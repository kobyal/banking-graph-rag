"""The Graph RAG chain — built once at FastAPI startup, reused per request.

Pipeline:
    NL question → Claude writes Cypher → Neo4j executes → Claude summarizes → answer.

Two LLM calls bracket one DB call. The two prompts (CYPHER_GEN_PROMPT and
CYPHER_QA_PROMPT) are overrides of LangChain's stock templates — see
:mod:`banking_rag.rag.prompts` for the *why*.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_anthropic import ChatAnthropic
from langchain_neo4j import GraphCypherQAChain

from banking_rag.config import get_settings
from banking_rag.rag.guardrails import ReadOnlyNeo4jGraph
from banking_rag.rag.prompts import CYPHER_GEN_PROMPT, CYPHER_QA_PROMPT
from banking_rag.rag.serialization import jsonable, to_copy_paste

log = logging.getLogger("banking_rag.rag.chain")


# =============================================================================
# RESPONSE SHAPE — internal type, converted to Pydantic at the HTTP boundary
# =============================================================================

@dataclass
class RagAnswer:
    """Internal shape returned by :func:`answer`. The API layer maps this to a
    Pydantic ``AskResponse`` before serializing to JSON.
    """
    question:          str
    answer:            str          # natural-language answer (LLM call #2 output)
    cypher:            str          # the Cypher Claude generated (for inspection)
    cypher_copy_paste: str          # one-line, single-quoted — paste into Neo4j Browser
    results:           list[dict]   # raw rows Neo4j returned


# =============================================================================
# CHAIN BUILDER — called once at FastAPI startup
# =============================================================================

def build_chain() -> GraphCypherQAChain:
    """Construct the chain. Heavy — schema introspection happens here.

    Called inside FastAPI's lifespan hook so it runs ONCE per process. Every
    ``/ask`` request reuses the returned object — no chain rebuild, no schema
    re-fetch.
    """
    settings = get_settings()

    log.info("chain.build.start",
             extra={"neo4j_uri": settings.neo4j_uri, "model": settings.anthropic_model})

    graph = ReadOnlyNeo4jGraph(
        url=settings.neo4j_uri,
        username=settings.neo4j_user,
        password=settings.neo4j_password,
    )
    # Fetches the live schema via apoc.meta.data() and caches it on the graph.
    graph.refresh_schema()

    # temperature=0 → deterministic Cypher. Same question → same query → debuggable.
    # Pass the key explicitly so we don't depend on os.environ side-effects from
    # load_dotenv — pydantic-settings reads the .env without populating environ.
    llm = ChatAnthropic(
        model=settings.anthropic_model,
        temperature=0,
        api_key=settings.anthropic_api_key,
    )

    # allow_dangerous_requests=True is required by langchain-neo4j as an
    # explicit acknowledgement that LLM-generated Cypher could in principle
    # issue writes. Our ReadOnlyNeo4jGraph regex + the prompt's read-only
    # rule are the actual guardrails — that flag is just a yes-I-understand.
    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        cypher_prompt=CYPHER_GEN_PROMPT,   # OURS — overrides LangChain default
        qa_prompt=CYPHER_QA_PROMPT,        # OURS — overrides LangChain default
        verbose=False,                     # JSON logger is the source of truth
        return_intermediate_steps=True,    # so we can expose the Cypher + rows
        allow_dangerous_requests=True,
    )
    log.info("chain.build.complete")
    return chain


# =============================================================================
# ANSWER — single-question entry point
# =============================================================================

def answer(chain: GraphCypherQAChain, question: str) -> RagAnswer:
    """Run one question through the chain.

    Returns a :class:`RagAnswer`. Errors inside the chain (typically the LLM
    returning prose where Cypher was expected — e.g. OUT_OF_SCOPE — which
    Neo4j then throws on) are caught and converted to a friendly fallback.

    GraphCypherQAChain.invoke returns::

        {
            "query": "<input>",
            "result": "<final NL answer>",
            "intermediate_steps": [
                {"query":   "<generated Cypher>"},
                {"context": [<rows from Neo4j>]},
            ],
        }
    """
    try:
        out = chain.invoke({"query": question})
    except Exception:
        # Friendly fallback — the chain has a quirk where the LLM may return
        # prose in the Cypher slot for unanswerable questions; Neo4j throws.
        return RagAnswer(
            question=question,
            answer=(
                "I couldn't answer that. The question may be outside the "
                "available schema, which only contains Branch, Customer, "
                "Account, and Transaction. Try rephrasing or asking about "
                "data the graph actually contains."
            ),
            cypher="",
            cypher_copy_paste="",
            results=[],
        )

    cypher = ""
    results: list[dict] = []
    for step in out.get("intermediate_steps", []):
        if not isinstance(step, dict):
            continue
        if "query" in step:
            cypher = step["query"]
        if "context" in step:
            results = [jsonable(row) for row in step["context"]]

    return RagAnswer(
        question=question,
        answer=out.get("result", ""),
        cypher=cypher,
        cypher_copy_paste=to_copy_paste(cypher),
        results=results,
    )
