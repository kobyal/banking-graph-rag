"""
rag.py
======
Core Graph RAG logic. Wraps LangChain's GraphCypherQAChain with our Neo4j
graph and Anthropic Claude as the LLM.

PIPELINE
--------
  NL question   →   Claude writes Cypher   →   Neo4j executes
                →   Claude summarizes results   →   final answer

Why GraphCypherQAChain:
  - Schema introspection: graph.refresh_schema() pulls the live labels,
    relationships, and properties and feeds them into the system prompt, so
    the generated Cypher respects what actually exists in the DB.
  - return_intermediate_steps=True surfaces the generated Cypher AND the raw
    Neo4j rows. Both are exposed in the API response for inspection.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)


# =============================================================================
# CONFIG
# =============================================================================

NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "koby1234")

# Default to Haiku 4.5 — small schema, simple Cypher, cheap + fast is right.
# Override via env: ANTHROPIC_MODEL=claude-sonnet-4-6 for harder questions.
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")


# =============================================================================
# RESPONSE SHAPE — what the API returns to the caller
# =============================================================================

@dataclass
class RagAnswer:
    question: str
    answer: str              # natural-language answer
    cypher: str              # the Cypher Claude generated (for inspection)
    cypher_copy_paste: str   # single-line, single-quoted — paste into Neo4j Browser
    results: list[dict]      # raw rows Neo4j returned


def _to_copy_paste(cypher: str) -> str:
    # Collapse whitespace to one line and swap " for ' so the string is safe
    # to paste directly into Neo4j Browser without JSON-escape artifacts.
    one_line = re.sub(r"\s+", " ", cypher).strip()
    return one_line.replace('"', "'")


# =============================================================================
# CHAIN BUILDER — called once at FastAPI startup, reused per request
# =============================================================================

def build_chain() -> GraphCypherQAChain:
    """
    Build a single chain instance. Schema introspection is non-trivial; doing
    it once at startup means each /ask request is a fast LLM round-trip only.
    """
    graph = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
    )
    graph.refresh_schema()

    # temperature=0 → deterministic Cypher generation. Two runs of the same
    # question should produce the same query, which makes debugging tractable.
    llm = ChatAnthropic(
        model=ANTHROPIC_MODEL,
        temperature=0,
    )

    # allow_dangerous_requests=True acknowledges that LLM-generated Cypher
    # could in principle issue destructive queries (DELETE, REMOVE). Acceptable
    # for a synthetic-data demo we own; would lock down with a read-only Neo4j
    # role in production.
    chain = GraphCypherQAChain.from_llm(
        llm=llm,
        graph=graph,
        verbose=True,
        return_intermediate_steps=True,
        allow_dangerous_requests=True,
    )
    return chain


# =============================================================================
# ANSWER — single-question entry point
# =============================================================================

def answer(chain: GraphCypherQAChain, question: str) -> RagAnswer:
    """
    Run one question through the chain.

    GraphCypherQAChain.invoke returns a dict shaped like:
      {
        "query": "<the input question>",
        "result": "<final NL answer>",
        "intermediate_steps": [
            {"query":   "<generated Cypher>"},
            {"context": [<rows from Neo4j>]},
        ],
      }

    Graceful-failure note: GraphCypherQAChain has a known quirk — when the LLM
    decides a question is unanswerable from the schema (e.g. "What's Jesse's
    home address?"), it sometimes returns a natural-language refusal in the
    Cypher slot. The chain then tries to execute that prose against Neo4j,
    which throws a CypherSyntaxError. We catch it here and return a friendly
    answer instead of letting the API bubble a 500.
    """
    try:
        out = chain.invoke({"query": question})
    except Exception:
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
            results = list(step["context"])

    return RagAnswer(
        question=question,
        answer=out.get("result", ""),
        cypher=cypher,
        cypher_copy_paste=_to_copy_paste(cypher),
        results=results,
    )
