"""
api.py
======
FastAPI app exposing the Graph RAG pipeline as an HTTP service.

ENDPOINTS
---------
  GET  /healthz   — liveness probe
  POST /ask       — body: {"question": "..."}; returns answer + Cypher + rows
  GET  /docs      — auto-generated Swagger UI (FastAPI gives this for free)

WHY A BACKEND (vs Streamlit calling rag.answer directly):
  - Separation of concerns: UI knows nothing about Neo4j or LangChain.
  - Same backend can later serve a React app, a Slack bot, or curl/Postman.

RUN
---
  cd 3_rag
  uvicorn api:app --reload --port 8000

  Then open http://localhost:8000/docs to test interactively.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import rag


# =============================================================================
# REQUEST / RESPONSE — Pydantic = runtime validation + auto OpenAPI schema
# =============================================================================

class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Natural-language question over the banking graph.",
        examples=["Who has the most accounts?"],
    )
    chat_history: list[dict] = Field(
        default_factory=list,
        description=(
            "Optional list of prior turns ({role, content}) for multi-turn "
            "context. The most recent few turns are prepended to the question."
        ),
    )


class AskResponse(BaseModel):
    question: str
    answer: str
    cypher: str
    cypher_copy_paste: str
    results: list[dict]


# =============================================================================
# LIFESPAN — build the chain once at startup, reuse it on every request
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: connect to Neo4j, introspect schema, build the LangChain chain.
    app.state.chain = rag.build_chain()
    yield
    # Shutdown: Neo4j driver / Anthropic HTTP pool close on process exit.


app = FastAPI(
    title="Koby Graph RAG",
    description="Banking Graph RAG over Neo4j. Ask in natural language.",
    version="0.1.0",
    lifespan=lifespan,
)


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        # Wrap the question with recent history so the LLM can resolve
        # pronouns / continuations ("how many transactions did SHE send?").
        formatted = rag.with_history(req.question, req.chat_history)
        out = rag.answer(app.state.chain, formatted)
    except Exception as e:
        # In prod we'd lock down the message; in the demo, surfacing the
        # underlying error (bad Cypher, Neo4j down, rate limit) is more useful.
        raise HTTPException(status_code=500, detail=str(e))
    return AskResponse(
        question=req.question,   # return the user's original, not the wrapped form
        answer=out.answer,
        cypher=out.cypher,
        cypher_copy_paste=out.cypher_copy_paste,
        results=out.results,
    )
