"""HTTP routes.

``/healthz`` is unauthenticated (k8s / load-balancer probes hit it).
``/ask`` requires a valid JWT via :func:`banking_rag.api.auth.verify_jwt`.
"""

from __future__ import annotations

import hashlib
import logging
import time

from fastapi import APIRouter, Depends, Request

from banking_rag.api.auth import JWTClaims, verify_jwt
from banking_rag.api.errors import BankingRAGError, ErrorCode
from banking_rag.api.schemas import AskRequest, AskResponse
from banking_rag.rag.chain import answer as rag_answer
from banking_rag.rag.memory import with_history

router = APIRouter()
log = logging.getLogger("banking_rag.api.ask")


# =============================================================================
# /healthz — liveness probe. No auth, no DB, no LLM.
# =============================================================================

@router.get("/healthz", tags=["health"])
def healthz() -> dict:
    return {"status": "ok"}


# =============================================================================
# /ask — the real endpoint. Requires a valid Bearer JWT.
# =============================================================================

@router.post("/ask", response_model=AskResponse, tags=["rag"])
def ask(
    req: AskRequest,
    request: Request,
    claims: JWTClaims = Depends(verify_jwt),   # ← FastAPI runs Pydantic THEN this
) -> AskResponse:
    """Run one NL question through the chain.

    Emits two structured log events: ``ask.received`` (start) and
    ``ask.completed`` (end) — both include ``request_id`` and ``user_id``
    so Splunk can correlate them across a request's full lifecycle.
    """
    request_id = getattr(request.state, "request_id", None)
    chain = request.app.state.chain
    started = time.perf_counter()

    # Hash the question so we can correlate identical questions in logs
    # without leaking the raw text (PII / sensitive content).
    question_hash = hashlib.sha256(req.question.encode("utf-8")).hexdigest()[:12]

    log.info(
        "ask.received",
        extra={
            "request_id":    request_id,
            "user_id":       claims.sub,
            "question_hash": question_hash,
            "history_turns": len(req.chat_history),
        },
    )

    try:
        formatted = with_history(req.question, req.chat_history)
        out = rag_answer(chain, formatted)
    except Exception as e:
        log.exception(
            "ask.failed",
            extra={
                "request_id":    request_id,
                "user_id":       claims.sub,
                "question_hash": question_hash,
                "latency_ms":    int((time.perf_counter() - started) * 1000),
            },
        )
        # The chain's own try/except catches OUT_OF_SCOPE / unparseable Cypher
        # and returns a friendly fallback — so reaching here means something
        # genuinely unexpected exploded.
        raise BankingRAGError(ErrorCode.RAG_INTERNAL_ERROR, detail=str(e))

    latency_ms = int((time.perf_counter() - started) * 1000)
    guardrail_status = "fallback" if not out.cypher else "passed"

    log.info(
        "ask.completed",
        extra={
            "request_id":       request_id,
            "user_id":          claims.sub,
            "question_hash":    question_hash,
            "cypher_length":    len(out.cypher),
            "rows_returned":    len(out.results),
            "guardrail_status": guardrail_status,
            "latency_ms":       latency_ms,
        },
    )

    return AskResponse(
        question=req.question,
        answer=out.answer,
        cypher=out.cypher,
        cypher_copy_paste=out.cypher_copy_paste,
        results=out.results,
    )
