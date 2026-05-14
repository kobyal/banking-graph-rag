"""FastAPI app — entry point for ``uvicorn banking_rag.api.app:app``.

Wires together:
    * JSON logging (configured first, in the lifespan hook)
    * Request-logging middleware (one structured event per request)
    * JWT-protected /ask + unauth /healthz routes
    * The GraphCypherQAChain — built once via lifespan, reused per request
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from banking_rag.api.errors import BankingRAGError
from banking_rag.api.logging_setup import setup_logging
from banking_rag.api.middleware import RequestLogMiddleware
from banking_rag.api.routes import router
from banking_rag.rag.chain import build_chain

# Install JSON logging at MODULE LOAD, not in the lifespan hook. Reason:
# uvicorn prints "Started server process" and "Waiting for application startup"
# BEFORE the lifespan runs. If we wait until lifespan to call setup_logging(),
# those two lines escape as plaintext. Doing it at import time means everything
# from "Waiting for application startup" onwards comes out as JSON.
setup_logging()

log = logging.getLogger("banking_rag.api.lifespan")
err_log = logging.getLogger("banking_rag.api.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs ONCE at startup, ONCE at shutdown."""
    log.info("lifespan.starting")

    # 2. Heavy machinery: connect to Neo4j, introspect schema, build the chain.
    app.state.chain = build_chain()
    log.info("lifespan.ready")

    yield

    # 3. Shutdown — driver / HTTP pool close on process exit; nothing to do.
    log.info("lifespan.shutdown")


app = FastAPI(
    title="Banking Graph RAG",
    description=(
        "Natural-language questions over a Neo4j banking graph. "
        "Two LLM calls bracket one DB call. JWT-protected. "
        "Every response includes the generated Cypher as an audit trail."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLogMiddleware)
app.include_router(router)


# =============================================================================
# CENTRAL ERROR HANDLER
# =============================================================================
# Every BankingRAGError raised anywhere (route handler, Depends dependency,
# middleware) is converted here into the standard JSON error response. Clients
# can switch on `error.code`; ops can filter Splunk on `error_code`.

@app.exception_handler(BankingRAGError)
async def _banking_rag_error_handler(
    request: Request,
    exc: BankingRAGError,
) -> JSONResponse:
    info = exc.info
    request_id = getattr(request.state, "request_id", None)

    body: dict = {
        "error": {
            "code":        exc.code.value,
            "message":     info.message,
            "explanation": info.explanation,
            "request_id":  request_id,
        }
    }
    if exc.detail:
        body["error"]["detail"] = exc.detail

    # WARNING for client errors, ERROR for server errors — controls alerting.
    log_method = getattr(err_log, info.log_level.lower())
    log_method(
        f"api.error.{exc.code.value.lower()}",
        extra={
            "error_code":   exc.code.value,
            "request_id":   request_id,
            "http_status":  info.http_status,
            "method":       request.method,
            "path":         request.url.path,
            "detail":       exc.detail,
        },
    )

    headers = {}
    # 401s get the standard WWW-Authenticate header so well-behaved clients
    # know what to do next.
    if info.http_status == 401:
        headers["WWW-Authenticate"] = "Bearer"

    return JSONResponse(status_code=info.http_status, content=body, headers=headers)
