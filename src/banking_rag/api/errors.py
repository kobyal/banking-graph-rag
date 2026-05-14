"""Centralized error catalog.

Every error the API returns is defined here exactly once. Each entry carries:

    * ``code``           — stable string identifier (e.g. ``AUTH_INVALID_SIGNATURE``)
                           used by clients and as a Splunk filter key
    * ``http_status``    — the HTTP status to return
    * ``message``        — short, user-facing one-liner
    * ``explanation``    — longer, developer-facing description of *why* this
                           happened and *what to do* about it
    * ``log_level``      — WARNING for client errors (4xx), ERROR for server
                           errors (5xx) — controls how it surfaces in alerts

The :class:`BankingRAGError` exception wraps a code. The single exception
handler registered in :mod:`banking_rag.api.app` converts the exception into
a consistent JSON response shape:

    {
        "error": {
            "code":        "AUTH_INVALID_SIGNATURE",
            "message":     "...",
            "explanation": "...",
            "request_id":  "8c2d-...",
            "detail":      "<optional extra context>"
        }
    }

Why centralized:
    - One source of truth — adding an error means one PR, one diff.
    - Clients can switch on ``error.code`` instead of regex-matching strings.
    - Logs include the same ``error_code`` field → Splunk dashboards per code.
    - The ``explanation`` lives next to the code so it doesn't drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


# =============================================================================
# Error definition shape
# =============================================================================

@dataclass(frozen=True)
class ErrorDef:
    """Static metadata for one error code."""

    http_status: int
    message:     str
    explanation: str
    log_level:   str = "WARNING"   # WARNING for 4xx, ERROR for 5xx


# =============================================================================
# Error codes — the stable identifiers
# =============================================================================

class ErrorCode(str, Enum):
    """The stable string identifier for every error.

    Inheriting from ``str`` makes ``code.value`` equivalent to the enum member
    in JSON serialization and comparison.
    """

    # ----- 4xx · auth ---------------------------------------------------------
    AUTH_MISSING_TOKEN      = "AUTH_MISSING_TOKEN"
    AUTH_MALFORMED_TOKEN    = "AUTH_MALFORMED_TOKEN"
    AUTH_INVALID_SIGNATURE  = "AUTH_INVALID_SIGNATURE"
    AUTH_EXPIRED_TOKEN      = "AUTH_EXPIRED_TOKEN"
    AUTH_MISSING_SUB_CLAIM  = "AUTH_MISSING_SUB_CLAIM"

    # ----- 5xx · server / infra ----------------------------------------------
    RAG_INTERNAL_ERROR         = "RAG_INTERNAL_ERROR"
    RAG_NEO4J_UNREACHABLE      = "RAG_NEO4J_UNREACHABLE"
    RAG_ANTHROPIC_UNAVAILABLE  = "RAG_ANTHROPIC_UNAVAILABLE"


# =============================================================================
# The catalog — single source of truth
# =============================================================================

ERROR_CATALOG: dict[ErrorCode, ErrorDef] = {
    # ----------------------------------------------------------------------
    # AUTH errors — all 401
    # ----------------------------------------------------------------------
    ErrorCode.AUTH_MISSING_TOKEN: ErrorDef(
        http_status=401,
        message="Missing Authorization Bearer token.",
        explanation=(
            "The request had no Authorization header, or the header value "
            "wasn't in the form 'Bearer <jwt>'. Acquire a token (in dev: "
            "`banking-rag-mint-jwt --subject <user>`) and send it as "
            "'Authorization: Bearer <token>'."
        ),
    ),

    ErrorCode.AUTH_MALFORMED_TOKEN: ErrorDef(
        http_status=401,
        message="Bearer token is malformed.",
        explanation=(
            "The provided token isn't a valid JWT structure (expected three "
            "dot-separated base64 segments). Common causes: the token was "
            "truncated in transit, the client URL-encoded it, or someone "
            "pasted a non-JWT string into the Authorization header."
        ),
    ),

    ErrorCode.AUTH_INVALID_SIGNATURE: ErrorDef(
        http_status=401,
        message="Bearer token signature verification failed.",
        explanation=(
            "The JWT signature does not match what the server recomputes "
            "with the configured JWT_SECRET. Common causes: token was minted "
            "with a different secret, the secret was rotated on the server "
            "after the token was issued, or the token was tampered with. "
            "Mint a fresh token against the current secret."
        ),
    ),

    ErrorCode.AUTH_EXPIRED_TOKEN: ErrorDef(
        http_status=401,
        message="Bearer token has expired.",
        explanation=(
            "The 'exp' claim on this token is in the past. Mint a fresh "
            "token. Default lifetime is JWT_DEFAULT_TTL_SECONDS (3600s); "
            "clients should re-mint before reaching that boundary."
        ),
    ),

    ErrorCode.AUTH_MISSING_SUB_CLAIM: ErrorDef(
        http_status=401,
        message="Bearer token is missing the required 'sub' claim.",
        explanation=(
            "Every token must carry a 'sub' (subject) claim — that's what "
            "the API records as 'user_id' in the audit log. Mint tokens via "
            "mint_token(subject='<user>') or "
            "`banking-rag-mint-jwt --subject <user>`."
        ),
    ),

    # ----------------------------------------------------------------------
    # SERVER / INFRA errors — 5xx
    # ----------------------------------------------------------------------
    ErrorCode.RAG_INTERNAL_ERROR: ErrorDef(
        http_status=500,
        message="Internal error processing the question.",
        explanation=(
            "An unexpected exception escaped the RAG pipeline (Cypher "
            "generation, Neo4j execution, or answer synthesis). Look up the "
            "API logs by 'request_id' — the full stack trace is logged as "
            "'ask.failed'. The chain's own try/except handles 'expected' "
            "failures (out-of-schema, OUT_OF_SCOPE) — this code means the "
            "failure was something else."
        ),
        log_level="ERROR",
    ),

    ErrorCode.RAG_NEO4J_UNREACHABLE: ErrorDef(
        http_status=503,
        message="Graph database is unreachable.",
        explanation=(
            "Couldn't open a Bolt session to Neo4j at the configured "
            "NEO4J_URI. Verify the container is healthy "
            "(`docker compose ps`), the URI is reachable from the API host, "
            "and credentials are correct. The chain depends on Neo4j being "
            "live; with it down, no question can be answered."
        ),
        log_level="ERROR",
    ),

    ErrorCode.RAG_ANTHROPIC_UNAVAILABLE: ErrorDef(
        http_status=503,
        message="LLM service is unavailable.",
        explanation=(
            "Couldn't reach the Anthropic API. Common causes: invalid "
            "ANTHROPIC_API_KEY, network issue between the API host and "
            "api.anthropic.com, Anthropic rate limit, or upstream outage. "
            "Check https://status.anthropic.com and the API logs."
        ),
        log_level="ERROR",
    ),
}


# Sanity check — every enum member must have a catalog entry.
_missing = [c for c in ErrorCode if c not in ERROR_CATALOG]
assert not _missing, f"ErrorCode without ERROR_CATALOG entry: {_missing}"


# =============================================================================
# Exception class — what we actually raise
# =============================================================================

class BankingRAGError(Exception):
    """All API errors raised by our code derive from this class.

    The exception handler registered in :mod:`banking_rag.api.app` converts
    each instance into the standard JSON error response.

    Example:
        raise BankingRAGError(ErrorCode.AUTH_INVALID_SIGNATURE)
        raise BankingRAGError(ErrorCode.RAG_INTERNAL_ERROR, detail=str(e))
    """

    def __init__(self, code: ErrorCode, *, detail: str | None = None) -> None:
        self.code:   ErrorCode = code
        self.detail: str | None = detail
        self.info:   ErrorDef = ERROR_CATALOG[code]
        super().__init__(f"{code.value}: {self.info.message}")
