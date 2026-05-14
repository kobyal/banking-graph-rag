"""Per-request structured logging middleware.

Emits one JSON event on completion (or on exception) for every HTTP request:

    {
      "ts": "...",
      "level": "INFO",
      "msg": "request.completed",
      "request_id": "...",
      "method": "POST",
      "path": "/ask",
      "status_code": 200,
      "latency_ms": 1834
    }

A ``request_id`` is generated (or honored if the client sends ``X-Request-Id``)
and stashed on ``request.state.request_id`` so route handlers can include it
in their own log events.
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

log = logging.getLogger("banking_rag.api.request")


class RequestLogMiddleware(BaseHTTPMiddleware):
    """Logs one structured event per HTTP request."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
        request.state.request_id = request_id

        start = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            latency_ms = int((time.perf_counter() - start) * 1000)
            log.exception(
                "request.error",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "latency_ms": latency_ms,
                },
            )
            raise

        latency_ms = int((time.perf_counter() - start) * 1000)

        # Echo the request_id so clients can correlate their logs with ours.
        response.headers["X-Request-Id"] = request_id

        log.info(
            "request.completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        return response
