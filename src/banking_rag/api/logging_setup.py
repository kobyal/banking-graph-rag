"""Production-grade structured logging for Splunk.

Every log line is one JSON object on stdout. Splunk's universal forwarder
picks up stdout, treats each line as one event, and parses the JSON into
indexed fields automatically (sourcetype = ``_json``).

Field conventions used here:
    ts           — ISO 8601 UTC with millisecond precision (Splunk-friendly)
    level        — INFO / WARNING / ERROR / CRITICAL
    logger       — Python logger name, e.g. "banking_rag.api.ask"
    msg          — short event name, e.g. "ask.completed"
    app, env     — for filtering across services / environments
    request_id   — UUID per HTTP request (set by RequestLogMiddleware)
    user_id      — sub claim from the JWT (for audit trail)
    latency_ms   — request duration in ms

Anything passed via ``extra={...}`` on a log call gets merged in as additional
top-level keys — pass per-event context that way.

This module is NOT named ``logging`` because that would shadow stdlib's
:mod:`logging` package inside the rest of the codebase. Always import via
``from banking_rag.api.logging_setup import setup_logging``.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

from pythonjsonlogger import jsonlogger

from banking_rag.config import get_settings


class SplunkJsonFormatter(jsonlogger.JsonFormatter):
    """Adds Splunk-friendly fields on top of the default JsonFormatter."""

    def add_fields(self, log_record, record, message_dict):
        super().add_fields(log_record, record, message_dict)

        # Splunk prefers ISO 8601 UTC with millisecond precision.
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc)
        log_record["ts"] = (
            ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(record.msecs):03d}Z"
        )
        log_record.pop("asctime", None)
        log_record.pop("timestamp", None)

        # Short, uppercase level — easier to grep / facet on in Splunk.
        log_record["level"] = (
            log_record.get("level") or record.levelname
        ).upper()
        log_record["logger"] = record.name

        # App-level tags for cross-service filtering.
        settings = get_settings()
        log_record.setdefault("app", settings.app_name)
        log_record.setdefault("env", settings.app_env)


_CONFIGURED = False


def setup_logging() -> None:
    """Install the JSON formatter on the root logger.

    Safe to call multiple times — only configures once. Called from the
    FastAPI lifespan hook so all subsequent logs (ours + uvicorn's) are JSON.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    settings = get_settings()

    handler = logging.StreamHandler(sys.stdout)
    # The format string just lists which LogRecord attributes to consider —
    # they each end up as JSON keys via add_fields above.
    handler.setFormatter(SplunkJsonFormatter("%(message)s %(level)s %(logger)s"))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level.upper())

    # Route uvicorn's loggers through ours so its access + error events also
    # come out as JSON (instead of uvicorn's default text format).
    for noisy in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        lg = logging.getLogger(noisy)
        lg.handlers.clear()
        lg.propagate = True

    _CONFIGURED = True
    logging.getLogger("banking_rag.api.logging_setup").info(
        "logging.configured",
        extra={"log_level": settings.log_level.upper()},
    )
