"""Boundary serializers — keep Pydantic + Splunk happy.

Two helpers:

:func:`to_copy_paste`
    Collapse Cypher to one line + swap " for '. Lets the UI emit a
    ``cypher_copy_paste`` field that pastes cleanly into Neo4j Browser.

:func:`jsonable`
    Neo4j temporal types (``DateTime``, ``Date``, ``Time``, ``Duration``) are
    not JSON-serializable by Pydantic. Coerce them to ISO strings here, at the
    chain boundary, so the rest of the stack only sees primitives.
"""

from __future__ import annotations

import re
from typing import Any

from neo4j.time import Date, DateTime, Duration, Time


def to_copy_paste(cypher: str) -> str:
    """Flatten Cypher to one line + single-quote string literals."""
    one_line = re.sub(r"\s+", " ", cypher).strip()
    return one_line.replace('"', "'")


def jsonable(value: Any) -> Any:
    """Recursively coerce Neo4j temporal types to ISO strings."""
    if isinstance(value, (DateTime, Date, Time, Duration)):
        return value.iso_format()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    return value
