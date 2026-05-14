"""Driver-level guardrail — rejects write Cypher before it reaches Neo4j.

This is defense in depth — the Cypher-generation prompt also forbids write
keywords, but if the prompt is bypassed (prompt injection, model misbehavior,
or the model just being clever), the regex catches it at the driver layer.

The pair (prompt rule + driver regex) makes ``/ask`` strictly read-only by
construction.
"""

from __future__ import annotations

import re

from langchain_neo4j import Neo4jGraph

WRITE_KEYWORDS_RE = re.compile(
    r"\b(CREATE|DELETE|MERGE|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b",
    re.IGNORECASE,
)


class ReadOnlyNeo4jGraph(Neo4jGraph):
    """Subclass of langchain-neo4j's ``Neo4jGraph`` that rejects any Cypher
    containing a write keyword.

    The chain's ``try/except`` in :func:`banking_rag.rag.chain.answer` turns
    a rejection into the friendly fallback message instead of a 500.
    """

    def query(self, query: str, params: dict | None = None) -> list[dict]:
        if WRITE_KEYWORDS_RE.search(query):
            raise ValueError(
                "Read-only mode: query contains a forbidden write keyword."
            )
        return super().query(query, params or {})
