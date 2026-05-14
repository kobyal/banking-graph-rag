"""Pydantic request / response models for the API.

These are the public HTTP contract. Pydantic validates incoming JSON against
``AskRequest`` BEFORE our handler runs — malformed bodies return 422 with no
code of ours executed.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """POST /ask body."""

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
    """POST /ask response."""

    question:          str
    answer:            str
    cypher:            str
    cypher_copy_paste: str
    results:           list[dict]
