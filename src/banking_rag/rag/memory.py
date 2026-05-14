"""Multi-turn conversation memory — prepend recent turns to a question
so the LLM can resolve pronouns and continuations.

The backend itself is stateless. The Streamlit client (or any other client)
sends the recent history along with the new question. We just trim it to
the last 6 turns and inline it as plain text into the prompt.
"""

from __future__ import annotations

MAX_TURNS = 6


def with_history(question: str, chat_history: list[dict]) -> str:
    """Wrap a question with the last :data:`MAX_TURNS` conversation turns.

    Args:
        question: the new user question.
        chat_history: a list of ``{"role": "user"|"assistant", "content": str}``
            dicts, oldest first. ``role`` is normalized to title-case; entries
            with empty content or prior ``"Backend error:"`` messages are
            skipped so junk doesn't leak into the LLM's context.

    Returns:
        Either the unchanged question (if there's no usable history) or a
        block of the form::

            Previous conversation (for context — answer the current question only):
            User: <prior question>
            Assistant: <prior answer>
            ...

            Current question: <question>
    """
    if not chat_history:
        return question

    lines: list[str] = []
    for turn in chat_history[-MAX_TURNS:]:
        role = (turn.get("role") or "").strip().capitalize()
        content = (turn.get("content") or "").strip()
        if role and content and not content.startswith("Backend error:"):
            lines.append(f"{role}: {content}")

    if not lines:
        return question

    return (
        "Previous conversation (for context — answer the current question only):\n"
        + "\n".join(lines)
        + f"\n\nCurrent question: {question}"
    )
