"""Graph RAG orchestration — prompts, guardrails, chain, memory.

Public API:
    build_chain()  -- one chain instance, reused per request
    answer()       -- run a single question through the chain
    with_history() -- prepend recent conversation turns to a question
"""

from banking_rag.rag.chain import RagAnswer, answer, build_chain
from banking_rag.rag.memory import with_history

__all__ = ["build_chain", "answer", "RagAnswer", "with_history"]
