"""Banking Graph RAG — package root.

Public submodules:
    banking_rag.config        — typed settings (env vars in, Settings out)
    banking_rag.data          — synthetic CSV generator
    banking_rag.db            — Neo4j loader + Cypher constants
    banking_rag.rag           — LangChain orchestration (prompts, chain, guardrails)
    banking_rag.api           — FastAPI app, JWT auth, JSON logging
    banking_rag.ui            — Streamlit chatbot
"""

__version__ = "0.2.0"
