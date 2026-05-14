"""Streamlit chatbot UI — talks ONLY to the FastAPI backend over HTTP.

Run:
    streamlit run src/banking_rag/ui/chatbot.py

Streamlit knows nothing about Neo4j, LangChain, or Anthropic. It POSTs to
``/ask`` and renders the JSON response. Auth: auto-mints a short-lived JWT
using the shared ``JWT_SECRET`` so demos work end-to-end.
"""

from __future__ import annotations

import requests
import streamlit as st

from banking_rag.api.auth import mint_token
from banking_rag.config import get_settings

settings = get_settings()
BACKEND_URL = settings.api_backend_url
REQUEST_TIMEOUT_SEC = 60


# =============================================================================
# AUTH HELPER — mint a token at startup so every /ask is authenticated
# =============================================================================

def _build_auth_header() -> dict:
    """Mint a JWT signed with the shared secret. Empty dict if it fails."""
    try:
        token = mint_token(subject="streamlit-demo", ttl_seconds=3600)
        return {"Authorization": f"Bearer {token}"}
    except Exception as e:    # noqa: BLE001 — Streamlit demo, surface the error
        st.warning(f"Could not mint JWT: {e}. /ask calls will likely 401.")
        return {}


AUTH_HEADERS = _build_auth_header()


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Banking Graph RAG",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# SIDEBAR — example questions + health check + clear
# =============================================================================

EXAMPLES = [
    "How many customers do we have?",
    "Who has the most accounts? Top 3.",
    "What are the 5 largest completed transactions?",
    "Who did Jesse Flowers send money to?",
    "How many accounts are at the Tel Aviv branch?",
    "What is the home address of Jesse Flowers?",   # deliberate out-of-schema
]

with st.sidebar:
    st.header("Example questions")
    st.caption("Click any to ask it.")
    for ex in EXAMPLES:
        if st.button(ex, key=f"ex::{ex}", use_container_width=True):
            st.session_state.pending_question = ex
            st.rerun()

    st.divider()
    st.caption(f"Backend: `{BACKEND_URL}`")
    if st.button("Health check", use_container_width=True):
        try:
            r = requests.get(f"{BACKEND_URL}/healthz", timeout=5)
            r.raise_for_status()
            st.success(f"Backend OK — {r.json()}")
        except Exception as e:
            st.error(f"Backend down — {e}")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# =============================================================================
# MAIN — chat surface
# =============================================================================

st.title("Banking Graph RAG")
st.caption(
    "Ask questions in natural language. The backend translates each question "
    "to Cypher, runs it on Neo4j, and grounds the answer in the returned rows."
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_message(msg: dict) -> None:
    """Render a single message + its inspectable artifacts (Cypher, rows)."""
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("cypher"):
            with st.expander("Show generated Cypher"):
                st.code(msg["cypher"], language="cypher")
                st.caption(
                    "Paste this into Neo4j Browser at "
                    "http://localhost:7474 — it returns the same rows."
                )
        if msg.get("results"):
            with st.expander(f"Show graph results ({len(msg['results'])} rows)"):
                st.dataframe(msg["results"], use_container_width=True)


# History replay (Streamlit re-runs the script per interaction).
for msg in st.session_state.messages:
    render_message(msg)


# Either a sidebar example was clicked (pending_question), or the user typed.
question = st.session_state.pop("pending_question", None) or st.chat_input(
    "Ask a question..."
)

if question:
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    # Filter out empty + prior backend errors so junk doesn't leak into LLM context.
    history_to_send = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
        if m.get("role") in ("user", "assistant")
        and m.get("content")
        and not m.get("content", "").startswith("Backend error:")
    ]

    with st.chat_message("assistant"):
        with st.spinner("Asking the graph..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={"question": question, "chat_history": history_to_send},
                    headers=AUTH_HEADERS,
                    timeout=REQUEST_TIMEOUT_SEC,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.exceptions.RequestException as e:
                err = f"Backend error: {e}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
                st.stop()

        assistant_msg = {
            "role":    "assistant",
            "content": data["answer"],
            "cypher":  data.get("cypher_copy_paste", ""),
            "results": data.get("results", []),
        }
        st.markdown(assistant_msg["content"])
        if assistant_msg["cypher"]:
            with st.expander("Show generated Cypher"):
                st.code(assistant_msg["cypher"], language="cypher")
                st.caption(
                    "Paste this into Neo4j Browser at "
                    "http://localhost:7474 — it returns the same rows."
                )
        if assistant_msg["results"]:
            with st.expander(f"Show graph results ({len(assistant_msg['results'])} rows)"):
                st.dataframe(assistant_msg["results"], use_container_width=True)
        st.session_state.messages.append(assistant_msg)
