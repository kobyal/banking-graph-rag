"""
chatbot.py
==========
Streamlit chatbot UI for the Banking Graph RAG.

ARCHITECTURE
------------
  This UI process talks ONLY to the Step 3 FastAPI backend over HTTP.
  Streamlit knows nothing about Neo4j, LangChain, or Anthropic. The same
  backend can later serve a different UI (React, Slack, CLI) without changes.

WHY STREAMLIT (vs raw HTML / React / Gradio):
  - Pure Python, ~100 lines for a real chat UI.
  - st.chat_message + st.chat_input give chat-shaped components for free.
  - st.session_state preserves conversation history across reruns.
  - Built-in expanders work well for the "Show generated Cypher" panel.

RUN
---
  pip install -r 4_chatbot/requirements.txt
  streamlit run 4_chatbot/chatbot.py

  Backend must be running at $RAG_BACKEND_URL (default http://localhost:8000).
"""

from __future__ import annotations

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

BACKEND_URL = os.getenv("RAG_BACKEND_URL", "http://localhost:8000")
REQUEST_TIMEOUT_SEC = 60


# =============================================================================
# PAGE CONFIG — runs once per browser tab
# =============================================================================

st.set_page_config(
    page_title="Banking Graph RAG",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# SIDEBAR — example questions + backend health check
# =============================================================================

EXAMPLES = [
    "How many customers do we have?",
    "Who has the most accounts? Top 3.",
    "What are the 5 largest completed transactions?",
    "Who did Jesse Flowers send money to?",
    "How many accounts are at the Tel Aviv branch?",
    "What is the home address of Jesse Flowers?",  # deliberate out-of-schema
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
            with st.expander(
                f"Show graph results ({len(msg['results'])} rows)"
            ):
                st.dataframe(msg["results"], use_container_width=True)


# Replay conversation history (Streamlit re-runs the script on every interaction;
# this loop ensures past turns stay visible).
for msg in st.session_state.messages:
    render_message(msg)


# Either the user clicked a sidebar example (→ pending_question) or typed in
# the chat box. Whichever fires, the rest of the flow is identical.
question = st.session_state.pop("pending_question", None) or st.chat_input(
    "Ask a question..."
)

if question:
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    # Send PRIOR turns as chat_history so the backend can resolve pronouns /
    # continuations across turns. We just appended user_msg, so [:-1] excludes
    # it. Filter out errors so they don't pollute LLM context.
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
                    timeout=REQUEST_TIMEOUT_SEC,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.exceptions.RequestException as e:
                err = f"Backend error: {e}"
                st.error(err)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err}
                )
                st.stop()

        assistant_msg = {
            "role": "assistant",
            "content": data["answer"],
            "cypher": data.get("cypher_copy_paste", ""),
            "results": data.get("results", []),
        }
        # Render now (so the spinner-wrapped st.chat_message context shows it)
        # AND save to history so it persists across the next rerun.
        st.markdown(assistant_msg["content"])
        if assistant_msg["cypher"]:
            with st.expander("Show generated Cypher"):
                st.code(assistant_msg["cypher"], language="cypher")
                st.caption(
                    "Paste this into Neo4j Browser at "
                    "http://localhost:7474 — it returns the same rows."
                )
        if assistant_msg["results"]:
            with st.expander(
                f"Show graph results ({len(assistant_msg['results'])} rows)"
            ):
                st.dataframe(
                    assistant_msg["results"], use_container_width=True
                )
        st.session_state.messages.append(assistant_msg)
