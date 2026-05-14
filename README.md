# Banking Graph RAG

Ask questions in plain English about a banking dataset. The system translates
each question to **Cypher**, runs it on **Neo4j**, and answers grounded in the
returned rows. Every answer comes with the generated Cypher so the user (or an
auditor) can re-run it and verify independently.

All data is synthetic — names from [Faker](https://faker.readthedocs.io/), no
real customers, no real transactions.

---

## Architecture

```
┌──────────────┐    HTTP     ┌────────────────────────┐
│  Streamlit   │ ──────────► │  FastAPI backend       │
│  chatbot     │  + JWT      │  /healthz · /ask       │
│  (port 8501) │             │  JSON logs · JWT auth  │
└──────────────┘             │  (port 8000)           │
                             └─────────┬──────────────┘
                                       │
                       ┌───────────────┴───────────────┐
                       ▼                               ▼
              ┌────────────────┐              ┌────────────────┐
              │  Neo4j 5       │              │  Anthropic     │
              │  + APOC        │              │  Claude        │
              │  Bolt :7687    │              │  /v1/messages  │
              └────────────────┘              └────────────────┘
```

Per `/ask` request: **2 LLM calls bracket 1 DB call.**

- **LLM #1** — generates Cypher from the question + live schema.
- **Bolt** — Neo4j executes the Cypher, returns row dicts.
- **LLM #2** — synthesizes a natural-language answer from the rows.

Two guardrails make it strictly read-only:

1. **Prompt-level** — `CYPHER_GEN_PROMPT` forbids write keywords; refuses
   off-topic questions with the `OUT_OF_SCOPE` sentinel.
2. **Driver-level** — `ReadOnlyNeo4jGraph` is a `Neo4jGraph` subclass that
   regex-rejects any write keyword *before* it reaches Neo4j.

---

## Project layout

```
shimon/
├── pyproject.toml                 # one source of truth (deps + entry points)
├── README.md
├── .env.example
├── docker-compose.yml             # Neo4j + APOC
├── data/                          # generated CSVs (gitignored)
└── src/banking_rag/               # the package
    ├── config.py                  # typed Settings (env vars in)
    ├── data/generator.py          # synthetic CSV generator
    ├── db/                        # Neo4j loader + Cypher constants
    │   ├── cypher.py
    │   └── loader.py
    ├── rag/                       # the chain
    │   ├── prompts.py             # CYPHER_GEN_PROMPT, CYPHER_QA_PROMPT
    │   ├── guardrails.py          # ReadOnlyNeo4jGraph
    │   ├── memory.py              # with_history
    │   ├── serialization.py       # jsonable, to_copy_paste
    │   └── chain.py               # build_chain, answer
    ├── api/                       # FastAPI app
    │   ├── app.py                 # FastAPI instance + lifespan
    │   ├── routes.py              # /healthz, /ask
    │   ├── schemas.py             # AskRequest, AskResponse
    │   ├── auth.py                # JWT verification + mint CLI
    │   ├── logging_setup.py       # JSON formatter for Splunk
    │   └── middleware.py          # per-request structured logging
    └── ui/chatbot.py              # Streamlit UI
```

---

## Quick start

```bash
# 1. Install (editable) — pulls in all deps from pyproject.toml
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Copy .env and fill in ANTHROPIC_API_KEY + JWT_SECRET
cp .env.example .env

# 3. Start Neo4j
docker compose up -d

# 4. Generate the synthetic dataset
banking-rag-generate-data

# 5. Load it into Neo4j
banking-rag-load-neo4j

# 6. Run the API (in one terminal)
uvicorn banking_rag.api.app:app --reload --port 8000

# 7. Run the UI (in another terminal)
streamlit run src/banking_rag/ui/chatbot.py
```

Open the chatbot at http://localhost:8501.
Swagger at http://localhost:8000/docs.

---

## Authentication — JWT

All `/ask` calls require a `Bearer` token. The mechanism is
[`fastapi.security.HTTPBearer`](https://fastapi.tiangolo.com/reference/security/?h=httpbearer#fastapi.security.HTTPBearer)
+ PyJWT (`HS256`).

**Mint a token for curl:**
```bash
TOKEN=$(banking-rag-mint-jwt --subject demo)
curl -X POST http://localhost:8000/ask \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "How many customers do we have?"}'
```

**Streamlit** mints its own token at startup using the shared `JWT_SECRET`.

**For demos without a token**, set `JWT_VERIFY=false` in `.env`. The endpoint
still requires *some* token but skips the signature check (so a bare
`Authorization: Bearer demo` works).

`/healthz` is unauthenticated — it's the liveness probe for load balancers.

---

## Logging — JSON for Splunk

Every log line is one JSON object on stdout. Each HTTP request emits:

```json
{
  "ts":          "2026-05-14T10:30:00.123Z",
  "level":       "INFO",
  "logger":      "banking_rag.api.request",
  "msg":         "request.completed",
  "request_id":  "8c2d…",
  "method":      "POST",
  "path":        "/ask",
  "status_code": 200,
  "latency_ms":  1834,
  "app":         "banking-graph-rag",
  "env":         "dev"
}
```

`/ask` adds a richer `ask.completed` event with `user_id` (from the JWT),
`question_hash`, `cypher_length`, `rows_returned`, `guardrail_status`, and
`latency_ms`.

Point Splunk's UF at stdout (or pipe to a file). `sourcetype=_json` and you're
done.

Tune verbosity via `LOG_LEVEL=INFO|DEBUG|WARNING|ERROR` in `.env`.

---

## Tests

```bash
pip install -e ".[dev]"
pytest                 # placeholder — golden-set harness lives in V2
ruff check src/        # lint
```

---

## V2 — designed, not yet built

- **Hybrid retrieval** — vector layer for fuzzy entity resolution
  (`"sara"` → `"Sarah Rivera"` before Cypher generation).
- **Eval harness** — golden set of ~50 questions, row-equivalence checks +
  LLM-as-judge for NL answer quality, gated in CI.
- **Structured outputs** — move LLM #1 from prompt-only to Anthropic's
  tool-use API. Hard-typed Cypher, no parsing.
- **Audit log** — every `(question, cypher, rows, user_id)` retained for the
  regulator's window. The `cypher_copy_paste` field is the audit trail.
