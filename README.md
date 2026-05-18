# Banking Graph RAG

Ask questions in plain English about a synthetic banking dataset. The system translates each question to Cypher, runs it on Neo4j, and answers grounded in the returned rows.

All data is synthetic — names from [Faker](https://faker.readthedocs.io/), no real customers or transactions.

---

## Architecture

```
┌─────────────┐    HTTP     ┌──────────────────────┐
│  Streamlit  │ ──────────► │  FastAPI backend     │
│  chatbot    │             │  /ask endpoint       │
│  (port 8501)│             │  (port 8000)         │
└─────────────┘             └──────┬───────────────┘
                                   │
                ┌──────────────────┴──────────────────┐
                ▼                                     ▼
        ┌──────────────┐                    ┌────────────────┐
        │  Neo4j 5     │                    │  Anthropic     │
        │  + APOC      │                    │  Claude        │
        │  (port 7687) │                    │  (HTTPS)       │
        └──────────────┘                    └────────────────┘
```

Each `/ask` is two LLM calls (Cypher generation, then answer synthesis) wrapped around one Neo4j query.

---

## Run

Prereqs: Python 3.11+, Docker, an Anthropic API key.

```bash
python3 -m venv .venv && source .venv/bin/activate

pip install -r 1_generate_data/requirements.txt \
            -r 2_load_to_neo4j/requirements.txt \
            -r 3_rag/requirements.txt \
            -r 4_chatbot/requirements.txt

echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env

python 1_generate_data/generate_data.py
docker compose up -d                      # wait for "healthy" via: docker compose ps
python 2_load_to_neo4j/load_to_neo4j.py

cd 3_rag && uvicorn api:app --reload --port 8000   # terminal 1
streamlit run 4_chatbot/chatbot.py                  # terminal 2
```

| URL                         | What                                          |
|-----------------------------|-----------------------------------------------|
| http://localhost:8501       | Streamlit chatbot                             |
| http://localhost:8000/docs  | Backend Swagger UI                            |
| http://localhost:7474       | Neo4j Browser (`neo4j` / `koby1234`)          |

---

## Dataset

200 customers, 5 branches, ~330 accounts, 3,000 transactions over the last year. Generated from a fixed seed (default `42`); same seed reproduces the same data. Output: 4 CSVs in `data/`.

Distributions chosen to look less artificial:

- Transaction amounts are log-normal (median ~55, long tail to a few thousand).
- Timestamps biased to weekday business hours; Saturdays skipped.
- Currency mix 85% ILS / 10% USD / 5% EUR.
- Account types 60% checking / 30% savings / 10% credit.

CLI flags: `--seed`, `--customers`, `--transactions`, `--branches`, `--accounts-min`, `--accounts-max`.

---

## Graph schema

```
              (:Branch)
                 ▲
                 │ AT_BRANCH
                 │
(:Customer) ── OWNS ─▶ (:Account)
                          │
                  SENT    │
                          ▼
                   (:Transaction) ── TO ─▶ (:Account)
```

| Node          | Key             | Properties                                                    |
|---------------|-----------------|---------------------------------------------------------------|
| `Branch`      | `branch_id`     | `name`, `city`                                                |
| `Customer`    | `customer_id`   | `name`, `dob`, `occupation`, `registered_at`                  |
| `Account`     | `account_id`    | `type`, `currency`, `balance`, `opened_at`                    |
| `Transaction` | `transaction_id`| `amount`, `currency`, `timestamp`, `channel`, `status`        |

`Transaction` is a **node, not an edge** — it carries enough properties (amount, timestamp, channel, status) that questions are asked *about transactions* directly. Promoting it to a node makes those queries clean.

Each ID has a uniqueness constraint, which doubles as an index — `MERGE` on IDs is O(log n).

---

## RAG approach

```
NL question
    │
    ▼   LLM call #1: schema + question → Cypher
    ▼
Run the Cypher on Neo4j
    │
    ▼   LLM call #2: question + Cypher + rows → NL answer
    ▼
JSON: { question, answer, cypher, cypher_copy_paste, results }
```

Implemented with LangChain's `GraphCypherQAChain`. The schema is introspected once at FastAPI startup (via `apoc.meta.data` — that's why APOC is in `docker-compose.yml`) and reused. `temperature=0` makes Cypher generation deterministic.

The response includes the generated Cypher and the raw rows alongside the answer. Any answer can be verified by pasting `cypher_copy_paste` into Neo4j Browser and checking the same rows come back.

The cypher_prompt restricts generation to the banking schema and emits a sentinel for off-topic questions; a regex at the driver layer rejects any Cypher containing write keywords as a defense-in-depth read-only guardrail. `/ask` accepts an optional `chat_history` so pronoun references like *"how many transactions did she send?"* resolve across turns.

When the LLM decides a question is unanswerable from the schema, `GraphCypherQAChain` sometimes returns prose in the Cypher slot and the executor throws a syntax error. `rag.answer()` catches that and returns a friendly fallback. The system never fabricates data — it answers from rows or explicitly says it can't.

---

## Example questions

Verified end-to-end on default-seed data.

**Simple count.** *"How many customers do we have?"*
```cypher
MATCH (c:Customer) RETURN count(c) AS customer_count
```
→ *"We have 200 customers."*

**Multi-hop traversal.** *"Who did Jesse Flowers send money to?"*
```cypher
MATCH (c:Customer {name: 'Jesse Flowers'})-[:OWNS]->(:Account)
      -[:SENT]->(:Transaction)-[:TO]->(:Account)
      <-[:OWNS]-(recipient:Customer)
RETURN DISTINCT recipient.name
```
→ Lists 9 distinct recipients. The 5-node, 4-hop pattern is the kind of structural query a graph DB handles natively.

**Top-N + filter.** *"5 largest completed transactions, with sender and receiver?"* — joins customers on both ends of the transaction, filters on `status = 'completed'`, orders by amount.

**Out-of-schema.** *"What is the home address of Jesse Flowers?"* — no address property exists. The system answers: *"I couldn't answer that. The question may be outside the available schema, which only contains Branch, Customer, Account, and Transaction. Try rephrasing or asking about data the graph actually contains."* No Cypher, no fabricated answer.

---

## Limitations

- **Exact name matching.** The LLM-generated Cypher does exact string matching on `Customer.name`. Asking *"tell me about allison"* when the customer is `Allison Hill` returns 0 rows. The system says it doesn't know rather than hallucinating, but the UX is brittle.
- **Schema-bound.** Questions outside the four entities are gracefully refused.
- **Demo-grade hardening.** Broad `try/except`, plaintext credentials in `docker-compose.yml`. Production would narrow exception handling, move secrets to a secret manager, and lock the Neo4j user to a read-only role for defense in depth.

### Proposed enhancement: hybrid retrieval

Fix the exact-name limitation with vector similarity for entity resolution, keeping Cypher for the structural traversal:

1. Embed each `Customer.name` once (e.g. `sentence-transformers/all-MiniLM-L6-v2`, free + local) and store as a property. Neo4j 5+ has native vector indexes — no separate vector DB needed.
2. At query time, embed the user's question (or extract the name span first) and do a top-K vector search to resolve the closest customer to a `customer_id`.
3. Generate Cypher using the resolved ID — *"Allison"* → `customer_id='CU00001'` before the prompt sees it. The graph traversal is unchanged.

Pure vector RAG can't do multi-hop. Pure Cypher can't do fuzzy entity resolution. Hybrid handles both.

---

## Stop / reset

```bash
# Stop everything (Ctrl+C in each terminal also works)
lsof -ti :8000,:8501 | xargs kill 2>/dev/null
docker compose down                          # Neo4j; volume preserved

# Hard reset
docker compose down -v && rm -rf data/       # then re-run from "Run" above
```

---

## Configuration

Defaults match `docker-compose.yml`. Override in `.env` or shell.

| Var                 | Default                       |
|---------------------|-------------------------------|
| `NEO4J_URI`         | `bolt://localhost:7687`       |
| `NEO4J_USER`        | `neo4j`                       |
| `NEO4J_PASSWORD`    | `koby1234`                    |
| `ANTHROPIC_MODEL`   | `claude-haiku-4-5-20251001`   |
| `ANTHROPIC_API_KEY` | *(required)*                  |
| `RAG_BACKEND_URL`   | `http://localhost:8000`       |

---

## Layout

```
shimon/
├── README.md
├── docker-compose.yml           Neo4j 5 + APOC plugin
├── .env                         ANTHROPIC_API_KEY (gitignored)
├── 1_generate_data/             generate_data.py + requirements.txt
├── 2_load_to_neo4j/             load_to_neo4j.py + requirements.txt
├── 3_rag/                       rag.py + api.py + requirements.txt
├── 4_chatbot/                   chatbot.py + requirements.txt
└── data/                        generated CSVs (gitignored)
```

Stack: Python 3.14, Neo4j 5 + APOC, LangChain (`langchain-neo4j`, `langchain-anthropic`), Anthropic Claude, FastAPI + Uvicorn + Pydantic, Streamlit.
