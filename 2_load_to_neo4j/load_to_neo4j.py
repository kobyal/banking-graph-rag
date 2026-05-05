"""
load_to_neo4j.py
================
Load the banking CSVs from ./data/ into Neo4j.

PIPELINE
--------
1. Connect to Neo4j (defaults below; override with env vars).
2. WIPE existing data — keeps the script idempotent (re-runnable).
3. Create unique constraints on each entity's ID.
   (In Neo4j, a uniqueness constraint also creates an index, which speeds
    up MERGE — without it, every MERGE would scan the whole label.)
4. Load nodes + edges in dependency order:
     Branch
     Customer
     Account     + (Customer)-[:OWNS]->(Account)
                 + (Account)-[:AT_BRANCH]->(Branch)
     Transaction + (Account)-[:SENT]->(Transaction)
                 + (Transaction)-[:TO]->(Account)

USAGE
-----
  # 1. Start Neo4j (in another terminal):
  docker compose up -d

  # 2. Wait until the container is healthy:
  docker compose ps

  # 3. Load the data:
  python load_to_neo4j.py

  # 4. Browse the graph:
  open http://localhost:7474   (login: neo4j / koby1234)

ENV VARS
--------
  NEO4J_URI       (default: bolt://localhost:7687)
  NEO4J_USER      (default: neo4j)
  NEO4J_PASSWORD  (default: koby1234)
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase


# =============================================================================
# CONFIG
# =============================================================================

URI  = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASS = os.getenv("NEO4J_PASSWORD", "koby1234")

# Resolving relative to __file__ keeps the path stable regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


# =============================================================================
# HELPERS
# =============================================================================

def read_csv(path: Path) -> list[dict]:
    """
    Read a CSV into a list of dicts. Every value is a string here; we cast
    to the right Cypher type (toFloat, datetime) inside the load queries.
    """
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# =============================================================================
# CYPHER QUERIES
# =============================================================================

# Uniqueness constraints. Creating them BEFORE the loads is critical:
#   - they implicitly create an index on the property
#   - MERGE on an indexed property is O(log n); without an index it's O(n)
#   - they enforce that we never accidentally double-load the same row
CONSTRAINTS = [
    "CREATE CONSTRAINT branch_id      IF NOT EXISTS FOR (b:Branch)      REQUIRE b.branch_id      IS UNIQUE",
    "CREATE CONSTRAINT customer_id    IF NOT EXISTS FOR (c:Customer)    REQUIRE c.customer_id    IS UNIQUE",
    "CREATE CONSTRAINT account_id     IF NOT EXISTS FOR (a:Account)     REQUIRE a.account_id     IS UNIQUE",
    "CREATE CONSTRAINT transaction_id IF NOT EXISTS FOR (t:Transaction) REQUIRE t.transaction_id IS UNIQUE",
]

# UNWIND $rows lets us send the whole CSV as one parameter to one Cypher
# statement, instead of N round-trips. Neo4j handles 10k+ rows per UNWIND
# comfortably, so we don't need batching at this dataset size.

LOAD_BRANCHES = """
UNWIND $rows AS r
MERGE (b:Branch {branch_id: r.branch_id})
SET b.name = r.name,
    b.city = r.city
"""

LOAD_CUSTOMERS = """
UNWIND $rows AS r
MERGE (c:Customer {customer_id: r.customer_id})
SET c.name          = r.name,
    c.dob           = r.dob,
    c.occupation    = r.occupation,
    c.registered_at = r.registered_at
"""

# Accounts: node + 2 edges (OWNS to Customer, AT_BRANCH to Branch).
# `WITH a, r` keeps the row context across MERGE clauses.
LOAD_ACCOUNTS = """
UNWIND $rows AS r
MERGE (a:Account {account_id: r.account_id})
SET a.type      = r.type,
    a.currency  = r.currency,
    a.balance   = toFloat(r.balance),
    a.opened_at = r.opened_at
WITH a, r
MATCH (c:Customer {customer_id: r.customer_id})
MERGE (c)-[:OWNS]->(a)
WITH a, r
MATCH (b:Branch {branch_id: r.branch_id})
MERGE (a)-[:AT_BRANCH]->(b)
"""

# Transactions: node + 2 edges (SENT from sender, TO receiver).
# datetime() parses the ISO-8601 timestamps the generator emits.
LOAD_TRANSACTIONS = """
UNWIND $rows AS r
MERGE (t:Transaction {transaction_id: r.transaction_id})
SET t.amount      = toFloat(r.amount),
    t.currency    = r.currency,
    t.timestamp   = datetime(r.timestamp),
    t.channel     = r.channel,
    t.status      = r.status,
    t.description = r.description
WITH t, r
MATCH (src:Account {account_id: r.from_account_id})
MERGE (src)-[:SENT]->(t)
WITH t, r
MATCH (dst:Account {account_id: r.to_account_id})
MERGE (t)-[:TO]->(dst)
"""


# =============================================================================
# MAIN
# =============================================================================

def main() -> int:
    if not DATA_DIR.exists():
        print(f"ERROR: {DATA_DIR} does not exist.")
        print("Run `python generate_data.py` first.")
        return 1

    # Read all CSVs up-front. Tiny files at this scale; no streaming needed.
    branches     = read_csv(DATA_DIR / "branches.csv")
    customers    = read_csv(DATA_DIR / "customers.csv")
    accounts     = read_csv(DATA_DIR / "accounts.csv")
    transactions = read_csv(DATA_DIR / "transactions.csv")

    print(f"[load] connecting to {URI} as {USER}")
    driver = GraphDatabase.driver(URI, auth=(USER, PASS))

    # Quick connectivity check with a friendly error message.
    try:
        driver.verify_connectivity()
    except Exception as e:
        print(f"ERROR: cannot connect to Neo4j at {URI}: {e}")
        print("Hint: did you run `docker compose up -d` and wait for healthy status?")
        return 1

    with driver.session() as session:
        # 1. Wipe existing data — makes this script idempotent (safe to re-run).
        print("[load] wiping existing data")
        session.run("MATCH (n) DETACH DELETE n")

        # 2. Constraints / indexes.
        print("[load] creating constraints")
        for stmt in CONSTRAINTS:
            session.run(stmt)

        # 3. Load nodes + edges. Order matters: a child node's edge MERGE
        # uses MATCH on the parent, which has to exist already.
        print(f"[load] loading {len(branches)} branches")
        session.run(LOAD_BRANCHES, rows=branches)

        print(f"[load] loading {len(customers)} customers")
        session.run(LOAD_CUSTOMERS, rows=customers)

        print(f"[load] loading {len(accounts)} accounts (+ OWNS, AT_BRANCH edges)")
        session.run(LOAD_ACCOUNTS, rows=accounts)

        print(f"[load] loading {len(transactions)} transactions (+ SENT, TO edges)")
        session.run(LOAD_TRANSACTIONS, rows=transactions)

        # 4. Verify by counting nodes and edges in the database.
        print("[load] node counts:")
        for r in session.run(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c ORDER BY label"
        ):
            print(f"  {r['label']:>12}: {r['c']}")

        print("[load] edge counts:")
        for r in session.run(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS c ORDER BY type"
        ):
            print(f"  {r['type']:>12}: {r['c']}")

    driver.close()
    print("[load] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
