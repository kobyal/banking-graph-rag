"""Load the four banking CSVs from ``data/`` into Neo4j.

Console entry-point: ``banking-rag-load-neo4j``

Pipeline:
    1. Connect to Neo4j (env via Settings).
    2. WIPE existing data — keeps the script idempotent.
    3. Create unique constraints (= indexes) BEFORE the loads.
    4. Load nodes + edges in dependency order:
       Branch → Customer → Account → Transaction.
    5. Print node + edge counts as a sanity check.
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path

from neo4j import GraphDatabase

from banking_rag.config import get_settings
from banking_rag.db import cypher as Q

log = logging.getLogger("banking_rag.db.loader")


def _read_csv(path: Path) -> list[dict]:
    """Read a CSV into a list of dicts. Values stay as strings —
    casting to numeric / datetime types happens inside the Cypher.
    """
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    """Console entry-point: ``banking-rag-load-neo4j``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    data_dir = settings.data_dir

    if not data_dir.exists():
        log.error("ERROR: %s does not exist. Run `banking-rag-generate-data` first.",
                  data_dir)
        return 1

    branches     = _read_csv(data_dir / "branches.csv")
    customers    = _read_csv(data_dir / "customers.csv")
    accounts     = _read_csv(data_dir / "accounts.csv")
    transactions = _read_csv(data_dir / "transactions.csv")

    log.info("[load] connecting to %s as %s", settings.neo4j_uri, settings.neo4j_user)
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )

    try:
        driver.verify_connectivity()
    except Exception as e:
        log.error("ERROR: cannot connect to Neo4j at %s: %s", settings.neo4j_uri, e)
        log.error("Hint: did you run `docker compose up -d` and wait for healthy status?")
        driver.close()
        return 1

    try:
        with driver.session() as session:
            log.info("[load] wiping existing data")
            session.run(Q.WIPE)

            log.info("[load] creating constraints")
            for stmt in Q.CONSTRAINTS:
                session.run(stmt)

            log.info("[load] loading %d branches", len(branches))
            session.run(Q.LOAD_BRANCHES, rows=branches)

            log.info("[load] loading %d customers", len(customers))
            session.run(Q.LOAD_CUSTOMERS, rows=customers)

            log.info("[load] loading %d accounts (+ OWNS, AT_BRANCH edges)", len(accounts))
            session.run(Q.LOAD_ACCOUNTS, rows=accounts)

            log.info("[load] loading %d transactions (+ SENT, TO edges)", len(transactions))
            session.run(Q.LOAD_TRANSACTIONS, rows=transactions)

            log.info("[load] node counts:")
            for r in session.run(Q.COUNT_NODES):
                log.info("  %12s: %d", r["label"], r["c"])

            log.info("[load] edge counts:")
            for r in session.run(Q.COUNT_EDGES):
                log.info("  %12s: %d", r["type"], r["c"])
    finally:
        driver.close()

    log.info("[load] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
