"""All Cypher constants used by the loader, pulled out of code.

Why separate from loader.py:
    - The Cypher is the part most likely to be reviewed by a graph DBA;
      keeping it out of the Python plumbing makes it grep-friendly.
    - Reusable in tests and ad-hoc scripts without importing driver code.
"""

# =============================================================================
# Uniqueness constraints — created BEFORE the loads.
#   A uniqueness constraint implicitly creates an index, which turns every
#   MERGE on that property from O(n) → O(log n).
# =============================================================================

CONSTRAINTS = [
    "CREATE CONSTRAINT branch_id      IF NOT EXISTS FOR (b:Branch)      REQUIRE b.branch_id      IS UNIQUE",
    "CREATE CONSTRAINT customer_id    IF NOT EXISTS FOR (c:Customer)    REQUIRE c.customer_id    IS UNIQUE",
    "CREATE CONSTRAINT account_id     IF NOT EXISTS FOR (a:Account)     REQUIRE a.account_id     IS UNIQUE",
    "CREATE CONSTRAINT transaction_id IF NOT EXISTS FOR (t:Transaction) REQUIRE t.transaction_id IS UNIQUE",
]


# =============================================================================
# LOAD QUERIES — UNWIND $rows sends the whole CSV as one parameter in one
# round-trip; Neo4j handles 10k+ rows per UNWIND comfortably.
# =============================================================================

WIPE = "MATCH (n) DETACH DELETE n"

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

# Account node + 2 edges (OWNS to Customer, AT_BRANCH to Branch).
# WITH a, r keeps the row context across MERGE clauses.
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

# Transaction node + 2 edges (SENT from sender, TO receiver).
# datetime() parses ISO-8601 → real Neo4j Datetime type.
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
# VERIFICATION QUERIES — printed after the load completes
# =============================================================================

COUNT_NODES = "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c ORDER BY label"
COUNT_EDGES = "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS c ORDER BY type"
