"""
generate_data.py
================
Generate a synthetic banking dataset (Branch, Customer, Account, Transaction)
and write it to ./data/ as four CSVs.

USAGE
-----
  python generate_data.py                              # defaults, seed=42
  python generate_data.py --seed 7 --customers 500 --transactions 20000

REPRODUCIBILITY
---------------
A single seeded `random.Random` and a single seeded Faker drive everything.
Same seed → same data, every time.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from dataclasses import dataclass, asdict, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path

from faker import Faker

# Resolving relative to __file__ keeps the script working whether run from
# the project root, from inside this folder, or anywhere else.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# CONFIG — every knob lives here.
# =============================================================================

DEFAULTS = {
    "n_branches":       5,
    "n_customers":      200,
    "n_transactions":   3000,    # account-to-account transactions
    "min_accounts_per_customer": 1,
    "max_accounts_per_customer": 3,
    "noise_window_days": 365,    # transactions span the last N days
    "seed":             42,
}

# Account types and their relative likelihoods. Most retail accounts are checking.
ACCOUNT_TYPE_WEIGHTS = {
    "checking": 0.60,
    "savings":  0.30,
    "credit":   0.10,
}

# Currency mix — most transactions are domestic ILS.
CURRENCY_WEIGHTS = {"ILS": 0.85, "USD": 0.10, "EUR": 0.05}

# How a transaction was performed. Adds a property to filter on.
TRANSACTION_CHANNELS = ["wire", "p2p", "atm", "online"]

# Israeli cities — keeps the domain consistent with the ILS-heavy currency mix.
BRANCH_CITIES = ["Tel Aviv", "Jerusalem", "Haifa", "Beer Sheva", "Netanya"]


# =============================================================================
# DATACLASSES — schema for each CSV.
# Why dataclasses, not dicts:
#   - Field names + types are visible in one place (self-documenting schema).
#   - asdict() gives a clean dict for csv.DictWriter.
#   - CSV column order = field declaration order, automatically.
# =============================================================================

@dataclass
class Branch:
    branch_id: str
    name: str
    city: str


@dataclass
class Customer:
    customer_id: str
    name: str
    dob: str             # YYYY-MM-DD
    occupation: str
    registered_at: str   # YYYY-MM-DD


@dataclass
class Account:
    account_id: str
    customer_id: str     # FK → Customer
    branch_id: str       # FK → Branch
    type: str            # checking | savings | credit
    currency: str        # ILS | USD | EUR
    balance: float
    opened_at: str       # YYYY-MM-DD


@dataclass
class Transaction:
    """
    A Transaction is REIFIED — it's its own entity, not just an edge between
    two accounts. Why: a transaction has many properties of its own
    (amount, timestamp, channel, status), and we want to ask questions
    *about transactions* ("how many over 10k last month?"). Edges with
    rich properties are awkward to query.
    """
    transaction_id: str
    from_account_id: str
    to_account_id: str
    amount: float
    currency: str
    timestamp: str         # ISO 8601
    channel: str           # wire | p2p | atm | online
    status: str            # completed | failed | pending
    description: str


# =============================================================================
# ID MINTER — hands out unique, prefixed, zero-padded IDs.
# `BR0001`, `CU00001`, `AC000001`, `TX0000001` — easier to read and to talk
# about ("transaction TX0001234 was the largest") than UUIDs.
# =============================================================================

class IdMint:
    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def next(self, prefix: str, width: int = 6) -> str:
        n = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = n
        return f"{prefix}{n:0{width}d}"


# =============================================================================
# DISTRIBUTIONS — small helpers reused across generators.
# =============================================================================

def weighted_choice(weights: dict, rng: random.Random) -> str:
    """Pick a key from `{key: weight}` using rng. Weights need not sum to 1."""
    keys = list(weights.keys())
    return rng.choices(keys, weights=[weights[k] for k in keys], k=1)[0]


def lognormal_amount(rng: random.Random,
                     mu: float = 4.0,
                     sigma: float = 1.2,
                     floor: float = 5.0,
                     ceiling: float = 50_000.0) -> float:
    """
    Real transaction amounts are *log-normally* distributed: many small
    everyday transfers, a long tail of large ones. mu=4.0 / sigma=1.2 →
    median ≈ 55, p99 a few thousand. Clamp prevents absurd values.
    """
    val = rng.lognormvariate(mu, sigma)
    return float(max(floor, min(ceiling, round(val, 2))))


def biased_timestamp(rng: random.Random,
                     now: datetime,
                     window_days: int) -> datetime:
    """
    Pick a random moment in the last `window_days`, biased toward weekday
    business hours (08:00–19:00). Saturdays are skipped (Israeli Shabbat).
    Makes time-based queries ("last week", "off-hours") have signal.
    """
    days_back = rng.uniform(0, window_days)
    base = now - timedelta(days=days_back)

    while base.weekday() == 5:                # 5 = Saturday
        base -= timedelta(days=1)

    if rng.random() < 0.70:                   # 70% business hours
        hour = rng.randint(8, 19)
    else:                                     # 30% off-hours
        hour = rng.randint(0, 23)

    return base.replace(
        hour=hour,
        minute=rng.randint(0, 59),
        second=rng.randint(0, 59),
        microsecond=0,
    )


# =============================================================================
# ENTITY GENERATORS — one per entity. Stateless; easy to test.
# =============================================================================

def generate_branches(n: int, mint: IdMint) -> list[Branch]:
    """Generate n branches, cycling through BRANCH_CITIES so each has a location."""
    out: list[Branch] = []
    for i in range(n):
        city = BRANCH_CITIES[i % len(BRANCH_CITIES)]
        out.append(Branch(
            branch_id=mint.next("BR", 4),
            name=f"Branch {city}",
            city=city,
        ))
    return out


def generate_customers(n: int,
                       rng: random.Random,
                       faker: Faker,
                       mint: IdMint) -> list[Customer]:
    """Generate n customers with realistic-looking names, jobs, and ages."""
    out: list[Customer] = []
    today = datetime.now(timezone.utc)

    for _ in range(n):
        # Adults aged 18..85.
        age = rng.randint(18, 85)
        dob = today - timedelta(days=age * 365 + rng.randint(0, 364))
        # Registered with the bank at some point in the last 15 years.
        registered = today - timedelta(days=rng.randint(30, 15 * 365))

        out.append(Customer(
            customer_id=mint.next("CU", 5),
            name=faker.name(),
            dob=dob.strftime("%Y-%m-%d"),
            occupation=faker.job(),
            registered_at=registered.strftime("%Y-%m-%d"),
        ))
    return out


def generate_accounts(customers: list[Customer],
                      branches: list[Branch],
                      cfg: dict,
                      rng: random.Random,
                      mint: IdMint) -> list[Account]:
    """
    Each customer gets 1–3 accounts, biased toward 1–2 (most retail customers
    don't have 3+ accounts).
    """
    out: list[Account] = []
    today = datetime.now(timezone.utc)

    # Weights for [1 acc, 2 accs, 3 accs] — biased toward fewer.
    range_weights_full = [5, 3, 1]
    span = cfg["max_accounts_per_customer"] - cfg["min_accounts_per_customer"] + 1
    range_weights = range_weights_full[:span]

    for c in customers:
        n_acc = rng.choices(
            range(cfg["min_accounts_per_customer"], cfg["max_accounts_per_customer"] + 1),
            weights=range_weights,
            k=1,
        )[0]

        for _ in range(n_acc):
            opened = today - timedelta(days=rng.randint(30, 12 * 365))
            out.append(Account(
                account_id=mint.next("AC", 6),
                customer_id=c.customer_id,
                branch_id=rng.choice(branches).branch_id,
                type=weighted_choice(ACCOUNT_TYPE_WEIGHTS, rng),
                currency=weighted_choice(CURRENCY_WEIGHTS, rng),
                # Balances: log-normal so most are small with a long tail.
                balance=round(rng.lognormvariate(7, 1.5), 2),
                opened_at=opened.strftime("%Y-%m-%d"),
            ))
    return out


def generate_transactions(n: int,
                          accounts: list[Account],
                          cfg: dict,
                          rng: random.Random,
                          mint: IdMint) -> list[Transaction]:
    """
    Generate n account-to-account transactions. Picks a random `from_account`
    and a different random `to_account`. Amount is log-normal, timestamp is
    weekday-biased, status is mostly completed.
    """
    out: list[Transaction] = []
    now = datetime.now(timezone.utc)

    for _ in range(n):
        from_acc = rng.choice(accounts)

        # Pick a different account as the destination.
        while True:
            to_acc = rng.choice(accounts)
            if to_acc.account_id != from_acc.account_id:
                break

        out.append(Transaction(
            transaction_id=mint.next("TX", 7),
            from_account_id=from_acc.account_id,
            to_account_id=to_acc.account_id,
            amount=lognormal_amount(rng),
            # Use the sender's currency — most flows are same-currency.
            currency=from_acc.currency,
            timestamp=biased_timestamp(rng, now, cfg["noise_window_days"]).isoformat(),
            channel=rng.choice(TRANSACTION_CHANNELS),
            status=rng.choices(
                ["completed", "failed", "pending"],
                weights=[95, 3, 2],
                k=1,
            )[0],
            description="Transfer",
        ))
    return out


# =============================================================================
# CSV WRITER
# =============================================================================

def write_csv(path: Path, rows: list, dataclass_type) -> None:
    """
    Write a list of dataclass instances to CSV. Header order = field
    declaration order on the dataclass. None becomes the empty string.
    """
    headers = [f.name for f in fields(dataclass_type)]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--output-dir",   type=Path, default=PROJECT_ROOT / "data")
    p.add_argument("--seed",         type=int,  default=DEFAULTS["seed"])
    p.add_argument("--branches",     type=int,  default=DEFAULTS["n_branches"])
    p.add_argument("--customers",    type=int,  default=DEFAULTS["n_customers"])
    p.add_argument("--transactions", type=int,  default=DEFAULTS["n_transactions"])
    p.add_argument("--accounts-min", type=int,  default=DEFAULTS["min_accounts_per_customer"])
    p.add_argument("--accounts-max", type=int,  default=DEFAULTS["max_accounts_per_customer"])
    return p.parse_args()


def main() -> int:
    args = parse_args()

    cfg = {
        "n_branches":      args.branches,
        "n_customers":     args.customers,
        "n_transactions":  args.transactions,
        "min_accounts_per_customer": args.accounts_min,
        "max_accounts_per_customer": args.accounts_max,
        "noise_window_days": DEFAULTS["noise_window_days"],
    }

    # One seeded RNG, one seeded Faker → reproducibility.
    rng = random.Random(args.seed)
    Faker.seed(args.seed)
    faker = Faker("en_US")    # English names; switch to "he_IL" for Hebrew.
    mint = IdMint()

    print(f"[generate_data] seed={args.seed}, output={args.output_dir}")

    # 1. Branches.
    branches = generate_branches(cfg["n_branches"], mint)

    # 2. Customers.
    customers = generate_customers(cfg["n_customers"], rng, faker, mint)

    # 3. Accounts (1–3 per customer).
    accounts = generate_accounts(customers, branches, cfg, rng, mint)

    # 4. Transactions (account-to-account).
    transactions = generate_transactions(cfg["n_transactions"], accounts, cfg, rng, mint)

    # 5. Write CSVs.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "branches.csv",     branches,     Branch)
    write_csv(args.output_dir / "customers.csv",    customers,    Customer)
    write_csv(args.output_dir / "accounts.csv",     accounts,     Account)
    write_csv(args.output_dir / "transactions.csv", transactions, Transaction)

    # 6. Summary.
    print(f"  branches:     {len(branches):>6}")
    print(f"  customers:    {len(customers):>6}")
    print(f"  accounts:     {len(accounts):>6}")
    print(f"  transactions: {len(transactions):>6}")
    print(f"[generate_data] done -> {args.output_dir.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
