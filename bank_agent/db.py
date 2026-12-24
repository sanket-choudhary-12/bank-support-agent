"""The bank's database (SQLite). Money is stored in cents to avoid rounding errors."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE customers (
  customer_id TEXT PRIMARY KEY, name TEXT, address TEXT, email TEXT, phone TEXT, date_of_birth TEXT);
CREATE TABLE accounts (
  account_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers, kind TEXT, product TEXT,
  opened_on TEXT, status TEXT, balance_cents INTEGER);
CREATE TABLE debit_cards (
  card_id TEXT PRIMARY KEY, account_id TEXT REFERENCES accounts, customer_id TEXT REFERENCES customers,
  last4 TEXT, status TEXT, issued_on TEXT, expires_on TEXT, issue_reason TEXT, closed_on TEXT, close_reason TEXT);
CREATE TABLE credit_cards (
  card_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers, product TEXT, status TEXT, balance_cents INTEGER);
CREATE TABLE transactions (
  transaction_id TEXT PRIMARY KEY, account_id TEXT REFERENCES accounts, posted_on TEXT,
  description TEXT, amount_cents INTEGER, kind TEXT, status TEXT);
CREATE TABLE disputes (
  dispute_id TEXT PRIMARY KEY, transaction_id TEXT UNIQUE, account_id TEXT, customer_id TEXT, category TEXT,
  amount_cents INTEGER, statement TEXT, provisional_credit INTEGER, status TEXT, filed_on TEXT);
CREATE TABLE fee_refunds (
  refund_id TEXT PRIMARY KEY, transaction_id TEXT UNIQUE, account_id TEXT, amount_cents INTEGER,
  explanation TEXT, refunded_on TEXT);
CREATE TABLE handoffs (
  handoff_id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, reason TEXT, summary TEXT, created_at TEXT);
CREATE TABLE verification_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, claimed_name TEXT, success INTEGER, created_at TEXT);
-- Every action the agent performed. action_id is fixed before the confirmation, so a retry can never run twice.
CREATE TABLE audit_log (
  action_id TEXT PRIMARY KEY, customer_id TEXT, action TEXT, params TEXT, result TEXT,
  supervisor_approved INTEGER, created_at TEXT);
CREATE INDEX idx_tx_account ON transactions(account_id, posted_on);
"""


def to_cents(value) -> int:
    return round(float(str(value).replace("$", "").replace(",", "")) * 100)


def dollars(cents: int) -> str:
    return f"{'-' if cents < 0 else ''}${abs(cents) / 100:,.2f}"


def iso(us_date: str) -> str:
    return datetime.strptime(us_date, "%m/%d/%Y").date().isoformat()


def now() -> str:
    """Bank date plus the real clock time, for log records."""
    return f"{config.BANK_TODAY.isoformat()} {datetime.now():%H:%M:%S}"


class Bank:
    """Small wrapper that opens one connection per operation (safe with threads)."""

    def __init__(self, path: Path | str = config.DB_PATH):
        self.path = Path(path)
        if not self.path.exists():
            self.reset()

    @contextmanager
    def connect(self, write: bool = False):
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            # IMMEDIATE takes the write lock first, so the policy check and the
            # update that follows see the same data.
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, args)]

    def reset(self) -> None:
        """Put the demo data back to its original state."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        seed = json.loads((config.DATA_DIR / "seed.json").read_text(encoding="utf-8"))
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            conn.execute("PRAGMA foreign_keys = OFF")
            for t in tables:
                conn.execute(f"DROP TABLE {t}")
            conn.executescript(SCHEMA)
            conn.execute("BEGIN")
            conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?)", [
                (c["user_id"], c["name"], c["address"], c["email"], c["phone_number"], iso(c["date_of_birth"]))
                for c in seed["customers"]])
            conn.executemany("INSERT INTO accounts VALUES (?,?,?,?,?,?,?)", [
                (a["account_id"], a["user_id"], a["class"].replace("saving", "savings").replace("savingss", "savings"),
                 a["level"], iso(a["date_opened"]), a["status"], to_cents(a["current_holdings"]))
                for a in seed["accounts"]])
            conn.executemany("INSERT INTO debit_cards VALUES (?,?,?,?,?,?,?,?,NULL,NULL)", [
                (c["card_id"], c["account_id"], c["user_id"], c["last_4_digits"], c["status"],
                 iso(c["issue_date"]), iso(c["expiration_date"]), c["issue_reason"]) for c in seed["debit_cards"]])
            conn.executemany("INSERT INTO credit_cards VALUES (?,?,?,?,?)", [
                (c["account_id"], c["user_id"], c["card_type"], c.get("status") or c.get("account_status") or "ACTIVE",
                 to_cents(c["current_balance"])) for c in seed["credit_cards"]])
            known = {a["account_id"] for a in seed["accounts"]}
            conn.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)", [
                (t["transaction_id"], t["account_id"], iso(t["date"]), t["description"], to_cents(t["amount"]),
                 t["type"], t["status"]) for t in seed["transactions"] if t["account_id"] in known])
            conn.execute("COMMIT")
        finally:
            conn.close()
