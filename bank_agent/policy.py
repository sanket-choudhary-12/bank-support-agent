"""The bank's rules, as plain code.

The LLM only PROPOSES an action. The functions here decide if it is allowed, using
the database and never the LLM's claims. So a tricked or confused model cannot
break a rule. Each rule names the policy document it comes from.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta

from . import config
from .db import dollars, to_cents

DOC = "doc_bank_accounts_bank_accounts_(general)_"

# DOC 005. Products that are not listed there have no known tier.
TIERS = {
    "Light Blue Account": "entry", "Light Green Account": "entry", "Green Fee-Free Account": "entry",
    "Blue Account": "mid", "Green Account": "mid",
    "Evergreen Account": "premium", "Bluest Account": "elite",
}
# DOC 029. Fees in cents. A delivery option that is missing is not offered.
DELIVERY_FEES = {
    "entry": {"STANDARD": 0},
    "mid": {"STANDARD": 0, "EXPEDITED": 1500},
    "premium": {"STANDARD": 0, "EXPEDITED": 0, "RUSH": 3500},
    "elite": {"STANDARD": 0, "EXPEDITED": 0, "RUSH": 0},
}
DESIGN_FEES = {
    "entry": {"CLASSIC": 0, "PREMIUM": 1000, "CUSTOM": 2500},
    "mid": {"CLASSIC": 0, "PREMIUM": 1000, "CUSTOM": 2500},
    "premium": {"CLASSIC": 0, "PREMIUM": 0, "CUSTOM": 1500},
    "elite": {"CLASSIC": 0, "PREMIUM": 0, "CUSTOM": 0},
}
REPLACEMENTS_PER_YEAR = {"entry": 2, "mid": 3, "premium": 5, "elite": None}
EXCESS_REPLACEMENT_FEE = {"entry": 2500, "mid": 1500, "premium": None}
SECURITY_REASONS = {"lost", "stolen", "fraud_suspected"}
REPLACEMENT_REASONS = {"lost", "stolen", "fraud", "fraud_suspected", "damaged"}


@dataclass
class Decision:
    allowed: bool
    reason: str = ""             # why not, in words the agent can explain
    summary: str = ""            # what the customer is asked to confirm
    needs_supervisor: bool = False
    source: str = ""             # policy document
    facts: dict = field(default_factory=dict)  # values worked out by code (fees, amounts)


def deny(reason: str, source: str = "") -> Decision:
    return Decision(False, reason=reason, source=source)


def _today() -> date:
    return config.BANK_TODAY


def _days_since(iso_date: str) -> int:
    return (_today() - date.fromisoformat(iso_date)).days


def _business_days_since(iso_date: str) -> int:
    d, n = date.fromisoformat(iso_date), 0
    while d < _today():
        d += timedelta(days=1)
        n += d.weekday() < 5
    return n


def _one(conn: sqlite3.Connection, sql: str, *args) -> dict | None:
    row = conn.execute(sql, args).fetchone()
    return dict(row) if row else None


# Ownership is part of the query. A card of somebody else looks the same as a card
# that does not exist, so nothing leaks.
def _card(conn, customer_id, card_id):
    return _one(conn, "SELECT * FROM debit_cards WHERE card_id=? AND customer_id=?", card_id, customer_id)


def _account(conn, customer_id, account_id):
    return _one(conn, "SELECT * FROM accounts WHERE account_id=? AND customer_id=?", account_id, customer_id)


NO_CARD = "This customer has no debit card with that card_id. Look up the cards first."
NO_ACCOUNT = "This customer has no account with that account_id. Look up the accounts first."


def freeze_debit_card(conn, customer_id, a) -> Decision:
    card = _card(conn, customer_id, a["card_id"])
    if not card:
        return deny(NO_CARD)
    if card["status"] != "ACTIVE":
        return deny(f"Only an ACTIVE card can be frozen. This card is {card['status']}.", DOC + "026")
    return Decision(True, source=DOC + "026", facts={"last4": card["last4"]},
                    summary=f"Freeze debit card ending in {card['last4']}. New payments will be declined until you unfreeze it.")


def unfreeze_debit_card(conn, customer_id, a) -> Decision:
    card = _card(conn, customer_id, a["card_id"])
    if not card:
        return deny(NO_CARD)
    if card["status"] != "FROZEN":
        return deny(f"Only a FROZEN card can be unfrozen. This card is {card['status']}.", DOC + "026")
    if _account(conn, customer_id, card["account_id"])["status"] != "OPEN":
        return deny("The linked checking account is not open.", DOC + "026")
    return Decision(True, source=DOC + "026", facts={"last4": card["last4"]},
                    summary=f"Unfreeze debit card ending in {card['last4']}. It can be used again immediately.")


def close_debit_card(conn, customer_id, a) -> Decision:
    card = _card(conn, customer_id, a["card_id"])
    if not card:
        return deny(NO_CARD)
    urgent = a["reason"] in SECURITY_REASONS
    # The document lists ACTIVE and PENDING. We also accept FROZEN for lost, stolen or
    # fraud: otherwise a stolen card would have to be unfrozen before it can be closed.
    ok = {"ACTIVE", "PENDING"} | ({"FROZEN"} if urgent else set())
    if card["status"] not in ok:
        return deny(f"This card is {card['status']} and cannot be closed for this reason.", DOC + "025")
    if not urgent:
        age = _days_since(card["issued_on"])
        if age < 14:
            when = date.fromisoformat(card["issued_on"]) + timedelta(days=14)
            return deny(f"The card must be at least 14 days old. The earliest closing date is {when}.", DOC + "025")
        pending = _one(conn, "SELECT COUNT(*) n FROM transactions WHERE account_id=? AND status<>'posted'", card["account_id"])
        if pending["n"]:
            return deny("There are pending transactions. The customer must wait until they are settled.", DOC + "025")
    return Decision(True, source=DOC + "025", facts={"last4": card["last4"]},
                    summary=f"Permanently close debit card ending in {card['last4']} (reason: {a['reason'].replace('_', ' ')}). This cannot be undone.")


def _extra_replacement_fee(tier: str, cards: list[dict]) -> int | None:
    """0 while under the yearly limit, a fee above it, or None if ordering is not possible (DOC 029)."""
    limit = REPLACEMENTS_PER_YEAR[tier]
    used = sum(c["issue_reason"] in REPLACEMENT_REASONS and _days_since(c["issued_on"]) <= 365 for c in cards)
    return 0 if limit is None or used < limit else EXCESS_REPLACEMENT_FEE[tier]


def card_order_options(conn, customer_id: str, account_id: str) -> dict:
    """Delivery and design choices with the exact fees, so the LLM does not have to search for them."""
    acc = _account(conn, customer_id, account_id)
    if not acc:
        return {"error": NO_ACCOUNT}
    tier = TIERS.get(acc["product"]) if acc["kind"] == "checking" else None
    if not tier:
        return {"error": f"A new debit card for a {acc['product']} cannot be ordered here. Offer a human agent."}
    cards = [dict(r) for r in conn.execute("SELECT * FROM debit_cards WHERE account_id=?", (account_id,))]
    extra = _extra_replacement_fee(tier, cards)
    if extra is None:
        return {"error": "The yearly limit of replacement cards is reached."}
    days = {"STANDARD": "7-10", "EXPEDITED": "3-5", "RUSH": "1-2"}
    return {"delivery": {k: f"{dollars(v)}, {days[k]} business days" for k, v in DELIVERY_FEES[tier].items()},
            "design": {k: dollars(v) for k, v in DESIGN_FEES[tier].items()},
            "extra_fee_above_yearly_limit": dollars(extra), "policy": DOC + "029"}


def order_replacement_card(conn, customer_id, a) -> Decision:
    src = DOC + "029"
    acc = _account(conn, customer_id, a["account_id"])
    if not acc:
        return deny(NO_ACCOUNT)
    if acc["kind"] != "checking":
        return deny("This service can only order debit cards for personal checking accounts.", DOC + "023")
    tier = TIERS.get(acc["product"])
    if not tier:
        return deny(f"The replacement rules for a {acc['product']} are not documented. Offer a human agent.", src)
    if acc["status"] != "OPEN":
        return deny("The account is not open.", DOC + "023")
    if _business_days_since(acc["opened_on"]) < 3:
        return deny("The account must be open for at least 3 business days.", DOC + "023")
    if acc["balance_cents"] < 2500:
        return deny("The account needs a balance of at least $25.", DOC + "023")
    birth = date.fromisoformat(_one(conn, "SELECT date_of_birth d FROM customers WHERE customer_id=?", customer_id)["d"])
    t = _today()
    if t.year - birth.year - ((t.month, t.day) < (birth.month, birth.day)) < 18:
        return deny("The customer must be at least 18 years old.", DOC + "023")
    cards = [dict(r) for r in conn.execute("SELECT * FROM debit_cards WHERE account_id=?", (acc["account_id"],))]
    if any(c["status"] == "PENDING" for c in cards):
        return deny("A new card is already on its way for this account.", DOC + "023")
    usable = [c for c in cards if c["status"] in ("ACTIVE", "FROZEN")]
    if len(usable) > 1:
        return deny("There is already more than one active card on this account.", DOC + "023")
    if a["reason"] in SECURITY_REASONS and usable:
        return deny(f"Close the old card ending in {usable[0]['last4']} first (close_debit_card).", DOC + "025")
    if tier == "entry":
        recent = [c for c in cards if c["closed_on"] and _days_since(c["closed_on"]) < 2]
        if recent:
            return deny("This account type has a 48-hour waiting period after a card is closed. Ask the customer to contact us again after that.", src)
    if a["delivery"] not in DELIVERY_FEES[tier]:
        return deny(f"{a['delivery']} delivery is not offered for this account. Options: {', '.join(DELIVERY_FEES[tier])}.", src)
    fee = DELIVERY_FEES[tier][a["delivery"]] + DESIGN_FEES[tier][a["design"]]
    extra = _extra_replacement_fee(tier, cards)
    if extra is None:
        return deny(f"The limit of {REPLACEMENTS_PER_YEAR[tier]} replacement cards in 12 months is reached.", src)
    fee += extra
    if acc["balance_cents"] < fee:
        return deny(f"The balance does not cover the fee of {dollars(fee)}.", DOC + "023")
    return Decision(True, source=src, facts={"fee_cents": fee, "fee": dollars(fee)},
                    summary=f"Order a new {a['design'].lower()} debit card for your {acc['product']}, {a['delivery'].lower()} delivery to your address on file. "
                            + (f"A fee of {dollars(fee)} will be taken from the account." if fee else "There is no fee."))


def transfer_between_accounts(conn, customer_id, a) -> Decision:
    src_doc = DOC + "010"
    src, dst = _account(conn, customer_id, a["from_account_id"]), _account(conn, customer_id, a["to_account_id"])
    if not src or not dst:
        return deny("Both accounts must belong to this customer. Transfers to other people are not possible here.", src_doc)
    cents = to_cents(a["amount"])
    if src["account_id"] == dst["account_id"]:
        return deny("The two accounts must be different.", src_doc)
    if cents <= 0:
        return deny("The amount must be more than zero.", src_doc)
    if src["status"] != "OPEN" or dst["status"] != "OPEN":
        return deny("Both accounts must be open.", src_doc)
    if src["balance_cents"] < cents:
        return deny(f"Not enough money. The available balance is {dollars(src['balance_cents'])}.", src_doc)
    # Count everything moved today, so a large transfer cannot be split into small ones.
    moved = _one(conn, """SELECT COALESCE(-SUM(amount_cents), 0) c FROM transactions JOIN accounts USING (account_id)
                          WHERE customer_id=? AND posted_on=? AND transactions.kind='internal_transfer' AND amount_cents < 0""",
                 customer_id, str(_today()))["c"]
    return Decision(True, source=src_doc, facts={"amount_cents": cents},
                    needs_supervisor=cents + moved >= config.SUPERVISOR_TRANSFER_LIMIT_CENTS,
                    summary=f"Move {dollars(cents)} from your {src['product']} to your {dst['product']}.")


RULES = {f.__name__: f for f in (freeze_debit_card, unfreeze_debit_card, close_debit_card, order_replacement_card,
                                 transfer_between_accounts)}


def check(conn, customer_id: str, action: str, args: dict) -> Decision:
    return RULES[action](conn, customer_id, args)
