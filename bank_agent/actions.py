"""Performs an approved action. The only file that changes customer data."""
from __future__ import annotations

import json
import uuid
from datetime import date

from . import config, policy
from .db import Bank, dollars, now


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _fee(conn, account_id: str, cents: int, text: str) -> None:
    if cents:
        conn.execute("UPDATE accounts SET balance_cents = balance_cents - ? WHERE account_id=?", (cents, account_id))
        conn.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)",
                     (_id("btxn"), account_id, str(config.BANK_TODAY), text, -cents, "card_fee", "posted"))


def _move(conn, account_id: str, cents: int, text: str, kind: str) -> None:
    conn.execute("UPDATE accounts SET balance_cents = balance_cents + ? WHERE account_id=?", (cents, account_id))
    conn.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)",
                 (_id("btxn"), account_id, str(config.BANK_TODAY), text, cents, kind, "posted"))


def _apply(conn, customer_id: str, action: str, a: dict, d: policy.Decision) -> dict:
    today = str(config.BANK_TODAY)
    if action == "freeze_debit_card":
        conn.execute("UPDATE debit_cards SET status='FROZEN' WHERE card_id=?", (a["card_id"],))
        return {"card": d.facts["last4"], "new_status": "FROZEN"}
    if action == "unfreeze_debit_card":
        conn.execute("UPDATE debit_cards SET status='ACTIVE' WHERE card_id=?", (a["card_id"],))
        return {"card": d.facts["last4"], "new_status": "ACTIVE"}
    if action == "close_debit_card":
        conn.execute("UPDATE debit_cards SET status='CLOSED', closed_on=?, close_reason=? WHERE card_id=?",
                     (today, a["reason"], a["card_id"]))
        result = {"card": d.facts["last4"], "new_status": "CLOSED"}
        if a["reason"] in ("lost", "stolen"):  # DOC 030: ask about other cards, but only if they exist
            credit = [r[0] for r in conn.execute("SELECT product FROM credit_cards WHERE customer_id=? AND status='ACTIVE'", (customer_id,))]
            if credit:
                result["ask_if_also_lost"] = credit
        return result
    if action == "order_replacement_card":
        card_id = _id("dbc")
        conn.execute("INSERT INTO debit_cards VALUES (?,?,?,?,?,?,?,?,NULL,NULL)",
                     (card_id, a["account_id"], customer_id, f"{uuid.uuid4().int % 10000:04d}", "PENDING", today,
                      date(config.BANK_TODAY.year + 4, config.BANK_TODAY.month, 28).isoformat(), a["reason"]))
        _fee(conn, a["account_id"], d.facts["fee_cents"], "DEBIT CARD REPLACEMENT FEE")
        days = {"STANDARD": "7-10", "EXPEDITED": "3-5", "RUSH": "1-2"}[a["delivery"]]
        return {"new_card_status": "PENDING", "fee": d.facts["fee"], "arrives_in_business_days": days}
    if action == "transfer_between_accounts":
        cents = d.facts["amount_cents"]
        _move(conn, a["from_account_id"], -cents, "INTERNAL TRANSFER OUT", "internal_transfer")
        _move(conn, a["to_account_id"], cents, "INTERNAL TRANSFER IN", "internal_transfer")
        return {"moved": dollars(cents)}
    if action == "file_dispute":
        dispute_id = _id("dsp")
        account = conn.execute("SELECT account_id FROM transactions WHERE transaction_id=?", (a["transaction_id"],)).fetchone()[0]
        conn.execute("INSERT INTO disputes VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (dispute_id, a["transaction_id"], account, customer_id, a["category"], d.facts["amount_cents"],
                      a["statement"], int(d.facts["provisional_credit"]), "OPEN", today))
        return {"dispute_id": dispute_id, "amount": dollars(d.facts["amount_cents"]),
                "provisional_credit_eligible": d.facts["provisional_credit"],
                "credit_within_business_days": d.facts["credit_within_business_days"],
                "next_card_step": d.facts["next_card_step"]}
    if action == "request_fee_refund":
        account = conn.execute("SELECT account_id FROM transactions WHERE transaction_id=?", (a["transaction_id"],)).fetchone()[0]
        _move(conn, account, d.facts["amount_cents"], "FEE REFUND", "refund")
        conn.execute("INSERT INTO fee_refunds VALUES (?,?,?,?,?,?)",
                     (_id("rfd"), a["transaction_id"], account, d.facts["amount_cents"], a["explanation"], today))
        return {"refunded": dollars(d.facts["amount_cents"])}
    raise ValueError(f"Unknown action {action}")


def execute(bank: Bank, customer_id: str, action: str, args: dict, action_id: str, supervisor_approved: bool) -> dict:
    """Check the rules again and run the action, all in one database transaction."""
    with bank.connect(write=True) as conn:
        done = conn.execute("SELECT result FROM audit_log WHERE action_id=?", (action_id,)).fetchone()
        if done:  # already executed: return the first result, do not run it twice
            return json.loads(done[0])
        decision = policy.check(conn, customer_id, action, args)  # data may have changed while we waited
        if not decision.allowed:
            return {"status": "denied", "reason": decision.reason}
        if decision.needs_supervisor and not supervisor_approved:
            return {"status": "denied", "reason": "A supervisor must approve this action first."}
        result = {"status": "done", **_apply(conn, customer_id, action, args, decision)}
        conn.execute("INSERT INTO audit_log VALUES (?,?,?,?,?,?,?)",
                     (action_id, customer_id, action, json.dumps(args), json.dumps(result), int(supervisor_approved), now()))
        return result
