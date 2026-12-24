"""The tools the LLM can call.

READ tools run immediately. WRITE tools never run directly: the graph first checks the
policy, then asks the customer to confirm, and sometimes asks a supervisor.
No tool takes a customer id. The id comes from the verified session, so the LLM
cannot ask for the data of another person.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from . import config
from .db import Bank, dollars, now
from .retrieval import get_search


class SearchPolicies(BaseModel):
    """Search the bank's policy documents. Use it before you explain a rule, fee, limit or product. Write a short, specific query in English."""
    query: str = Field(min_length=2, description="For example: 'replacement debit card delivery fee mid tier'")


class VerifyCustomer(BaseModel):
    """Check the customer's identity. Needs the full name and at least 2 of: date of birth, email, phone, address. Only pass values the customer typed. Leave the others empty."""
    full_name: str = Field(min_length=2)
    date_of_birth: str = Field("", description="YYYY-MM-DD")
    email: str = ""
    phone: str = ""
    address: str = Field("", description="Street with house number")


class GetProfile(BaseModel):
    """Show the verified customer's accounts with balances, debit cards and credit cards, with the ids that other tools need."""


class GetTransactions(BaseModel):
    """List the latest transactions of one account of the verified customer."""
    account_id: str
    search: str = Field("", description="Optional word to look for in the description, for example 'AMAZON' or 'FEE'")
    limit: int = Field(15, ge=1, le=40)


class GetCardOrderOptions(BaseModel):
    """Show the delivery and design choices with exact fees for a new debit card on one account. Use this instead of searching the policies for card fees."""
    account_id: str


class TransferToHuman(BaseModel):
    """Hand the conversation to a human agent. Use it only if the customer agreed, or if verification failed too often."""
    reason: Literal["customer_request", "not_supported", "verification_failed", "complaint", "other"]
    summary: str = Field(description="Short summary for the human agent")


class FreezeDebitCard(BaseModel):
    """Temporarily block a debit card. For a misplaced card or extra safety. It can be undone."""
    card_id: str
    reason: str = Field(description="Why the customer wants this")


class UnfreezeDebitCard(BaseModel):
    """Make a frozen debit card usable again."""
    card_id: str


class CloseDebitCard(BaseModel):
    """Permanently close a debit card. Only if the customer clearly asked to close it, or said it is certainly lost or stolen. Never for a card that is only misplaced."""
    card_id: str
    reason: Literal["lost", "stolen", "fraud_suspected", "damaged", "no_longer_needed", "account_closing"]


class OrderReplacementCard(BaseModel):
    """Order a new debit card for a checking account. Use get_card_order_options first. Ask the customer for delivery and design if they did not say it."""
    account_id: str
    reason: Literal["lost", "stolen", "fraud_suspected", "damaged", "expired"]
    delivery: Literal["STANDARD", "EXPEDITED", "RUSH"]
    design: Literal["CLASSIC", "PREMIUM", "CUSTOM"]


class TransferBetweenAccounts(BaseModel):
    """Move money between two accounts of the same customer. Not possible to other people."""
    from_account_id: str
    to_account_id: str
    amount: float = Field(gt=0, description="Amount in US dollars")


class FileDispute(BaseModel):
    """File a dispute for one debit card payment or ATM withdrawal. Ask the customer for the missing facts first. With duplicate charges, dispute the earliest one."""
    transaction_id: str
    category: Literal["unauthorized_transaction", "card_present_fraud", "card_not_present_fraud", "atm_cash_discrepancy",
                      "duplicate_charge", "incorrect_amount", "goods_services_not_received",
                      "recurring_charge_after_cancellation"] = Field(
        description="Fraud in a shop: card_present_fraud. Fraud online or by phone: card_not_present_fraud. unauthorized_transaction only if fraud is not suspected.")
    statement: str = Field(description="What happened, in the customer's own words")
    contacted_merchant: bool = Field(description="Did the customer already contact the shop? Ask, do not guess.")
    pin_shared: bool = Field(description="Did the customer share the PIN with someone? Ask, do not guess.")


class RequestFeeRefund(BaseModel):
    """Ask for a refund of a wrongly charged bank fee. Look at the transactions and the fee policy first. A supervisor decides."""
    transaction_id: str = Field(description="The transaction id of the fee itself")
    amount: float = Field(gt=0, description="Amount in US dollars, at most the fee")
    explanation: str = Field(description="Why the fee is wrong, with the policy rule, for the supervisor")


READ_TOOLS = {"search_policies": SearchPolicies, "verify_customer": VerifyCustomer, "get_profile": GetProfile,
              "get_transactions": GetTransactions, "get_card_order_options": GetCardOrderOptions, "transfer_to_human": TransferToHuman}
WRITE_TOOLS = {"freeze_debit_card": FreezeDebitCard, "unfreeze_debit_card": UnfreezeDebitCard,
               "close_debit_card": CloseDebitCard, "order_replacement_card": OrderReplacementCard,
               "transfer_between_accounts": TransferBetweenAccounts, "file_dispute": FileDispute,
               "request_fee_refund": RequestFeeRefund}
ALL_TOOLS = READ_TOOLS | WRITE_TOOLS
NO_LOGIN_NEEDED = {"search_policies", "verify_customer", "transfer_to_human"}


def tool_schemas() -> list[dict]:
    """The tool list in the format that every provider understands."""
    out = []
    for name, model in ALL_TOOLS.items():
        schema = model.model_json_schema()
        props = {k: {x: y for x, y in v.items() if x in ("type", "description", "enum")} for k, v in schema.get("properties", {}).items()}
        out.append({"type": "function", "function": {
            "name": name, "description": " ".join(model.__doc__.split()),
            "parameters": {"type": "object", "properties": props, "required": schema.get("required", [])}}})
    return out


# ---------- read tools ----------

def search_policies(query: str) -> dict:
    results = get_search().search(query)
    if not results:
        return {"results": [], "note": "Nothing found. Try other words, or tell the customer you do not know."}
    return {"results": [{"doc_id": c.doc_id, "title": c.title, "text": c.text} for c in results]}


def _parse_date(text: str) -> date | None:
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d %B %Y", "%B %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _address_matches(given: str, stored: str) -> bool:
    """The house number and street are enough: '1420 Lake Shore Drive'."""
    street = _norm(stored.split(",")[0])
    return len(_norm(given)) >= 5 and (_norm(given) + " ").startswith(street + " ")


def verify_customer(bank: Bank, a: VerifyCustomer) -> dict | None:
    """Returns the customer row if the name and 2 more values match, otherwise None."""
    match = None
    for c in bank.rows("SELECT * FROM customers"):
        if _norm(c["name"]) != _norm(a.full_name):
            continue
        phone = re.sub(r"\D", "", a.phone)
        hits = [
            bool(a.date_of_birth) and _parse_date(a.date_of_birth) == date.fromisoformat(c["date_of_birth"]),
            bool(a.email) and a.email.strip().lower() == c["email"].lower(),
            len(phone) >= 10 and phone[-10:] == re.sub(r"\D", "", c["phone"])[-10:],
            bool(a.address) and _address_matches(a.address, c["address"]),
        ]
        if sum(hits) >= 2:
            match = c
    with bank.connect(write=True) as conn:
        conn.execute("INSERT INTO verification_log (claimed_name, success, created_at) VALUES (?,?,?)",
                     (a.full_name, int(match is not None), now()))
    return match


def get_profile(bank: Bank, customer_id: str) -> dict:
    accounts = bank.rows("SELECT * FROM accounts WHERE customer_id=?", (customer_id,))
    cards = bank.rows("SELECT * FROM debit_cards WHERE customer_id=?", (customer_id,))
    credit = bank.rows("SELECT product, status FROM credit_cards WHERE customer_id=?", (customer_id,))
    return {
        "today": str(config.BANK_TODAY),
        "accounts": [{"account_id": a["account_id"], "type": a["kind"], "product": a["product"], "status": a["status"],
                      "balance": dollars(a["balance_cents"]), "opened_on": a["opened_on"]} for a in accounts],
        "debit_cards": [{k: c[k] for k in ("card_id", "account_id", "last4", "status", "issued_on", "expires_on")} for c in cards],
        "credit_cards": credit,
    }


def get_transactions(bank: Bank, customer_id: str, a: GetTransactions) -> dict:
    if not bank.rows("SELECT 1 FROM accounts WHERE account_id=? AND customer_id=?", (a.account_id, customer_id)):
        return {"error": "This customer has no account with that account_id. Use get_profile first."}
    word = a.search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    rows = bank.rows("""SELECT transaction_id, posted_on, description, amount_cents, kind, status FROM transactions
                        WHERE account_id=? AND description LIKE ? ESCAPE '\\' ORDER BY posted_on DESC, transaction_id LIMIT ?""",
                     (a.account_id, f"%{word}%", a.limit))
    for r in rows:
        r["amount"] = dollars(r.pop("amount_cents"))
    return {"transactions": rows} if rows else {"transactions": [], "note": "No matching transactions."}


def create_handoff(bank: Bank, customer_id: str | None, a: TransferToHuman) -> dict:
    with bank.connect(write=True) as conn:
        conn.execute("INSERT INTO handoffs (customer_id, reason, summary, created_at) VALUES (?,?,?,?)",
                     (customer_id, a.reason, a.summary, now()))
    return {"status": "done", "message": "A human agent will take over this conversation."}


def as_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)
