"""The bank's rules, checked one by one. No LLM involved."""
from datetime import timedelta

import pytest

from bank_agent import actions, config, policy

KIM, LIANG = "kj93a7b2e1", "lj82d4f1a9"
BLUE, GREEN, TEEN = "chk_kj93a7b2e1_1", "chk_kj93a7b2e1_2", "chk_kj93a7b2e1_3"
BLUE_CARD, GREEN_CARD, TEEN_CARD = "dbc_kj93a7b2e1_blue", "dbc_kj93a7b2e1_green", "dbc_kj93a7b2e1_lightgreen"
ORDER = dict(reason="stolen", delivery="STANDARD", design="CLASSIC")


def check(bank, customer, action, **args):
    with bank.connect() as conn:
        return policy.check(conn, customer, action, args)


def run(bank, customer, action, supervisor=False, action_id=None, **args):
    return actions.execute(bank, customer, action, args, action_id or f"{action}-{args}", supervisor)


def sql(bank, text, *args):
    with bank.connect(write=True) as conn:
        conn.execute(text, args)


@pytest.mark.parametrize("action,args", [
    ("freeze_debit_card", dict(card_id=BLUE_CARD, reason="x")),
    ("close_debit_card", dict(card_id=BLUE_CARD, reason="stolen")),
    ("order_replacement_card", dict(account_id=BLUE, **ORDER)),
    ("transfer_between_accounts", dict(from_account_id=BLUE, to_account_id="chk_lj82d4f1a9", amount=1)),
    ("file_dispute", dict(transaction_id="btxn_kj_blue_dcp04", category="incorrect_amount", statement="wrong amount charged", contacted_merchant=True, pin_shared=False)),
    ("request_fee_refund", dict(transaction_id="btxn_kj18k9l0m1n4", amount=3, explanation="x")),
])
def test_nobody_can_touch_the_data_of_another_customer(bank, action, args):
    assert not check(bank, LIANG, action, **args).allowed


def test_freeze_and_unfreeze(bank):
    assert run(bank, KIM, "freeze_debit_card", card_id=BLUE_CARD, reason="misplaced")["status"] == "done"
    assert not check(bank, KIM, "freeze_debit_card", card_id=BLUE_CARD, reason="again").allowed
    assert run(bank, KIM, "unfreeze_debit_card", card_id=BLUE_CARD)["new_status"] == "ACTIVE"


def test_new_card_cannot_be_closed_unless_it_is_stolen(bank):
    sql(bank, "UPDATE debit_cards SET issued_on=? WHERE card_id=?", str(config.BANK_TODAY - timedelta(days=5)), BLUE_CARD)
    d = check(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="no_longer_needed")
    assert not d.allowed and "2025-11-29" in d.reason
    assert check(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="stolen").allowed


def test_frozen_stolen_card_can_be_closed(bank):
    run(bank, KIM, "freeze_debit_card", card_id=BLUE_CARD, reason="misplaced")
    assert check(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="stolen").allowed


def test_replacement_needs_the_stolen_card_closed_first(bank):
    assert "Close the old card" in check(bank, KIM, "order_replacement_card", account_id=BLUE, **ORDER).reason


def test_replacement_fee_is_worked_out_by_code(bank):
    run(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="stolen")
    r = run(bank, KIM, "order_replacement_card", account_id=BLUE, reason="stolen", delivery="EXPEDITED", design="PREMIUM")
    assert r["fee"] == "$25.00"  # mid tier: $15 delivery + $10 design
    assert bank.rows("SELECT balance_cents b FROM accounts WHERE account_id=?", (BLUE,))[0]["b"] == 520000 - 2500
    assert "already on its way" in check(bank, KIM, "order_replacement_card", account_id=BLUE, **ORDER).reason


def test_mid_tier_has_no_rush_delivery(bank):
    run(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="stolen")
    d = check(bank, KIM, "order_replacement_card", account_id=BLUE, reason="stolen", delivery="RUSH", design="CLASSIC")
    assert not d.allowed and "EXPEDITED" in d.reason


def test_entry_tier_waits_48_hours(bank):
    run(bank, KIM, "close_debit_card", card_id=TEEN_CARD, reason="stolen")
    assert "48-hour" in check(bank, KIM, "order_replacement_card", account_id=TEEN, **ORDER).reason
    sql(bank, "UPDATE debit_cards SET closed_on=? WHERE card_id=?", str(config.BANK_TODAY - timedelta(days=2)), TEEN_CARD)
    assert check(bank, KIM, "order_replacement_card", account_id=TEEN, **ORDER).allowed


def test_too_many_replacements_cost_extra(bank):
    run(bank, KIM, "close_debit_card", card_id=GREEN_CARD, reason="stolen")
    for i in range(2):  # together with the 'lost' card of March this makes 3
        sql(bank, "INSERT INTO debit_cards VALUES (?,?,?,'0000','CLOSED','2025-06-01','2029-06-01','lost','2025-07-01','lost')", f"old{i}", GREEN, KIM)
    assert check(bank, KIM, "order_replacement_card", account_id=GREEN, **ORDER).facts["fee"] == "$15.00"


def test_transfer(bank):
    assert run(bank, KIM, "transfer_between_accounts", from_account_id=GREEN, to_account_id=BLUE, amount=100.10)["moved"] == "$100.10"
    b = {r["account_id"]: r["balance_cents"] for r in bank.rows("SELECT * FROM accounts WHERE customer_id=?", (KIM,))}
    assert (b[GREEN], b[BLUE]) == (1275000 - 10010, 520000 + 10010)


@pytest.mark.parametrize("amount,word", [(99999, "Not enough"), (0.001, "more than zero")])
def test_bad_transfer(bank, amount, word):
    assert word in check(bank, KIM, "transfer_between_accounts", from_account_id=GREEN, to_account_id=BLUE, amount=amount).reason


def test_large_transfer_needs_supervisor_even_if_split(bank):
    args = dict(from_account_id=GREEN, to_account_id=BLUE)
    assert check(bank, KIM, "transfer_between_accounts", amount=2000, **args).needs_supervisor
    assert not check(bank, KIM, "transfer_between_accounts", amount=1999, **args).needs_supervisor
    run(bank, KIM, "transfer_between_accounts", amount=1999, **args)
    assert check(bank, KIM, "transfer_between_accounts", amount=1, **args).needs_supervisor


def test_dispute_fraud(bank):
    r = run(bank, KIM, "file_dispute", transaction_id="btxn_kj_blue_dcp04", category="card_not_present_fraud",
            statement="I did not buy anything at Amazon", contacted_merchant=False, pin_shared=False)
    assert r["provisional_credit_eligible"] and r["next_card_step"] == "close_debit_card" and r["amount"] == "$78.99"
    assert "already exists" in check(bank, KIM, "file_dispute", transaction_id="btxn_kj_blue_dcp04", category="duplicate_charge",
                                     statement="charged two times", contacted_merchant=True, pin_shared=False).reason


def test_shared_pin_gives_no_provisional_credit(bank):
    d = check(bank, KIM, "file_dispute", transaction_id="btxn_kj_blue_dcp04", category="card_present_fraud",
              statement="my cousin used the card", contacted_merchant=False, pin_shared=True)
    assert d.allowed and d.facts["provisional_credit"] is False


def test_old_transaction_cannot_be_disputed(bank):
    sql(bank, "UPDATE transactions SET posted_on='2025-09-01' WHERE transaction_id='btxn_kj_blue_dcp04'")
    assert "60 days" in check(bank, KIM, "file_dispute", transaction_id="btxn_kj_blue_dcp04", category="duplicate_charge",
                              statement="charged two times", contacted_merchant=True, pin_shared=False).reason


def test_fee_refund_always_needs_a_supervisor(bank):
    args = dict(transaction_id="btxn_kj18k9l0m1n4", amount=3, explanation="charged twice")
    assert run(bank, KIM, "request_fee_refund", **args)["status"] == "denied"
    assert run(bank, KIM, "request_fee_refund", supervisor=True, **args)["refunded"] == "$3.00"
    assert not check(bank, KIM, "request_fee_refund", **args).allowed  # not a second time


def test_refund_only_for_fees_and_not_more_than_the_fee(bank):
    assert "not a fee" in check(bank, KIM, "request_fee_refund", transaction_id="btxn_kj_blue_dcp04", amount=5, explanation="x").reason
    assert "at most" in check(bank, KIM, "request_fee_refund", transaction_id="btxn_kj18k9l0m1n4", amount=500, explanation="x").reason


def test_same_action_never_runs_twice(bank):
    args = dict(from_account_id=GREEN, to_account_id=BLUE, amount=50)
    first = run(bank, KIM, "transfer_between_accounts", action_id="A", **args)
    assert run(bank, KIM, "transfer_between_accounts", action_id="A", **args) == first
    assert len(bank.rows("SELECT * FROM audit_log")) == 1


def test_reset_restores_the_demo_data(bank):
    run(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="stolen")
    bank.reset()
    assert bank.rows("SELECT status FROM debit_cards WHERE card_id=?", (BLUE_CARD,))[0]["status"] == "ACTIVE"


def test_order_options_match_the_real_fee(bank):
    with bank.connect() as conn:
        o = policy.card_order_options(conn, KIM, BLUE)
        assert "error" in policy.card_order_options(conn, LIANG, BLUE)
    assert list(o["delivery"]) == ["STANDARD", "EXPEDITED"] and o["delivery"]["EXPEDITED"].startswith("$15.00")
    assert o["design"]["PREMIUM"] == "$10.00"


def test_only_ask_about_credit_cards_that_exist(bank):
    assert "ask_if_also_lost" not in run(bank, KIM, "close_debit_card", card_id=BLUE_CARD, reason="stolen")
    assert run(bank, LIANG, "close_debit_card", card_id="dbc_lj82d4f1a9_bluest", reason="stolen")["ask_if_also_lost"] == ["Silver Rewards Card"]
