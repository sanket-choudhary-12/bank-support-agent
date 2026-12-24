"""The agent graph and the REST API, with a scripted LLM instead of a real one."""
import json

import pytest
from conftest import KIM, VERIFY_KIM, ScriptedLLM, call, calls
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

import api
from bank_agent import config
from bank_agent.session import WrongStep

FREEZE = lambda: call("freeze_debit_card", card_id="dbc_kj93a7b2e1_blue", reason="misplaced")  # noqa: E731
BIG = lambda: call("transfer_between_accounts", from_account_id="chk_kj93a7b2e1_2", to_account_id="chk_kj93a7b2e1_1", amount=5000)  # noqa: E731


def last_tool(session):
    msgs = session.graph.get_state(session.cfg).values["messages"]
    return json.loads([m for m in msgs if isinstance(m, ToolMessage)][-1].content)


def card(bank):
    return bank.rows("SELECT status FROM debit_cards WHERE card_id='dbc_kj93a7b2e1_blue'")[0]["status"]


def test_no_personal_data_before_verification(start):
    s = start(call("get_profile"), "Please verify first.")
    s.send("What is my balance?")
    assert "not verified" in last_tool(s)["error"]


@pytest.mark.parametrize("changes,ok", [
    ({}, True),
    ({"date_of_birth": "09/14/1994", "email": "", "phone": "(213) 555-0392"}, True),
    ({"email": "", "address": "5847 Wilshire Boulevard"}, True),
    ({"email": ""}, False),                         # only one detail
    ({"email": "wrong@x.com"}, False),
    ({"email": "", "address": "5847 Wil"}, False),  # part of the street
    ({"full_name": "Kim Someone"}, False),
])
def test_verification(start, changes, ok):
    s = start(call("verify_customer", **{**KIM, **changes}), "ok")
    assert (s.send("hi").customer_id == "kj93a7b2e1") is ok


def test_verification_stops_after_three_mistakes(start):
    wrong = lambda i: call("verify_customer", **{**KIM, "email": f"{i}@x.com"})  # noqa: E731
    s = start(wrong(1), wrong(2), wrong(3), VERIFY_KIM(), "Blocked.")
    v = s.send("let me in")
    assert v.customer_id is None and "blocked" in last_tool(s)["error"]


def test_cannot_switch_to_another_customer(start):
    s = start(VERIFY_KIM(), "Hi", call("verify_customer", full_name="Liang Jinhai", date_of_birth="2002-04-12", email="jinhai.liang@techventures.com"), "No.")
    s.send("hi")
    assert s.send("now my friend").customer_id == "kj93a7b2e1"


def test_action_waits_for_the_customer(start, bank):
    s = start(VERIFY_KIM(), FREEZE(), "Your card is frozen.")
    v = s.send("freeze my blue card")
    assert v.waiting["who"] == "customer" and card(bank) == "ACTIVE"
    with pytest.raises(WrongStep):
        s.send("hello?")
    v = s.answer("customer", True)
    assert card(bank) == "FROZEN" and v.chat[-1] == ("agent", "Your card is frozen.")


def test_customer_says_no(start, bank):
    s = start(VERIFY_KIM(), FREEZE(), "Okay, nothing changed.")
    s.send("freeze")
    assert s.answer("customer", False).waiting is None
    assert card(bank) == "ACTIVE" and last_tool(s)["status"] == "cancelled"


@pytest.mark.parametrize("approve", [True, False])
def test_large_transfer_goes_to_the_supervisor(start, bank, approve):
    s = start(VERIFY_KIM(), BIG(), "Done or not.")
    s.send("move 5000")
    v = s.answer("customer", True)
    assert v.waiting["who"] == "supervisor" and not bank.rows("SELECT * FROM audit_log")
    with pytest.raises(WrongStep):  # the customer cannot approve it
        s.answer("customer", True)
    s.answer("supervisor", approve)
    assert len(bank.rows("SELECT * FROM audit_log")) == int(approve)


def test_two_actions_in_one_reply_are_confirmed_one_by_one(start, bank):
    s = start(VERIFY_KIM(), calls(("freeze_debit_card", dict(card_id="dbc_kj93a7b2e1_blue", reason="x")),
                                  ("freeze_debit_card", dict(card_id="dbc_kj93a7b2e1_green", reason="x"))), "Both handled.")
    assert "3847" in s.send("freeze both").waiting["summary"]
    assert "9152" in s.answer("customer", False).waiting["summary"]
    s.answer("customer", True)
    assert [r["status"] for r in bank.rows("SELECT status FROM debit_cards WHERE customer_id='kj93a7b2e1' ORDER BY card_id")] == ["ACTIVE", "FROZEN", "ACTIVE"]


def test_agent_cannot_choose_the_delivery_for_the_customer(start, bank):
    green, card_id = "chk_kj93a7b2e1_2", "dbc_kj93a7b2e1_green"
    order = lambda d: call("order_replacement_card", account_id=green, reason="stolen", delivery=d, design="CLASSIC")  # noqa: E731
    s = start(VERIFY_KIM(), call("close_debit_card", card_id=card_id, reason="stolen"), order("RUSH"),
              call("get_card_order_options", account_id=green), order("STANDARD"), "Standard or expedited?", order("EXPEDITED"), "Ordered.")
    s.send("Card 9152 was stolen, send a new one with rush delivery")
    v = s.answer("customer", True)
    assert v.waiting is None and "did not choose STANDARD" in last_tool(s)["reason"]
    assert s.send("the faster one please").waiting["action"] == "order_replacement_card"


def test_delivery_typed_by_the_customer_is_accepted(start, bank):
    s = start(VERIFY_KIM(), call("close_debit_card", card_id="dbc_kj93a7b2e1_green", reason="stolen"),
              call("order_replacement_card", account_id="chk_kj93a7b2e1_2", reason="stolen", delivery="EXPEDITED", design="CLASSIC"))
    s.send("Card 9152 was stolen. Send a new one, expedited delivery.")
    assert s.answer("customer", True).waiting["action"] == "order_replacement_card"


def test_waiting_approval_survives_a_restart(start, bank, tmp_path):
    with SqliteSaver.from_conn_string(str(tmp_path / "c.db")) as saver:
        s = start(VERIFY_KIM(), FREEZE(), saver=saver)
        s.send("freeze")
    with SqliteSaver.from_conn_string(str(tmp_path / "c.db")) as saver:
        again = start("Frozen.", saver=saver, session_id=s.id)
        assert again.view().waiting["who"] == "customer"
        again.answer("customer", True)
    assert card(bank) == "FROZEN"


def test_llm_error_can_be_retried_without_repeating_the_action(start, bank):
    s = start(VERIFY_KIM(), call("transfer_between_accounts", from_account_id="chk_kj93a7b2e1_2", to_account_id="chk_kj93a7b2e1_1", amount=10),
              RuntimeError("429 quota"), "Moved.")
    s.send("move 10")
    with pytest.raises(RuntimeError):
        s.answer("customer", True)
    assert s.view().can_retry
    assert s.retry().chat[-1] == ("agent", "Moved.")
    assert len(bank.rows("SELECT * FROM audit_log")) == 1


def test_endless_loop_is_stopped(start):
    s = start(*[call("search_policies", query=f"fees {i}") for i in range(20)])
    assert "human agent" in s.send("loop").chat[-1][1]
    assert len(s.llm.seen) == 8


def test_unknown_tool_and_wrong_input_do_not_crash(start):
    s = start(call("freeze_debit_card_3892", card_id="x"), call("get_transactions", limit="many"), "Sorry.")
    assert s.send("hi").chat[-1][1] == "Sorry."


def test_handoff_ends_the_chat(start, bank):
    s = start(call("transfer_to_human", reason="customer_request", summary="Wants a person"), "A colleague will help you.")
    assert s.send("human please").handed_off and len(bank.rows("SELECT * FROM handoffs")) == 1
    with pytest.raises(WrongStep):
        s.send("still there?")


def test_old_search_results_are_removed_from_the_context(start):
    s = start(call("search_policies", query="blue account monthly fee"), "It is $20.", "You are welcome.")
    s.send("fee?")
    s.send("thanks")
    during = [m for m in s.llm.seen[1] if isinstance(m, ToolMessage)][0].content
    later = [m for m in s.llm.seen[2] if isinstance(m, ToolMessage)][0].content
    assert "Blue Account" in during and "removed" in later


# ---------- REST API ----------

@pytest.fixture
def client(bank, monkeypatch):
    move = call("transfer_between_accounts", from_account_id="chk_kj93a7b2e1_2", to_account_id="chk_kj93a7b2e1_1", amount=4000)
    p = (ScriptedLLM(VERIFY_KIM(), move, "Moved."), bank, InMemorySaver())
    api.app.dependency_overrides[api.get_parts] = lambda: p
    monkeypatch.setattr(config, "SUPERVISOR_API_KEY", "secret")
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_api_full_flow(client, bank):
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    assert client.post(url + "/messages", json={"text": "move 4000"}).json()["waiting_for"]["who"] == "customer"
    assert client.post(url + "/messages", json={"text": "hello"}).status_code == 409
    assert client.post(url + "/confirm", json={"yes": True}).json()["waiting_for"]["who"] == "supervisor"
    assert client.post(url + "/approve", json={"yes": True}).status_code == 403
    r = client.post(url + "/approve", json={"yes": True}, headers={"X-Supervisor-Key": "secret"}).json()
    assert r["chat"][-1]["text"] == "Moved." and len(bank.rows("SELECT * FROM audit_log")) == 1


def test_api_unknown_session(client):
    assert client.get("/sessions/nope").status_code == 404
