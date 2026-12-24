import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import api
from bank_agent import config
from .conftest import VERIFY_KIM, ScriptedLLM, call


@pytest.fixture
def client(bank, monkeypatch):
    move = call("transfer_between_accounts", from_account_id="chk_kj93a7b2e1_2", to_account_id="chk_kj93a7b2e1_1", amount=4000)
    p = (ScriptedLLM(VERIFY_KIM(), move, "Moved."), bank, InMemorySaver())
    api.app.dependency_overrides[api.get_parts] = lambda: p
    monkeypatch.setattr(config, "SUPERVISOR_API_KEY", "secret")
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_full_flow(client, bank):
    url = "/sessions/" + client.post("/sessions").json()["session_id"]
    assert client.post(url + "/messages", json={"text": "move 4000"}).json()["waiting_for"]["who"] == "customer"
    assert client.post(url + "/messages", json={"text": "hello"}).status_code == 409
    assert client.post(url + "/confirm", json={"yes": True}).json()["waiting_for"]["who"] == "supervisor"
    assert client.post(url + "/approve", json={"yes": True}).status_code == 403
    r = client.post(url + "/approve", json={"yes": True}, headers={"X-Supervisor-Key": "secret"}).json()
    assert r["chat"][-1]["text"] == "Moved." and len(bank.rows("SELECT * FROM audit_log")) == 1


def test_unknown_session(client):
    assert client.get("/sessions/nope").status_code == 404
