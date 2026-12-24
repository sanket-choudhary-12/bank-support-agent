"""Shared test helpers. No test needs an API key or internet."""
import copy
import uuid

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from bank_agent import retrieval
from bank_agent.db import Bank
from bank_agent.session import SupportSession


class ScriptedLLM:
    """Plays back fixed replies, so we test OUR code and not a model's mood."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, schemas):
        return self

    def invoke(self, messages):
        self.seen.append(copy.deepcopy(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIMessage(reply) if isinstance(reply, str) else reply


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": uuid.uuid4().hex}])


def calls(*pairs):
    return AIMessage("", tool_calls=[{"name": n, "args": a, "id": uuid.uuid4().hex} for n, a in pairs])


KIM = dict(full_name="Kim Junho", date_of_birth="1994-09-14", email="junho.kim@gmail.com")
VERIFY_KIM = lambda: call("verify_customer", **KIM)  # noqa: E731


@pytest.fixture
def bank(tmp_path):
    return Bank(tmp_path / "bank.db")


@pytest.fixture(autouse=True)
def keyword_search(monkeypatch):
    search = retrieval._shared or retrieval.PolicySearch()
    search.vector_error = "off in tests"
    monkeypatch.setattr(retrieval, "_shared", search)


@pytest.fixture
def start(bank):
    def _start(*replies, saver=None, session_id=None):
        llm = ScriptedLLM(*replies)
        s = SupportSession(llm, bank, saver or InMemorySaver(), session_id)
        s.llm = llm
        return s
    return _start
