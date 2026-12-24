"""One customer conversation. The web page, the API and the tests all use this class."""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from . import config
from .graph import build_graph, text_of


def sqlite_checkpointer():
    """Saves conversations to disk, so a waiting approval survives a restart."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    config.CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(config.CHECKPOINT_PATH, check_same_thread=False))
    saver.setup()
    return saver


class WrongStep(Exception):
    """For example: a new message while a confirmation is still open."""


@dataclass
class View:
    chat: list[tuple[str, str]]     # ("customer" | "agent", text)
    waiting: dict | None            # the open question for the customer or supervisor
    can_retry: bool                 # the last step failed and can run again
    customer_id: str | None
    handed_off: bool
    trace: list[dict]


class SupportSession:
    def __init__(self, model, bank, checkpointer, session_id: str | None = None):
        self.id = session_id or uuid.uuid4().hex
        self.graph = build_graph(model, bank, checkpointer)
        self.cfg = {"configurable": {"thread_id": self.id}, "recursion_limit": 80}

    def view(self) -> View:
        snap = self.graph.get_state(self.cfg)
        v = snap.values
        chat = []
        for m in v.get("messages", []):
            if isinstance(m, HumanMessage):
                chat.append(("customer", text_of(m)))
            elif isinstance(m, AIMessage) and text_of(m).strip():
                chat.append(("agent", text_of(m)))
        waiting = next((i.value for t in snap.tasks for i in t.interrupts), None)
        return View(chat, waiting, bool(snap.next) and waiting is None, v.get("customer_id"), v.get("handed_off", False), v.get("trace", []))

    def send(self, text: str) -> View:
        v = self.view()
        if v.waiting or v.can_retry:
            raise WrongStep("Finish the open step first.")
        if v.handed_off:
            raise WrongStep("A human agent has taken over this conversation.")
        self.graph.invoke({"messages": [HumanMessage(text)], "llm_calls": 0,
                           "trace": [{"type": "turn", "text": text}]}, self.cfg)
        return self.view()

    def answer(self, who: str, yes: bool) -> View:
        """The customer or supervisor pressed a button."""
        waiting = self.view().waiting
        if not waiting or waiting["who"] != who:
            raise WrongStep(f"There is no open question for the {who}.")
        self.graph.invoke(Command(resume=yes), self.cfg)
        return self.view()

    def retry(self) -> View:
        """Continue after an LLM error. Finished steps are not repeated."""
        if self.view().can_retry:
            self.graph.invoke(None, self.cfg)
        return self.view()
