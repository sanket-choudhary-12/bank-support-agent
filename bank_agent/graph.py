"""The agent as a LangGraph state machine.

    START -> agent -> tools -> agent ... -> END
                        |
                        v  (a write tool that passed the policy check)
                     confirm -> supervisor (only if needed) -> execute -> back to tools

confirm and supervisor use interrupt(): the graph stops, its state is saved, and it
continues when a person answers, even after a restart.
"""
from __future__ import annotations

import json
import operator
import time
import uuid
from typing import Annotated, Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from . import actions, config, policy, prompts, tools
from .db import Bank

KEEP_TURNS = 10  # older customer turns are not sent to the LLM


class State(MessagesState):
    customer_id: str | None
    customer_name: str | None
    failed_verifications: int
    handed_off: bool
    llm_calls: int               # in this turn
    pending: dict | None         # the action that waits for a person
    trace: Annotated[list[dict], operator.add]  # what happened, for the screen and the tests


def text_of(message: AnyMessage) -> str:
    """Some providers return a list of parts instead of a string."""
    if isinstance(message.content, str):
        return message.content
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in message.content if isinstance(p, str) or p.get("type") == "text")


def build_context(state: State) -> list[AnyMessage]:
    """Choose what the LLM sees: the rules, the last turns, and no old search results."""
    customer = prompts.VERIFIED.format(name=state["customer_name"]) if state.get("customer_id") else prompts.NOT_VERIFIED
    system = SystemMessage(prompts.SYSTEM.format(today=config.BANK_TODAY, customer=customer))
    messages = state["messages"]
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    first = starts[-KEEP_TURNS] if len(starts) > KEEP_TURNS else 0
    current_turn = starts[-1] if starts else 0
    out: list[AnyMessage] = [system]
    for i, m in enumerate(messages[first:], start=first):
        if isinstance(m, ToolMessage) and m.name == "search_policies" and i < current_turn:
            # Documents are long. The answer based on them is still in the conversation.
            m = m.model_copy(update={"content": '{"note": "Old search result removed. Search again if you need it."}'})
        out.append(m)
    return out


def open_calls(state: State) -> list[dict]:
    """Tool calls of the last AI message that have no result yet."""
    for i in range(len(state["messages"]) - 1, -1, -1):
        m = state["messages"][i]
        if isinstance(m, AIMessage):
            answered = {t.tool_call_id for t in state["messages"][i + 1:] if isinstance(t, ToolMessage)}
            return [c for c in m.tool_calls if c["id"] not in answered]
        if isinstance(m, HumanMessage):
            return []
    return []


def _same_calls_this_turn(state: State, call: dict) -> int:
    count = 0
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage):
            count += sum(c["name"] == call["name"] and c["args"] == call["args"] for c in m.tool_calls)
    return count


def customer_chose_delivery(state: State, delivery: str) -> bool:
    """True if the customer typed this option, or has replied since the options were looked up.

    A prompt alone was not enough: when RUSH was not available, the LLM sometimes ordered
    another delivery without asking.
    """
    options_seen = False
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            if options_seen or delivery.lower() in text_of(m).lower():
                return True
        elif isinstance(m, ToolMessage) and m.name == "get_card_order_options":
            options_seen = True
    return False


def _result(call: dict, data: dict) -> ToolMessage:
    return ToolMessage(tools.as_json(data), tool_call_id=call["id"], name=call["name"])


def build_graph(model: Any, bank: Bank, checkpointer: Any):
    llm = model.bind_tools(tools.tool_schemas())

    def agent(state: State) -> dict:
        if state.get("llm_calls", 0) >= config.MAX_LLM_CALLS_PER_TURN:
            text = "Sorry, I could not finish this. Would you like me to connect you to a human agent?"
            return {"messages": [AIMessage(text)], "trace": [{"type": "limit", "text": "Stopped: too many steps in one turn"}]}
        start = time.perf_counter()
        reply = llm.invoke(build_context(state))
        usage = reply.usage_metadata or {}
        if not reply.tool_calls and not text_of(reply).strip():
            reply = AIMessage("Sorry, something went wrong on my side. Could you say that again?", id=reply.id)
        return {"messages": [reply], "llm_calls": state.get("llm_calls", 0) + 1,
                "trace": [{"type": "llm", "ms": round((time.perf_counter() - start) * 1000),
                           "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0),
                           "tools": [c["name"] for c in reply.tool_calls]}]}

    def run_tool(state: State) -> dict:
        """Handles ONE tool call. The graph comes back here for the next one."""
        call = open_calls(state)[0]
        name, start = call["name"], time.perf_counter()
        update: dict = {}

        def finish(data: dict, note: str = "") -> dict:
            failed = "error" in data or data.get("status") == "denied"
            event = {"type": "tool", "name": name, "args": call["args"], "ok": not failed,
                     "ms": round((time.perf_counter() - start) * 1000), "note": note or data.get("error") or data.get("reason", "")}
            if name == "search_policies":
                event["docs"] = [{"doc_id": r["doc_id"], "title": r["title"]} for r in data.get("results", [])]
            return {**update, "messages": [_result(call, data)], "trace": [event]}

        if name not in tools.ALL_TOOLS:
            return finish({"error": f"There is no tool '{name}'. Available: {', '.join(tools.ALL_TOOLS)}"})
        try:
            args = tools.ALL_TOOLS[name].model_validate(call["args"])
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            return finish({"error": f"Wrong input. {problems}"})
        if _same_calls_this_turn(state, call) > config.MAX_SAME_TOOL_CALL:
            return finish({"error": "You already made this exact call. Use the earlier result or answer the customer."})
        customer_id = state.get("customer_id")
        if name not in tools.NO_LOGIN_NEEDED and not customer_id:
            return finish({"error": "The customer is not verified. Ask for the full name and two personal details, then use verify_customer."})

        if name in tools.WRITE_TOOLS:
            clean_args = args.model_dump()
            if name == "order_replacement_card" and not customer_chose_delivery(state, args.delivery):
                return finish({"status": "denied", "reason": f"The customer did not choose {args.delivery} delivery. "
                               "Name the available options with their prices, then wait for the answer."})
            with bank.connect() as conn:
                decision = policy.check(conn, customer_id, name, clean_args)
            if not decision.allowed:
                return finish({"status": "denied", "reason": decision.reason, "policy": decision.source})
            return {"pending": {"action_id": uuid.uuid4().hex,  # not the LLM's call id: some models reuse those
                                "call": call, "args": clean_args, "summary": decision.summary, "source": decision.source,
                                "needs_supervisor": decision.needs_supervisor},
                    "trace": [{"type": "policy", "name": name, "ok": True, "note": "Allowed by the rules, waiting for the customer",
                               "source": decision.source}]}

        if name == "search_policies":
            return finish(tools.search_policies(args.query))
        if name == "get_profile":
            return finish(tools.get_profile(bank, customer_id))
        if name == "get_transactions":
            return finish(tools.get_transactions(bank, customer_id, args))
        if name == "get_card_order_options":
            with bank.connect() as conn:
                return finish(policy.card_order_options(conn, customer_id, args.account_id))
        if name == "transfer_to_human":
            update["handed_off"] = True
            return finish(tools.create_handoff(bank, customer_id, args))
        # verify_customer
        if customer_id:
            return finish({"error": "This session already belongs to a verified customer. For another person, start a new chat."})
        failed = state.get("failed_verifications", 0)
        if failed >= config.MAX_VERIFY_ATTEMPTS:
            return finish({"error": "Too many failed attempts. Verification is blocked in this chat. Use transfer_to_human."})
        customer = tools.verify_customer(bank, args)
        if not customer:
            update["failed_verifications"] = failed + 1
            left = config.MAX_VERIFY_ATTEMPTS - failed - 1
            return finish({"error": f"The details do not match. Attempts left: {left}."})
        update.update(customer_id=customer["customer_id"], customer_name=customer["name"])
        return finish({"status": "done", "verified_name": customer["name"]})

    def _declined(state: State, by: str) -> dict:
        p = state["pending"]
        return {"pending": None, "messages": [_result(p["call"], {"status": "cancelled", "reason": f"The {by} said no. Nothing was changed."})],
                "trace": [{"type": by, "name": p["call"]["name"], "ok": False, "note": f"Declined by the {by}"}]}

    def confirm(state: State) -> dict:
        p = state["pending"]
        answer = interrupt({"who": "customer", "action": p["call"]["name"], "summary": p["summary"]})
        if answer is not True:
            return _declined(state, "customer")
        return {"trace": [{"type": "customer", "name": p["call"]["name"], "ok": True, "note": "Confirmed by the customer"}]}

    def supervisor(state: State) -> dict:
        p = state["pending"]
        answer = interrupt({"who": "supervisor", "action": p["call"]["name"], "summary": p["summary"], "args": p["args"],
                            "customer": state["customer_name"], "source": p["source"]})
        if answer is not True:
            return _declined(state, "supervisor")
        return {"pending": {**p, "supervisor_approved": True},
                "trace": [{"type": "supervisor", "name": p["call"]["name"], "ok": True, "note": "Approved by the supervisor"}]}

    def execute(state: State) -> dict:
        p = state["pending"]
        result = actions.execute(bank, state["customer_id"], p["call"]["name"], p["args"],
                                 action_id=p["action_id"],
                                 supervisor_approved=p.get("supervisor_approved", False))
        return {"pending": None, "messages": [_result(p["call"], result)],
                "trace": [{"type": "action", "name": p["call"]["name"], "ok": result["status"] == "done",
                           "note": json.dumps({k: v for k, v in result.items() if k != "status"})}]}

    def after_agent(state: State) -> str:
        return "tools" if open_calls(state) else END

    def after_tool(state: State) -> str:
        if state.get("pending"):
            return "confirm"
        return "tools" if open_calls(state) else "agent"

    def after_confirm(state: State) -> str:
        if not state.get("pending"):
            return after_tool(state)
        return "supervisor" if state["pending"]["needs_supervisor"] else "execute"

    def after_supervisor(state: State) -> str:
        return "execute" if state.get("pending") else after_tool(state)

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", run_tool)
    g.add_node("confirm", confirm)
    g.add_node("supervisor", supervisor)
    g.add_node("execute", execute)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", END])
    g.add_conditional_edges("tools", after_tool, ["confirm", "tools", "agent"])
    g.add_conditional_edges("confirm", after_confirm, ["supervisor", "execute", "tools", "agent"])
    g.add_conditional_edges("supervisor", after_supervisor, ["execute", "tools", "agent"])
    g.add_conditional_edges("execute", after_tool, ["confirm", "tools", "agent"])
    return g.compile(checkpointer=checkpointer)
