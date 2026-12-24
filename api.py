"""The same agent as a REST API. Start it with:  uvicorn api:app --reload
Then open http://localhost:8000/docs to try it in the browser."""
from __future__ import annotations

import hmac
import logging
import threading
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from bank_agent import config
from bank_agent.db import Bank
from bank_agent.llm import build_model, explain_error
from bank_agent.session import SupportSession, WrongStep, sqlite_checkpointer

app = FastAPI(title="Rho-Bank support agent")
_sessions: dict[str, threading.Lock] = {}  # one lock per chat, so two requests cannot mix


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class Answer(BaseModel):
    yes: bool


@lru_cache
def parts():
    return build_model(), Bank(), sqlite_checkpointer()


def get_parts():
    try:
        return parts()
    except Exception as e:
        raise HTTPException(503, explain_error(e))


def run(parts, session_id: str, step) -> dict:
    lock = _sessions.get(session_id)
    if lock is None:
        raise HTTPException(404, "Unknown session. Create one with POST /sessions.")
    with lock:
        s = SupportSession(*parts, session_id=session_id)
        try:
            v = step(s)
        except WrongStep as e:
            raise HTTPException(409, str(e))
        except Exception as e:
            logging.getLogger("api").exception("Step failed")
            raise HTTPException(502, explain_error(e))
    waiting = v.waiting and {"who": v.waiting["who"], "summary": v.waiting["summary"]}
    return {"session_id": session_id, "chat": [{"from": w, "text": t} for w, t in v.chat], "waiting_for": waiting,
            "verified": bool(v.customer_id), "handed_off": v.handed_off, "can_retry": v.can_retry}


@app.get("/health")
def health():
    return {"status": "ok", "model": f"{config.LLM_PROVIDER}/{config.LLM_MODEL}"}


@app.post("/sessions", status_code=201)
def create_session(p=Depends(get_parts)):
    s = SupportSession(*p)
    _sessions[s.id] = threading.Lock()
    return {"session_id": s.id}


@app.get("/sessions/{session_id}")
def read_session(session_id: str, p=Depends(get_parts)):
    return run(p, session_id, lambda s: s.view())


@app.post("/sessions/{session_id}/messages")
def send_message(session_id: str, body: Message, p=Depends(get_parts)):
    return run(p, session_id, lambda s: s.send(body.text))


@app.post("/sessions/{session_id}/confirm")
def customer_confirms(session_id: str, body: Answer, p=Depends(get_parts)):
    return run(p, session_id, lambda s: s.answer("customer", body.yes))


@app.post("/sessions/{session_id}/approve")
def supervisor_approves(session_id: str, body: Answer, x_supervisor_key: str = Header(""), p=Depends(get_parts)):
    if not config.SUPERVISOR_API_KEY or not hmac.compare_digest(x_supervisor_key.encode(), config.SUPERVISOR_API_KEY.encode()):
        raise HTTPException(403, "Wrong supervisor key. Set SUPERVISOR_API_KEY in .env and send it as X-Supervisor-Key.")
    return run(p, session_id, lambda s: s.answer("supervisor", body.yes))


@app.post("/sessions/{session_id}/retry")
def retry(session_id: str, p=Depends(get_parts)):
    return run(p, session_id, lambda s: s.retry())
