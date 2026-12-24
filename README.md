# Bank support agent

[![tests](https://github.com/sanket-choudhary-12/bank-support-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/sanket-choudhary-12/bank-support-agent/actions/workflows/tests.yml)

A customer support agent for a fictional bank. It answers questions from 697 policy documents, checks who the customer is, and performs real actions in a database: freeze, unfreeze, close or replace a card, and move money between the customer's own accounts.

**The LLM proposes, code decides.** An LLM can be tricked or simply wrong, so it never changes data itself. Every action must pass rules written in Python, then the customer confirms it. Transfers from $2,000 also need a supervisor.

```mermaid
flowchart LR
  U[Customer] --> A[agent: LLM]
  A -->|question or lookup| T[tools: search, profile, transactions]
  T --> A
  A -->|action| P{rules in Python}
  P -->|refused, with reason| A
  P -->|allowed| C[customer confirms]
  C -->|normal| E[execute + audit log]
  C -->|large transfer| S[supervisor approves]
  S --> E
  E --> A
```

## Results

**Agent:** 29 full conversations with the real LLM. A conversation passes only if the audit log holds exactly the expected actions.

| Model | Passed | LLM calls per chat | Tokens per chat | Actions refused by code |
|---|---|---|---|---|
| gemini-3.5-flash-lite | 29 of 29 | 3.6 | 8,016 | 2 of 15 |

This is one run on 24 December 2026. Earlier versions scored 28 and 27, and I fixed the agent using these same conversations, so new conversations will probably score lower. LLM answers also vary between runs.

**Document search:** 45 questions in everyday words. Is a right document in the top 4?

| Method | hit@4 | MRR@4 | p95 latency |
|---|---|---|---|
| Keywords (BM25) | 0.467 | 0.300 | 1.4 ms |
| Meaning (vectors) | 0.800 | 0.619 | 10.0 ms |
| Hybrid (RRF, default) | 0.778 | 0.572 | 9.8 ms |
| Hybrid + reranker | 0.733 | 0.641 | 1407 ms |

Vectors and hybrid differ by one question out of 45, too little to pick a winner. The reranker puts the right document higher when it finds it, but takes over a second, so it is off by default.

## What failed, and what I changed

- **A passing test hid a mistake.** A customer asked for rush delivery, which that account does not have. The agent ordered another option without asking. The test only compared the final actions, so it passed. It now also checks what happened before the customer's second message.
- **A better prompt did not solve it.** With a new instruction, the agent still chose a delivery itself in 2 of 4 runs. Now code refuses the order until the customer has chosen.
- **Similar product names confuse the search.** "Green checking" sometimes returns the Lime Green and Hunter Green accounts instead of the Green Account. The agent is told to check the product name and search again. This is not fully solved.

## Design decisions

- **Identity comes from the session.** No tool accepts a customer id, so the LLM cannot ask for another person's data.
- **Rules run twice,** before the confirmation and again just before the change, because data can change while we wait for a person.
- **An action can never run twice.** Its id is fixed before the confirmation, so a retry returns the first result.
- **Waiting approvals survive a restart.** LangGraph saves the state in SQLite.
- **A document with a master code is never indexed.** What the LLM never sees, it cannot leak.
- **One agent, not several.** It is easier to test and needs fewer LLM calls.

## Run it

Python 3.11 to 3.13.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add a free Gemini key
streamlit run app.py
```

| What | Command |
|---|---|
| Unit tests, no key needed | `python -m pytest` |
| Compare the search methods, no key needed | `python -m evals.run_search` |
| Test conversations with the real LLM | `python -m evals.run_agent` |
| REST API, docs at localhost:8000/docs | `uvicorn api:app` |
| Docker | `docker build -t bank-agent . && docker run --env-file .env -p 8501:8501 bank-agent` |

## Code

```
bank_agent/
  graph.py       the LangGraph agent
  policy.py      the bank's rules: is this action allowed?
  actions.py     performs an allowed action and writes the audit log
  tools.py       what the LLM can call
  retrieval.py   document search
  session.py     one conversation, used by the web page, API and tests
  db.py, llm.py, prompts.py, config.py
app.py           web page        api.py    REST API
tests/           our code, with a scripted LLM
evals/           the real LLM's behaviour, and search quality
```

## Limits

- Disputes, fee refunds and payments to other people are handed to a human agent.
- The rules in `policy.py` were translated from the documents. If a document changes, the code must change too.
- The $2,000 supervisor limit is my own control. It is not in the documents.
- The test questions and conversations are few and come from the same project, so they are not a neutral benchmark.
- Customer and supervisor share one page for the demo. In production they need separate logins.
- The API keeps its list of open sessions in memory, so it needs one server process.

## Data

Documents and customers come from [τ-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research (MIT licence, see `data/LICENSE-tau2-bench.txt`). All customers are invented. The agent, tools, rules and tests are separate from the benchmark, so results cannot be compared with its leaderboard.
