# Bank support agent

A customer support agent for a fictional bank. It searches 697 policy documents, checks who the customer is, and performs real actions in a database: freeze or close a card, order a new one, move money, file a dispute, refund a fee.

**Main idea: the LLM proposes, code decides.** Every action passes rules written in Python, then the customer confirms it, and risky actions also need a supervisor.

```mermaid
flowchart LR
  U[Customer] --> A[agent: LLM]
  A -->|question or lookup| T[tools: search, profile, transactions]
  T --> A
  A -->|action| P{policy check in code}
  P -->|denied, with reason| A
  P -->|allowed| C[customer confirms]
  C -->|low risk| E[execute + audit log]
  C -->|high risk| S[supervisor approves]
  S --> E
  E --> A
```

## Run it

You need Python 3.11, 3.12 or 3.13.

```bash
conda create -n bank python=3.12 -y     # or: python3.12 -m venv .venv
conda activate bank                     # or: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # then put a free Gemini key in .env
streamlit run app.py
```

Other ways to run it:

| What | Command |
|---|---|
| Unit tests (no key needed) | `python -m pytest` |
| Compare the search methods (no key needed) | `python -m evals.run_retrieval` |
| 5 test conversations with the real LLM | `python -m evals.run_agent --limit 5` |
| All 31 test conversations | `python -m evals.run_agent` |
| REST API, then open localhost:8000/docs | `uvicorn api:app --reload` |
| Docker | `docker build -t bank-agent . && docker run --env-file .env -p 8501:8501 bank-agent` |

## Results

Fill this table with your own runs. Do not copy numbers from anywhere else.

**Search** (45 questions in everyday words, top 4 documents)

| Method | hit@4 | MRR@4 | p95 latency |
|---|---|---|---|
| Keywords (BM25) | 0.467 | 0.300 | 1.5 ms |
| Meaning (vectors) | 0.800 | 0.619 | 10.0 ms |
| Hybrid (RRF) | 0.778 | 0.572 | 9.8 ms |
| Hybrid + reranker | 0.733 | 0.641 | 1407 ms |

**Agent** (31 conversations, graded by comparing the audit log)

| Model | Passed | LLM calls per chat | Tokens per chat |
|---|---|---|---|
| gemini-3.5-flash-lite | | | |

## Known limits

- The rules cover personal checking accounts and the seven actions. Everything else goes to a human.
- The $2,000 supervisor limit for transfers is my own control. It is not in the bank's documents.
- Failed logins are counted per chat. A real bank would also count them per customer.
- The page shows customer and supervisor side by side for the demo. In production these are separate apps with separate logins. The API already asks for a supervisor key.
- The API keeps its list of open sessions in memory, so it needs one server process.
- The search questions were written by hand by one author, so the set is small and not neutral.
- The rules in `policy.py` were copied from the documents by hand. If a document changes, the code must change too.

## Data

Documents and customers come from [τ-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research (MIT licence, see `data/LICENSE-tau2-bench.txt`). All customers are invented. Card security codes were removed. The agent, rules, tools and tests here are new, so scores cannot be compared with the τ-bench leaderboard.
