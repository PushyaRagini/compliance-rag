# Compliance RAG

A question-answering assistant for HIPAA, Basel III and SEC rules. It cites the section behind every statement, shows each user only what their role allows, refuses when the evidence is weak, and logs every request in a tamper-evident audit log.

![The web page answering a question, with its source and the audit log](docs/screenshot.png)

> Demo project, not legal advice. The bundled documents are short plain-English **summaries**, not the official text. The "Example Bank" documents are fictional.

## Quick start

You need Python 3.10 or newer. No API key is required.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn compliance_rag.api:app
```

Open http://127.0.0.1:8000, pick a user and ask a question. API docs are at `/docs`.

Or use the terminal:

```bash
compliance-rag ask "How soon must we notify patients after a breach?"
compliance-rag ask "What makes an incident Severity 1?" --key demo-officer
compliance-rag verify-audit
```

Without an API key, answers are quoted from the passages. To have a language model write them, run `cp .env.example .env` and set `LLM_API_KEY` and `LLM_MODEL`. It works with OpenAI and, by setting `LLM_BASE_URL`, with any OpenAI-compatible service, including local models.

## How a question is handled

```mermaid
flowchart TD
    Q[Question] --> P[Redact personal data]
    P --> I{Injection attempt?}
    I -- yes --> B[Block]
    I -- no --> A[Pick the index for this user's access scope]
    A --> S[BM25 + vector search, merged by rank]
    S --> R[Rerank]
    R --> C{Confidence high enough?}
    C -- no --> F[Refuse]
    C -- yes --> G[Write answer from the passages]
    G --> V{Citations and numbers match?}
    V -- no --> X[Quote the passage instead]
    V -- yes --> O[Answer]
    X --> O
    B & F & O --> L[(Audit log)]
```

| Feature | How it works | Code |
|---|---|---|
| Section-aware chunking | Splits by legal section, keeps the citation on every chunk, searches small chunks and answers from the full section | `chunking.py` |
| Hybrid search | BM25 keywords plus vectors, merged with reciprocal rank fusion, then reranked | `retrieval.py` |
| Access control | Each access scope has its own index, so hidden documents cannot affect results or scores | `access.py`, `pipeline.py` |
| Refusal | Refuses before calling a model when the best passages do not cover the question | `retrieval.py` |
| Injection defense | Checks questions and documents, escapes passages, and does not rely on detection alone | `guardrails.py`, `generator.py` |
| Answer checking | Every statement needs a real citation, and every number must appear in the passage it cites | `guardrails.py` |
| Audit log | Hash-chained entries, optionally signed. If logging fails, no answer is returned | `audit.py` |

`src/compliance_rag/pipeline.py` shows the whole flow in one file. The reasons behind the design are in [docs/DESIGN.md](docs/DESIGN.md).

## Demo users

| User | Key | Can see |
|---|---|---|
| Guest | `demo-guest` | Public HIPAA, Basel III and SEC documents |
| Privacy analyst | `demo-analyst` | HIPAA and internal documents |
| Compliance officer | `demo-officer` | Everything, plus the audit log |

These keys are public. For real ones, run `compliance-rag hash-key`, copy `config/users.demo.json` to `config/users.json` (git-ignored), and replace each `"key"` with the `"key_sha256"` it prints.

## Results

55 hand-written questions: 24 dev questions for tuning and 31 test questions for checking.

| Test split | Result |
|---|---|
| Right section ranked first | 18 of 18 |
| Answered, citing the right section | 18 of 18 |
| Refused when it should | 10 of 10 |
| Blocked injection attempts | 3 of 3 |
| Answers that used a hidden document | 0 |

An earlier version refused two test questions it could have answered. After fixing them, both moved to the dev split and six new questions were added to the test split.

This is a small set over a small corpus, so read it as a regression check rather than proof of quality. On this corpus plain keyword search does as well as hybrid search, and better on the dev split. Full tables, including that comparison, are in [evals/RESULTS.md](evals/RESULTS.md).

```bash
pytest
python evals/run_eval.py
```

## Going further

**Use the official text.** `python scripts/fetch_ecfr.py` downloads the rules from the eCFR. Then set `RAG_EXTRA_CORPUS=data/ecfr` in `.env`, and re-check the refusal threshold with `python evals/run_eval.py --sweep`.

**Use neural search.** Run `pip install -e ".[neural]"` and set `RAG_BACKEND=neural`. It downloads an embedding model and a cross-encoder on first use, and handles paraphrases better in principle. Compare with `python evals/run_eval.py --backend neural`.

**Add your own document.** Copy a file in `data/corpus/`, keep the header, and set `access_level` to `public`, `internal` or `restricted`. A missing or misspelled level stops the app from starting.

## Limits

- Pattern matching misses some injection attempts. The other layers limit the damage, but do not remove the risk.
- Confidence measures word coverage. A question that uses the right words about something the documents do not say can pass it.
- The number check catches wrong figures, not wrong reasoning.
- Redaction covers emails, US phone numbers, SSNs, card numbers and medical record numbers. It does not catch names or addresses.
- API keys are for the demo. Production needs single sign-on, rate limits and a database-backed log.

## License

MIT
