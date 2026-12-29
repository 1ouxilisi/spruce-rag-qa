# Spruce RAG Q&A — Answers with Citations

[![tests](https://github.com/1ouxilisi/spruce-rag-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/1ouxilisi/spruce-rag-qa/actions/workflows/tests.yml)
[![Demo](https://img.shields.io/badge/Demo-live-brightgreen)](https://modelscope.cn/studios/hongxin123/spruce-rag-demo)
[![Video](https://img.shields.io/badge/Video-3%20min-blue)](https://1ouxilisi.github.io/videos/spruce.html)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)

> **Four-project LLM series:** Spruce RAG (this repo) · [TaskPilot](https://github.com/1ouxilisi/taskpilot-langgraph-agent) · [LeadFlow](https://github.com/1ouxilisi/leadflow-ai-automation) · [FramePilot](https://github.com/1ouxilisi/framepilot-vision-agent) — case studies PDF: [case-studies-en.pdf](https://1ouxilisi.github.io/case-studies-en.pdf)

Ask questions over a folder of documents, get answers with source citations — and a refusal when the documents don't contain the answer.

- **Live demo:** [ModelScope](https://modelscope.cn/studios/hongxin123/spruce-rag-demo) · **3-min walkthrough:** [video](https://1ouxilisi.github.io/videos/spruce.html)
- **Evidence:** [`results/eval_results.md`](results/eval_results.md) · [`60-question retrieval run`](results/eval_results_retrieval_60q.md) · [`ablation`](results/ablation.md) · [`synthetic pilot`](results/synthetic_pilot_report.md) · [`CASE_STUDY.md`](CASE_STUDY.md)

![Spruce RAG Streamlit UI](docs/ui.png)

---

## Numbers first

| Check | Result |
|---|---|
| 60-question retrieval set (offline) | Hybrid RRF **Recall@5 46/46 (100%)**, **MRR@5 0.989**, Hit@1 45/46 |
| Retrieval ablation | BM25-only MRR 0.973 · dense-only 0.964 · **Hybrid RRF 0.989** |
| 30-question full LLM run | answer **25/25**, refusal **5/5**, avg latency 1648 ms (`DeepSeek-V4.1-Flash`) |
| Tests / CI | **13 tests** (ingest, citation/refusal, auth, validation, rate limit, timeout) + Ruff + synthetic pilot + Docker build |

**Important boundary:** dense similarity threshold alone refuses **0/14** topically related unanswerable questions — those rely on the LLM prompt returning “资料中未提及”. The full LLM run exists only for 30 questions, not all 60; judge uses the same model as the answerer and is not in CI. Details in [`CASE_STUDY.md`](CASE_STUDY.md).

---

## How it works

`data/corpus/*.md` → chunker (400/80) → BM25 + `bge-small-zh-v1.5` (Qdrant local) → RRF → similarity threshold refusal → prompt with `[1..k]` context → LLM answer + structured citations.

- **Hybrid retrieval:** BM25 + dense with Reciprocal Rank Fusion.
- **Refusal:** off-topic probes stopped before the LLM; topic-adjacent unanswerable questions refused by the prompt.
- **Citations:** `[n]` markers mapped back to chunk snippets and returned as structured `citations`.
- **Eval:** 60 questions (46 answerable + 14 unanswerable); Recall@5, MRR, answer accuracy, refusal accuracy, latency + retrieval ablation.

---

## Quick start

```bash
git clone https://github.com/1ouxilisi/spruce-rag-qa.git && cd spruce-rag-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill OPENAI_API_KEY and set a real API_TOKEN

python scripts/build_index.py                  # build local index (~10 s CPU)
python scripts/evaluate.py --retrieval-only    # no API key needed
python scripts/evaluate.py                     # full eval with LLM answers

uvicorn app.api:app --reload                   # http://127.0.0.1:8000/docs
streamlit run app/ui.py                        # http://localhost:8501
```

`/ask` requires `X-API-Token` (`503` if unset, `401` if wrong); question 1–2,000 chars, `top_k` 1–10, body ≤128 KB, 30 req/min per IP; LLM timeout 30 s with 1 retry. Tests: `pip install -r requirements-dev.txt && pytest -q`.

> Demo corpus is 11 fictional company policy documents. Point `CORPUS_DIR` at your own folder to reuse it.

---

## Scope & links

- **Stack:** Python 3.12, FastAPI, Streamlit, Qdrant local, BM25/jieba, `bge-small-zh-v1.5`, OpenAI-compatible LLM.
- **Not included yet:** semantic/table-aware chunking, reranker, cross-user/tenant auth, streaming, answer feedback; rate limit is per-process in memory.
- **Acceptance review service:** [sample report](https://1ouxilisi.github.io/rag-eval-sample-report.html) · [scope & pricing](https://1ouxilisi.github.io/rag-eval-audit.html).

MIT © 2026 Hongxin Zhang.
