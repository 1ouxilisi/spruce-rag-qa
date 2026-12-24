# Spruce RAG Q&A — Answers with Citations

[![tests](https://github.com/1ouxilisi/spruce-rag-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/1ouxilisi/spruce-rag-qa/actions/workflows/tests.yml)

[![Demo](https://img.shields.io/badge/Demo-live-brightgreen)](https://modelscope.cn/studios/hongxin123/spruce-rag-demo)
[![Video](https://img.shields.io/badge/Video-3%20min-blue)](https://1ouxilisi.github.io/videos/spruce.html)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)

> **Four-project LLM series:** Spruce RAG (this repo) · [TaskPilot](https://github.com/1ouxilisi/taskpilot-langgraph-agent) · [LeadFlow](https://github.com/1ouxilisi/leadflow-ai-automation) · [FramePilot](https://github.com/1ouxilisi/framepilot-vision-agent) — all four case studies in one PDF: [case-studies-en.pdf](https://1ouxilisi.github.io/case-studies-en.pdf)

**One-liner:** Ask questions over a folder of documents, get answers with source citations — and a refusal when the documents don't contain the answer.

- **Live demo:** [Try Spruce RAG on ModelScope](https://modelscope.cn/studios/hongxin123/spruce-rag-demo)
- **3-min walkthrough video:** [Watch 3-min walkthrough](https://1ouxilisi.github.io/videos/spruce.html)
- **Evaluation:** [`results/eval_results.md`](results/eval_results.md) · 60-question retrieval run: [`results/eval_results_retrieval_60q.md`](results/eval_results_retrieval_60q.md) · ablation: [`results/ablation.md`](results/ablation.md)
- **Case study (English, 1 page):** [`CASE_STUDY.md`](CASE_STUDY.md)
- **Independent RAG acceptance review:** [sample report (fictional company)](https://1ouxilisi.github.io/rag-eval-sample-report.html) · [service scope & pricing (Chinese)](https://1ouxilisi.github.io/rag-eval-audit.html)
- **UI preview:** `docs/ui.png` (Streamlit page: answer sentence + citation card)

![Spruce RAG Streamlit UI](docs/ui.png)

> The demo corpus in `data/corpus/` is 11 fictional company policy documents, so nothing private is published. Point `CORPUS_DIR` at your own folder to reuse it on real documents.

---

## 1. Problem & approach

Vanilla "vector search + LLM" RAG fails in three predictable ways: it misses exact keywords (prices, IDs, error codes), it hallucinates when the answer is absent, and nobody can tell whether a change made it better.

This project fixes each with a measurable step:

1. **Hybrid retrieval** — BM25 (jieba tokenizer) + dense vectors (`BAAI/bge-small-zh-v1.5`), fused with Reciprocal Rank Fusion.
2. **Refusal threshold** — if the best dense similarity is below `SIM_THRESHOLD`, the pipeline refuses instead of calling the LLM.
3. **Citation enforcement** — the prompt asks for `[n]` markers; the API maps them back to chunk snippets and returns them as structured `citations`.
4. **A 60-question eval set** — 46 answerable + 14 unanswerable — reporting Recall@5, MRR, answer accuracy, refusal accuracy and latency, plus a retrieval ablation (`scripts/ablation.py`) comparing BM25-only, dense-only and hybrid RRF.

## 2. Architecture

```mermaid
flowchart LR
  D[data/corpus/*.md] --> CH[Chunker 400/80]
  CH --> E[FastEmbed bge-small-zh]
  CH --> BM25[BM25 · jieba]
  E --> Q[(Qdrant local)]
  Q --> R[RRF fusion]
  BM25 --> R
  R --> G{Best vec sim >= threshold?}
  G -- no --> X[Refuse: '未提及']
  G -- yes --> P[Prompt with [1..k] context]
  P --> LLM[OpenAI-compatible LLM]
  LLM --> A[Answer + parsed citations]
```

**Request path:** `Streamlit UI` / `POST /ask` → `HybridRetriever.search()` → `RAGPipeline.answer()`.

## 3. Evaluation results

Measured locally (`python scripts/evaluate.py`, `top_k=5`):

| Mode | Recall@5 | MRR@5 | Answer accuracy | Refusal accuracy | Avg latency |
| --- | --- | --- | --- | --- | --- |
| Retrieval-only (`--retrieval-only`) | 25/25 = 100% | 0.980 | — | — | — |
| Full (LLM answers + LLM judge) | 25/25 = 100% | 0.980 | 25/25 = 100% | 5/5 = 100% | 1648 ms |

Full run: `deepseek-ai/DeepSeek-V4.1-Flash` via an OpenAI-compatible endpoint (2026-12-16), answer and judge temperature 0, same model as judge. Note: the hosted endpoint can show slight run-to-run variance — before judge-prompt calibration, repeated runs landed at 22–25/25 answer accuracy; after calibration, two consecutive runs scored 25/25 with 5/5 refusal accuracy, while Recall@5 and MRR@5 stayed deterministic (25/25 and 0.980).

Notes on refusal: the similarity threshold catches off-topic questions before the LLM is called. The 5 unanswerable questions in the eval set are *topically related* to the corpus (e.g. "Is there an overseas office?"), so dense similarity alone cannot reject them — refusal for those relies on the LLM prompt ("资料中未提及"). At temperature 0 it refused 5/5; an earlier temperature 0.1 run refused 4/5, so the pipeline now uses temperature 0.

Earlier a run marked Q15 wrong: the gold answer says "尚未上传任何客户数据", while the model answered "标准产品，并且尚未上传任何客户数据" — manual review shows the model is correct and more complete, so the judge was over-strict rather than the RAG pipeline wrong. The judge prompt now explicitly accepts answers that contain the core facts and may be more complete or include non-contradictory extra details.

Raw output is written to `results/eval_results.md` (30-question full run).

**Retrieval ablation on the 60-question set** (`python scripts/ablation.py`, offline, no API key; `results/ablation.md`):

| Retriever | Recall@5 | MRR@5 | Hit@1 |
| --- | --- | --- | --- |
| BM25 only | 46/46 = 100% | 0.973 | 44/46 = 95.7% |
| Dense only (`bge-small-zh-v1.5`) | 46/46 = 100% | 0.964 | 43/46 = 93.5% |
| **Hybrid RRF (shipped)** | **46/46 = 100%** | **0.989** | **45/46 = 97.8%** |

With 11 single-chunk documents Recall@5 saturates; Hit@1 and MRR separate the three. Hybrid fixes
the BM25-only misses (Q9, Q34) and two of the three dense-only misses (Q5, Q25). On the same
60-question set the retrieval-only run gets Recall@5 46/46 and MRR@5 0.989
(`results/eval_results_retrieval_60q.md`); the full LLM run on all 60 questions is not yet done, so
the table above stays at the original 30-question full run.

The ablation also shows a limit worth stating plainly: the dense similarity threshold alone refuses
**0/14** of the 60-question unanswerable set, because those questions are topically close to the
corpus. For them refusal comes from the LLM prompt ("资料中未提及"); the threshold is for clearly
off-topic probes (10/12 in the synthetic pilot). See `CASE_STUDY.md` for the one-page write-up.

### Synthetic pilot (offline, no external users)

To exercise retrieval, threshold refusal, repeat consistency and citation wiring without external users or LLM calls, `scripts/synthetic_pilot.py` builds a fresh local index from the 11-document corpus and runs 30 synthetic answerable queries, 12 clearly off-topic probes, and 5 timed repeat passes.

| Metric | Snapshot (`--repeats 5`) |
| --- | --- |
| Retrieval Hit@1 / Hit@5 on synthetic queries | 29/30 = 96.7% / 30/30 = 100% |
| MRR@5 | 0.983 |
| Off-topic refused by vector threshold | 10/12 |
| Threshold false positives caught by stubbed prompt refusal | 2/2 |
| Exact top-5 repeat ranking consistency | 30/30 |
| Retrieval throughput | ~349 queries/sec |
| Retrieval latency p50 / p95 | 2.8 ms / 3.4 ms |
| Stubbed-LLM citation wiring | 10/10 passed |

Full report: [`results/synthetic_pilot_report.md`](results/synthetic_pilot_report.md). Run: `python scripts/synthetic_pilot.py`.

> Synthetic pilot only: the queries are authored for this pilot (not a held-out human evaluation), the citation/refusal-fallback check stubs the LLM, and latency is local CPU timing. Two generic off-topic queries (`Python`/`高铁`) pass the vector threshold, so full-pipeline refusal there still depends on the LLM prompt; the separate real-LLM eval set checks topically related unanswerable questions (5/5 refusal).

## 4. Quick start

```bash
git clone https://github.com/1ouxilisi/spruce-rag-qa.git && cd spruce-rag-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill OPENAI_API_KEY and set a real API_TOKEN

python scripts/build_index.py # embeds 11 docs, ~10 s on CPU
python scripts/evaluate.py --retrieval-only   # no API key needed
python scripts/evaluate.py                    # full eval with LLM answers

uvicorn app.api:app --reload                  # http://127.0.0.1:8000/docs
streamlit run app/ui.py                       # http://localhost:8501
```

Call the API (set `API_TOKEN` in `.env` first; the endpoint refuses to run without it):

```bash
curl -s http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Token: $API_TOKEN" \
  -d '{"question":"P1 故障多久恢复？","top_k":5}'
```

Docker: build the index locally first (it is mounted into the containers), then `docker compose up --build`.

### API guardrails

- `/ask` requires `X-API-Token` (returns `503` if `API_TOKEN` is unset, `401` if missing/wrong). `/health` stays open.
- Request bounds: question 1–2,000 chars, `top_k` 1–10, JSON body ≤128 KB; whitespace-only questions are rejected with `422`.
- In-process rate limit: 30 requests/minute per client IP (`RATE_LIMIT_PER_MINUTE`, `0` disables it).
- LLM calls use a 30 s timeout and at most 1 SDK retry (`LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`); upstream errors are mapped to generic `504`/`502` responses.
- The Streamlit UI calls the pipeline in-process for the local/ModelScope demo, so it is intentionally not gated by `API_TOKEN`; add platform auth or a reverse proxy if you expose it publicly.

Tests: `pip install -r requirements-dev.txt && pytest -q` (13 tests: ingest, citation/refusal, API auth, validation, rate limit, timeout mapping). CI also runs Ruff, the offline synthetic pilot smoke check and a Docker build check.

## 5. Project structure

```
app/
  config.py      # env-driven settings
  ingest.py      # markdown loader + chunker (400 chars / 80 overlap)
  retriever.py   # Qdrant local + BM25 + RRF
  rag.py         # prompt, refusal threshold, citation parsing
  api.py         # FastAPI /ask with auth, validation, rate limit
  security.py    # token/body/rate-limit helpers
  ui.py          # Streamlit demo
scripts/
  build_index.py
  evaluate.py    # Recall@5 / MRR / answer accuracy / refusal accuracy
  ablation.py    # BM25-only vs dense-only vs hybrid RRF (offline)
  synthetic_pilot.py  # offline synthetic retrieval / refusal / citation-wiring pilot
eval/qa_set.jsonl  # 60 questions (46 answerable, 14 unanswerable)
results/eval_results.md               # 30-question full LLM run (2026-12-16)
results/eval_results_retrieval_60q.md  # 60-question retrieval-only run
results/ablation.md
CASE_STUDY.md                           # 1-page English case study
results/synthetic_pilot_report.md
tests/test_ingest.py
tests/test_rag.py        # refusal threshold + citation mapping
tests/test_api.py        # auth, input bounds, rate limit, timeout mapping
```

## 6. Design decisions & trade-offs

| Decision | Why | Alternative |
| --- | --- | --- |
| Qdrant local mode (`path=`) | Zero-ops, same API as a real server | Chroma (heavier), pgvector (needs Postgres) |
| BM25 via `rank-bm25` + `jieba` | Exact terms matter for numbers and codes | Dense-only (misses numbers) |
| RRF instead of weighted score sum | No score-scale tuning | Weighted sum (needs calibration) |
| Similarity threshold refusal | Cheapest reliable guard before the LLM | LLM self-judging (costly, still hallucinates) |
| 400-char fixed chunks | Simple baseline; easy to compare | Semantic chunking (next iteration) |

## 7. Limitations & next steps

- Chunking is fixed-size; semantic chunking and table-aware parsing are the next iteration.
- The eval set is small (60 questions, up from 30) and written by me; the full LLM run exists only for the first 30; judge accuracy uses an LLM (same model as the answerer), with no held-out split or inter-rater agreement, and the judge step is not part of CI. The synthetic pilot is a separate self-authored regression/load check, not external-user validation.
- Reranker (e.g. `bge-reranker-v2-m3`) is not included yet; RRF covers most of it at this scale.
- API guardrails are single-process: the rate limiter is in memory per worker (use a gateway or Redis for multi-worker), and there is no user/tenant auth, streaming, or answer-feedback loop yet. `/ask` refuses to serve until `API_TOKEN` is configured; `/health` remains open.

## 8. Independent RAG acceptance review

If you are preparing a RAG / enterprise knowledge-base project for acceptance or regression, I offer a fixed-scope external review: 20–30 real questions, Recall@5 / MRR@5 / refusal accuracy, failure examples, prioritized fixes, and a rerunnable evaluation script — no production access required.

- [Sample report (fictional company "Spruce Data")](https://1ouxilisi.github.io/rag-eval-sample-report.html)
- [Service scope & pricing (Chinese)](https://1ouxilisi.github.io/rag-eval-audit.html)

## License

MIT
