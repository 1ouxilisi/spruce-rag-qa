# Spruce RAG Q&A — Answers with Citations

[![tests](https://github.com/1ouxilisi/spruce-rag-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/1ouxilisi/spruce-rag-qa/actions/workflows/tests.yml)

[![Demo](https://img.shields.io/badge/Demo-live-brightgreen)](https://modelscope.cn/studios/hongxin123/spruce-rag-demo)
[![Video](https://img.shields.io/badge/Video-3%20min-blue)](https://1ouxilisi.github.io/videos/spruce.html)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)

**One-liner:** Ask questions over a folder of documents, get answers with source citations — and a refusal when the documents don't contain the answer.

- **Live demo:** [Try Spruce RAG on ModelScope](https://modelscope.cn/studios/hongxin123/spruce-rag-demo)
- **3-min walkthrough video:** [Watch 3-min walkthrough](https://1ouxilisi.github.io/videos/spruce.html)
- **Evaluation:** [`results/eval_results.md`](results/eval_results.md)
- **UI preview:** `docs/ui.png` (Streamlit page: answer sentence + citation card)

![Spruce RAG Streamlit UI](docs/ui.png)

> The demo corpus in `data/corpus/` is 11 fictional company policy documents, so nothing private is published. Point `CORPUS_DIR` at your own folder (or upload a zip in the UI) to reuse it on real documents.

---

## 1. Problem & approach

Vanilla "vector search + LLM" RAG fails in three predictable ways: it misses exact keywords (prices, IDs, error codes), it hallucinates when the answer is absent, and nobody can tell whether a change made it better.

This project fixes each with a measurable step:

1. **Hybrid retrieval** — BM25 (jieba tokenizer) + dense vectors (`BAAI/bge-small-zh-v1.5`), fused with Reciprocal Rank Fusion.
2. **Refusal threshold** — if the best dense similarity is below `SIM_THRESHOLD`, the pipeline refuses instead of calling the LLM.
3. **Citation enforcement** — the prompt asks for `[n]` markers; the API maps them back to chunk snippets and returns them as structured `citations`.
4. **A 30-question eval set** — 25 answerable + 5 unanswerable — reporting Recall@5, MRR, answer accuracy, refusal accuracy and latency.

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

Raw output is written to `results/eval_results.md`.

## 4. Quick start

```bash
git clone https://github.com/1ouxilisi/spruce-rag-qa.git && cd spruce-rag-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill OPENAI_API_KEY (any OpenAI-compatible endpoint)

python scripts/build_index.py # embeds 11 docs, ~10 s on CPU
python scripts/evaluate.py --retrieval-only   # no API key needed
python scripts/evaluate.py                    # full eval with LLM answers

uvicorn app.api:app --reload                  # http://127.0.0.1:8000/docs
streamlit run app/ui.py                       # http://localhost:8501
```

Docker: `docker compose up --build` after building the index.

## 5. Project structure

```
app/
  config.py      # env-driven settings
  ingest.py      # markdown loader + chunker (400 chars / 80 overlap)
  retriever.py   # Qdrant local + BM25 + RRF
  rag.py         # prompt, refusal threshold, citation parsing
  api.py         # FastAPI /ask
  ui.py          # Streamlit demo
scripts/
  build_index.py
  evaluate.py    # Recall@5 / MRR / answer accuracy / refusal accuracy
eval/qa_set.jsonl  # 30 questions (25 answerable, 5 unanswerable)
tests/test_ingest.py
tests/test_rag.py        # refusal threshold + citation mapping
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
- The eval set is small (30 questions) and written by me; judge accuracy uses an LLM.
- Reranker (e.g. `bge-reranker-v2-m3`) is not included yet; RRF covers most of it at this scale.
- No auth / rate limiting — this is a demo, not a multi-tenant service.

## License

MIT
