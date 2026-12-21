# Case study — Spruce RAG: cited answers, and a refusal when the answer isn't there

**One line:** A retrieval-augmented Q&A service over a folder of documents that answers with source
citations, refuses when the documents don't cover the question, and ships with the eval numbers to
prove both.

| | |
| --- | --- |
| Repo | https://github.com/1ouxilisi/spruce-rag-qa |
| Live demo (ModelScope) | https://modelscope.cn/studios/hongxin123/spruce-rag-demo |
| 3-min walkthrough | https://1ouxilisi.github.io/videos/spruce.html |
| Stack | Python 3.12 · FastAPI · Streamlit · Qdrant (local) · BM25 (rank-bm25 + jieba) · fastembed `bge-small-zh-v1.5` · OpenAI-compatible LLM |
| Interface | `POST /ask` (token-gated) + Streamlit UI + CLI |

## The problem

A plain "vector search + LLM" bot fails in ways that matter to a business:

1. **It misses exact facts.** Prices, QPS limits, refund percentages and error codes are where
   semantic similarity is weakest.
2. **It answers anyway.** Ask about an overseas office that doesn't exist and a vanilla RAG will
   invent one.
3. **You can't tell if it's getting better.** Without a fixed question set, every prompt tweak is
   a guess.

## What I built

- **Hybrid retrieval** — dense vectors + BM25 fused with Reciprocal Rank Fusion, so exact terms and
  paraphrases both get retrieved.
- **Refusal path** — a dense-similarity threshold rejects clearly off-topic questions before the
  LLM is called; for topically-close unanswerable questions the system prompt forces
  "资料中未提及" (not in the documents).
- **Citations as structured data** — the prompt asks for `[n]` markers; the API maps them back to
  chunk snippets and returns `citations[]` (title, doc_id, chunk_id, snippet) alongside the answer.
- **Production guardrails** — `X-API-Token` auth, request-size and `top_k` bounds, in-process rate
  limit, LLM timeout/retry mapping, Dockerfile + docker-compose.
- **An evaluation harness** — `scripts/evaluate.py` (retrieval + optional LLM judge) and
  `scripts/ablation.py` (BM25-only vs dense-only vs hybrid, offline, deterministic).

## Results

Eval set: `eval/qa_set.jsonl` — **60 questions** (46 answerable, 14 unanswerable) written against
an 11-document fictional company corpus (so the repo holds no private data).

**Retrieval ablation** (`python scripts/ablation.py`, top_k = 5, 46 answerable questions):

| Retriever | Recall@5 | MRR@5 | Hit@1 |
| --- | --- | --- | --- |
| BM25 only | 46/46 = 100% | 0.973 | 44/46 = 95.7% |
| Dense only (`bge-small-zh-v1.5`) | 46/46 = 100% | 0.964 | 43/46 = 93.5% |
| **Hybrid RRF (shipped)** | **46/46 = 100%** | **0.989** | **45/46 = 97.8%** |

With 11 single-chunk documents, Recall@5 saturates; the ranking metrics are what separate the
three. Hybrid fixes BM25-only misses on policy-adjacent questions (Q9, Q34) and two of the three
dense-only misses (Q5, Q25).

**Full pipeline** (30-question version, real LLM `DeepSeek-V4.1-Flash`, 2026-12-16): answer accuracy
25/25, refusal on unanswerable 5/5, avg latency 1648 ms. The 60-question set has retrieval results
only so far (`results/eval_results_retrieval_60q.md`) — the full LLM run is next, and I say so
rather than mixing the two tables.

**Honest finding from the ablation:** the dense threshold alone refuses **0/14** of the new
unanswerable questions because they are topically close to the corpus (e.g. "Is the CEO named?").
The threshold is for clearly off-topic probes (10/12 caught in the synthetic pilot); refusal on
close-but-unanswerable questions rests on the LLM prompt. That's the design the numbers support,
not the one the README originally implied.

## How I'd run this on your documents (fixed scope)

1. **Day 1–2** — dump your folder into `data/corpus/`, agree 30–60 golden questions with you
   (answerable + unanswerable), build the index.
2. **Day 3–5** — tune chunking and threshold on the golden set, wire citations into your API/UI,
   run the ablation and hand over the scored report.
3. **Day 6–7** — deploy (Docker or your cloud), hand over the runbook and the eval script so you
   can re-run it after every change.

Typical fit: internal policy / product docs / support macros Q&A where "show me the source" and
"don't make things up" are hard requirements.

**Commercials:** fixed price agreed on scope and acceptance before kick-off. Typical full delivery: USD 4k–11k / ¥30,000–80,000 (3–6 weeks); the one-week plan above is quoted as a fixed-scope pilot. Rates: https://1ouxilisi.github.io/services-en.html

## Limits (what this is not)

- Corpus is 11 short fictional docs; chunking is fixed-size (400 chars / 80 overlap), no reranker.
- Eval questions are author-written, no held-out split or inter-rater agreement; the LLM judge is
  the same model that answers.
- Rate limiting is in-process (fine for one worker); no multi-tenant auth, streaming or feedback
  loop yet.

## Contact

Hongxin Zhang — https://1ouxilisi.github.io/ · 1401360873@qq.com