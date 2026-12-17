# Synthetic Pilot Report — Spruce RAG Q&A

Generated: 2026-12-17 00:40 UTC
Mode: offline synthetic retrieval + stubbed-LLM citation wiring (no external API calls)
Embedding model: `BAAI/bge-small-zh-v1.5`

## Workload

- Corpus: 11 documents, 11 chunks
- Fresh index build time: 718 ms
- Synthetic answerable queries: 30
- Off-topic threshold probes: 12
- Search repeats: 5 (150 timed retrieval calls, top_k=5)

## Results

| Metric | Value |
| --- | --- |
| Hit@1 on synthetic queries | 29/30 = 96.7% |
| Hit@5 on synthetic queries | 30/30 = 100.0% |
| MRR@5 | 0.983 |
| Answerable queries above SIM_THRESHOLD | 30/30 |
| Off-topic refused by vector threshold | 10/12 |
| Off-topic refused through RAGPipeline pre-LLM path | 10/12 |
| Threshold false positives caught by stubbed prompt refusal | 2/2 |
| Off-topic refused across both layers (with stubbed LLM) | 12/12 |
| Repeat ranking consistency | 30/30 exact top-5 ranking matches |
| Retrieval throughput | 349.0 queries/sec |
| Retrieval latency p50 / p95 | 2.8 ms / 3.4 ms |
| Stubbed-LLM citation wiring | 10/10 passed |

## Boundary / honesty note

- Queries are synthetic and authored for this pilot; they are not a held-out human evaluation set.
- Hit@k / MRR measure retrieval only (whether the gold document appears in top-k), not answer correctness.
- The citation-wiring check replaces the LLM with a fixed stub; it validates [n] parsing and chunk mapping,
  not generative answer quality or hallucination behavior.
- Some clearly off-topic generic queries still pass the vector threshold; the second layer relies on the LLM
  refusal prompt. The prompt-fallback row is a stubbed wiring check, not evidence of real-LLM refusal quality.
- Off-topic probes are clearly unrelated generic questions; topically related unanswerable questions are
  covered by the separate LLM-evaluated set in `eval/qa_set.jsonl`.
- No external users, paid traffic, or real LLM calls are involved. Latency is CPU-local and machine-dependent.
