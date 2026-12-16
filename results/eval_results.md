# Evaluation Results

- Mode: full (LLM answers + judge)
- Eval set: 30 questions (25 answerable, 5 unanswerable)
- top_k = 5

| Metric | Value |
| --- | --- |
| Recall@5 | 25/25 = 100.0% |
| MRR@5 | 0.980 |
| Answer accuracy (LLM judge) | 24/25 |
| Refusal accuracy on unanswerable | 5/5 = 100.0% |
| Avg latency | 3713 ms |
