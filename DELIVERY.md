# 交付实施包 · Spruce RAG Q&A — 带引用与拒答的文档问答

一份可以直接交给客户的实施包：30 分钟部署、交付物清单、验收标准、培训手册。

## 1. 30 分钟部署

```bash
git clone https://github.com/1ouxilisi/spruce-rag-qa.git && cd spruce-rag-qa
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 填 OPENAI_API_KEY 并设一个真实 API_TOKEN

python scripts/build_index.py                  # 建本地索引（约 10 秒 CPU）
python scripts/evaluate.py --retrieval-only    # 无需 API key
python scripts/evaluate.py                     # 带 LLM 答案的全量评测

uvicorn app.api:app --reload                   # http://127.0.0.1:8000/docs
streamlit run app/ui.py                        # http://localhost:8501
```

- `/ask` 需要 `X-API-Token`（未设置 503、错误 401）；question 1–2,000 字符、`top_k` 1–10、body ≤ 128 KB、30 req/min per IP；LLM 超时 30 s，重试 1 次。
- 演示语料是 11 篇虚构公司制度文档；把 `CORPUS_DIR` 指向自己的文件夹即可复用。

## 2. 交付物清单

| 类别 | 位置 |
|---|---|
| 检索链路：chunker (400/80) → BM25 + `bge-small-zh-v1.5`（Qdrant local）→ RRF → 阈值拒答 → Prompt → LLM 答案 + 结构化引用 | 源码 `app/`、`scripts/build_index.py` |
| 服务：FastAPI `/ask` + Streamlit UI | `app/api.py`、`app/ui.py` |
| 评测集与报告：60 题（46 可答 + 14 不可答）→ Recall@5、MRR、answer / refusal accuracy、latency + 检索消融 | `results/eval_results.md`、`results/eval_results_retrieval_60q.md`、`results/ablation.md`、`results/synthetic_pilot_report.md`、`CASE_STUDY.md` |
| 自动化测试与 CI | `tests/`（13 tests）+ Ruff + synthetic pilot + Docker build |
| 演示 | ModelScope live demo + [3 分钟演示](https://1ouxilisi.github.io/videos/spruce.html) |

## 3. 验收标准（每条都能自己复跑）

| 验收项 | 命令 / 证据 | 通过线 |
|---|---|---|
| 60 题检索集（离线） | `python scripts/evaluate.py --retrieval-only` | Hybrid RRF **Recall@5 46/46 (100%)**、**MRR@5 0.989**、Hit@1 45/46 |
| 检索消融 | `results/ablation.md` | BM25-only MRR 0.973 · dense-only 0.964 · **Hybrid RRF 0.989** |
| 30 题全量 LLM 跑 | `python scripts/evaluate.py` | answer **25/25**、refusal **5/5**、平均时延 1648 ms（DeepSeek-V4.1-Flash） |
| 测试与构建 | `pytest -q` | **13 tests** + Ruff + synthetic pilot + Docker build |

> 边界：仅靠向量相似度阈值只拦下 **0/14** 话题相关但无答案的问题，这类依赖 Prompt 输出「资料中未提及」；全量 LLM 跑只覆盖 30 题（不是 60 题）；判分用的是与答题同一模型，且不在 CI 里。

## 4. 培训手册（1 小时，给客户的运营 + IT）

**0–10 分钟 · 它是什么** — 对一文件夹文档提问，答案带 `[n]` 引用；文档里没有就拒答（「资料中未提及」）。

**10–25 分钟 · 怎么调** — `POST /ask`，带 `X-API-Token`；参数 `question`（1–2,000 字）、`top_k`（1–10）。

**25–35 分钟 · 引用怎么读** — 答案里的 `[n]` 标记对应 `citations` 数组里的 chunk 片段；反查原文核验。

**35–45 分钟 · 换自己的文档** — 把 `CORPUS_DIR` 指向自己的文档目录 → `python scripts/build_index.py` 重建索引。

**45–55 分钟 · 评测怎么跑** — `build_index.py` → `evaluate.py --retrieval-only`（无需 key）→ `evaluate.py`（全量）→ `pytest -q`。

**55–60 分钟 · 边界与未做项** — 未做：semantic / table-aware chunking、reranker、跨用户/租户鉴权、流式、答案反馈；限流是每进程内存。

## 5. 交付后

- 默认含 1 个月排错期（范围提前约定）。
- 只交付带引用的可复核答案与拒答行为，不承诺「问什么都答」。
