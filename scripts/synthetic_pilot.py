"""Offline synthetic retrieval pilot for Spruce RAG Q&A.

Builds a fresh local index from the 11-document demo corpus, runs a fixed set of
synthetic answerable queries and off-topic probes, and measures:

- retrieval Hit@1 / Hit@5 / MRR@5 on the synthetic answerable queries;
- pre-LLM refusal on off-topic probes;
- top-k repeat consistency;
- retrieval latency / throughput;
- citation-mapping wiring with a stubbed LLM (no network calls).

This is a synthetic engineering pilot, not a held-out human evaluation and not a
measurement of real LLM answer quality.

Usage:
    python scripts/synthetic_pilot.py
    python scripts/synthetic_pilot.py --repeats 1 --out /tmp/synthetic_pilot_report.md
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION,
    CORPUS_DIR,
    EMBED_MODEL,
    RESULTS_DIR,
    SIM_THRESHOLD,
)
from app.ingest import read_docs  # noqa: E402
from app.rag import RAGPipeline  # noqa: E402
from app.retriever import HybridRetriever  # noqa: E402

# Fixed synthetic answerable queries (authored for this pilot, distinct from eval/qa_set.jsonl).
SYNTHETIC_QUERIES: list[tuple[str, str]] = [
    ("公司哪一年创立，总部设在哪个城市？", "company_overview"),
    ("研发团队有多少人？", "company_overview"),
    ("公司主要服务哪些行业的客户？", "company_overview"),
    ("企业版产品怎么收费？", "product_pricing"),
    ("基础版包含几个账号席位？", "product_pricing"),
    ("专业版每年的费用是多少？", "product_pricing"),
    ("上线流程里的需求调研阶段要几天？", "onboarding"),
    ("数据接入阶段需要几个工作日？", "onboarding"),
    ("试运行阶段会持续多长时间？", "onboarding"),
    ("P2 级故障多久响应、多久恢复？", "sla"),
    ("平台承诺的可用性达到多少？", "sla"),
    ("P1 级故障的恢复时限是多久？", "sla"),
    ("非工作时间提交的普通工单什么时候处理？", "support_hours"),
    ("常规支持服务的时段是什么？", "support_hours"),
    ("数据传输和存储分别采用什么加密方式？", "security"),
    ("等保认证是几级？", "security"),
    ("审计日志会保留多少天？", "security"),
    ("退款申请审核通过后多久到账？", "refund_policy"),
    ("定制开发项目的验收款比例是多少？", "refund_policy"),
    ("七天无理由退款的前提条件是什么？", "refund_policy"),
    ("专业版 API 每秒最多允许多少次调用？", "api_rate_limits"),
    ("API 请求被限流时返回什么状态码？", "api_rate_limits"),
    ("企业版 API 是否限制调用频率？", "api_rate_limits"),
    ("云杉 Agent 平台能否接入 MCP 协议？", "agent_platform"),
    ("Agent 平台提供哪些记忆能力？", "agent_platform"),
    ("Agent 平台支持人工审批节点吗？", "agent_platform"),
    ("备份数据保存多久后会自动清除？", "data_retention"),
    ("删除客户数据后会生成审计记录吗？", "data_retention"),
    ("通过认证的合作伙伴能拿到多少返点？", "partner_program"),
    ("合作伙伴的返点多久结算一次？", "partner_program"),
]

OFF_TOPIC_QUERIES: list[str] = [
    "今天的天气怎么样？",
    "如何制作红烧肉？",
    "推荐一部好看的电影。",
    "2026 年世界杯冠军是谁？",
    "Python 怎么读取 Excel 文件？",
    "如何学习弹吉他？",
    "北京到上海的高铁要坐多久？",
    "猫为什么喜欢睡觉？",
    "明天的股票市场会涨吗？",
    "如何修理自行车链条？",
    "番茄炒蛋怎么做？",
    "请写一首关于春天的诗。",
]


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "synthetic_pilot_report.md")
    args = parser.parse_args()
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    docs = read_docs(CORPUS_DIR)
    known_doc_ids = {d["doc_id"] for d in docs}
    missing = {gold for _, gold in SYNTHETIC_QUERIES} - known_doc_ids
    if missing:
        raise SystemExit(f"Synthetic queries reference unknown documents: {sorted(missing)}")

    with tempfile.TemporaryDirectory(prefix="spruce-pilot-") as tmp:
        retriever = HybridRetriever(index_dir=Path(tmp), collection=COLLECTION, embed_model=EMBED_MODEL)
        build_t0 = time.perf_counter()
        chunk_count = retriever.build(corpus_dir=CORPUS_DIR, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        build_ms = (time.perf_counter() - build_t0) * 1000

        # Warm up model / Qdrant / BM25 paths before timing.
        retriever.search("预热查询", top_k=args.top_k)

        hit1 = 0
        hit5 = 0
        rr_sum = 0.0
        latencies_ms: list[float] = []
        first_pass_rankings: list[list[tuple[str, str]]] = []
        second_pass_rankings: list[list[tuple[str, str]]] = []
        above_threshold = 0

        for repeat in range(args.repeats):
            for query, gold_doc in SYNTHETIC_QUERIES:
                t0 = time.perf_counter()
                hits = retriever.search(query, top_k=args.top_k)
                latencies_ms.append((time.perf_counter() - t0) * 1000)

                ranking = [(h["doc_id"], h.get("chunk_id", "")) for h in hits]
                if repeat == 0:
                    first_pass_rankings.append(ranking)
                    docs_returned = [doc_id for doc_id, _ in ranking]
                    if docs_returned and docs_returned[0] == gold_doc:
                        hit1 += 1
                    if gold_doc in docs_returned:
                        hit5 += 1
                        rr_sum += 1.0 / (docs_returned.index(gold_doc) + 1)
                    best_vec = max((h["vec_score"] for h in hits), default=0.0)
                    if best_vec >= SIM_THRESHOLD:
                        above_threshold += 1
                elif repeat == 1:
                    second_pass_rankings.append(ranking)

        total_calls = len(latencies_ms)
        total_seconds = sum(latencies_ms) / 1000
        throughput = total_calls / total_seconds if total_seconds else 0.0
        n_q = len(SYNTHETIC_QUERIES)

        # Off-topic probes: direct threshold decision + the actual pre-LLM pipeline path.
        pipeline = RAGPipeline(retriever, sim_threshold=SIM_THRESHOLD)
        pipeline.api_key = ""  # guarantee a false positive cannot trigger a network call
        off_refused = 0
        off_pipeline_refused = 0
        off_false_positives: list[str] = []
        for query in OFF_TOPIC_QUERIES:
            hits = retriever.search(query, top_k=args.top_k)
            best_vec = max((h["vec_score"] for h in hits), default=0.0)
            if best_vec < SIM_THRESHOLD:
                off_refused += 1
                try:
                    res = pipeline.answer(query, top_k=args.top_k)
                    if res.get("refused"):
                        off_pipeline_refused += 1
                except Exception:  # noqa: BLE001 - should never reach LLM below threshold
                    pass
            else:
                off_false_positives.append(query)

        # Second defence layer wiring: for threshold false positives, a stubbed LLM refusal
        # must still yield refused=True with no citations (not a real LLM quality test).
        prompt_fallback_refused = 0
        pipeline._call_llm = lambda q, ctx: "资料中未提及。"  # type: ignore[method-assign]
        for query in off_false_positives:
            try:
                res = pipeline.answer(query, top_k=args.top_k)
                if res.get("refused") and not res.get("citations"):
                    prompt_fallback_refused += 1
            except Exception:  # noqa: BLE001
                pass

        # Citation-mapping wiring: stub the LLM response and verify [n] -> retrieved chunk mapping.
        citation_ok = 0
        citation_total = 0
        pipeline._call_llm = lambda q, ctx: "根据资料 [1]，答案见 [2][2]。"  # type: ignore[method-assign]
        for query, _ in SYNTHETIC_QUERIES:
            if citation_total >= 10:
                break
            res = pipeline.answer(query, top_k=args.top_k)
            if res.get("refused"):
                continue
            citation_total += 1
            citations = res.get("citations", [])
            indices = [c["index"] for c in citations]
            mappings_ok = all(
                0 <= c["index"] - 1 < len(res["retrieved"])
                and c["chunk_id"] == res["retrieved"][c["index"] - 1].get("chunk_id", "")
                for c in citations
            )
            if indices == [1, 2] and mappings_ok:
                citation_ok += 1

        determinism_line = "not run (requires --repeats >= 2)"
        if len(second_pass_rankings) == n_q:
            same = sum(a == b for a, b in zip(first_pass_rankings, second_pass_rankings, strict=True))
            determinism_line = f"{same}/{n_q} exact top-{args.top_k} ranking matches"

        p50 = percentile(latencies_ms, 0.50)
        p95 = percentile(latencies_ms, 0.95)
        report = [
            "# Synthetic Pilot Report — Spruce RAG Q&A",
            "",
            f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
            "Mode: offline synthetic retrieval + stubbed-LLM citation wiring (no external API calls)",
            f"Embedding model: `{EMBED_MODEL}`",
            "",
            "## Workload",
            "",
            f"- Corpus: {len(docs)} documents, {chunk_count} chunks",
            f"- Fresh index build time: {build_ms:.0f} ms",
            f"- Synthetic answerable queries: {n_q}",
            f"- Off-topic threshold probes: {len(OFF_TOPIC_QUERIES)}",
            f"- Search repeats: {args.repeats} ({total_calls} timed retrieval calls, top_k={args.top_k})",
            "",
            "## Results",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Hit@1 on synthetic queries | {hit1}/{n_q} = {hit1 / n_q:.1%} |",
            f"| Hit@{args.top_k} on synthetic queries | {hit5}/{n_q} = {hit5 / n_q:.1%} |",
            f"| MRR@{args.top_k} | {rr_sum / n_q:.3f} |",
            f"| Answerable queries above SIM_THRESHOLD | {above_threshold}/{n_q} |",
            f"| Off-topic refused by vector threshold | {off_refused}/{len(OFF_TOPIC_QUERIES)} |",
            f"| Off-topic refused through RAGPipeline pre-LLM path | {off_pipeline_refused}/{len(OFF_TOPIC_QUERIES)} |",
            f"| Threshold false positives caught by stubbed prompt refusal | {prompt_fallback_refused}/{len(off_false_positives)} |",
            f"| Off-topic refused across both layers (with stubbed LLM) | {off_pipeline_refused + prompt_fallback_refused}/{len(OFF_TOPIC_QUERIES)} |",
            f"| Repeat ranking consistency | {determinism_line} |",
            f"| Retrieval throughput | {throughput:.1f} queries/sec |",
            f"| Retrieval latency p50 / p95 | {p50:.1f} ms / {p95:.1f} ms |",
            f"| Stubbed-LLM citation wiring | {citation_ok}/{citation_total} passed |",
            "",
            "## Boundary / honesty note",
            "",
            "- Queries are synthetic and authored for this pilot; they are not a held-out human evaluation set.",
            "- Hit@k / MRR measure retrieval only (whether the gold document appears in top-k), not answer correctness.",
            "- The citation-wiring check replaces the LLM with a fixed stub; it validates [n] parsing and chunk mapping,",
            "  not generative answer quality or hallucination behavior.",
            "- Some clearly off-topic generic queries still pass the vector threshold; the second layer relies on the LLM",
            "  refusal prompt. The prompt-fallback row is a stubbed wiring check, not evidence of real-LLM refusal quality.",
            "- Off-topic probes are clearly unrelated generic questions; topically related unanswerable questions are",
            "  covered by the separate LLM-evaluated set in `eval/qa_set.jsonl`.",
            "- No external users, paid traffic, or real LLM calls are involved. Latency is CPU-local and machine-dependent.",
            "",
        ]
        text = "\n".join(report)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()