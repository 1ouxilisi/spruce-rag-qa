"""Evaluate retrieval (Recall@5, MRR) and optionally answer quality (LLM judge).

Usage:
    python scripts/evaluate.py --retrieval-only
    python scripts/evaluate.py            # needs OPENAI_API_KEY + index
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import COLLECTION, EMBED_MODEL, EVAL_SET, INDEX_DIR, RESULTS_DIR, SIM_THRESHOLD  # noqa: E402
from app.retriever import HybridRetriever  # noqa: E402

REFUSAL_MARKERS = ("未提及", "无法回答")


def judge_with_llm(question: str, gold: str, pred: str) -> int | None:
    try:
        from openai import OpenAI

        client = OpenAI()
        prompt = (
            "判断候选答案是否与参考答案语义一致（数字必须一致）。"
            "候选答案包含参考答案的核心事实即可判 1，可以更完整或附带不矛盾的额外说明；"
            "只有核心事实缺失、矛盾或数字不一致时判 0。只回复 1 或 0。\n"
            f"问题：{question}\n参考答案：{gold}\n候选答案：{pred}"
        )
        r = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "deepseek-chat"),
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        txt = (r.choices[0].message.content or "").strip()
        return 1 if txt.startswith("1") else 0
    except Exception as exc:  # judge unavailable -> skip accuracy
        print(f"[judge skipped] {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "eval_results.md")
    args = parser.parse_args()

    retriever = HybridRetriever(index_dir=INDEX_DIR, collection=COLLECTION, embed_model=EMBED_MODEL)
    qa = [json.loads(line) for line in EVAL_SET.read_text(encoding="utf-8").splitlines() if line.strip()]

    rag = None
    if not args.retrieval_only:
        from app.rag import RAGPipeline

        rag = RAGPipeline(retriever, sim_threshold=SIM_THRESHOLD)

    answerable = [x for x in qa if x["answerable"]]
    unanswerable = [x for x in qa if not x["answerable"]]

    recall_hits = 0
    rr_sum = 0.0
    answer_correct = 0
    answer_judged = 0
    refusal_correct = 0
    latencies: list[int] = []

    for item in answerable:
        t0 = time.time()
        hits = retriever.search(item["question"], top_k=args.top_k)
        docs = [h["doc_id"] for h in hits]
        if item["gold_doc"] in docs:
            recall_hits += 1
            rr_sum += 1.0 / (docs.index(item["gold_doc"]) + 1)

        if rag is not None:
            res = rag.answer(item["question"], top_k=args.top_k)
            latencies.append(res["latency_ms"])
            if res.get("refused"):
                answer_correct += 0
            else:
                verdict = judge_with_llm(item["question"], item["gold_answer"], res["answer"])
                if verdict is not None:
                    answer_judged += 1
                    answer_correct += verdict

    for item in unanswerable:
        if rag is not None:
            res = rag.answer(item["question"], top_k=args.top_k)
            latencies.append(res["latency_ms"])
            txt = res["answer"]
            if res.get("refused") or any(m in txt for m in REFUSAL_MARKERS):
                refusal_correct += 1
        else:
            hits = retriever.search(item["question"], top_k=args.top_k)
            best = max((h["vec_score"] for h in hits), default=0.0)
            if best < SIM_THRESHOLD:
                refusal_correct += 1

    n_a = len(answerable)
    n_u = len(unanswerable)
    recall = recall_hits / n_a if n_a else 0.0
    mrr = rr_sum / n_a if n_a else 0.0
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

    lines = [
        "# Evaluation Results",
        "",
        f"- Mode: {'retrieval-only' if args.retrieval_only else 'full (LLM answers + judge)'}",
        f"- Eval set: {len(qa)} questions ({n_a} answerable, {n_u} unanswerable)",
        f"- top_k = {args.top_k}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Recall@{args.top_k} | {recall_hits}/{n_a} = {recall:.1%} |",
        f"| MRR@{args.top_k} | {mrr:.3f} |",
        f"| Answer accuracy (LLM judge) | {answer_correct}/{answer_judged if answer_judged else n_a}"
        + ("" if not args.retrieval_only else " (not run)") + " |",
        f"| Refusal accuracy on unanswerable | {refusal_correct}/{n_u} = {refusal_correct / n_u if n_u else 0:.1%} |",
        f"| Avg latency | {avg_lat:.0f} ms |" if latencies else "| Avg latency | n/a (retrieval-only) |",
    ]
    out_text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out_text, encoding="utf-8")
    print(out_text)


if __name__ == "__main__":
    main()