from __future__ import annotations

import os
import re
import time

from app.retriever import HybridRetriever

REFUSAL_TEXT = "根据现有资料无法回答这个问题（资料中未提及）。"

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。
只能依据用户提供的资料回答，并在引用处标注来源编号，例如 [1][2]。
如果资料不足以回答，直接回复：资料中未提及。不要编造。"""


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, sim_threshold: float | None = None) -> None:
        self.retriever = retriever
        self.sim_threshold = (
            sim_threshold if sim_threshold is not None else float(os.getenv("SIM_THRESHOLD", "0.45"))
        )
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = os.getenv("OPENAI_BASE_URL") or None
        self.model = os.getenv("LLM_MODEL", "deepseek-chat")
        self.timeout_s = float(os.getenv("LLM_TIMEOUT_S", "30"))
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", "1"))

    def _call_llm(self, question: str, context: str) -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it.")
        from openai import OpenAI

        client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout_s,
            max_retries=self.max_retries,
        )
        try:
            resp = client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
                ],
            )
        except Exception as exc:  # map SDK timeouts to a stable API-facing error
            if "timeout" in type(exc).__name__.lower():
                raise TimeoutError("LLM request timed out") from exc
            raise
        return (resp.choices[0].message.content or "").strip()

    def answer(self, question: str, top_k: int = 5) -> dict:
        if not question or not question.strip():
            raise ValueError("question must not be blank")
        t0 = time.time()
        hits = self.retriever.search(question, top_k=top_k)
        best_vec = max((h["vec_score"] for h in hits), default=0.0)

        if not hits or best_vec < self.sim_threshold:
            return {
                "answer": REFUSAL_TEXT,
                "citations": [],
                "refused": True,
                "reason": f"low retrieval similarity ({best_vec:.3f} < {self.sim_threshold})",
                "latency_ms": int((time.time() - t0) * 1000),
                "retrieved": hits,
            }

        context = "\n\n".join(f"[{i}] ({h['title']} / {h['doc_id']})\n{h['text']}" for i, h in enumerate(hits, 1))
        text = self._call_llm(question, context)

        citations = []
        seen = set()
        for m in re.finditer(r"\[(\d+)\]", text):
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(hits) and idx not in seen:
                seen.add(idx)
                h = hits[idx]
                citations.append(
                    {
                        "index": idx + 1,
                        "title": h["title"],
                        "doc_id": h["doc_id"],
                        "chunk_id": h.get("chunk_id", ""),
                        "snippet": h["text"][:160],
                    }
                )

        refused = len(citations) == 0 and ("未提及" in text or "无法回答" in text)
        return {
            "answer": text,
            "citations": citations,
            "refused": refused,
            "latency_ms": int((time.time() - t0) * 1000),
            "retrieved": hits,
        }