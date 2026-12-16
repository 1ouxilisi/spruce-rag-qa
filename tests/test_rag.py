from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag import RAGPipeline  # noqa: E402


class FakeRetriever:
    def __init__(self, hits):
        self._hits = hits

    def search(self, query: str, top_k: int = 5):
        return self._hits[:top_k]


def _hit(idx: int, score: float) -> dict:
    return {
        "chunk_id": f"c{idx}",
        "doc_id": f"d{idx}",
        "title": f"title-{idx}",
        "text": f"chunk text {idx}",
        "vec_score": score,
        "score": score,
    }


def test_refuses_below_threshold():
    rag = RAGPipeline(FakeRetriever([_hit(1, 0.10)]), sim_threshold=0.45)
    res = rag.answer("完全离题的问题")
    assert res["refused"] is True
    assert res["citations"] == []
    assert "无法回答" in res["answer"]


def test_citations_mapped_and_deduplicated(monkeypatch):
    rag = RAGPipeline(FakeRetriever([_hit(1, 0.90), _hit(2, 0.85)]), sim_threshold=0.45)
    monkeypatch.setattr(rag, "_call_llm", lambda q, ctx: "答案是 22 天 [2]，详见 [2] 和 [1]。")
    res = rag.answer("P1 故障多久恢复？")
    assert res["refused"] is False
    assert [c["index"] for c in res["citations"]] == [2, 1]
    assert [c["chunk_id"] for c in res["citations"]] == ["c2", "c1"]