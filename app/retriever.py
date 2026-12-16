from __future__ import annotations

import json
import re
from pathlib import Path

import jieba
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

from app.ingest import Chunk, build_chunks


def tokenize(text: str) -> list[str]:
    """Chinese + English tokenizer for BM25."""
    tokens = [w.strip() for w in jieba.cut(text.lower()) if w.strip()]
    tokens = [w for w in tokens if not re.fullmatch(r"\W+", w)]
    return tokens or re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())


class HybridRetriever:
    """Dense (Qdrant local) + sparse (BM25) retrieval fused with RRF."""

    def __init__(
        self,
        index_dir: Path,
        collection: str = "spruce_docs",
        embed_model: str = "BAAI/bge-small-zh-v1.5",
    ) -> None:
        self.index_dir = Path(index_dir)
        self.collection = collection
        self.embed_model_name = embed_model
        self.embedder = TextEmbedding(model_name=embed_model)
        self.client = QdrantClient(path=str(self.index_dir / "qdrant"))

        chunks_path = self.index_dir / "chunks.jsonl"
        if chunks_path.exists():
            self.chunks: list[dict] = [
                json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            self.bm25: BM25Okapi | None = BM25Okapi([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None
        else:
            # Index not built yet — allowed so `scripts/build_index.py` can call build().
            self.chunks = []
            self.bm25 = None

    @staticmethod
    def _embed(texts: list[str], embedder: TextEmbedding):
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in embedder.embed(texts)]

    def build(self, corpus_dir: Path, size: int = 400, overlap: int = 80) -> int:
        chunks: list[Chunk] = build_chunks(corpus_dir, size=size, overlap=overlap)
        if not chunks:
            raise ValueError(f"No markdown docs found in {corpus_dir}")

        self.index_dir.mkdir(parents=True, exist_ok=True)
        vectors = self._embed([c.text for c in chunks], self.embedder)

        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
        )
        self.client.upsert(
            collection_name=self.collection,
            points=[
                PointStruct(
                    id=i,
                    vector=vec,
                    payload={
                        "chunk_id": c.id,
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "text": c.text,
                    },
                )
                for i, (c, vec) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

        with (self.index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps({"chunk_id": c.id, "doc_id": c.doc_id, "title": c.title, "text": c.text}, ensure_ascii=False) + "\n")

        # reload in-memory BM25 for the freshly built index
        self.chunks = [
            {"chunk_id": c.id, "doc_id": c.doc_id, "title": c.title, "text": c.text} for c in chunks
        ]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        return len(chunks)

    def search(self, query: str, top_k: int = 5, candidates: int = 20) -> list[dict]:
        if not self.chunks or self.bm25 is None:
            raise RuntimeError("Index is empty. Run: python scripts/build_index.py")
        qvec = self._embed([query], self.embedder)[0]

        res = self.client.query_points(
            collection_name=self.collection,
            query=qvec,
            limit=min(candidates, len(self.chunks)),
            with_payload=True,
        )
        vec_hits = []
        for p in res.points:
            payload = p.payload or {}
            vec_hits.append(
                {
                    "chunk_id": payload.get("chunk_id"),
                    "doc_id": payload.get("doc_id"),
                    "title": payload.get("title"),
                    "text": payload.get("text"),
                    "vec_score": float(p.score),
                }
            )

        bm25_scores = self.bm25.get_scores(tokenize(query))
        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)[:candidates]
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order)}

        rrf: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for rank, h in enumerate(vec_hits):
            cid = h["chunk_id"]
            by_id[cid] = h
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + rank + 1)
        for idx in bm25_order:
            c = self.chunks[idx]
            cid = c["chunk_id"]
            if cid not in by_id:
                by_id[cid] = {
                    "chunk_id": cid,
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "text": c["text"],
                    "vec_score": 0.0,
                }
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (60 + bm25_rank[idx] + 1)

        ranked = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        results = []
        for cid, score in ranked:
            h = dict(by_id[cid])
            h["score"] = float(score)
            results.append(h)
        return results