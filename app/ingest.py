from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str


def read_docs(corpus_dir: Path) -> list[dict]:
    docs: list[dict] = []
    for path in sorted(corpus_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        first_line = text.splitlines()[0].lstrip("# ").strip()
        docs.append(
            {
                "doc_id": path.stem,
                "title": first_line or path.stem,
                "text": text,
            }
        )
    return docs


def chunk_text(text: str, size: int = 400, overlap: int = 80) -> list[str]:
    """Fixed-size character chunking with overlap."""
    text = re.sub(r"\r\n", "\n", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def build_chunks(corpus_dir: Path, size: int = 400, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in read_docs(corpus_dir):
        for i, chunk in enumerate(chunk_text(doc["text"], size=size, overlap=overlap)):
            chunks.append(
                Chunk(
                    id=f"{doc['doc_id']}::{i}",
                    doc_id=doc["doc_id"],
                    title=doc["title"],
                    text=chunk,
                )
            )
    return chunks