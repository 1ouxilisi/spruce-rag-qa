import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from ingest import build_chunks, chunk_text, read_docs  # noqa: E402


def test_chunk_text_short():
    assert chunk_text("你好世界") == ["你好世界"]


def test_chunk_text_overlap():
    text = "a" * 1000
    chunks = chunk_text(text, size=400, overlap=80)
    assert len(chunks) == 3
    assert all(len(c) <= 400 for c in chunks)
    # overlap: tail of chunk 0 equals head of chunk 1
    assert chunks[0][-80:] == chunks[1][:80]


def test_corpus_loaded():
    docs = read_docs(ROOT / "data" / "corpus")
    assert len(docs) == 11
    chunks = build_chunks(ROOT / "data" / "corpus")
    doc_ids = {d["doc_id"] for d in docs}
    assert len(chunks) == len({c.id for c in chunks})
    assert all(c.doc_id in doc_ids for c in chunks)