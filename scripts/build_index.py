"""Build the hybrid index from data/corpus."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION, CORPUS_DIR, EMBED_MODEL, INDEX_DIR  # noqa: E402
from app.retriever import HybridRetriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    parser.add_argument("--corpus", type=Path, default=CORPUS_DIR)
    args = parser.parse_args()

    retriever = HybridRetriever(index_dir=INDEX_DIR, collection=COLLECTION, embed_model=EMBED_MODEL)
    n = retriever.build(corpus_dir=args.corpus, size=args.size, overlap=args.overlap)
    print(f"Indexed {n} chunks from {args.corpus} into {INDEX_DIR}")


if __name__ == "__main__":
    main()