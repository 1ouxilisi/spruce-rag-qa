from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Streamlit Community Cloud exposes secrets via st.secrets, not env vars.
try:
    for _k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_MODEL", "SIM_THRESHOLD"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

from app.config import COLLECTION, CORPUS_DIR, EMBED_MODEL, INDEX_DIR  # noqa: E402
from app.rag import RAGPipeline  # noqa: E402
from app.retriever import HybridRetriever  # noqa: E402

st.set_page_config(page_title="Spruce RAG Q&A", page_icon="📚", layout="wide")
st.title("📚 Spruce RAG Q&A — answers with citations")


@st.cache_resource
def load_pipeline() -> RAGPipeline:
    retriever = HybridRetriever(
        index_dir=INDEX_DIR, collection=COLLECTION, embed_model=EMBED_MODEL
    )
    # Fresh cloud deployment has no storage/ (it is gitignored) — build the index once on first load.
    if not (Path(INDEX_DIR) / "chunks.jsonl").exists():
        retriever.build(corpus_dir=CORPUS_DIR)
    return RAGPipeline(retriever)


rag = load_pipeline()

with st.sidebar:
    st.markdown("**Demo corpus**\n\n11 internal policy documents (fictional company).")
    top_k = st.slider("top_k", 3, 8, 5)
    if os.getenv("OPENAI_API_KEY"):
        st.caption(f"LLM: {os.getenv('LLM_MODEL', 'deepseek-chat')}")
    else:
        st.caption("Set OPENAI_API_KEY in .env to get generated answers.")

query = st.text_input("Ask a question about the documents", placeholder="例如：P1 故障多久恢复？")
if query:
    with st.spinner("Retrieving..."):
        res = rag.answer(query, top_k=top_k)
    if res["refused"]:
        st.warning(res["answer"])
    else:
        st.markdown(res["answer"])
    st.caption(f"latency: {res['latency_ms']} ms")

    if res.get("citations"):
        st.markdown("### Citations")
        for c in res["citations"]:
            with st.expander(f"[{c['index']}] {c['title']}  ·  {c['doc_id']}"):
                st.write(c["snippet"])

    with st.expander("Retrieved chunks (scores)"):
        for i, h in enumerate(res.get("retrieved", []), 1):
            st.write(f"{i}. `{h['chunk_id']}`  vec={h['vec_score']:.3f}  rrf={h['score']:.4f}")
            st.code(h["text"][:300])