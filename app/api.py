from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import COLLECTION, EMBED_MODEL, INDEX_DIR
from app.rag import RAGPipeline
from app.retriever import HybridRetriever

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = HybridRetriever(
        index_dir=INDEX_DIR, collection=COLLECTION, embed_model=EMBED_MODEL
    )
    state["rag"] = RAGPipeline(retriever)
    yield
    state.clear()


app = FastAPI(title="Spruce RAG Q&A", version="0.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    result = state["rag"].answer(req.question, top_k=req.top_k)
    # Keep the API response compact; retrieved chunks are visible via /debug if needed.
    result.pop("retrieved", None)
    return result