from __future__ import annotations

import hmac
import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from app.config import (
    COLLECTION,
    EMBED_MODEL,
    INDEX_DIR,
    MAX_QUESTION_CHARS,
    MAX_TOP_K,
)
from app.rag import RAGPipeline
from app.retriever import HybridRetriever
from app.security import RateLimiter, add_body_size_limit, client_key

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


def require_api_token(x_api_token: str | None = Header(default=None, alias="X-API-Token")) -> None:
    expected = os.getenv("API_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="API_TOKEN is not configured")
    if not x_api_token or not hmac.compare_digest(x_api_token, expected):
        raise HTTPException(status_code=401, detail="invalid API token")


def create_app(rag_pipeline: RAGPipeline | None = None) -> FastAPI:
    state: dict = {}
    limiter = RateLimiter()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if rag_pipeline is not None:
            state["rag"] = rag_pipeline
        else:
            retriever = HybridRetriever(
                index_dir=INDEX_DIR, collection=COLLECTION, embed_model=EMBED_MODEL
            )
            state["rag"] = RAGPipeline(retriever)
        yield
        state.clear()

    application = FastAPI(title="Spruce RAG Q&A", version="0.2.0", lifespan=lifespan)
    add_body_size_limit(application)

    @application.get("/health")
    def health() -> dict:
        return {"ok": True}

    @application.post("/ask", dependencies=[Depends(require_api_token)])
    def ask(req: AskRequest, request: Request) -> dict:
        limiter.check(client_key(request))
        rag = state.get("rag")
        if rag is None:
            raise HTTPException(status_code=503, detail="retriever is not ready")
        try:
            result = rag.answer(req.question, top_k=req.top_k)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="LLM request timed out") from exc
        except Exception as exc:  # noqa: BLE001 - never leak upstream details
            logger.exception("RAG answer failed")
            raise HTTPException(status_code=502, detail="answer generation failed") from exc
        # Keep the API response compact; retrieved chunks stay in the UI/eval output.
        result.pop("retrieved", None)
        return result

    return application


app = create_app()