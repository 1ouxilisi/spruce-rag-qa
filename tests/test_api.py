from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api import create_app  # noqa: E402


class StubRAG:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def answer(self, question: str, top_k: int = 5) -> dict:
        self.calls.append((question, top_k))
        return {
            "answer": "ok [1]",
            "citations": [{"index": 1, "title": "doc"}],
            "refused": False,
            "latency_ms": 5,
            "retrieved": [{"text": "internal chunk"}],
        }


def _client(monkeypatch, token: str | None = "test-token") -> tuple[TestClient, StubRAG]:
    if token is None:
        monkeypatch.delenv("API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("API_TOKEN", token)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")
    stub = StubRAG()
    app = create_app(rag_pipeline=stub)
    return TestClient(app), stub


def test_health_is_open(monkeypatch):
    monkeypatch.delenv("API_TOKEN", raising=False)
    client, _ = _client(monkeypatch, token=None)
    assert client.get("/health").json() == {"ok": True}


def test_ask_requires_configured_token(monkeypatch):
    client, _ = _client(monkeypatch, token=None)
    # lifespan is not needed to test the dependency; use a real request inside context.
    with client:
        r = client.post("/ask", json={"question": "hello"})
    assert r.status_code == 503


def test_ask_rejects_missing_or_wrong_token(monkeypatch):
    client, _ = _client(monkeypatch)
    with client:
        assert client.post("/ask", json={"question": "hello"}).status_code == 401
        assert client.post("/ask", json={"question": "hello"}, headers={"X-API-Token": "wrong"}).status_code == 401


def test_ask_success_hides_retrieved_chunks(monkeypatch):
    client, stub = _client(monkeypatch)
    with client:
        r = client.post("/ask", json={"question": "  P1 多久恢复？  ", "top_k": 4}, headers={"X-API-Token": "test-token"})
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "ok [1]"
    assert "retrieved" not in data
    assert stub.calls == [("P1 多久恢复？", 4)]


def test_ask_input_validation(monkeypatch):
    client, _ = _client(monkeypatch)
    headers = {"X-API-Token": "test-token"}
    with client:
        assert client.post("/ask", json={"question": "   "}, headers=headers).status_code == 422
        assert client.post("/ask", json={"question": "x" * 2001}, headers=headers).status_code == 422
        assert client.post("/ask", json={"question": "ok", "top_k": 0}, headers=headers).status_code == 422
        assert client.post("/ask", json={"question": "ok", "top_k": 11}, headers=headers).status_code == 422


def test_ask_body_size_limit(monkeypatch):
    client, _ = _client(monkeypatch)
    monkeypatch.setenv("MAX_BODY_BYTES", "120")
    with client:
        r = client.post("/ask", json={"question": "a" * 200}, headers={"X-API-Token": "test-token"})
    assert r.status_code == 413


def test_ask_rate_limit(monkeypatch):
    client, _ = _client(monkeypatch)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    headers = {"X-API-Token": "test-token"}
    with client:
        assert client.post("/ask", json={"question": "q1"}, headers=headers).status_code == 200
        assert client.post("/ask", json={"question": "q2"}, headers=headers).status_code == 200
        r = client.post("/ask", json={"question": "q3"}, headers=headers)
    assert r.status_code == 429
    assert r.headers.get("Retry-After")


def test_ask_maps_timeout_to_504(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "test-token")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "60")

    class TimeoutRAG:
        def answer(self, question: str, top_k: int = 5) -> dict:
            raise TimeoutError("boom")

    app = create_app(rag_pipeline=TimeoutRAG())
    with TestClient(app) as client:
        r = client.post("/ask", json={"question": "q"}, headers={"X-API-Token": "test-token"})
    assert r.status_code == 504