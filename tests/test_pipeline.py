from fastapi.testclient import TestClient

from app.graph_builder import run
from app.main import app
from app.observability import percentile


def test_rag_answer_cites_and_traces():
    out = run("What does the GIL do in CPython?")
    assert "one thread" in out["answer"]
    assert out["citations"] and not out.get("fallback_reason")
    nodes = [t["node"] for t in out["trace"]]
    assert nodes == ["route", "retrieve", "rerank", "generate"]
    assert out["usage"]["input_tokens"] > 0


def test_chitchat_skips_retrieval():
    out = run("hello")
    assert [t["node"] for t in out["trace"]] == ["route", "chitchat"]


def test_empty_retrieval_falls_back():
    out = run("zzzz qqqq xxxx")
    assert out["fallback_reason"] == "empty_retrieval"
    assert "couldn't find" in out["answer"]


def test_llm_failure_falls_back_with_passage(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("llm timeout")

    import sys

    monkeypatch.setattr(sys.modules["app.nodes.generate"], "_generate", boom)
    out = run("What does the GIL do in CPython?")
    assert out["fallback_reason"].startswith("llm_error")
    assert "Most relevant passage" in out["answer"]


def test_retrieval_failure_falls_back(retriever, monkeypatch):
    monkeypatch.setattr(retriever.store, "query", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down")))
    out = run("What does the GIL do in CPython?")
    assert out["fallback_reason"].startswith("retrieval_error")


def test_api_and_metrics():
    c = TestClient(app)
    r = c.post("/ask", json={"question": "What does P95 latency mean?"})
    assert r.status_code == 200 and r.json()["citations"]
    m = c.get("/metrics").json()
    assert m["requests"] >= 1 and m["latency"]["request"]["p95_ms"] >= 0
    assert c.post("/ask", json={"question": ""}).status_code == 422


def test_percentile():
    assert percentile([1, 2, 3, 4, 100], 95) == 100
    assert percentile([], 95) == 0.0


def test_hybrid_beats_nothing_on_keyword_query(retriever):
    res = retriever.retrieve("uvicorn main:app --reload")
    assert res and res[0]["source"] == "fastapi_notes.md"
