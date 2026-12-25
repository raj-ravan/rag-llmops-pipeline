import logging

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.graph_builder import run
from app.observability import metrics

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Production RAG service")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: float
    fallback_reason: str | None = None
    latency_ms: float
    usage: dict | None = None
    trace: list[dict]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    out = run(req.question)
    return AskResponse(
        answer=out.get("answer", ""), citations=out.get("citations", []),
        confidence=out.get("confidence", 0.0), fallback_reason=out.get("fallback_reason"),
        latency_ms=out["latency_ms"], usage=out.get("usage"), trace=out.get("trace", []),
    )


@app.get("/metrics")
def get_metrics():
    """Request count, token spend, cost and per-node P50/P95 latency."""
    return metrics.snapshot()
