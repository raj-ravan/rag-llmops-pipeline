"""Shared state passed between LangGraph nodes."""
import operator
from typing import Annotated, Literal, TypedDict


class Chunk(TypedDict):
    id: str
    source: str
    text: str
    score: float


class Usage(TypedDict):
    input_tokens: int
    output_tokens: int
    cost_usd: float


class GraphState(TypedDict, total=False):
    question: str
    route: Literal["rag", "chitchat"]
    candidates: list[Chunk]  # after hybrid retrieval
    contexts: list[Chunk]  # after rerank
    answer: str
    citations: list[str]
    confidence: float
    usage: Usage
    fallback_reason: str | None
    # operator.add merges per-node trace entries instead of overwriting them
    trace: Annotated[list[dict], operator.add]
