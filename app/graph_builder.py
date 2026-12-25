"""Builds the LangGraph StateGraph.

route -> chitchat -> END
route -> retrieve -> rerank -> (generate | fallback) -> (END | fallback)
"""
import time

from langgraph.graph import END, START, StateGraph

from app.nodes import chitchat, fallback, generate, rerank, retrieve, route
from app.observability import metrics, setup_langsmith
from app.state import GraphState


def _after_route(state) -> str:
    return "chitchat" if state["route"] == "chitchat" else "retrieve"


def _after_rerank(state) -> str:
    return "fallback" if state.get("fallback_reason") or not state.get("contexts") else "generate"


def _after_generate(state) -> str:
    return "fallback" if state.get("fallback_reason") else END


def build_graph():
    g = StateGraph(GraphState)
    for name, fn in [("route", route), ("chitchat", chitchat), ("retrieve", retrieve),
                     ("rerank", rerank), ("generate", generate), ("fallback", fallback)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", _after_route, ["chitchat", "retrieve"])
    g.add_edge("retrieve", "rerank")
    g.add_conditional_edges("rerank", _after_rerank, ["generate", "fallback"])
    g.add_conditional_edges("generate", _after_generate, ["fallback", END])
    g.add_edge("chitchat", END)
    g.add_edge("fallback", END)
    return g.compile()


_graph = None


def run(question: str) -> dict:
    """Run one request through the graph and record request-level metrics."""
    global _graph
    if _graph is None:
        setup_langsmith()
        _graph = build_graph()
    t0 = time.perf_counter()
    out = _graph.invoke({"question": question, "trace": []})
    dt = time.perf_counter() - t0
    out["latency_ms"] = round(dt * 1000, 2)
    metrics.observe_request(dt, out.get("usage"), bool(out.get("fallback_reason")))
    return out
