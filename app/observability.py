"""Per-node tracing, token/cost accounting and latency percentiles.

`traced` wraps every node: it records latency and errors into the state's
`trace` list, feeds an in-process latency tracker (for P95), and, when a
LangSmith key is configured, also emits a LangSmith run per node.
"""
import functools
import logging
import os
import threading
import time
from collections import defaultdict, deque

from app.config import get_settings

log = logging.getLogger("rag")


def setup_langsmith() -> None:
    s = get_settings()
    if s.langsmith_api_key:
        os.environ.setdefault("LANGSMITH_API_KEY", s.langsmith_api_key)
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", s.langsmith_project)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[idx]


class Metrics:
    """Rolling window of latencies plus cumulative token/cost counters."""

    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self._lat: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self.requests = 0
        self.fallbacks = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def observe_node(self, name: str, seconds: float) -> None:
        with self._lock:
            self._lat[name].append(seconds)

    def observe_request(self, seconds: float, usage: dict | None, fallback: bool) -> None:
        with self._lock:
            self._lat["request"].append(seconds)
            self.requests += 1
            self.fallbacks += int(fallback)
            if usage:
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)
                self.cost_usd += usage.get("cost_usd", 0.0)

    def snapshot(self) -> dict:
        with self._lock:
            lat = {
                k: {
                    "count": len(v),
                    "p50_ms": round(percentile(list(v), 50) * 1000, 2),
                    "p95_ms": round(percentile(list(v), 95) * 1000, 2),
                }
                for k, v in self._lat.items()
            }
            return {
                "requests": self.requests,
                "fallbacks": self.fallbacks,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "latency": lat,
            }


metrics = Metrics()


def compute_cost(input_tokens: int, output_tokens: int) -> float:
    s = get_settings()
    return (input_tokens * s.price_in_per_m + output_tokens * s.price_out_per_m) / 1e6


def traced(name: str):
    """Decorator for graph nodes (state -> partial state update)."""

    def deco(fn):
        inner = fn
        try:  # optional LangSmith run per node
            from langsmith import traceable

            inner = traceable(name=name, run_type="chain")(fn)
        except Exception:
            pass

        @functools.wraps(fn)
        def wrapper(state):
            t0 = time.perf_counter()
            err = None
            try:
                update = inner(state) or {}
            except Exception as e:  # nodes should handle their own errors;
                err = f"{type(e).__name__}: {e}"  # this is the last resort
                log.exception("node %s failed", name)
                update = {"fallback_reason": f"{name}_error"}
            dt = time.perf_counter() - t0
            metrics.observe_node(name, dt)
            entry = {"node": name, "latency_ms": round(dt * 1000, 2), "error": err}
            if "usage" in update:
                entry.update(update["usage"])
            update["trace"] = [entry]
            return update

        return wrapper

    return deco
