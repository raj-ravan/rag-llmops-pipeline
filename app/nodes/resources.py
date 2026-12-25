"""Lazily built shared retriever. Tests and eval can swap it with `set_retriever`."""
import threading

from app.tools.ingest import load_chunks
from app.tools.retriever import HybridRetriever
from app.tools.vector_store import get_store

_lock = threading.Lock()
_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    with _lock:
        if _retriever is None:
            chunks = load_chunks()
            store = get_store()
            store.upsert(chunks)  # idempotent upsert by chunk id
            _retriever = HybridRetriever(store, chunks)
        return _retriever


def set_retriever(r: HybridRetriever | None) -> None:
    global _retriever
    with _lock:
        _retriever = r
