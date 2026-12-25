"""Hybrid retrieval: dense (vector DB) + BM25, fused with weighted reciprocal rank."""
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.tools.embeddings import tokenize


class HybridRetriever:
    def __init__(self, store, chunks: list[dict]):
        self.store = store
        self.chunks = {c["id"]: c for c in chunks}
        self._ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["text"]) for i in self._ids]) if chunks else None

    def _bm25(self, q: str, k: int) -> list[dict]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(q))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self.chunks[self._ids[i]], "score": float(scores[i])} for i in ranked if scores[i] > 0]

    def retrieve(self, q: str, **override) -> list[dict]:
        s = get_settings()
        p = {k: override.get(k, getattr(s, k)) for k in
             ("dense_k", "bm25_k", "rrf_k", "dense_weight", "bm25_weight")}
        dense = self.store.query(q, p["dense_k"])
        sparse = self._bm25(q, p["bm25_k"])
        fused: dict[str, float] = {}
        by_id: dict[str, dict] = {}
        for weight, results in ((p["dense_weight"], dense), (p["bm25_weight"], sparse)):
            for rank, c in enumerate(results):
                fused[c["id"]] = fused.get(c["id"], 0.0) + weight / (p["rrf_k"] + rank + 1)
                by_id.setdefault(c["id"], c)
        order = sorted(fused, key=fused.get, reverse=True)
        return [{**by_id[i], "score": fused[i]} for i in order]
