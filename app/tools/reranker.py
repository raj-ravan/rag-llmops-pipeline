"""Rerankers: cheap lexical scorer (default) or a cross-encoder."""
from functools import lru_cache

from app.config import get_settings
from app.tools.embeddings import tokenize

_STOP = set("a an the is are was were of to in on for and or what how does do it its with by as at be this that which".split())


def lexical_scores(q: str, texts: list[str]) -> list[float]:
    qt = {t for t in tokenize(q) if t not in _STOP}
    if not qt:
        return [0.0] * len(texts)
    return [len(qt & set(tokenize(t))) / len(qt) for t in texts]


@lru_cache
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


def rerank(q: str, chunks: list[dict], top_n: int | None = None, min_score: float | None = None) -> list[dict]:
    s = get_settings()
    top_n = top_n or s.rerank_top_n
    min_score = s.min_rerank_score if min_score is None else min_score
    if not chunks:
        return []
    if s.reranker == "cross_encoder":
        scores = [float(x) for x in _cross_encoder(s.cross_encoder_model).predict([(q, c["text"]) for c in chunks])]
    else:
        scores = lexical_scores(q, [c["text"] for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [{**c, "score": sc} for sc, c in ranked[:top_n] if sc > min_score]
