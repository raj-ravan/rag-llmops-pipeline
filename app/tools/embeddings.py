"""Embedding functions. Offline mode uses deterministic hashed bag-of-words."""
import hashlib
import math
import re

from app.config import get_settings

DIM = 384
_tok = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _tok.findall(text.lower())


class HashEmbeddings:
    """Feature-hashing embeddings: no network, stable across runs."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * DIM
            for w in tokenize(t):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % DIM] += 1.0 if (h >> 8) & 1 else -1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class OpenAIEmbeddings:
    def __init__(self):
        from langchain_openai import OpenAIEmbeddings as _E

        s = get_settings()
        self._e = _E(model=s.embedding_model, api_key=s.openai_api_key, timeout=s.llm_timeout_s)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._e.embed_documents(texts)


def get_embedder():
    return HashEmbeddings() if get_settings().offline else OpenAIEmbeddings()
