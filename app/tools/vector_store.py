"""Vector DB adapters: Chroma for local dev, Pinecone for production."""
from typing import Protocol

from app.config import get_settings
from app.tools.embeddings import get_embedder


class VectorStore(Protocol):
    def upsert(self, chunks: list[dict]) -> None: ...
    def query(self, text: str, k: int) -> list[dict]: ...
    def reset(self) -> None: ...


class ChromaStore:
    def __init__(self, name: str | None = None, ephemeral: bool = False):
        import chromadb

        s = get_settings()
        self.name = name or s.collection
        self.client = chromadb.EphemeralClient() if ephemeral else chromadb.PersistentClient(path=s.chroma_path)
        self.emb = get_embedder()
        self.col = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def upsert(self, chunks):
        if not chunks:
            return
        self.col.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=self.emb.embed([c["text"] for c in chunks]),
            metadatas=[{"source": c["source"]} for c in chunks],
        )

    def query(self, text, k):
        n = self.col.count()
        if n == 0:
            return []
        r = self.col.query(query_embeddings=self.emb.embed([text]), n_results=min(k, n))
        return [
            {"id": i, "text": d, "source": m["source"], "score": 1 - dist}
            for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])
        ]

    def reset(self):
        self.client.delete_collection(self.name)
        self.col = self.client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})


class PineconeStore:
    """Dense retrieval in Pinecone. The BM25 half of hybrid search runs locally
    over the ingested chunks (see retriever.py)."""

    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec

        s = get_settings()
        pc = Pinecone(api_key=s.pinecone_api_key)
        self.emb = get_embedder()
        if s.pinecone_index not in pc.list_indexes().names():
            dim = len(self.emb.embed(["x"])[0])
            pc.create_index(s.pinecone_index, dimension=dim, metric="cosine",
                            spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        self.index = pc.Index(s.pinecone_index)

    def upsert(self, chunks):
        vecs = self.emb.embed([c["text"] for c in chunks])
        self.index.upsert(vectors=[
            {"id": c["id"], "values": v, "metadata": {"source": c["source"], "text": c["text"]}}
            for c, v in zip(chunks, vecs)
        ])

    def query(self, text, k):
        r = self.index.query(vector=self.emb.embed([text])[0], top_k=k, include_metadata=True)
        return [{"id": m["id"], "text": m["metadata"]["text"], "source": m["metadata"]["source"],
                 "score": m["score"]} for m in r["matches"]]

    def reset(self):
        self.index.delete(delete_all=True)


def get_store(ephemeral: bool = False, name: str | None = None) -> VectorStore:
    if get_settings().vector_store == "pinecone":
        return PineconeStore()
    return ChromaStore(name=name, ephemeral=ephemeral)
