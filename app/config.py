"""Central settings, read from environment variables or a .env file."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Providers. Without OPENAI_API_KEY the app runs in offline mode
    # (hash embeddings + extractive mock LLM) so tests and demos work anywhere.
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    llm_timeout_s: float = 20.0
    llm_max_retries: int = 2

    # Vector store: "chroma" (local dev) or "pinecone" (production)
    vector_store: str = "chroma"
    chroma_path: str = ".chroma"
    collection: str = "docs"
    pinecone_api_key: str | None = None
    pinecone_index: str = "rag-docs"

    # Retrieval parameters (the knobs the eval harness tunes)
    docs_dir: str = "data/docs"
    chunk_size: int = 400
    chunk_overlap: int = 60
    dense_k: int = 8
    bm25_k: int = 8
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    rerank_top_n: int = 3
    min_rerank_score: float = 0.0  # drop chunks scoring at or below this
    reranker: str = "lexical"  # "lexical" or "cross_encoder"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Structured output with Outlines (needs a local HF model name)
    outlines_model: str | None = None

    # Observability
    langsmith_api_key: str | None = None
    langsmith_project: str = "rag-llmops"
    # USD per 1M tokens (input, output). Adjust to your model's pricing.
    price_in_per_m: float = 0.15
    price_out_per_m: float = 0.60

    @property
    def offline(self) -> bool:
        return not self.openai_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
