import os

os.environ["OPENAI_API_KEY"] = ""  # force offline mode
os.environ["LANGSMITH_API_KEY"] = ""

import uuid

import pytest

from app.config import get_settings
from app.nodes.resources import set_retriever
from app.tools.ingest import load_chunks
from app.tools.retriever import HybridRetriever
from app.tools.vector_store import ChromaStore


@pytest.fixture(autouse=True)
def retriever():
    get_settings.cache_clear()
    chunks = load_chunks()
    store = ChromaStore(name=f"t_{uuid.uuid4().hex[:8]}", ephemeral=True)
    store.upsert(chunks)
    r = HybridRetriever(store, chunks)
    set_retriever(r)
    yield r
    set_retriever(None)
