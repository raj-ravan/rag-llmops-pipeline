"""Load documents, split into overlapping chunks, upsert into the vector store."""
from pathlib import Path

from app.config import get_settings


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries, packing paragraphs up to `size` characters."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n\n" + p if overlap else p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def load_chunks(docs_dir: str | None = None, size: int | None = None, overlap: int | None = None) -> list[dict]:
    s = get_settings()
    size = size or s.chunk_size
    overlap = s.chunk_overlap if overlap is None else overlap
    out = []
    for path in sorted(Path(docs_dir or s.docs_dir).glob("*.md")):
        for i, c in enumerate(chunk_text(path.read_text(encoding="utf-8"), size, overlap)):
            out.append({"id": f"{path.stem}#{i}", "source": path.name, "text": c, "score": 0.0})
    return out


def ingest(store, **kw) -> list[dict]:
    chunks = load_chunks(**kw)
    store.upsert(chunks)
    return chunks


if __name__ == "__main__":
    from app.tools.vector_store import get_store

    n = len(ingest(get_store()))
    print(f"ingested {n} chunks")
