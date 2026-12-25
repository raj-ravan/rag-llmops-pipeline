"""Evaluation harness.

Always computes deterministic retrieval metrics (evidence-phrase based).
When OPENAI_API_KEY is set (or --ragas is passed) it also runs RAGAS
faithfulness, answer_relevancy, context_precision and context_recall.

Each run writes a versioned JSON file to eval/results/ containing the config,
git-independent run id, per-metric scores and per-question details.

Usage:
  python -m eval.evaluate --label baseline
  python -m eval.evaluate --label tuned --set dense_k=12 rerank_top_n=4 chunk_size=300
"""
import argparse
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings

RESULTS = Path(__file__).parent / "results"
DATASET = Path(__file__).parent / "dataset.json"
TUNABLE = ["chunk_size", "chunk_overlap", "dense_k", "bm25_k", "rrf_k", "dense_weight",
           "bm25_weight", "rerank_top_n", "min_rerank_score", "reranker"]


def apply_overrides(pairs: list[str]) -> None:
    for p in pairs:
        k, v = p.split("=", 1)
        if k not in TUNABLE:
            raise SystemExit(f"unknown parameter {k!r}; choose from {TUNABLE}")
        os.environ[k.upper()] = v
    get_settings.cache_clear()


def build_pipeline_retriever():
    from app.nodes.resources import set_retriever
    from app.tools.ingest import load_chunks
    from app.tools.retriever import HybridRetriever
    from app.tools.vector_store import ChromaStore

    chunks = load_chunks()
    store = ChromaStore(name=f"eval_{uuid.uuid4().hex[:8]}", ephemeral=True)
    store.upsert(chunks)
    set_retriever(HybridRetriever(store, chunks))
    return len(chunks)


def norm(t: str) -> str:
    return " ".join(t.lower().split())


def retrieval_metrics(rows: list[dict]) -> dict:
    prec, rec = [], []
    for r in rows:
        ctx = [norm(c) for c in r["contexts"]]
        hits = [r["evidence"] in c for c in ctx]
        prec.append(sum(hits) / len(ctx) if ctx else 0.0)
        rec.append(1.0 if any(hits) else 0.0)
    n = len(rows)
    return {"retrieval_context_precision": round(sum(prec) / n, 4),
            "retrieval_context_recall": round(sum(rec) / n, 4)}


def ragas_metrics(rows: list[dict]) -> dict:
    from langchain_openai import OpenAIEmbeddings
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    from app.tools.llm import get_chat_llm

    s = get_settings()
    ds = EvaluationDataset(samples=[
        SingleTurnSample(user_input=r["question"], response=r["answer"],
                         retrieved_contexts=r["contexts"] or [""], reference=r["reference"])
        for r in rows])
    res = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                   llm=LangchainLLMWrapper(get_chat_llm()),
                   embeddings=LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=s.embedding_model,
                                                                          api_key=s.openai_api_key)))
    df = res.to_pandas()
    return {f"ragas_{m}": round(float(df[m].mean()), 4)
            for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}


def main() -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V")
    ap.add_argument("--ragas", action="store_true", help="force RAGAS (needs OPENAI_API_KEY)")
    ap.add_argument("--no-ragas", action="store_true")
    ap.add_argument("--dataset", default=str(DATASET))
    a = ap.parse_args()

    apply_overrides(a.set)
    s = get_settings()
    use_ragas = (a.ragas or not s.offline) and not a.no_ragas
    if use_ragas and s.offline:
        raise SystemExit("RAGAS needs OPENAI_API_KEY")

    n_chunks = build_pipeline_retriever()
    from app.graph_builder import run

    data = json.loads(Path(a.dataset).read_text())
    rows = []
    for item in data:
        out = run(item["question"])
        rows.append({**item, "answer": out.get("answer", ""),
                     "contexts": [c["text"] for c in out.get("contexts", [])],
                     "context_ids": [c["id"] for c in out.get("contexts", [])],
                     "latency_ms": out["latency_ms"], "cost_usd": (out.get("usage") or {}).get("cost_usd", 0.0),
                     "fallback_reason": out.get("fallback_reason")})

    scores = retrieval_metrics([{**r, "evidence": norm(r["evidence"])} for r in rows])
    if use_ragas:
        scores.update(ragas_metrics(rows))
    lats = sorted(r["latency_ms"] for r in rows)
    scores["p95_latency_ms"] = lats[min(len(lats) - 1, round(0.95 * (len(lats) - 1)))]
    scores["total_cost_usd"] = round(sum(r["cost_usd"] for r in rows), 6)
    scores["fallback_rate"] = round(sum(bool(r["fallback_reason"]) for r in rows) / len(rows), 4)

    ts = datetime.now(timezone.utc)
    result = {
        "run_id": f"{ts.strftime('%Y%m%dT%H%M%SZ')}_{a.label}",
        "label": a.label, "timestamp": ts.isoformat(), "mode": "offline" if s.offline else "openai",
        "num_questions": len(rows), "num_chunks": n_chunks,
        "config": {k: getattr(s, k) for k in TUNABLE} | {"llm_model": s.llm_model},
        "scores": scores,
        "details": [{k: r[k] for k in ("question", "answer", "context_ids", "latency_ms", "fallback_reason")} for r in rows],
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{result['run_id']}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(scores, indent=2))
    print(f"saved {path}")
    return path


if __name__ == "__main__":
    main()
