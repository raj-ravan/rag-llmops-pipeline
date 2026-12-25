# rag-llmops-pipeline

FastAPI (or Streamlit) → LangGraph `StateGraph` → hybrid retrieval (dense + BM25, RRF) → rerank → structured answer, with per-node tracing, token/cost tracking, P95 latency, fallbacks, and a versioned RAGAS evaluation harness.

```
route ─┬─ chitchat ───────────────────────────► END
       └─ retrieve ─ rerank ─┬─ generate ─┬────► END
                             │            └─ fallback ─► END   (LLM timeout / bad JSON)
                             └─ fallback ───────────► END      (empty retrieval / DB error)
```

## Layout

| Path | Purpose |
|---|---|
| `app/graph_builder.py` | Builds the StateGraph and conditional routing; `run()` records request metrics |
| `app/state.py` | `GraphState` TypedDict (trace uses an additive reducer) |
| `app/nodes/` | `route`, `retrieve`, `rerank`, `generate`, `fallback`, `chitchat` |
| `app/tools/` | embeddings, Chroma/Pinecone adapters, hybrid retriever, reranker, LLM + Outlines, ingest |
| `app/observability.py` | `@traced` per-node latency/tokens/errors, cost, P50/P95, optional LangSmith |
| `app/main.py` | `POST /ask`, `GET /metrics`, `GET /health` |
| `eval/` | `evaluate.py`, `compare.py`, `dataset.json`, `results/` (versioned JSON) |

## Run

```bash
pip install -r requirements.txt        # Python 3.11 or 3.12 recommended
cp .env.example .env                   # add OPENAI_API_KEY for real LLM/embeddings
uvicorn app.main:app --reload          # API on :8000
streamlit run ui/streamlit_app.py      # optional UI
docker compose up --build              # API :8000 + UI :8501
pytest                                 # runs fully offline
```

Without `OPENAI_API_KEY` the app runs offline: hashed bag-of-words embeddings and an extractive mock LLM. This is for tests and demos. Answer quality comes from real models.

## Observability

Every node returns a trace entry (`node`, `latency_ms`, tokens, `cost_usd`, `error`) in the `/ask` response. `GET /metrics` reports request count, fallbacks, cumulative tokens and USD, and per-node P50/P95. Set `LANGSMITH_API_KEY` to also send a run per node to LangSmith. Set the token prices in `.env`-backed settings (`PRICE_IN_PER_M`, `PRICE_OUT_PER_M`).

Fallbacks: empty retrieval, vector DB errors, LLM timeouts/retries exhausted, and unparseable JSON all end in the `fallback` node with a `fallback_reason`.

## Evaluation and tuning

```bash
python -m eval.evaluate --label baseline
python -m eval.evaluate --label tuned --set dense_k=12 rerank_top_n=4 chunk_size=300
python -m eval.compare                 # oldest vs newest, with deltas and config diff
```

Each run writes `eval/results/<timestamp>_<label>.json` with config, scores and per-question details. Retrieval precision/recall (evidence-phrase match) always run. With `OPENAI_API_KEY`, RAGAS faithfulness, answer relevancy, context precision and context recall run as well.

## Optional pieces

- **Pinecone**: `pip install pinecone`, set `VECTOR_STORE=pinecone` and `PINECONE_API_KEY`. BM25 still runs locally over the ingested chunks.
- **Cross-encoder rerank**: `pip install sentence-transformers`, set `RERANKER=cross_encoder`.
- **Outlines**: `pip install outlines transformers torch`, set `OUTLINES_MODEL=<hf model>`. Decoding is then constrained to the `Answer` JSON schema.
