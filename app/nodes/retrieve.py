from app.nodes.resources import get_retriever
from app.observability import traced


@traced("retrieve")
def retrieve(state):
    try:
        return {"candidates": get_retriever().retrieve(state["question"])}
    except Exception as e:  # vector DB down or timeout: degrade, don't crash
        return {"candidates": [], "fallback_reason": f"retrieval_error: {type(e).__name__}"}
