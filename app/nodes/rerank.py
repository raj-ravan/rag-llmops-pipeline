from app.observability import traced
from app.tools.reranker import rerank as _rerank


@traced("rerank")
def rerank(state):
    contexts = _rerank(state["question"], state.get("candidates", []))
    update = {"contexts": contexts}
    if not contexts and not state.get("fallback_reason"):
        update["fallback_reason"] = "empty_retrieval"
    return update
