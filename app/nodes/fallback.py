from app.observability import traced

_MESSAGES = {
    "empty_retrieval": "I couldn't find relevant information in the knowledge base for that question.",
}
_DEFAULT = "The service is temporarily unable to answer that. Please try again shortly."


@traced("fallback")
def fallback(state):
    reason = state.get("fallback_reason") or "unknown"
    msg = _MESSAGES.get(reason, _DEFAULT)
    # If we had contexts but the LLM failed, surface the best passage instead of nothing.
    ctx = state.get("contexts") or []
    if ctx and reason.startswith("llm_error"):
        msg = f"The language model is unavailable. Most relevant passage:\n\n{ctx[0]['text']}"
    return {"answer": msg, "citations": [c["id"] for c in ctx[:1]], "confidence": 0.0,
            "fallback_reason": reason}
