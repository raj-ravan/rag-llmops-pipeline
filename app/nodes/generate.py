from app.observability import compute_cost, traced
from app.tools.llm import generate as _generate


@traced("generate")
def generate(state):
    try:
        ans, u = _generate(state["question"], state["contexts"])
    except Exception as e:  # timeout, rate limit, bad JSON after retries
        return {"fallback_reason": f"llm_error: {type(e).__name__}"}
    usage = {"input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"],
             "cost_usd": compute_cost(u["input_tokens"], u["output_tokens"])}
    return {"answer": ans.answer, "citations": ans.citations, "confidence": ans.confidence, "usage": usage}
