"""LLM access with a JSON answer schema, retries and an offline mock.

Schema enforcement:
  1. If OUTLINES_MODEL is set, Outlines constrains decoding of a local HF model
     to the Answer schema at the token level.
  2. Otherwise OpenAI structured output (JSON schema) is used.
  3. Offline mode returns an extractive answer from the top context.
"""
import re

from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.tools.reranker import lexical_scores


class Answer(BaseModel):
    answer: str = Field(description="Answer grounded only in the provided context")
    citations: list[str] = Field(default_factory=list, description="IDs of chunks used")
    confidence: float = Field(ge=0.0, le=1.0, description="Self-assessed confidence")


SYSTEM = (
    "Answer the question using ONLY the context. If the context does not contain "
    "the answer, say you don't know. Cite the chunk ids you used."
)


def build_prompt(question: str, contexts: list[dict]) -> str:
    ctx = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in contexts)
    return f"{SYSTEM}\n\nContext:\n{ctx}\n\nQuestion: {question}"


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _mock(question: str, contexts: list[dict]) -> tuple[Answer, dict]:
    sents = [(s.strip(), c["id"]) for c in contexts for s in re.split(r"(?<=[.!?])\s+", c["text"]) if s.strip()]
    scores = lexical_scores(question, [s for s, _ in sents])
    best = max(range(len(sents)), key=lambda i: scores[i]) if sents else None
    prompt = build_prompt(question, contexts)
    if best is None:
        a = Answer(answer="I don't know.", citations=[], confidence=0.0)
    else:
        a = Answer(answer=sents[best][0], citations=[sents[best][1]], confidence=round(min(1.0, scores[best]), 2))
    return a, {"input_tokens": _est_tokens(prompt), "output_tokens": _est_tokens(a.answer)}


def _outlines(prompt: str) -> tuple[Answer, dict]:
    """Token-level JSON enforcement. Written against the Outlines 1.x API."""
    import outlines
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = get_settings().outlines_model
    model = outlines.from_transformers(AutoModelForCausalLM.from_pretrained(name), AutoTokenizer.from_pretrained(name))
    raw = model(prompt, Answer, max_new_tokens=300)
    a = Answer.model_validate_json(raw)
    return a, {"input_tokens": _est_tokens(prompt), "output_tokens": _est_tokens(raw)}


def _openai(prompt: str) -> tuple[Answer, dict]:
    from langchain_openai import ChatOpenAI

    s = get_settings()
    llm = ChatOpenAI(model=s.llm_model, api_key=s.openai_api_key, timeout=s.llm_timeout_s,
                     max_retries=0, temperature=0)
    res = llm.with_structured_output(Answer, include_raw=True).invoke(prompt)
    if res.get("parsing_error") or res["parsed"] is None:
        raise ValueError(f"unparseable LLM output: {res.get('parsing_error')}")
    u = getattr(res["raw"], "usage_metadata", None) or {}
    return res["parsed"], {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0)}


def generate(question: str, contexts: list[dict]) -> tuple[Answer, dict]:
    """Returns (Answer, {"input_tokens", "output_tokens"}). Raises on persistent failure."""
    s = get_settings()
    prompt = build_prompt(question, contexts)
    if s.outlines_model:
        return _outlines(prompt)
    if s.offline:
        return _mock(question, contexts)

    @retry(stop=stop_after_attempt(s.llm_max_retries + 1), wait=wait_exponential(min=0.5, max=4), reraise=True)
    def call():
        return _openai(prompt)

    return call()


def get_chat_llm():
    """Plain chat model for RAGAS judging (needs OPENAI_API_KEY)."""
    from langchain_openai import ChatOpenAI

    s = get_settings()
    return ChatOpenAI(model=s.llm_model, api_key=s.openai_api_key, temperature=0)
