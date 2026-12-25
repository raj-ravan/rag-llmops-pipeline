import re

from app.observability import traced

_CHITCHAT = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|bye|good (morning|evening))\b[\s!.?]*$", re.I)


@traced("route")
def route(state):
    return {"route": "chitchat" if _CHITCHAT.match(state["question"]) else "rag"}


@traced("chitchat")
def chitchat(state):
    return {"answer": "Hello! Ask me a question about the indexed documents.",
            "citations": [], "confidence": 1.0, "contexts": []}
