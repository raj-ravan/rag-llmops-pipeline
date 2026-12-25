import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.title("RAG assistant")
q = st.text_input("Ask a question")
if q:
    r = httpx.post(f"{API}/ask", json={"question": q}, timeout=60).json()
    st.write(r["answer"])
    if r.get("fallback_reason"):
        st.warning(f"Fallback: {r['fallback_reason']}")
    st.caption(f"Citations: {', '.join(r['citations']) or 'none'} | {r['latency_ms']} ms | confidence {r['confidence']}")
    with st.expander("Node trace"):
        st.dataframe(r["trace"])
with st.sidebar:
    st.subheader("Service metrics")
    st.json(httpx.get(f"{API}/metrics", timeout=10).json())
