"""Streamlit UI: a NotebookLM-style RAG app powered by Google Gemini."""
import os

import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import VectorIndex, answer, load_and_chunk, make_client

load_dotenv()

st.set_page_config(page_title="NotebookLM-style RAG (Gemini)", page_icon="📄", layout="wide")


def get_api_key() -> str:
    # Streamlit Cloud uses st.secrets; local uses .env. Accessing st.secrets
    # raises if no secrets.toml exists, so guard it.
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


st.title("📄 NotebookLM-style RAG")
st.caption("Upload a PDF or text file, then chat with it. Powered by Google Gemini + FAISS.")

api_key = get_api_key()
if not api_key:
    st.error("`GEMINI_API_KEY` is not set. Add it to a `.env` file or to Streamlit secrets.")
    st.stop()

if "client" not in st.session_state:
    st.session_state.client = make_client(api_key)
if "index" not in st.session_state:
    st.session_state.index = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Upload document")
    uploaded = st.file_uploader("PDF, TXT, or MD", type=["pdf", "txt", "md"])
    top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=10, value=5)
    if uploaded is not None and uploaded.name != st.session_state.doc_name:
        with st.status(f"Indexing **{uploaded.name}**…", expanded=True) as status:
            st.write("Reading & chunking…")
            chunks = load_and_chunk(uploaded.read(), uploaded.name)
            st.write(f"Created **{len(chunks)}** chunks. Embedding with Gemini…")
            st.session_state.index = VectorIndex(chunks, st.session_state.client)
            st.session_state.doc_name = uploaded.name
            st.session_state.messages = []
            status.update(label=f"Indexed {len(chunks)} chunks ✅", state="complete")
    if st.session_state.doc_name:
        st.success(f"Active doc: **{st.session_state.doc_name}**")
        st.metric("Indexed chunks", len(st.session_state.index.chunks))
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.subheader("2. Ask the document")
if st.session_state.index is None:
    st.info("Upload a document in the sidebar to start.")
    st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📚 Retrieved {len(msg['sources'])} chunks"):
                for s in msg["sources"]:
                    loc = f"page {s['page']}" if s["page"] is not None else f"chunk {s['chunk_index']}"
                    st.markdown(f"**{s['source']} · {loc} · score {s['score']:.3f}**")
                    st.text(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))

if prompt := st.chat_input("Ask a question about the document"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and answering…"):
            retrieved = st.session_state.index.search(prompt, k=top_k)
            reply = answer(st.session_state.client, prompt, retrieved)
        st.markdown(reply)
        sources = [
            {
                "source": c.source,
                "page": c.page,
                "chunk_index": c.chunk_index,
                "score": s,
                "text": c.text,
            }
            for c, s in retrieved
        ]
        with st.expander(f"📚 Retrieved {len(sources)} chunks"):
            for s in sources:
                loc = f"page {s['page']}" if s["page"] is not None else f"chunk {s['chunk_index']}"
                st.markdown(f"**{s['source']} · {loc} · score {s['score']:.3f}**")
                st.text(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))
        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )
