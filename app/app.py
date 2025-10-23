import os
import streamlit as st
from dotenv import load_dotenv
from chain import build_retriever, build_qa_chain

load_dotenv()
st.set_page_config(page_title="RAG Research Paper Q&A", layout="wide")
st.title("RAG Research Paper Q&A")

INDEX_DIR = "data/faiss_index"

with st.sidebar:
    st.header("Settings")
    k = st.slider("Top-K documents", 3, 10, 5)
    if st.button("Check Index"):
        st.write("Index exists" if os.path.isdir(INDEX_DIR) else "No index found")
    st.caption("Use scripts/ingest_papers.py after placing PDFs in data/papers")

if "history" not in st.session_state:
    st.session_state.history = []

if os.path.isdir(INDEX_DIR):
    retriever = build_retriever(INDEX_DIR, k=k)
    qa = build_qa_chain(retriever)
else:
    st.warning("No FAISS index found. Add PDFs to data/papers and run scripts/ingest_papers.py")
    st.stop()

query = st.chat_input("Ask about your papers...")
if query:
    with st.spinner("Thinking..."):
        result = qa({"query": query})
        answer = result["result"]
        sources = result.get("source_documents", [])
        st.session_state.history.append((query, answer, sources))

for q, a, srcs in st.session_state.history[::-1]:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)
        if srcs:
            st.markdown("Sources:")
            for d in srcs[:5]:
                title = d.metadata.get("source","unknown.pdf")
                page = d.metadata.get("page", "n/a")
                st.write(f"- {title} (page {page})")
