from __future__ import annotations
import streamlit as st
from utils import (
bootstrap_dirs,
save_upload,
extract_text_from_pdf,
chunk_text,
build_vectorstore,
persist_vectorstore,
load_vectorstore,
retrieve,
answer_question,
DEFAULT_TOP_K,
)


st.set_page_config(page_title="StudyMate", page_icon="📚", layout="wide")


st.title("📚 StudyMate — PDF Q&A (Granite 3B + Streamlit)")
st.caption("Upload PDFs, build an index, and ask grounded questions. Uses IBM Granite 3B via Hugging Face token.")


bootstrap_dirs()


with st.sidebar:
st.header("Ingestion")
uploads = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
build = st.button("Build / Rebuild Index", use_container_width=True)
st.markdown(
"""
**How to use**
1) Upload PDFs
2) Click **Build / Rebuild Index**
3) Ask questions below
"""
)


@st.cache_resource(show_spinner=False)
def _load_vs_cached():
return load_vectorstore()


vs = _load_vs_cached()


if build:
if not uploads:
st.warning("Please upload at least one PDF.")
else:
pages = []
with st.spinner("Extracting text and chunking…"):
for f in uploads:
path = save_upload(f, f.name)
text = extract_text_from_pdf(path)
chunks = chunk_text(text)
pages.append((f.name, chunks))
with st.spinner("Embedding & building FAISS index…"):
vs = build_vectorstore(pages)
persist_vectorstore(vs)
st.success("Index built! You can start asking questions.")
_load_vs_cached.clear()
vs = _load_vs_cached()


st.subheader("Ask a question")
col1, col2 = st.columns([2, 1])
with col1:
question = st.text_input(
"Your question",
placeholder="e.g., Summarize the algorithm in Section 3 and cite sources.",
)
with col2:
top_k = st.slider("# of chunks", min_value=3, max_value=10, value=DEFAULT_TOP_K, step=1)


ask = st.button("Ask", disabled=vs is None, use_container_width=True)


if vs is None:
st.code(prompt)