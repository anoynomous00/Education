from __future__ import annotations
import os
import json
from typing import List, Tuple, Optional

from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------- Config ----------
load_dotenv()

try:
    import streamlit as st
    _secrets = st.secrets
except Exception:
    _secrets = {}


def _get(name: str, default: Optional[str] = None) -> Optional[str]:
    if name in _secrets:
        return str(_secrets[name])
    return os.getenv(name, default)

HF_TOKEN = _get("HUGGINGFACEHUB_API_TOKEN", "")
GRANITE_MODEL_ID = _get("GRANITE_MODEL_ID", "ibm-granite/granite-3b-instruct")

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCS_DIR = DATA_DIR  # keep PDFs here too (simple)
INDEX_DIR = os.path.join(DATA_DIR, "index")

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 5

MAX_NEW_TOKENS = 512
TEMPERATURE = 0.2
TOP_P = 0.95
REPETITION_PENALTY = 1.05

# ---------- Filesystem ----------

def bootstrap_dirs():
    for d in (DATA_DIR, INDEX_DIR):
        os.makedirs(d, exist_ok=True)


def save_upload(file, save_as: str) -> str:
    bootstrap_dirs()
    dest = os.path.join(DOCS_DIR, save_as)
    with open(dest, "wb") as f:
        f.write(file.getbuffer())
    return dest

# ---------- PDF -> text ----------

def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
    return answer, prompt