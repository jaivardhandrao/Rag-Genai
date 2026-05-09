"""
RAG pipeline: PDF/TXT ingestion -> chunking -> Gemini embeddings ->
FAISS vector store -> retrieval -> grounded generation with Gemini.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import List, Optional

import faiss
import numpy as np
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768  # reduced output dimensionality for speed/storage
GEN_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Chunking strategy: recursive character split with overlap. We split first on
# paragraph breaks, then sentences, then words, so each chunk is a coherent
# slice of prose rather than a hard byte cut. ~1000 chars keeps chunks small
# enough to embed precisely while still carrying enough context for the LLM.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    text: str
    source: str
    page: Optional[int]
    chunk_index: int


def _read_pdf(data: bytes, filename: str) -> List[Chunk]:
    reader = PdfReader(io.BytesIO(data))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Chunk] = []
    idx = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            chunks.append(Chunk(text=piece, source=filename, page=page_num, chunk_index=idx))
            idx += 1
    return chunks


def _read_txt(data: bytes, filename: str) -> List[Chunk]:
    text = data.decode("utf-8", errors="ignore")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [
        Chunk(text=piece, source=filename, page=None, chunk_index=i)
        for i, piece in enumerate(splitter.split_text(text))
    ]


def load_and_chunk(file_bytes: bytes, filename: str) -> List[Chunk]:
    name = filename.lower()
    if name.endswith(".pdf"):
        return _read_pdf(file_bytes, filename)
    if name.endswith(".txt") or name.endswith(".md"):
        return _read_txt(file_bytes, filename)
    raise ValueError(f"Unsupported file type: {filename}. Use .pdf, .txt, or .md")


def _embed(client: genai.Client, texts: List[str], task_type: str) -> np.ndarray:
    # Gemini embedding API caps batch size; chunk requests to stay safe.
    out: List[List[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBED_DIM,
                task_type=task_type,
            ),
        )
        out.extend(e.values for e in resp.embeddings)
    arr = np.asarray(out, dtype="float32")
    # Normalize for cosine similarity via inner-product index.
    faiss.normalize_L2(arr)
    return arr


class VectorIndex:
    """In-memory FAISS index of chunk embeddings keyed back to Chunk objects."""

    def __init__(self, chunks: List[Chunk], client: genai.Client):
        self.chunks = chunks
        self.client = client
        vectors = _embed(client, [c.text for c in chunks], task_type="RETRIEVAL_DOCUMENT")
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.index.add(vectors)

    def search(self, query: str, k: int = 5) -> List[tuple[Chunk, float]]:
        q = _embed(self.client, [query], task_type="RETRIEVAL_QUERY")
        scores, idxs = self.index.search(q, min(k, len(self.chunks)))
        return [
            (self.chunks[i], float(scores[0][rank]))
            for rank, i in enumerate(idxs[0])
            if i != -1
        ]


SYSTEM_INSTRUCTION = """You are a document QA assistant. Answer the user's question using ONLY the provided context chunks from their uploaded document.

Rules:
- Ground every claim in the supplied context. If the answer is not in the context, reply exactly: "I couldn't find that in the document."
- Do NOT use outside or general knowledge.
- When useful, cite the source as (page N) or (chunk N) drawn from the chunk metadata.
- Be concise and direct."""


def answer(client: genai.Client, query: str, retrieved: List[tuple[Chunk, float]]) -> str:
    if not retrieved:
        return "I couldn't find that in the document."
    context_parts = []
    for chunk, score in retrieved:
        loc = f"page {chunk.page}" if chunk.page is not None else f"chunk {chunk.chunk_index}"
        context_parts.append(
            f"[source: {chunk.source} | {loc} | score={score:.3f}]\n{chunk.text}"
        )
    context = "\n\n---\n\n".join(context_parts)
    prompt = f"Context from the user's document:\n\n{context}\n\nUser question: {query}"
    resp = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,
        ),
    )
    return resp.text or ""


def make_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)
