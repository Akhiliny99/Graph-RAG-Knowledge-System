"""
Chunking + embedding: splits raw text documents into overlapping chunks,
embeds them with Sentence Transformers, and builds a FAISS index -- the same
pattern used in the RAG Chatbot project, extracted into a reusable module.
"""
import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, FAISS_INDEX_PATH

_model = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Simple sliding-window chunker on whitespace-split words."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def build_faiss_index(documents: list[dict]) -> None:
    """
    documents: list of {"id": str, "source": str, "text": str}
    Chunks each document, embeds all chunks, and persists a FAISS index plus
    a sidecar JSON mapping index positions back to chunk metadata.
    """
    model = get_embedding_model()

    all_chunks = []
    metadata = []
    for doc in documents:
        for i, chunk in enumerate(chunk_text(doc["text"])):
            all_chunks.append(chunk)
            metadata.append({
                "doc_id": doc["id"],
                "source": doc.get("source", doc["id"]),
                "chunk_index": i,
                "text": chunk,
            })

    if not all_chunks:
        raise ValueError("No chunks produced -- check your input documents.")

    embeddings = model.encode(all_chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity via normalized inner product
    index.add(embeddings)

    os.makedirs(os.path.dirname(FAISS_INDEX_PATH) or ".", exist_ok=True)
    faiss.write_index(index, f"{FAISS_INDEX_PATH}.index")
    with open(f"{FAISS_INDEX_PATH}.meta.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Indexed {len(all_chunks)} chunks from {len(documents)} documents.")


if __name__ == "__main__":
    # quick manual test with a toy document
    build_faiss_index([{
        "id": "doc1",
        "source": "test",
        "text": "LangGraph is a library for building stateful multi-agent applications. "
                 "It represents workflows as graphs of nodes and edges, supporting loops "
                 "and conditional branching, unlike simple linear chains.",
    }])
