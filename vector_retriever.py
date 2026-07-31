"""
Pure vector similarity retrieval over the FAISS index built by
ingestion/chunk_and_embed.py. This alone is what a "vector-only RAG" system
would use -- graph_retriever.py is what GraphRAG adds on top.
"""
import json
import faiss
import numpy as np

from config import FAISS_INDEX_PATH
from ingestion.chunk_and_embed import get_embedding_model


class VectorRetriever:
    def __init__(self, index_path: str = FAISS_INDEX_PATH):
        self.index = faiss.read_index(f"{index_path}.index")
        with open(f"{index_path}.meta.json") as f:
            self.metadata = json.load(f)
        self.model = get_embedding_model()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vec = self.model.encode([query], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(query_vec)
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = dict(self.metadata[idx])
            meta["score"] = float(score)
            results.append(meta)
        return results


if __name__ == "__main__":
    retriever = VectorRetriever()
    for r in retriever.search("What is LangGraph used for?", top_k=3):
        print(f"[{r['score']:.3f}] {r['text'][:150]}")
