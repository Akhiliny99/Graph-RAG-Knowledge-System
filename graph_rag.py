"""
The core GraphRAG pipeline: combine vector similarity search with graph
traversal, then hand the merged context to the LLM to answer.

    question
       |
       v
  vector search (top-k chunks)
       |
       v
  graph expansion (entities in those chunks -> N-hop related entities
                    -> other chunks mentioning them)
       |
       v
  merged context (vector chunks + graph-discovered chunks) -> LLM answer

This answers multi-hop questions a pure vector-only RAG system would miss,
because the second-hop chunks may be semantically unrelated to the query
text even though they're conceptually connected via the graph.
"""
from langchain_groq import ChatGroq
from config import GROQ_API_KEY, GROQ_MODEL

from retrieval.vector_retriever import VectorRetriever
from retrieval.graph_retriever import GraphRetriever

llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)

ANSWER_PROMPT = """Answer the question using ONLY the context below. If the context
doesn't contain the answer, say so explicitly rather than guessing.

Question: {question}

--- Context from direct semantic search ---
{vector_context}

--- Context discovered via graph traversal (related entities & their chunks) ---
{graph_context}
"""


class GraphRAG:
    def __init__(self):
        self.vector_retriever = VectorRetriever()
        self.graph_retriever = GraphRetriever()

    def close(self):
        self.graph_retriever.close()

    def query(self, question: str, top_k: int = 4) -> dict:
        vector_hits = self.vector_retriever.search(question, top_k=top_k)
        expansion = self.graph_retriever.graph_expand_from_chunks(vector_hits)

        vector_context = "\n\n".join(f"- {h['text']}" for h in vector_hits)

        graph_lines = []
        for e in expansion["related_entities"]:
            graph_lines.append(
                f"- {e['name']} ({e['type']}), {e['hop_count']} hop(s) away "
                f"via {' -> '.join(e['rel_types'])}"
            )
        for c in expansion["extra_chunks"]:
            graph_lines.append(f"- Related chunk: {c['text']}")
        graph_context = "\n".join(graph_lines) or "(no additional graph context found)"

        prompt = ANSWER_PROMPT.format(
            question=question,
            vector_context=vector_context or "(no vector hits)",
            graph_context=graph_context,
        )
        answer = llm.invoke(prompt).content

        return {
            "question": question,
            "answer": answer,
            "vector_hits": vector_hits,
            "graph_expansion": expansion,
        }


if __name__ == "__main__":
    rag = GraphRAG()
    try:
        result = rag.query("How does LangGraph relate to Neo4j?")
        print(result["answer"])
    finally:
        rag.close()
