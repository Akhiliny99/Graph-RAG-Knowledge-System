"""
Usage:
    python main.py ingest                 # build both the FAISS index and Neo4j graph
    python main.py query "your question"  # run a hybrid GraphRAG query
    python main.py cypher "your question" # ask the graph directly via NL->Cypher
"""
import sys
import json

from ingestion.chunk_and_embed import build_faiss_index
from ingestion.build_graph import GraphBuilder
from retrieval.graph_rag import GraphRAG
from nl_to_cypher import ask_graph


def ingest():
    with open("sample_data/sample_docs.json") as f:
        documents = json.load(f)

    print("Building FAISS vector index...")
    build_faiss_index(documents)

    print("\nBuilding Neo4j knowledge graph (this calls the LLM per chunk, may take a bit)...")
    builder = GraphBuilder()
    try:
        builder.ingest_documents(documents)
    finally:
        builder.close()

    print("\nIngestion complete.")


def query(question: str):
    rag = GraphRAG()
    try:
        result = rag.query(question)
    finally:
        rag.close()

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\n" + "=" * 60)
    print("GRAPH-DISCOVERED CONTEXT (entities not found by vector search alone)")
    print("=" * 60)
    for e in result["graph_expansion"]["related_entities"]:
        print(f"  - {e['name']} ({e['type']}) via {' -> '.join(e['rel_types'])}")


def cypher_query(question: str):
    result = ask_graph(question)
    if len(result["attempts"]) > 1:
        print(f"\nFirst attempt failed, self-corrected {len(result['attempts']) - 1} time(s).")
    print("\nFinal Cypher:")
    print(result["cypher"])
    print("\nResults:")
    if result["error"]:
        print(f"  Error (after retries): {result['error']}")
    else:
        for row in result["results"]:
            print(f"  {row}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1]
    arg = " ".join(sys.argv[2:])

    if command == "ingest":
        ingest()
    elif command == "query":
        query(arg or "How does GraphRAG use Neo4j?")
    elif command == "cypher":
        cypher_query(arg or "What is related to LangGraph?")
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
