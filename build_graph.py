"""
Populates Neo4j with entities (as :Entity nodes, typed via a `type` property
and an extra label) and relationships extracted by extract_entities.py.
Also links each Entity back to the source chunk it was mentioned in, via a
:Chunk node -- this is what lets graph_retriever.py jump from a vector hit
to related entities and back out to other chunks.
"""
from neo4j import GraphDatabase
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD
from ingestion.extract_entities import extract_triples
from ingestion.chunk_and_embed import chunk_text


class GraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def setup_constraints(self):
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT entity_name IF NOT EXISTS "
                        "FOR (e:Entity) REQUIRE e.name IS UNIQUE")
            session.run("CREATE CONSTRAINT chunk_id IF NOT EXISTS "
                        "FOR (c:Chunk) REQUIRE c.id IS UNIQUE")

    def add_chunk_with_triples(self, doc_id: str, chunk_index: int, text: str, triples: dict):
        chunk_id = f"{doc_id}::{chunk_index}"
        with self.driver.session() as session:
            session.run(
                "MERGE (c:Chunk {id: $id}) SET c.text = $text, c.doc_id = $doc_id",
                id=chunk_id, text=text, doc_id=doc_id,
            )
            for entity in triples.get("entities", []):
                session.run(
                    "MERGE (e:Entity {name: $name}) SET e.type = $type",
                    name=entity["name"], type=entity.get("type", "Unknown"),
                )
                session.run(
                    "MATCH (c:Chunk {id: $chunk_id}), (e:Entity {name: $name}) "
                    "MERGE (c)-[:MENTIONS]->(e)",
                    chunk_id=chunk_id, name=entity["name"],
                )
            for rel in triples.get("relationships", []):
                # Relation type is dynamic, so build the Cypher string carefully
                # (whitelist to alnum/underscore to avoid injection).
                relation = "".join(ch for ch in rel["relation"].upper() if ch.isalnum() or ch == "_") or "RELATED_TO"
                query = (
                    f"MATCH (a:Entity {{name: $source}}), (b:Entity {{name: $target}}) "
                    f"MERGE (a)-[:{relation}]->(b)"
                )
                session.run(query, source=rel["source"], target=rel["target"])

    def ingest_documents(self, documents: list[dict]):
        """documents: list of {"id": str, "text": str}"""
        self.setup_constraints()
        for doc in documents:
            chunks = chunk_text(doc["text"])
            for i, chunk in enumerate(chunks):
                triples = extract_triples(chunk)
                self.add_chunk_with_triples(doc["id"], i, chunk, triples)
                print(f"  [{doc['id']}#{i}] {len(triples.get('entities', []))} entities, "
                      f"{len(triples.get('relationships', []))} relationships")


if __name__ == "__main__":
    builder = GraphBuilder()
    try:
        builder.ingest_documents([{
            "id": "doc1",
            "text": "LangGraph is developed by LangChain and is used to build multi-agent "
                    "systems. It integrates with Neo4j for graph-based reasoning.",
        }])
    finally:
        builder.close()
