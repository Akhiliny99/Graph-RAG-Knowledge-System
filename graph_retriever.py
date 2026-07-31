"""
Graph traversal retrieval: given entities mentioned in the top vector hits,
walk N hops out in Neo4j to pull in related entities and the other chunks
that mention them. This is what answers multi-hop questions ("what is X
related to, and what does THAT connect to") that pure vector similarity
misses, since two chunks can be semantically dissimilar yet graph-adjacent.
"""
from neo4j import GraphDatabase
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, GRAPH_HOP_LIMIT


class GraphRetriever:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def entities_for_chunk(self, doc_id: str, chunk_index: int) -> list[str]:
        chunk_id = f"{doc_id}::{chunk_index}"
        with self.driver.session() as session:
            result = session.run(
                "MATCH (c:Chunk {id: $id})-[:MENTIONS]->(e:Entity) RETURN e.name AS name",
                id=chunk_id,
            )
            return [r["name"] for r in result]

    def expand_entities(self, entity_names: list[str], hops: int = GRAPH_HOP_LIMIT) -> list[dict]:
        """
        Given starting entity names, traverse up to `hops` relationships out
        and return the related entities plus the relationship path.
        """
        if not entity_names:
            return []
        with self.driver.session() as session:
            result = session.run(
                f"""
                MATCH path = (start:Entity)-[*1..{hops}]-(related:Entity)
                WHERE start.name IN $names AND start.name <> related.name
                RETURN DISTINCT related.name AS name, related.type AS type,
                       [r IN relationships(path) | type(r)] AS rel_types,
                       length(path) AS hop_count
                ORDER BY hop_count ASC
                LIMIT 25
                """,
                names=entity_names,
            )
            return [dict(r) for r in result]

    def chunks_mentioning(self, entity_names: list[str]) -> list[dict]:
        if not entity_names:
            return []
        with self.driver.session() as session:
            result = session.run(
                "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE e.name IN $names "
                "RETURN DISTINCT c.id AS chunk_id, c.text AS text",
                names=entity_names,
            )
            return [dict(r) for r in result]

    def graph_expand_from_chunks(self, chunk_hits: list[dict]) -> dict:
        """
        Full pipeline: chunk hits from the vector search -> their entities ->
        N-hop related entities -> other chunks that mention those related
        entities. Returns everything needed to enrich the answer context.
        """
        seed_entities = []
        for hit in chunk_hits:
            seed_entities.extend(self.entities_for_chunk(hit["doc_id"], hit["chunk_index"]))
        seed_entities = list(set(seed_entities))

        related_entities = self.expand_entities(seed_entities)
        related_names = [e["name"] for e in related_entities]
        extra_chunks = self.chunks_mentioning(related_names)

        return {
            "seed_entities": seed_entities,
            "related_entities": related_entities,
            "extra_chunks": extra_chunks,
        }


if __name__ == "__main__":
    gr = GraphRetriever()
    try:
        expansion = gr.graph_expand_from_chunks([{"doc_id": "doc1", "chunk_index": 0}])
        print(expansion)
    finally:
        gr.close()
