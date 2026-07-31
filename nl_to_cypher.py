"""
Translates a natural-language question into a read-only Cypher query using
the LLM, runs it against Neo4j, and returns the raw results. This is the
"reasoning layer" that lets the agent query the graph directly instead of
only doing entity expansion.

Safety: only SELECT-style (MATCH/RETURN) queries are allowed -- any query
containing a write clause is rejected before it touches the database.
"""
import re
from langchain_groq import ChatGroq
from neo4j import GraphDatabase

from config import GROQ_API_KEY, GROQ_MODEL, NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)

WRITE_CLAUSES = re.compile(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP|DETACH)\b", re.IGNORECASE)

CYPHER_PROMPT = """You translate natural-language questions into Cypher queries for a
Neo4j graph with this schema:

  (:Entity {{name: string, type: string}})
  (:Chunk {{id: string, text: string, doc_id: string}})
  (:Chunk)-[:MENTIONS]->(:Entity)
  (:Entity)-[:<SOME_RELATION>]->(:Entity)   -- relation types vary, e.g. USES, DEVELOPED_BY, PART_OF

Return ONLY the Cypher query, nothing else -- no markdown fences, no explanation.
The query must be read-only (MATCH/RETURN/WHERE/ORDER BY/LIMIT only).

Examples of correct syntax:
- Direct relationships with their type:
  MATCH (a:Entity {{name: 'LangGraph'}})-[r]->(b:Entity)
  RETURN b.name AS related_entity, type(r) AS relation_type

- Variable-length paths (1 to 3 hops), listing relationship types along the path:
  MATCH path = (a:Entity {{name: 'LangGraph'}})-[*1..3]-(b:Entity)
  RETURN DISTINCT b.name AS related_entity, [rel IN relationships(path) | type(rel)] AS relation_types

Never write `[:*]` (invalid). Never put a path expression directly inside RETURN --
assign the path with `path = (...)` first, then reference it.

Question: {question}
"""

CORRECTION_PROMPT = """The Cypher query below failed against Neo4j. Fix it and return
ONLY the corrected query, no explanation, no markdown fences.

Original question: {question}

Failed query:
{query}

Error from Neo4j:
{error}
"""


def question_to_cypher(question: str) -> str:
    response = llm.invoke(CYPHER_PROMPT.format(question=question))
    query = response.content.strip()
    # strip accidental markdown fences
    query = re.sub(r"^```(?:cypher)?|```$", "", query, flags=re.MULTILINE).strip()
    return query


def run_safe_cypher(query: str) -> list[dict]:
    if WRITE_CLAUSES.search(query):
        raise ValueError(f"Refusing to run a query with write clauses: {query}")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session() as session:
            result = session.run(query)
            return [dict(r) for r in result]
    finally:
        driver.close()


def correct_cypher(question: str, query: str, error: str) -> str:
    response = llm.invoke(CORRECTION_PROMPT.format(question=question, query=query, error=error))
    fixed = response.content.strip()
    fixed = re.sub(r"^```(?:cypher)?|```$", "", fixed, flags=re.MULTILINE).strip()
    return fixed


def ask_graph(question: str, max_retries: int = 1) -> dict:
    query = question_to_cypher(question)
    attempts = [query]

    for attempt in range(max_retries + 1):
        try:
            results = run_safe_cypher(query)
            return {
                "question": question, "cypher": query, "results": results,
                "error": None, "attempts": attempts,
            }
        except Exception as e:
            error_msg = str(e)
            if attempt < max_retries:
                query = correct_cypher(question, query, error_msg)
                attempts.append(query)
            else:
                return {
                    "question": question, "cypher": query, "results": [],
                    "error": error_msg, "attempts": attempts,
                }


if __name__ == "__main__":
    out = ask_graph("What technologies is LangGraph related to?")
    print(out)
