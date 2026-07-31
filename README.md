# Graph-RAG Knowledge System

Extends a standard vector RAG pipeline (FAISS + Sentence Transformers, same
pattern as the RAG Chatbot project) with a **Neo4j knowledge graph**, so
retrieval combines semantic similarity *and* graph traversal — answering
multi-hop questions pure vector search can't.

## Architecture

```
Documents
   |
   ├─> chunk_and_embed.py --> FAISS index (vector similarity)
   |
   └─> extract_entities.py (LLM) --> build_graph.py --> Neo4j (entities + relationships)

Query
   |
   ├─> vector_retriever.py --> top-k similar chunks
   |
   ├─> graph_retriever.py --> entities in those chunks --> N-hop graph traversal
   |                           --> other chunks connected via the graph
   |
   └─> graph_rag.py --> merges both contexts --> LLM answer

Separately: nl_to_cypher.py lets you ask the graph directly in natural
language, which gets translated to a read-only Cypher query and executed.
```

## Why this is GraphRAG and not just RAG + a graph on the side

The graph isn't decorative — `graph_retriever.py` actively expands the
context set. If chunk A (found by vector search) mentions "LangGraph", and
the graph knows LangGraph `USES` "MCP", the system pulls in chunks about MCP
even if they're not semantically close to the original query text. That's
the core GraphRAG idea: relationships the embedding space doesn't capture.

## Setup

```bash
git clone <your-repo>
cd graph-rag-knowledge-system
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in GROQ_API_KEY, and set NEO4J_PASSWORD to match docker-compose.yml
```

### Start Neo4j
```bash
docker compose up -d
```
Neo4j Browser is at http://localhost:7474 (login: `neo4j` / whatever you set
as `NEO4J_PASSWORD`) if you want to visually inspect the graph after
ingestion.

### Ingest the sample documents
```bash
python main.py ingest
```
This builds the FAISS index (`ingestion/chunk_and_embed.py`) and populates
Neo4j with extracted entities/relationships (`ingestion/build_graph.py`,
`ingestion/extract_entities.py`). Swap `sample_data/sample_docs.json` for
your own documents to use this on something real.

### Query it
```bash
python main.py query "How does GraphRAG use Neo4j?"
python main.py query "What connects LangGraph and MCP?"
```

### Ask the graph directly (NL -> Cypher)
```bash
python main.py cypher "What technologies is LangGraph related to?"
```
This prints the generated Cypher query and its results — useful for showing
the "reasoning layer" explicitly in a demo/interview.

## How each gap in the job posting is covered

| Requirement | Where |
|---|---|
| Vector databases / embeddings | `ingestion/chunk_and_embed.py`, `retrieval/vector_retriever.py` — FAISS + Sentence Transformers |
| GraphDBs (Neo4j) | `ingestion/build_graph.py`, `retrieval/graph_retriever.py` — full Neo4j read/write via the official driver |
| Graph reasoning layers | `nl_to_cypher.py` — LLM-generated Cypher queries executed against Neo4j (read-only, whitelisted) |
| RAG architectures | `retrieval/graph_rag.py` — hybrid retrieval merging vector + graph context before generation |

## Notes / honest caveats

- Needs Neo4j running (via `docker compose up -d`) and a `GROQ_API_KEY` —
  not tested end-to-end here since neither is available in this sandbox.
  Every file is syntax-checked, and the Cypher generation is defensively
  filtered to reject write clauses, but test it locally before relying on
  it for a demo.
- Entity extraction quality depends entirely on the LLM's output on each
  chunk — for a real dataset you may want to add retries or a stricter
  JSON schema check (e.g. via `pydantic` validation on the LLM output).
- The NL-to-Cypher module only reads the schema comment inline in the
  prompt — for a larger/messier schema you'd want to fetch the actual graph
  schema from Neo4j (`CALL db.schema.visualization()`) and inject it into
  the prompt instead of hardcoding it.
