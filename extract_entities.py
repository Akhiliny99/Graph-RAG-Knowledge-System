"""
Uses the LLM to extract (entity, relationship, entity) triples from text
chunks, which get loaded into Neo4j by build_graph.py.
"""
import json
import re
from langchain_groq import ChatGroq
from config import GROQ_API_KEY, GROQ_MODEL

llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)

EXTRACTION_PROMPT = """Extract entities and relationships from the text below.

Return ONLY valid JSON in this exact shape, no other text:
{{
  "entities": [{{"name": "...", "type": "..."}}],
  "relationships": [{{"source": "...", "relation": "...", "target": "..."}}]
}}

Rules:
- Entity types should be short (e.g. Person, Organization, Technology, Concept, Location).
- Relations should be short verb phrases in UPPER_SNAKE_CASE (e.g. USES, DEVELOPED_BY, PART_OF, RELATED_TO).
- source/target in relationships must exactly match a "name" in entities.
- Only extract what's explicitly stated in the text. If nothing is extractable, return empty lists.

Text:
{text}
"""


def _extract_json(raw: str) -> dict:
    """LLMs sometimes wrap JSON in markdown fences -- strip them defensively."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"entities": [], "relationships": []}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"entities": [], "relationships": []}


def extract_triples(text: str) -> dict:
    """Returns {"entities": [...], "relationships": [...]} for one chunk of text."""
    prompt = EXTRACTION_PROMPT.format(text=text)
    response = llm.invoke(prompt)
    return _extract_json(response.content)


if __name__ == "__main__":
    sample = (
        "LangGraph is developed by LangChain and is used to build multi-agent "
        "systems. It integrates with Neo4j for graph-based reasoning."
    )
    print(json.dumps(extract_triples(sample), indent=2))
