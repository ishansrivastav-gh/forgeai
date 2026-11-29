CONTEXT EXCERPTS (cite these by doc and chunk_id):
"""
{{context}}
"""

TOOL RESULTS:
{{tool_results}}

USER QUESTION: {{question}}

Answer by following your system rules. Use only the excerpts and tool results above.
- citations: list each excerpt you used as {"doc": "...", "chunk_id": "..."} copied exactly from the excerpt headers. Use an empty list when refusing.
- refused: true if you decline because the question is out of scope, on a refusal topic, or not answered by the excerpts; otherwise false.
- confidence: a number from 0 to 1.
Return JSON with keys: answer, citations, refused, confidence.
