Decide which tool calls, if any, are needed to answer the user's question. Most questions need none: the document excerpts are usually enough.

TOOLS YOU MAY USE:
{{tools}}

DOCUMENT EXCERPTS ALREADY RETRIEVED:
"""
{{context}}
"""

QUESTION: {{question}}

Rules:
- Use a tool only if the answer needs data or a calculation the excerpts do not already give.
- calculator: pass a plain arithmetic expression with numbers only, e.g. "4 * 1240 * 0.95".
- csv_lookup: pass a short query such as a part number or part name, optionally a column.
- At most 3 calls. Use only the tools listed above.

Return JSON: {"calls": [{"tool": "...", "args": {...}}]} or {"calls": []}
