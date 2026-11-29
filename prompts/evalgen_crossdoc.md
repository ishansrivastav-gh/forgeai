Write ONE test question for an assistant whose audience is: {{audience}}.
The question must need information from BOTH excerpts below to answer completely (for example a rule from one document applied to a number from the other). It must sound like a natural user question and must not mention "excerpt" or "document".

EXCERPT A ({{doc_a}}):
"""
{{text_a}}
"""

EXCERPT B ({{doc_b}}):
"""
{{text_b}}
"""

Give facts_a: 1 or 2 short phrases copied EXACTLY from excerpt A that the answer needs, and facts_b: 1 or 2 short phrases copied EXACTLY from excerpt B.

Return JSON: {"question": "...", "facts_a": ["..."], "facts_b": ["..."]}
