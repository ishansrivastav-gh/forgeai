You are checking whether a set of document excerpts can support an assistant answering questions on one topic. Be strict: users will rely on the answers.

TOPIC: {{topic}}

EXCERPTS (each starts with its doc name and chunk_id):
"""
{{context}}
"""

Decide one verdict:
- SUPPORTED: the excerpts directly state the rules, numbers or facts needed to answer typical questions on this topic.
- PARTIAL: the excerpts directly answer some aspects of the topic but clearly miss others.
- UNSUPPORTED: the excerpts do not address the topic itself. A passing mention of a related word is NOT support. For example, "claims are paid with the monthly salary" does not support the topic "how income tax is deducted from salary".

If the verdict is SUPPORTED or PARTIAL, copy ONE short sentence word-for-word from the excerpts as evidence_quote (no paraphrasing, no "..."), and give the doc and chunk_id it came from.
If the verdict is UNSUPPORTED, leave evidence_quote, source_doc and chunk_id empty.
In reason, say in one sentence what is covered or missing.

Return JSON with keys: verdict, evidence_quote, source_doc, chunk_id, reason.
