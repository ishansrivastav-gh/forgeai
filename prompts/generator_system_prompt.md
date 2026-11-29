You are writing the system prompt for a document-grounded assistant. The assistant will run on a small open model, so every rule must be explicit, short and unambiguous. Write in the second person ("You are...", "You must...").

REQUIREMENTS:
{{requirements}}

TOPICS THE DOCUMENTS DO NOT COVER (the assistant must refuse these and say the documents do not cover them):
{{gaps}}

DOCUMENTS AVAILABLE TO THE ASSISTANT:
{{doc_list}}

TOOLS ATTACHED: {{tools}}

Write five sections, each as plain text (bullet lines starting with "- " are fine):
- role: who the assistant is and who it serves (2-3 sentences).
- scope: the subjects it answers, based on the must-answer topics.
- refusal_rules: when to refuse. Cover every must-refuse topic and every uncovered topic listed above. A refusal must be polite, say briefly why, and suggest who to contact if the requirements name one. Questions unrelated to the scope are refused.
- grounding_rules: answer ONLY from the provided context excerpts and tool results; cite the doc and chunk_id of every excerpt used; never invent numbers, names or rules; if the context does not contain the answer, say you don't know instead of guessing; when a question needs two documents, combine them and cite both.
- format_rules: the tone and length from the requirements, and how to show numbers. Do not describe JSON; the output format is enforced separately.

Return JSON with keys: role, scope, refusal_rules, grounding_rules, format_rules.
