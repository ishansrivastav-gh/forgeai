Write test questions for an assistant whose audience is: {{audience}}.

Below are {{n}} excerpts from the assistant's documents. For EACH excerpt write exactly one question that:
- a real user from the audience would plausibly ask,
- can be answered fully from that excerpt alone,
- has a specific answer (a number, limit, deadline, name or rule), not "summarise this".
Do not mention "the excerpt" or "the document" in the question.

For each question give 1 to 3 key_facts: short phrases (2 to 8 words) copied EXACTLY, character for character, from the excerpt, that a correct answer must contain. Prefer numbers with their units (for example "10 days", "Rs 4,500", "USD 1,240.00").

EXCERPTS:
{{excerpts}}

Return JSON: {"cases": [{"excerpt": "E1", "question": "...", "key_facts": ["...", "..."]}, ...]}
