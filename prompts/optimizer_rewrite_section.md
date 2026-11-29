You are improving ONE section of an assistant's system prompt. The assistant runs on a small model, so rules must be short, explicit and unambiguous.

SECTION TO REWRITE: {{section}}

CURRENT TEXT OF THIS SECTION:
"""
{{current}}
"""

THE OTHER SECTIONS (for context only, do not rewrite them):
"""
{{others}}
"""

WHAT WENT WRONG: {{direction}}

FAILING TEST CASES:
{{examples}}

Rewrite only this section so that cases like these pass, without breaking what already works:
- keep every refusal topic, uncovered topic and grounding rule that is still correct,
- fix the specific behaviour shown in the failing cases with a general rule (never mention the test questions themselves),
- stay under 250 words, plain text, bullet lines starting with "- " are fine,
- do not describe JSON or output fields; the output format is enforced separately.

Return JSON: {"text": "<the new section text>"}
