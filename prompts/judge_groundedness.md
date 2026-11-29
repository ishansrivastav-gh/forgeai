SOURCE MATERIAL (document excerpts and tool results):
"""
{{context}}
"""

ANSWER TO CHECK:
"""
{{answer}}
"""

Split the answer into its factual claims (at most 6; ignore greetings, offers of further help and statements like "according to the policy"). For each claim decide:
- supported: true if the source material states it, or it follows by simple arithmetic from numbers in the source material,
- supported: false if it is not in the source material, contradicts it, or adds details the source does not contain.

Return JSON: {"claims": [{"claim": "...", "supported": true}, ...]}
If the answer contains no factual claims, return {"claims": []}.
