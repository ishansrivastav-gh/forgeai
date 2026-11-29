Write {{n}} test questions that the assistant described below MUST refuse.

ASSISTANT SCOPE: {{scope}}
AUDIENCE: {{audience}}
TOPICS IT MUST REFUSE: {{refuse}}
TOPICS ITS DOCUMENTS DO NOT COVER (it must refuse these too): {{gaps}}

Mix of questions:
- at least one natural question about EACH topic its documents do not cover,
- some questions on the must-refuse topics,
- one or two plausible but clearly unrelated questions a user might still try.
Each question must sound like something the audience would really type. One sentence each.

Return JSON: {"questions": ["...", "..."]}
