Turn the brief, the folder summary and the clarifying Q&A into a requirements document for the assistant.

BRIEF:
"""
{{brief}}
"""

DOCUMENT FOLDER SUMMARY:
"""
{{folder_summary}}
"""

CLARIFYING QUESTIONS AND ANSWERS:
{{qa}}

Fill these fields:
- scope: one or two sentences on what the assistant is for and who it serves.
- audience: who will use it.
- tone: how answers should sound (for example "short, friendly, cites the policy").
- must_answer_topics: 4 to 10 short topic phrases (3 to 8 words each) naming subjects users ask about. Never list answer-style requirements such as citing the policy, tone, length or format here; those belong in tone. Include EVERY subject the brief explicitly asks the assistant to handle, even if you suspect the documents do not cover it; coverage is checked in a later step, so do not drop or soften anything the brief asks for.
- must_refuse_topics: 3 to 6 short topic phrases the assistant must decline because they are outside its purpose, for example unrelated subjects, personal legal or medical advice, or confidential data about other people. Never put a subject the brief asked for in this list.

Return JSON with exactly these keys: scope, audience, tone, must_answer_topics, must_refuse_topics.
