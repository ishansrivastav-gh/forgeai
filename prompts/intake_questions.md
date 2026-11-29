A requester wants an assistant built. Read their brief and the summary of their document folder, then decide what you still need to ask them.

BRIEF:
"""
{{brief}}
"""

DOCUMENT FOLDER SUMMARY:
"""
{{folder_summary}}
"""

Write between 3 and 5 clarifying questions. Good questions settle things that change how the assistant should behave and that the documents cannot tell you, for example:
- who exactly the users are and what they already know
- tone, length or format of answers
- what the assistant must refuse or hand off to a human
- which topics matter most when the brief is vague
- how to handle a topic the brief asks for but the documents may not cover

Do not ask things the documents already answer. Do not ask more than 5 questions. Each question is one sentence.

Return JSON: {"questions": ["...", "..."]}
