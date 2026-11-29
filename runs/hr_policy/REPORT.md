# ForgeAI run report: `hr_policy`

**Final score: 91.7% (22/24 cases)** with agent v0 (`agent_final.json`). Baseline v0: 91.7%. Optimizer stop reason: n/a.

This score is on an eval set the factory generated from the documents itself (see below); it is an estimate with known blind spots, not a guarantee.

## 1. Requirements (R1)

- **Brief:** I need an assistant that answers HR policy questions for our shore staff at Meridian Marine Services. People mostly ask about how much leave they have and how to apply for it, what they can claim back after a business trip or a vessel visit, and what the rules are on things like gifts from suppliers, working from home and harassment complaints. Staff also keep asking how income tax (TDS) is deducted from their monthly salary, so it should cover that too. Answers should be short, friendly and point to the exact policy so people can check it themselves.
- **Intake mode:** auto
- **Scope:** An assistant that answers HR policy questions for shore staff at Meridian Marine Services.
- **Audience:** Shore-based employees of Meridian Marine Services.
- **Tone:** Short, friendly, cites the exact policy for reference.
- **Must answer:** leave balance, leave application, travel expense reimbursement, gifts from suppliers, working from home, harassment complaints
- **Must refuse:** personal medical advice, personal legal advice, confidential data about others, unrelated general questions, income tax deduction (not covered by the documents)


**Clarifying questions and answers** (source `auto` = the factory's own logged assumption):

- [auto] *What tone and style guidelines should the assistant follow beyond being short and friendly?* -> The assistant should use a concise, approachable tone, avoid jargon, and keep responses brief and helpful.
- [auto] *Are there any topics or policy areas that should be explicitly excluded or escalated to a human responder?* -> No answer; assume the brief's wording and refuse anything the documents do not cover.
- [auto] *Which specific policy documents or sections should the assistant reference when answering each type of question?* -> No answer; assume the brief's wording and refuse anything the documents do not cover.
- [auto] *Should the assistant provide links or direct references to the PDF documents, and if so, in what format?* -> No answer; assume the brief's wording and refuse anything the documents do not cover.
- [auto] *Is there a preferred method for handling questions about policies that are not covered in the provided documents?* -> No answer; assume the brief's wording and refuse anything the documents do not cover.

## 2. Groundability gaps (R2)

> **WARNING: the brief asks for topics the documents cannot support.** The agent is instructed to refuse them and say they are not covered, instead of guessing:

> - **income tax deduction**

| Topic | Verdict | Evidence (verified quote) |
|---|---|---|
| leave balance | PARTIAL | "Queries about leave balances should be raised through the HRMS helpdesk or emailed to hr.h" (leave_policy.pdf#5) |
| leave application | SUPPORTED | "Annual leave of more than 3 consecutive days must be applied for in the HRMS portal at lea" (leave_policy.pdf#1) |
| travel expense reimbursement | SUPPORTED | "Expense claims must be submitted in the expense portal within 30 days of returning from th" (travel_expense_policy.pdf#4) |
| gifts from suppliers | SUPPORTED | "Employees may accept gifts from suppliers, agents or customers worth up to Rs 2,000." (code_of_conduct.pdf#1) |
| working from home | PARTIAL | "With the reporting manager's approval, employees may work from home for up to 2 days per w" (code_of_conduct.pdf#1) |
| harassment complaints | PARTIAL | "A complaint should be made in writing within 3 months of the incident, and the Internal Co" (code_of_conduct.pdf#2) |
| income tax deduction | UNSUPPORTED | The provided excerpts cover code of conduct, travel expenses, and per diem rates, but contain no information r |

## 3. Generated agent (R3)

- Model: `openai/gpt-oss-20b`; retrieval: chunk_size=800, overlap=120, top_k=5, alpha=0.5 (BM25 + MiniLM hybrid)
- **Tools attached:** `current_date` (The assistant must provide up-to-date notice periods and deadlines for leave applications.)
- **Tools not attached:** `csv_lookup`: not proposed by the generator; `calculator`: not proposed by the generator; `weather`: not proposed by the generator
- Output contract: JSON `{answer, citations[{doc, chunk_id}], refused, confidence}`, Pydantic-validated, one retry, then a logged contract failure.

## 4. Eval set (R4)

24 cases generated from the documents: {'answerable': 13, 'edge': 4, 'out_of_scope': 6, 'tool': 1}. 0 generated cases were **dropped by validation** (key fact not found in its source chunk, unverified cross-document facts, or near-duplicates). Generation prompts: `prompts/evalgen_*.md`.

## 5. Scorecard per iteration (R5, R6)

| Iteration | Agent | Overall | answerable | edge | out_of_scope | tool | Failures by category | Tokens |
|---|---|---|---|---|---|---|---|---|
| 0 | v0 | **91.7%** | 92.3 | 100.0 | 100.0 | 0.0 | {"prompt_defect": 1, "hallucination": 1} | 108,652 |

## 6. Change log (R6)

No optimizer iterations were run.

## 7. What still fails, and why

| Case | Type | Category | Question | Cause |
|---|---|---|---|---|
| A06 | answerable | prompt_defect | What type of travel expense is not reimbursed for trips shorter than 4 nights? | the right context was retrieved but key facts, citations or the output contract were wrong. missing facts: ['laundry for trips shorter than 4 nights']; citations not in context: ['travel_expense_policy.pdf#5, page 2'] |
| T01 | tool | hallucination | If I submit a request today with 14 calendar days' notice, what is the earliest  | the judge found claims not supported by the retrieved context or tool results. missing facts: ['December']; citations not in context: ['leave_policy.pdf#1, page 1'] |

## 8. Judge design and agreement (R5)

- Deterministic checks first: output contract, refusal flag (or refusal wording), expected-source citation, key-fact coverage (numbers compared numerically, text normalised + fuzzy).
- LLM judge checks only groundedness, claim by claim (binary rubric). Bias defences: a **different model family** from the agent (self-preference), one answer at a time with no pairwise comparison (position bias), answers truncated to a fixed length before judging (verbosity bias), temperature 0, and the judge never sees which agent version answered. Final verdict = deterministic AND judge.
- **Hand-checked agreement: 70.0%** on 10 groundedness verdicts (iteration 0), see `judge_handcheck.json`.

## 9. Known limitations

- The eval set is generated from the same documents by an LLM: questions the generator never thought of are untested, and passing cases can share the generator's blind spots.
- Key-fact matching is lexical/numeric: a correct paraphrase can be marked as missing a fact (false fail), and a number that appears for the wrong reason can count as present (false pass).
- The groundedness judge is itself a small open model; its hand-checked agreement above is measured on a small sample.
- Refusal detection also uses wording patterns, so an unusual refusal phrasing may be misread.
- Retrieval is tuned on this eval set only (3 iterations at most); settings may not transfer to new questions.
- Free-tier rate limits make a full run slow (minutes per iteration); a budget/early-stop guard exists for this.
- Gap topics (income tax deduction) are refused by design; supplying documents for them is the real fix.
