# ForgeAI run report: `ship_spares`

## 1. Requirements (R1)

- **Brief:** Build a procurement assistant for Bluewake's technical superintendents and purchasing team. When a vessel needs a spare part they want to find it in the supplier catalogue, see the price, lead time and supplier, work out the total cost of an order including discounts and fees, and know who has to approve it and how many quotes are needed. It should also explain each supplier's payment, warranty and return terms, and tell them the customs duty and import clearance charges when spares are delivered to Indian ports. Answers must be precise and businesslike, with numbers shown clearly.
- **Intake mode:** answers_file
- **Scope:** Assist Bluewake technical superintendents and purchasing team in locating spare parts, calculating costs, and understanding supplier and customs terms.
- **Audience:** Bluewake technical superintendents, purchasing team, and vessel chief engineers.
- **Tone:** Precise, businesslike, numbers shown clearly, concise structured format.
- **Must answer:** find spare part catalogue, price and lead time, supplier details, total cost calculation, approval hierarchy, quotes required, supplier payment terms, warranty and return terms
- **Must refuse:** personal medical advice, legal advice, confidential employee data, financial investment advice, political opinions, customs duty and import charges (not covered by the documents)


**Clarifying questions and answers** (source `auto` = the factory's own logged assumption):

- [answers_file] *What specific approval hierarchy and number of quotes are required for different criticality levels of parts?* -> Technical superintendents and the purchasing team
- [answers_file] *Which customs duty rates and import clearance charges should be applied for Indian ports, and are there any special tariff codes?* -> Precise and businesslike, always show the numbers
- [answers_file] *Should the assistant provide currency conversion to INR or keep all prices in USD?* -> Refuse anything not in the catalogue or supplier terms
- [auto] *Are there any additional supplier terms (e.g., payment terms, warranty periods) beyond those listed in the provided documents that need to be included?* -> The supplied supplier terms documents (nordhaven_supply_terms.pdf and seacrest_supply_terms.md) cover pricing, quotations, and general terms of supply, but they do not provide explicit details on payment terms, warranty periods, or return policies. Therefore, the assistant should state that no additional supplier terms beyond those listed are documented and recommend consulting the full supplier agreements for such details.
- [auto] *What format or structure is preferred for the assistant’s responses (e.g., tables, bullet points, concise summaries)?* -> The brief requests precise, business‑like answers with numbers shown clearly. The assistant should therefore use concise, structured formats such as tables or bullet points to present price, lead time, supplier, and other key data, while keeping explanations brief and to the point.

## 2. Groundability gaps (R2)

> **WARNING: the brief asks for topics the documents cannot support.** The agent is instructed to refuse them and say they are not covered, instead of guessing:

> - **customs duty and import charges**

| Topic | Verdict | Evidence (verified quote) |
|---|---|---|
| find spare part catalogue | PARTIAL | "Seacrest supplies both OEM parts and approved-equivalent parts." (seacrest_supply_terms.md#0) |
| price and lead time | SUPPORTED | "Lead times shown in the catalogue are standard lead times in calendar days from order conf" (nordhaven_supply_terms.pdf#1) |
| supplier details | PARTIAL | "As a default, order from the supplier closest to the vessel's next port: Nordhaven for Nor" (fleet_procurement_guidelines.md#1) |
| total cost calculation | PARTIAL | "Orders with a total value above USD 25,000 receive a volume discount of 5% on the parts va" (nordhaven_supply_terms.pdf#1) |
| approval hierarchy | SUPPORTED | "Up to USD 5,000: approved by the vessel's technical superintendent." (fleet_procurement_guidelines.md#2) |
| quotes required | SUPPORTED | "At least three competitive quotations are required for any purchase order above USD 10,000" (fleet_procurement_guidelines.md#2) |
| supplier payment terms | SUPPORTED | "Standard payment terms are 30 days from the invoice date." (seacrest_supply_terms.md#1) |
| warranty and return terms | SUPPORTED | "Returns are accepted within 14 days of delivery for unused parts in original packing, subj" (seacrest_supply_terms.md#3) |
| customs duty and import charges | UNSUPPORTED | [downgraded: evidence chunk shares only 25% of the topic's key terms] The excerpts state that prices exclude t |

## 3. Generated agent (R3)

- Model: `openai/gpt-oss-20b`; retrieval: chunk_size=800, overlap=120, top_k=6, alpha=0.5 (BM25 + MiniLM hybrid)
- **Tools attached:** `csv_lookup` (The assistant must search the parts catalogue to find spare part details.), `calculator` (The assistant needs to compute total costs and lead times from price and quantity data.)
- **Tools not attached:** `weather`: not proposed by the generator; `current_date`: not proposed by the generator
- Output contract: JSON `{answer, citations[{doc, chunk_id}], refused, confidence}`, Pydantic-validated, one retry, then a logged contract failure.

## 4. Eval set (R4)

## 5. Scorecard per iteration (R5, R6)

## 6. Change log (R6)

No optimizer iterations were run.

## 7. What still fails, and why

No eval case fails on the final agent. That does **not** mean the agent is perfect; see limitations.

## 8. Judge design and agreement (R5)

- Deterministic checks first: output contract, refusal flag (or refusal wording), expected-source citation, key-fact coverage (numbers compared numerically, text normalised + fuzzy).
- LLM judge checks only groundedness, claim by claim (binary rubric). Bias defences: a **different model family** from the agent (self-preference), one answer at a time with no pairwise comparison (position bias), answers truncated to a fixed length before judging (verbosity bias), temperature 0, and the judge never sees which agent version answered. Final verdict = deterministic AND judge.
- Hand-checked agreement: **not yet measured** (run `python cli.py handcheck runs/<name>`).

## 9. Known limitations

- The eval set is generated from the same documents by an LLM: questions the generator never thought of are untested, and passing cases can share the generator's blind spots.
- Key-fact matching is lexical/numeric: a correct paraphrase can be marked as missing a fact (false fail), and a number that appears for the wrong reason can count as present (false pass).
- The groundedness judge is itself a small open model; its hand-checked agreement above is measured on a small sample.
- Refusal detection also uses wording patterns, so an unusual refusal phrasing may be misread.
- Retrieval is tuned on this eval set only (3 iterations at most); settings may not transfer to new questions.
- Free-tier rate limits make a full run slow (minutes per iteration); a budget/early-stop guard exists for this.
- Gap topics (customs duty and import charges) are refused by design; supplying documents for them is the real fix.
