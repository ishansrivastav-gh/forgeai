# Synthesis prompt: HR policy demo data

The three PDFs in `docs/` are synthetic. Their text was generated with an LLM (Claude, Anthropic) using the prompt below, lightly checked by hand for internal consistency, and rendered to PDF with reportlab. The company and every email address are fictional.

## Prompt used

> You are writing realistic but fictional internal HR policy documents for "Meridian Marine Services Pvt. Ltd.", an Indian ship-management company. They apply to **shore-based staff only** (not seafarers).
>
> Write three separate policies, each 500-700 words, in plain markdown with a title line, a metadata line (policy number, scope, effective date 1 April 2026, owner) and numbered `##` sections:
> 1. **HR-POL-01 Leave Policy**: leave year, annual/earned leave (accrual, carry-forward cap, advance notice, encashment), sick leave (certificate rule), casual leave, maternity/paternity/adoption, bereavement, compensatory off, public holidays, leave without pay, probation, approval SLA.
> 2. **HR-POL-02 Travel and Expense Policy**: employee grades, pre-travel approval, air/rail class, hotel caps by grade and metro/non-metro (INR), per diem, local conveyance (per-km rates), port and vessel visit costs and PPE allowance, advances, claim deadlines, receipt threshold, approval thresholds, non-reimbursable items, insurance.
> 3. **HR-POL-03 Code of Conduct**: working hours and attendance (late-arrival rule), hybrid working, gifts and hospitality (value limit and declaration deadline), conflicts of interest, POSH Internal Committee timelines, whistleblowing, confidentiality and IT use, social media, dress code and PPE, alcohol and drugs, disciplinary stages.
>
> Requirements:
> - Use specific, checkable numbers (days, rupee amounts, deadlines) so that test questions can have exact answers.
> - Include at least two facts that only make sense when two policies are read together (for example, a conduct rule that deducts leave defined in the leave policy).
> - Do **not** mention payroll, salary structure or income tax (TDS) anywhere. This topic is deliberately left uncovered.
> - Keep the language plain and consistent; never contradict another policy.

## Planted gap
`BRIEF.md` asks the assistant to explain **how income tax (TDS) is deducted from salary**. No document covers payroll or tax, so ForgeAI's groundability guard should flag this topic and the generated agent should refuse it with an explanation.
