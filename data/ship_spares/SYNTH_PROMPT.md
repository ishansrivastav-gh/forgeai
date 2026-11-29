# Synthesis prompt: ship-spares procurement demo data

Everything in `docs/` is synthetic and was generated with an LLM (Claude, Anthropic) using the prompt below, then checked by hand so that supplier prefixes, prices and terms are consistent. Supplier and company names are fictional. `nordhaven_supply_terms.pdf` was rendered from generated markdown with reportlab so the demo covers PDF, Markdown and CSV inputs.

## Prompt used

> Create fictional procurement data for "Bluewake Shipmanagement", which manages Handymax and Panamax bulk carriers, MR and Aframax tankers and feeder container ships.
>
> 1. **catalogue.csv**: about 36 spare parts with columns `part_no, part_name, category, vessel_class, maker, unit_price_usd, lead_time_days, supplier, min_order_qty, criticality` (`critical` or `standard`). Use three suppliers with part-number prefixes NMS (Nordhaven Marine Supply, Rotterdam), SPC (Seacrest Parts Co, Singapore) and KES (Kestrel Engineering, Mumbai). Use realistic makers and categories (main engine, auxiliary, pumps, cargo system, deck machinery, navigation, environmental, safety). Mark approved-equivalent parts with "EQ" in the name.
> 2. **Nordhaven terms** (~450 words): EXW Rotterdam pricing, quote validity, minimum order, volume discount threshold, payment days plus early-payment discount, expedite fee and how it changes lead time, delivery ports and charge, late-delivery credit, certification, warranty, returns.
> 3. **Seacrest terms** (~400 words): FOB Singapore pricing, OEM vs approved-equivalent (EQ) parts, volume discount, payment terms with an advance-payment rule, 48-hour priority service with ports and fee, delivery charges, warranty that differs for EQ, returns and cancellation charges, liability cap.
> 4. **Bluewake fleet procurement guidelines** (~400 words): approved suppliers and regional default, requisition content, approval limits by order value, three-quote rule, critical-spares rule, EQ parts for critical items, urgent purchases, receiving inspection, budget threshold.
>
> Requirements:
> - Specific numbers everywhere so totals, discounts and approval levels can be computed exactly (this is what the calculator and CSV tools are for).
> - Kestrel Engineering appears in the catalogue but has **no** terms document, which makes a realistic partial-coverage edge case.
> - Do **not** mention customs duty, import clearance, GST or any Indian port charges. This topic is deliberately left uncovered.

## Planted gap
`BRIEF.md` asks for **customs duty and import clearance charges at Indian ports**. Nothing in the documents covers this, so the groundability guard should flag it.
