You are choosing tools for an assistant that ForgeAI is building. Pick exactly the tools the requirements need: a tool that is not needed is a defect (an HR assistant with a weather tool is wrong), and a tool that is needed but missing is also a defect.

REQUIREMENTS:
{{requirements}}

DOCUMENT FOLDER SUMMARY:
"""
{{folder_summary}}
"""

AVAILABLE TOOLS:
{{tools}}

How to decide:
- csv_lookup: attach if the folder has a CSV the assistant must search (catalogue, price list, table). Never attach without a CSV.
- calculator: attach if users will need totals, discounts, fees, costs of N items, or counts of days computed from document numbers.
- current_date: attach if answers depend on today's date, e.g. notice periods, "apply N days in advance", deadlines, expiry, "within N days".
- weather: attach ONLY if the brief explicitly asks about weather, forecasts or sea conditions.

For each tool you attach, give:
- name: exactly one of csv_lookup, calculator, weather, current_date
- justification: one sentence on why the assistant needs it
- requirement: the must-answer topic or brief phrase that needs it

Return JSON with this exact key: {"tools": [{"name": "...", "justification": "...", "requirement": "..."}]}
Return {"tools": []} only if none of the rules above apply.
