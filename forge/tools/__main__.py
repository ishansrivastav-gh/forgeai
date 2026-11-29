"""Smoke test: python -m forge.tools"""
import json
from pathlib import Path

from forge.tools import describe_tools, run_tool

smoke_dir = Path(__file__).resolve().parents[2] / "runs" / "_smoke"
smoke_dir.mkdir(parents=True, exist_ok=True)
(smoke_dir / "parts.csv").write_text(
    "part_no,name,price_usd\nP-100,Fuel injector,450.50\nP-200,Impeller,1200\n", encoding="utf-8")
ctx = {"data_dir": str(smoke_dir)}

print(describe_tools(), "\n")
checks = [
    ("calculator", {"expression": "3 * 450.5 + 1200"}),
    ("calculator", {"expression": "__import__('os')"}),  # must be rejected
    ("current_date", {}),
    ("csv_lookup", {"query": "injector"}),
    ("weather", {"location": "Chennai"}),  # needs internet
    ("teleport", {}),  # unknown tool
]
for name, args in checks:
    out = run_tool(name, args, ctx)
    print(f"{name:<13} ok={out['ok']!s:<5} {json.dumps(out.get('result', out.get('error')))[:110]}")

assert run_tool("calculator", {"expression": "3 * 450.5 + 1200"})["result"]["result"] == 2551.5
assert not run_tool("calculator", {"expression": "__import__('os')"})["ok"]
assert run_tool("csv_lookup", {"query": "injector"}, ctx)["result"]["matches"] == 1
print("\ntools smoke test PASSED")
