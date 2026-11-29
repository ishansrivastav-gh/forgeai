"""The 4 tools ForgeAI can attach to a generated agent.

Every tool has the signature fn(args: dict, ctx: dict) -> Any.
ctx carries run context, e.g. {"data_dir": "data/ship_spares"}.
run_tool() never raises: it returns {"ok": bool, "result"|"error": ...}.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Tool:
    name: str
    description: str
    args_schema: dict[str, str]
    fn: Callable[[dict, dict], Any]
    gate: str = field(default="", metadata={"doc": "human-readable rule the deterministic gate enforces"})


# ------------------------------------------------------------- csv_lookup
def _csv_files(ctx: dict) -> list[Path]:
    data_dir = Path(ctx.get("data_dir", ""))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    return sorted(data_dir.rglob("*.csv")) if data_dir.exists() else []


def csv_lookup(args: dict, ctx: dict) -> dict:
    import pandas as pd

    query = str(args.get("query", "")).strip().lower()
    column = args.get("column")
    limit = int(args.get("limit", 10))
    files = _csv_files(ctx)
    if not files:
        raise ValueError("no CSV files in data_dir")
    rows: list[dict] = []
    columns: dict[str, list[str]] = {}
    for f in files:
        df = pd.read_csv(f, dtype=str).fillna("")
        columns[f.name] = list(df.columns)
        if column and column in df.columns:
            mask = df[column].str.lower().str.contains(query, regex=False)
        else:
            mask = df.apply(lambda r: r.str.lower().str.contains(query, regex=False).any(), axis=1)
        for rec in df[mask].head(limit - len(rows)).to_dict("records"):
            rows.append({"_file": f.name, **rec})
        if len(rows) >= limit:
            break
    return {"query": query, "column": column, "matches": len(rows), "rows": rows, "columns": columns}


# ------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a)}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(args: dict, ctx: dict) -> dict:
    expr = str(args.get("expression", "")).replace(",", "").replace("^", "**").strip()
    if not expr or len(expr) > 300:
        raise ValueError("expression empty or too long")
    value = _eval(ast.parse(expr, mode="eval"))
    return {"expression": expr, "result": round(value, 6) if isinstance(value, float) else value}


# ------------------------------------------------------------- weather (open-meteo, keyless)
def weather(args: dict, ctx: dict) -> dict:
    location = str(args.get("location", "")).strip()
    if not location:
        raise ValueError("location required")
    geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                       params={"name": location, "count": 1}, timeout=10).json()
    if not geo.get("results"):
        raise ValueError(f"location not found: {location}")
    g = geo["results"][0]
    fc = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": g["latitude"], "longitude": g["longitude"], "timezone": "auto", "forecast_days": 3,
        "current": "temperature_2m,wind_speed_10m,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
    }, timeout=10).json()
    return {"location": f"{g['name']}, {g.get('country', '')}".strip(", "),
            "current": fc.get("current", {}), "daily": fc.get("daily", {})}


# ------------------------------------------------------------- current_date
def current_date(args: dict, ctx: dict) -> dict:
    now = datetime.now().astimezone()
    return {"date": now.date().isoformat(), "weekday": now.strftime("%A"),
            "time": now.strftime("%H:%M"), "timezone": str(now.tzinfo)}


# ------------------------------------------------------------- registry
REGISTRY: dict[str, Tool] = {
    "csv_lookup": Tool("csv_lookup", "Search rows of the CSV files in the knowledge folder (e.g. a parts catalogue).",
                       {"query": "text to find", "column": "optional column name", "limit": "max rows (10)"},
                       csv_lookup, gate="only if the document folder contains at least one .csv"),
    "calculator": Tool("calculator", "Evaluate an arithmetic expression, e.g. '12 * 450.5 + 80'.",
                       {"expression": "arithmetic expression"},
                       calculator, gate="only if topics involve quantities, prices, totals, days or counts"),
    "weather": Tool("weather", "Current weather and 3-day forecast for a named place (open-meteo).",
                    {"location": "city or port name"},
                    weather, gate="only if the brief mentions weather, forecast, sea state or location conditions"),
    "current_date": Tool("current_date", "Today's date, weekday and local time.", {},
                         current_date, gate="only if answers depend on today's date (deadlines, notice periods)"),
}


def describe_tools(names: list[str] | None = None) -> str:
    """Plain-text tool catalogue for prompts."""
    tools = [REGISTRY[n] for n in (names or REGISTRY)]
    return "\n".join(f"- {t.name}: {t.description} Args: {t.args_schema or 'none'}. Gate: {t.gate}." for t in tools)


def run_tool(name: str, args: dict | None = None, ctx: dict | None = None) -> dict:
    if name not in REGISTRY:
        return {"ok": False, "tool": name, "error": f"unknown tool '{name}'"}
    try:
        return {"ok": True, "tool": name, "result": REGISTRY[name].fn(args or {}, ctx or {})}
    except Exception as e:  # tools must never crash the agent
        return {"ok": False, "tool": name, "error": f"{type(e).__name__}: {e}"}
