"""R3 Agent generator: requirements + documents -> declarative AgentDefinition.

Tool selection has two layers:
  1. the LLM proposes tools, each with a one-line justification tied to a requirement
  2. deterministic gates drop any tool the folder/brief cannot justify; every drop is logged
The LLM writes the system prompt sections; code then guarantees that every gap and
must-refuse topic is in the refusal rules and that the grounding rules are present,
so a weak model cannot silently omit them.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from forge.ingest import ROOT, folder_summary, load_folder, resolve_dir
from forge.llm import LLMClient, LLMValidationError, load_prompt
from forge.schemas import (AgentDefinition, OutputContract, Requirements, RetrievalParams,
                           SystemPromptSections, ToolChoice, ToolSelection, load_json, save_json)
from forge.tools import REGISTRY, describe_tools

# ------------------------------------------------------------------ deterministic tool gates
_WEATHER = re.compile(r"\b(weather|forecast|sea state|wind|temperature|storm|rain|swell|wave height)\b", re.I)
_QUANTITY = re.compile(r"\b(cost|costs|price|prices|pricing|total|totals|calculat\w*|discount\w*|fee|fees|amount|"
                       r"quantit\w*|sum|budget|rate|rates|how much|how many|number of days|days)\b", re.I)
_DATE = re.compile(r"\b(date|dates|today|deadline\w*|due|expir\w*|notice|lead time|when)\b", re.I)
_DOC_DEADLINE = re.compile(r"\b(within|in advance|before|after)\b[^.]{0,30}?\b\d+\s+(calendar |working )?days\b", re.I)


def _req_text(req: Requirements) -> str:
    return " ".join([req.brief, req.scope, *req.must_answer_topics])


def gate(tool: str, req: Requirements, data_dir: str | Path, doc_text: str) -> tuple[bool, str]:
    """Return (allowed, reason). Rules mirror REGISTRY[tool].gate."""
    text = _req_text(req)
    if tool == "csv_lookup":
        n = len(list(resolve_dir(data_dir).rglob("*.csv")))
        return (n > 0, f"{n} CSV file(s) in the folder" if n else "no CSV file in the document folder")
    if tool == "weather":
        m = _WEATHER.search(text)
        return (bool(m), f"brief mentions '{m.group(0)}'" if m else "brief never mentions weather, forecast or sea conditions")
    if tool == "calculator":
        m = _QUANTITY.search(text)
        return (bool(m), f"requirements involve '{m.group(0)}'" if m else "no quantities, prices or totals in the requirements")
    if tool == "current_date":
        m = _DATE.search(text) or _DOC_DEADLINE.search(doc_text)
        return (bool(m), f"date-dependent rules ('{m.group(0)[:40]}')" if m else "nothing depends on today's date")
    return False, "unknown tool"


def select_tools(req: Requirements, data_dir: str | Path, summary: str, llm: LLMClient,
                 doc_text: str) -> tuple[list[ToolChoice], list[dict[str, str]]]:
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt(
                "generator_tools", requirements=_req_json(req), folder_summary=summary, tools=describe_tools())}]
    try:
        proposed = llm.complete_json(msgs, ToolSelection, tag="generator_tools").tools
    except LLMValidationError as e:
        print(f"[generator] tool selection failed, attaching no tools: {e}", file=sys.stderr)
        return [], [{"tool": "*", "stage": "llm", "reason": f"selection output invalid: {str(e)[:150]}"}]

    kept, dropped, seen = [], [], set()
    for t in proposed:
        if t.name in seen:
            continue
        seen.add(t.name)
        ok, why = gate(t.name, req, data_dir, doc_text)
        if ok:
            kept.append(t)
        else:
            dropped.append({"tool": t.name, "stage": "gate", "llm_justification": t.justification, "reason": why})
    for name in REGISTRY:  # record tools the LLM never proposed, for the report
        if name not in seen:
            dropped.append({"tool": name, "stage": "llm", "reason": "not proposed by the generator"})
    return kept, dropped


# ------------------------------------------------------------------ system prompt
MANDATORY_GROUNDING = [
    "Use ONLY the context excerpts and tool results given with the question. Never use outside knowledge about the company.",
    "Cite the doc and chunk_id of every excerpt you rely on, copied exactly from the excerpt header.",
    "If the excerpts do not contain the answer, say you don't know or that the documents do not cover it, and set refused to true. Never guess numbers, dates, names or rules.",
]


def _req_json(req: Requirements) -> str:
    return json.dumps({k: getattr(req, k) for k in ("scope", "audience", "tone", "must_answer_topics",
                                                    "must_refuse_topics", "gaps")}, indent=2, ensure_ascii=False)


def _ensure_rules(sp: SystemPromptSections, req: Requirements) -> SystemPromptSections:
    """Code-level guarantee: gaps and refusals are listed, grounding rules are present."""
    refusal = sp.refusal_rules.strip()
    low = refusal.lower()
    extra = [f"- {g}: the documents do not cover this. Refuse, say it is not covered, and suggest asking the responsible team."
             for g in req.gaps if g.lower() not in low]
    extra += [f"- Refuse questions about {t}." for t in req.must_refuse_topics
              if t.lower() not in low and not t.endswith("(not covered by the documents)")]
    if extra:
        refusal += "\n" + "\n".join(extra)
    grounding = sp.grounding_rules.strip()
    missing = [r for r in MANDATORY_GROUNDING if r.lower()[:40] not in grounding.lower()]
    if missing:
        grounding += "\n" + "\n".join(f"- {r}" for r in missing)
    # the JSON contract is enforced by the runner; a "do not use JSON" line would contradict it
    fmt = re.sub(r"[^.\n]*\bjson\b[^.\n]*\.?", "", sp.format_rules, flags=re.I)
    fmt = re.sub(r"[ \t]{2,}", " ", fmt).strip() or "- Keep answers short and clear."
    return sp.model_copy(update={"refusal_rules": refusal, "grounding_rules": grounding, "format_rules": fmt})


def write_system_prompt(req: Requirements, docs: list[str], tools: list[ToolChoice], llm: LLMClient) -> SystemPromptSections:
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt(
                "generator_system_prompt", requirements=_req_json(req),
                gaps="\n".join(f"- {g}" for g in req.gaps) or "(none)",
                doc_list="\n".join(f"- {d}" for d in docs),
                tools=", ".join(t.name for t in tools) or "none")}]
    try:
        sp = llm.complete_json(msgs, SystemPromptSections, tag="generator_system_prompt", max_tokens=3000)
    except LLMValidationError as e:  # fall back to a minimal but safe prompt rather than abort the run
        print(f"[generator] system prompt generation failed, using template: {e}", file=sys.stderr)
        sp = SystemPromptSections(
            role=f"You are an assistant for {req.audience}. {req.scope}",
            scope="You answer questions about: " + "; ".join(req.must_answer_topics),
            refusal_rules="- Politely refuse anything outside the scope above.",
            grounding_rules="", format_rules=f"- Tone: {req.tone}")
    return _ensure_rules(sp, req)


# ------------------------------------------------------------------ retrieval defaults
def initial_retrieval(docs) -> RetrievalParams:
    """Sensible v0 parameters; the optimizer tunes them from eval failures."""
    has_csv = any(d.kind == "csv" for d in docs)
    total_words = sum(len(d.text.split()) for d in docs)
    return RetrievalParams(chunk_size=800 if total_words < 20000 else 1000, overlap=120,
                           top_k=6 if has_csv else 5, alpha=0.5)


# ------------------------------------------------------------------ main entry
def generate_agent(req: Requirements, data_dir: str | Path, llm: LLMClient | None = None,
                   save: bool = True) -> AgentDefinition:
    llm = llm or LLMClient("agent")
    docs = load_folder(data_dir)
    summary = folder_summary(data_dir)
    doc_text = "\n".join(d.text for d in docs)

    tools, dropped = select_tools(req, data_dir, summary, llm, doc_text)
    sp = write_system_prompt(req, [d.name for d in docs], tools, llm)

    rel = resolve_dir(data_dir)
    try:
        rel = rel.relative_to(ROOT)
    except ValueError:
        pass
    agent = AgentDefinition(
        name=req.name, version=0, description=req.scope, data_dir=rel.as_posix(),
        system_prompt=sp, retrieval=initial_retrieval(docs), tools=tools, dropped_tools=dropped,
        output_contract=OutputContract(), gaps=req.gaps, agent_model=llm.model)
    if save:
        save_json(agent, ROOT / "runs" / req.name / "agent_v0.json")
    return agent


def print_agent(a: AgentDefinition) -> None:
    print(f"\n=== AgentDefinition: {a.name} v{a.version} ({a.agent_model}) ===")
    print(f"data_dir: {a.data_dir}\nretrieval: {a.retrieval.model_dump()}")
    print("tools attached:")
    for t in a.tools or []:
        print(f"  + {t.name:<13} {t.justification}  [for: {t.requirement}]")
    if not a.tools:
        print("  (none)")
    print("tools not attached:")
    for d in a.dropped_tools:
        print(f"  - {d['tool']:<13} ({d['stage']}) {d['reason']}")
    print(f"gaps (refused): {a.gaps or 'none'}")
    print("\n--- system prompt ---\n" + a.system_prompt.render())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI agent generator (R3)")
    ap.add_argument("data_dir", help="e.g. data/hr_policy")
    ap.add_argument("--name", help="run name (default: folder name)")
    a = ap.parse_args()
    from forge.intake import default_name
    name = a.name or default_name(a.data_dir)
    req_path = ROOT / "runs" / name / "requirements.json"
    if not req_path.exists():
        sys.exit(f"{req_path} not found: run intake and groundability first")
    agent = generate_agent(load_json(Requirements, req_path), a.data_dir)
    print_agent(agent)
    print(f"\nSaved runs/{name}/agent_v0.json\ngenerator OK")
