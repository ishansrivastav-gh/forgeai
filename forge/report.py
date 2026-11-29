"""R7 Honest report: runs/<name>/REPORT.md built only from the run's own artifacts.

Contents: requirements + assumptions, groundability gaps (loud), tool choices and drops,
eval-set composition, per-iteration scorecard table, change log, remaining failures
with causes, judge design + hand-checked agreement, and known limitations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forge.ingest import ROOT
from forge.schemas import (AgentDefinition, EvalSet, GroundabilityReport, IterationLog, Requirements,
                           Scorecard, load_json)

CAUSE = {
    "retrieval_miss": "the expected source document was not among the retrieved chunks",
    "wrong_refusal": "refusal behaviour was wrong (answered something it must refuse, or refused something the documents answer)",
    "hallucination": "the judge found claims not supported by the retrieved context or tool results",
    "prompt_defect": "the right context was retrieved but key facts, citations or the output contract were wrong",
}


def _load(path: Path, cls=None):
    if not path.exists():
        return None
    return load_json(cls, path) if cls else json.loads(path.read_text(encoding="utf-8-sig"))


def build_report(run: Path) -> str:
    req = _load(run / "requirements.json", Requirements)
    gr = _load(run / "groundability.json", GroundabilityReport)
    a0 = _load(run / "agent_v0.json", AgentDefinition)
    final = _load(run / "agent_final.json", AgentDefinition) or a0
    evals = _load(run / "evals.json", EvalSet)
    summary = _load(run / "optimizer_summary.json") or {}
    hand = _load(run / "judge_handcheck.json")
    transcript = _load(run / "intake_transcript.json") or {}
    cards = []
    i = 0
    while (run / f"scorecard_iter{i}.json").exists():
        cards.append(load_json(Scorecard, run / f"scorecard_iter{i}.json"))
        i += 1
    logs = [IterationLog.model_validate_json(l) for l in (run / "iter_logs.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()] if (run / "iter_logs.jsonl").exists() else []
    final_iter = final.version
    final_results = _load(run / f"eval_results_iter{final_iter}.json") or []
    final_card = next((c for c in cards if c.iteration == final_iter), cards[-1] if cards else None)

    L: list[str] = []
    w = L.append
    w(f"# ForgeAI run report: `{run.name}`\n")
    if final_card:
        w(f"**Final score: {final_card.overall}% ({final_card.n_passed}/{final_card.n_cases} cases)** with agent "
          f"v{final.version} (`agent_final.json`). Baseline v0: {cards[0].overall}%. "
          f"Optimizer stop reason: {summary.get('stop_reason', 'n/a')}.\n")
        w("This score is on an eval set the factory generated from the documents itself (see below); it is an "
          "estimate with known blind spots, not a guarantee.\n")

    w("## 1. Requirements (R1)\n")
    if req:
        w(f"- **Brief:** {req.brief}\n- **Intake mode:** {transcript.get('mode', 'n/a')}\n- **Scope:** {req.scope}\n"
          f"- **Audience:** {req.audience}\n- **Tone:** {req.tone}\n"
          f"- **Must answer:** {', '.join(req.must_answer_topics)}\n- **Must refuse:** {', '.join(req.must_refuse_topics)}\n")
        w("\n**Clarifying questions and answers** (source `auto` = the factory's own logged assumption):\n")
        for x in req.assumptions:
            w(f"- [{x.source}] *{x.question}* -> {x.answer}")
        w("")

    w("## 2. Groundability gaps (R2)\n")
    if req and req.gaps:
        w("> **WARNING: the brief asks for topics the documents cannot support.** The agent is instructed to refuse "
          "them and say they are not covered, instead of guessing:\n")
        for g in req.gaps:
            w(f"> - **{g}**")
        w("")
    else:
        w("No gaps: every must-answer topic had verified evidence.\n")
    if gr:
        w("| Topic | Verdict | Evidence (verified quote) |\n|---|---|---|")
        for t in gr.topics:
            ev = f'"{t.evidence_quote[:90]}" ({t.chunk_id})' if t.final_verdict != "UNSUPPORTED" else t.reason[:110]
            w(f"| {t.topic} | {t.final_verdict} | {ev.replace('|', '/')} |")
        w("")

    w("## 3. Generated agent (R3)\n")
    if final:
        r = final.retrieval
        w(f"- Model: `{final.agent_model}`; retrieval: chunk_size={r.chunk_size}, overlap={r.overlap}, "
          f"top_k={r.top_k}, alpha={r.alpha} (BM25 + MiniLM hybrid)")
        w("- **Tools attached:** " + (", ".join(f"`{t.name}` ({t.justification})" for t in final.tools) or "none"))
        w("- **Tools not attached:** " + "; ".join(f"`{d['tool']}`: {d['reason']}" for d in final.dropped_tools))
        w("- Output contract: JSON `{answer, citations[{doc, chunk_id}], refused, confidence}`, Pydantic-validated, "
          "one retry, then a logged contract failure.\n")

    w("## 4. Eval set (R4)\n")
    if evals:
        w(f"{len(evals.cases)} cases generated from the documents: {evals.counts()}. "
          f"{len(evals.dropped)} generated cases were **dropped by validation** (key fact not found in its source "
          f"chunk, unverified cross-document facts, or near-duplicates). Generation prompts: `prompts/evalgen_*.md`.\n")

    w("## 5. Scorecard per iteration (R5, R6)\n")
    if cards:
        types = sorted({t for c in cards for t in c.per_type})
        w("| Iteration | Agent | Overall | " + " | ".join(types) + " | Failures by category | Tokens |")
        w("|---|---|---|" + "---|" * len(types) + "---|---|")
        for c in cards:
            reverted = any(l.iteration == c.iteration and l.reverted for l in logs)
            w(f"| {c.iteration} | v{c.agent_version}{' (reverted)' if reverted else ''} | **{c.overall}%** | "
              + " | ".join(f"{c.per_type.get(t, '-')}" for t in types)
              + f" | {json.dumps(c.failure_counts) if c.failure_counts else 'none'} | {c.tokens_used:,} |")
        w("")

    w("## 6. Change log (R6)\n")
    if logs:
        for l in logs:
            w(f"### Iteration {l.iteration}: {l.category_targeted} -> {'REVERTED' if l.reverted else 'kept'}\n")
            w(f"- **Change:** {l.reason}\n- **Failures targeted:** {', '.join(l.failures_targeted) or '-'}\n"
              f"- **Score:** {l.score_before}% -> {l.score_after}% ({l.score_after - l.score_before:+.1f})\n"
              f"- **Tokens:** {l.tokens:,}\n")
            if l.change_diff and l.change_diff != "(none)":
                w("<details><summary>diff</summary>\n\n```diff\n" + l.change_diff[:3000] + "\n```\n</details>\n")
    else:
        w("No optimizer iterations were run.\n")

    w("## 7. What still fails, and why\n")
    fails = [d for d in final_results if not d.get("passed")]
    if fails:
        by_id = {c.id: c for c in evals.cases} if evals else {}
        w("| Case | Type | Category | Question | Cause |\n|---|---|---|---|---|")
        for d in fails:
            c = by_id.get(d["case_id"])
            cause = CAUSE.get(d["failure_category"], "")
            detail = d.get("notes") or ("unsupported: " + "; ".join(d.get("unsupported_claims", [])))
            w(f"| {d['case_id']} | {d['case_type']} | {d['failure_category']} | {(c.question if c else '')[:80]} | "
              f"{cause}. {detail[:160]} |".replace("\n", " "))
        w("")
    else:
        w("No eval case fails on the final agent. That does **not** mean the agent is perfect; see limitations.\n")

    w("## 8. Judge design and agreement (R5)\n")
    w("- Deterministic checks first: output contract, refusal flag (or refusal wording), expected-source citation, "
      "key-fact coverage (numbers compared numerically, text normalised + fuzzy).")
    w("- LLM judge checks only groundedness, claim by claim (binary rubric). Bias defences: a **different model "
      "family** from the agent (self-preference), one answer at a time with no pairwise comparison (position bias), "
      f"answers truncated to a fixed length before judging (verbosity bias), temperature 0, and the judge never "
      "sees which agent version answered. Final verdict = deterministic AND judge.")
    if hand:
        w(f"- **Hand-checked agreement: {hand['agreement_pct']}%** on {hand['n']} groundedness verdicts "
          f"(iteration {hand['iteration']}), see `judge_handcheck.json`.\n")
    else:
        w("- Hand-checked agreement: **not yet measured** (run `python cli.py handcheck runs/<name>`).\n")

    w("## 9. Known limitations\n")
    w("- The eval set is generated from the same documents by an LLM: questions the generator never thought of are untested, "
      "and passing cases can share the generator's blind spots.")
    w("- Key-fact matching is lexical/numeric: a correct paraphrase can be marked as missing a fact (false fail), and "
      "a number that appears for the wrong reason can count as present (false pass).")
    w("- The groundedness judge is itself a small open model; its hand-checked agreement above is measured on a small sample.")
    w("- Refusal detection also uses wording patterns, so an unusual refusal phrasing may be misread.")
    w("- Retrieval is tuned on this eval set only (3 iterations at most); settings may not transfer to new questions.")
    w("- Free-tier rate limits make a full run slow (minutes per iteration); a budget/early-stop guard exists for this.")
    if req and req.gaps:
        w(f"- Gap topics ({', '.join(req.gaps)}) are refused by design; supplying documents for them is the real fix.")
    w("")
    return "\n".join(L)


def write_report(run: Path) -> Path:
    path = run / "REPORT.md"
    path.write_text(build_report(run), encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI honest report (R7)")
    ap.add_argument("run", help="run folder, e.g. runs/hr_policy")
    a = ap.parse_args()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    p = write_report(run)
    print(p.read_text(encoding="utf-8")[:1500] + "\n...\n")
    print(f"Saved {a.run}/REPORT.md\nreport OK")
