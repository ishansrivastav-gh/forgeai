"""End-to-end factory: brief + folder -> tested agent + honest report, unattended with --auto.

intake (R1) -> groundability (R2) -> [optional human checkpoint] -> generator (R3)
-> eval generation (R4) -> baseline judge (R5) -> optimizer loop (R6) -> report (R7)
Every artifact lands in runs/<name>/; run_meta.json records timings, models and tokens.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from forge.evalgen import generate_evals
from forge.generator import generate_agent, print_agent
from forge.groundability import print_report, run_groundability
from forge.ingest import ROOT
from forge.intake import Mode, print_requirements, run_dir, run_intake
from forge.judge import print_scorecard, run_evals
from forge.llm import GLOBAL_USAGE, LLMClient
from forge.optimizer import optimize
from forge.report import write_report
from forge.schemas import Requirements, load_json, save_json


def _banner(text: str) -> None:
    print(f"\n{'=' * 70}\n  {text}\n{'=' * 70}", flush=True)


def human_checkpoint(req: Requirements, path: Path) -> Requirements:
    """Stretch goal: requester approves or edits the requirements before generation."""
    while True:
        ans = input("\nApprove these requirements? [Y]es / [e]dit in Notepad / [q]uit > ").strip().lower()
        if ans in ("", "y", "yes"):
            return req
        if ans in ("q", "quit"):
            sys.exit("Stopped at the human checkpoint.")
        if ans.startswith("e"):
            editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "nano")
            subprocess.call([editor, str(path)])
            try:
                req = load_json(Requirements, path)
                print_requirements(req)
            except Exception as e:  # keep asking until the file is valid again
                print(f"requirements.json is not valid any more: {e}")


def run_pipeline(data_dir: str, mode: Mode = "auto", answers: str | None = None, brief: str | None = None,
                 name: str | None = None, max_iters: int = 3, budget: int | None = None,
                 approve: bool = False) -> Path:
    t0, timings = time.time(), {}
    agent_llm, judge_llm = LLMClient("agent"), LLMClient("judge")

    def lap(stage: str, start: float) -> None:
        timings[stage] = round(time.time() - start, 1)

    _banner(f"R1 INTAKE  ({mode})  {data_dir}")
    s = time.time()
    req = run_intake(data_dir, mode, answers, brief, name, llm=agent_llm)
    print_requirements(req)
    lap("intake", s)
    out = run_dir(req.name)

    _banner("R2 GROUNDABILITY GUARD")
    s = time.time()
    req, gr = run_groundability(req, data_dir, llm=judge_llm)
    print_report(gr)
    lap("groundability", s)

    if approve:
        _banner("HUMAN CHECKPOINT")
        print_requirements(req)
        req = human_checkpoint(req, out / "requirements.json")
        save_json(req, out / "requirements.json")

    _banner("R3 AGENT GENERATOR")
    s = time.time()
    agent = generate_agent(req, data_dir, llm=agent_llm)
    print_agent(agent)
    lap("generator", s)

    _banner("R4 EVAL GENERATOR")
    s = time.time()
    evals = generate_evals(req, agent, llm=agent_llm)
    print(f"{len(evals.cases)} cases {evals.counts()}, {len(evals.dropped)} dropped by validation")
    lap("evalgen", s)

    _banner("R5 BASELINE EVALS + JUDGE (iteration 0)")
    s = time.time()
    res, card, _ = run_evals(agent, evals, iteration=0, judge_llm=judge_llm)
    print_scorecard(card, res)
    lap("baseline_evals", s)

    _banner("R6 CRITIC-OPTIMIZER LOOP")
    s = time.time()
    final, cards, logs = optimize(req, agent, evals, res, card, llm=agent_llm, max_iters=max_iters,
                                  token_budget=budget)
    lap("optimizer", s)

    _banner("R7 REPORT")
    meta = {"data_dir": data_dir, "mode": mode, "agent_model": agent_llm.model, "judge_model": judge_llm.model,
            "provider": agent_llm.provider, "timings_s": timings, "total_s": round(time.time() - t0, 1),
            "tokens": GLOBAL_USAGE.as_dict(), "scores": [c.overall for c in cards]}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rp = write_report(out)
    print(f"Scores by iteration: {' -> '.join(f'{c.overall}%' for c in cards)}")
    print(f"Total time {meta['total_s'] / 60:.1f} min, tokens {GLOBAL_USAGE.total_tokens:,}")
    print(f"Agent:  {out.relative_to(ROOT) / 'agent_final.json'}\nReport: {rp.relative_to(ROOT)}")
    print(f"Chat:   python cli.py chat {(out / 'agent_final.json').relative_to(ROOT).as_posix()}")
    return out
