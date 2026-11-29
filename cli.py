"""ForgeAI command line.

  python cli.py run data/hr_policy --auto          full factory, unattended
  python cli.py run data/it_helpdesk --brief "..." --auto
  python cli.py chat runs/hr_policy/agent_final.json
  python cli.py eval runs/hr_policy --agent agent_final.json
  python cli.py optimize runs/hr_policy            loop on an existing run
  python cli.py report runs/hr_policy
  python cli.py handcheck runs/hr_policy           hand-check 10 judge verdicts
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(add_completion=False, help="ForgeAI: the agent that builds agents.")
ROOT = Path(__file__).resolve().parent


def _run_path(run: str) -> Path:
    p = Path(run)
    return p if p.is_absolute() else ROOT / p


@app.command()
def run(data_dir: str = typer.Argument(..., help="document folder, e.g. data/hr_policy"),
        auto: bool = typer.Option(False, "--auto", help="answer intake questions automatically (unattended)"),
        answers: Optional[str] = typer.Option(None, "--answers", help="JSON file with intake answers"),
        brief: Optional[str] = typer.Option(None, "--brief", help="brief text or file (default BRIEF.md)"),
        name: Optional[str] = typer.Option(None, "--name", help="run name (default: folder name)"),
        max_iters: int = typer.Option(3, "--max-iters", help="optimizer iterations (max 3)"),
        budget: Optional[int] = typer.Option(None, "--budget", help="token budget for the optimizer loop"),
        approve: bool = typer.Option(False, "--approve", help="human checkpoint: approve/edit requirements")):
    """Build, test, diagnose and fix an agent from a brief + folder."""
    from forge.pipeline import run_pipeline
    mode = "auto" if auto else "answers_file" if answers else "interactive"
    run_pipeline(data_dir, mode, answers, brief, name, min(max_iters, 3), budget, approve)


@app.command()
def chat(definition: str = typer.Argument(..., help="e.g. runs/hr_policy/agent_final.json"),
         question: Optional[str] = typer.Option(None, "-q", "--question", help="ask one question and exit")):
    """Chat with ANY generated agent definition (R8)."""
    from forge.runner import chat as _chat
    _chat(_run_path(definition), question)


@app.command("eval")
def eval_(run: str = typer.Argument(..., help="run folder"),
          agent: str = typer.Option("agent_final.json", "--agent"),
          iteration: int = typer.Option(99, "--iteration", help="label for the output files")):
    """Re-run the saved eval set against an agent definition."""
    from forge.judge import print_scorecard, run_evals
    from forge.schemas import AgentDefinition, EvalSet, load_json
    rp = _run_path(run)
    res, card, _ = run_evals(load_json(AgentDefinition, rp / agent), load_json(EvalSet, rp / "evals.json"), iteration)
    print_scorecard(card, res)


@app.command()
def optimize(run: str = typer.Argument(..., help="run folder"),
             max_iters: int = typer.Option(3, "--max-iters"),
             budget: Optional[int] = typer.Option(None, "--budget")):
    """Run the R6 loop on an existing run (uses the saved baseline if present), then write the report."""
    from forge.optimizer import load_baseline, optimize as _opt
    from forge.report import write_report
    from forge.schemas import AgentDefinition, EvalSet, Requirements, load_json
    rp = _run_path(run)
    agent = load_json(AgentDefinition, rp / "agent_v0.json")
    evals = load_json(EvalSet, rp / "evals.json")
    res, card = load_baseline(rp, agent, evals)
    _opt(load_json(Requirements, rp / "requirements.json"), agent, evals, res, card,
         max_iters=min(max_iters, 3), token_budget=budget)
    print(f"Report: {write_report(rp)}")


@app.command()
def report(run: str = typer.Argument(..., help="run folder")):
    """(Re)write runs/<name>/REPORT.md from the run's artifacts."""
    from forge.report import write_report
    print(f"Saved {write_report(_run_path(run))}")


@app.command()
def handcheck(run: str = typer.Argument(..., help="run folder"),
              iteration: Optional[int] = typer.Option(None, "--iteration", help="default: final agent's iteration")):
    """Hand-check 10 judge verdicts; agreement % goes into the report."""
    from forge.judge import handcheck as _hc
    from forge.report import write_report
    from forge.schemas import AgentDefinition, load_json
    rp = _run_path(run)
    if iteration is None:
        fp = rp / "agent_final.json"
        iteration = load_json(AgentDefinition, fp).version if fp.exists() else 0
    _hc(rp, iteration)
    write_report(rp)


if __name__ == "__main__":
    app()
