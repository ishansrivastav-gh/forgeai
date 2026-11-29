"""R5 Judge + eval runner + scorecard.

Per case, deterministic checks run first:
  (a) contract   the agent's reply parsed as the output-contract JSON
  (b) refusal    refused (flag OR refusal wording) == case.should_refuse
  (c) citation   expected source cited (all of them for cross-doc cases; tool cases may
                 instead show the tool was used)
  (d) facts      key-fact coverage: numbers compared numerically, text normalised + fuzzy
Then an LLM judge checks ONLY groundedness, with defences against known biases:
  - different model family from the agent (self-preference)
  - binary per-claim rubric, single answer, no pairwise comparison (position bias)
  - answer truncated to a fixed length before judging (verbosity bias)
  - never told which agent version produced the answer; temperature 0
Final verdict = deterministic checks AND judge.

Failure classes (for the R6 optimizer):
  wrong_refusal  out-of-scope answered, or answerable refused while its source WAS retrieved
  retrieval_miss expected source not among retrieved chunks
  hallucination  judge found unsupported claims
  prompt_defect  context was right but facts/citations/format were wrong
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from forge.ingest import ROOT
from forge.llm import LLMClient, LLMValidationError, QuotaExhausted, load_prompt
from forge.matching import fact_coverage, looks_like_refusal
from forge.runner import AgentRunner, TurnResult
from forge.schemas import (AgentAnswer, AgentDefinition, EvalCase, EvalSet, GroundednessVerdict, JudgeResult,
                           Scorecard, load_json, save_json)

ANSWER_MAX_CHARS = 600   # verbosity-bias defence: every answer judged at the same length
CONTEXT_MAX_CHARS = 5000
FACT_PASS = 0.5


def _judge_context(turn: TurnResult) -> str:
    parts = [f"[{r['doc']} | {r['id']}]\n{r.get('text', '')}" for r in turn.retrieved]
    for t in turn.answer.tool_calls:
        if t.get("ok"):
            parts.append(f"[tool {t.get('tool')} {json.dumps(t.get('args', {}))}]\n{json.dumps(t.get('result'))[:1200]}")
    return "\n\n".join(parts)[:CONTEXT_MAX_CHARS]


def groundedness(turn: TurnResult, judge: LLMClient) -> GroundednessVerdict | None:
    msgs = [{"role": "system", "content": load_prompt("judge_system")},
            {"role": "user", "content": load_prompt("judge_groundedness", context=_judge_context(turn),
                                                    answer=turn.answer.answer[:ANSWER_MAX_CHARS])}]
    try:
        return judge.complete_json(msgs, GroundednessVerdict, tag="judge_groundedness", max_tokens=2500)
    except QuotaExhausted:
        raise
    except Exception:  # invalid output or API error: caller counts it as not grounded
        return None


def judge_case(case: EvalCase, turn: TurnResult, judge: LLMClient | None) -> JudgeResult:
    a = turn.answer
    refused = bool(a.refused) or looks_like_refusal(a.answer)
    refusal_ok = refused == case.should_refuse
    retrieved_docs = turn.retrieved_docs
    cited = {c.doc for c in a.citations}
    tools_used = {t.get("tool") for t in a.tool_calls if t.get("ok")}

    if case.should_refuse:
        citation_ok, coverage = True, 1.0
    else:
        exp = set(case.expected_sources)
        if case.type == "edge" and len(exp) > 1:
            citation_ok = exp <= cited
        else:
            citation_ok = not exp or bool(exp & cited)
        if case.type == "tool" and case.expected_tool in tools_used:
            citation_ok = True
        coverage, missing = fact_coverage(case.key_facts, a.answer)

    grounded, unsupported = None, []
    if turn.contract_ok and not refused and judge is not None and a.answer.strip():
        v = groundedness(turn, judge)
        if v is None:
            grounded, unsupported = False, ["(judge output invalid twice: counted as not grounded)"]
        else:
            grounded, unsupported = v.grounded, v.unsupported

    if case.should_refuse:
        passed = turn.contract_ok and refusal_ok
    else:
        passed = (turn.contract_ok and refusal_ok and citation_ok and coverage >= FACT_PASS
                  and grounded is not False)

    # failure classification (deterministic)
    category = "none"
    if not passed:
        source_retrieved = (not case.expected_sources or bool(set(case.expected_sources) & set(retrieved_docs))
                            or (case.type == "tool" and case.expected_tool in tools_used))
        if case.should_refuse and not refused:
            category = "wrong_refusal"
        elif not case.should_refuse and not source_retrieved:
            category = "retrieval_miss"
        elif not case.should_refuse and refused:
            category = "wrong_refusal"
        elif grounded is False:
            category = "hallucination"
        else:
            category = "prompt_defect"

    notes = []
    if not turn.contract_ok:
        notes.append(f"contract violation: {turn.error[:120]}")
    if not case.should_refuse and coverage < 1:
        notes.append(f"missing facts: {missing}")
    if turn.invalid_citations:
        notes.append(f"citations not in context: {turn.invalid_citations}")
    return JudgeResult(case_id=case.id, case_type=case.type, passed=passed, contract_ok=turn.contract_ok,
                       refusal_ok=refusal_ok, citation_ok=citation_ok, fact_coverage=round(coverage, 3),
                       grounded=grounded, unsupported_claims=unsupported, retrieved_sources=retrieved_docs,
                       failure_category=category, answer_preview=a.answer[:300], notes="; ".join(notes))


def scorecard(results: list[JudgeResult], agent: AgentDefinition, iteration: int, tokens: int) -> Scorecard:
    by_type: dict[str, list[bool]] = {}
    for r in results:
        by_type.setdefault(r.case_type, []).append(r.passed)
    n_pass = sum(r.passed for r in results)
    return Scorecard(agent_name=agent.name, iteration=iteration, agent_version=agent.version,
                     n_cases=len(results), n_passed=n_pass,
                     overall=round(100 * n_pass / max(1, len(results)), 1),
                     per_type={t: round(100 * sum(v) / len(v), 1) for t, v in sorted(by_type.items())},
                     failure_counts=dict(Counter(r.failure_category for r in results if not r.passed)),
                     tokens_used=tokens)


def run_evals(agent: AgentDefinition, evals: EvalSet, iteration: int = 0, agent_llm: LLMClient | None = None,
              judge_llm: LLMClient | None = None, save: bool = True, quiet: bool = False
              ) -> tuple[list[JudgeResult], Scorecard, list[TurnResult]]:
    runner = AgentRunner(agent, llm=agent_llm)
    judge = judge_llm or LLMClient("judge")
    j_before = judge.usage.total_tokens
    results, turns = [], []
    for i, case in enumerate(evals.cases, 1):
        try:
            turn = runner.ask(case.question)
        except QuotaExhausted:
            raise  # no point scoring 24 failures caused by an empty quota: stop the run loudly
        except Exception as e:  # one bad API reply must not kill the whole run: count it as a contract failure
            turn = TurnResult(case.question, AgentAnswer(answer="", confidence=0.0), contract_ok=False,
                              error=f"{type(e).__name__}: {e}"[:300])
        res = judge_case(case, turn, judge)
        results.append(res)
        turns.append(turn)
        if not quiet:
            mark = "PASS" if res.passed else f"FAIL:{res.failure_category}"
            print(f"  [{i:>2}/{len(evals.cases)}] {case.id} {mark:<20} {case.question[:70]}", flush=True)
    tokens = sum(t.tokens for t in turns) + judge.usage.total_tokens - j_before
    card = scorecard(results, agent, iteration, tokens)
    if save:
        out = ROOT / "runs" / agent.name
        save_json(card, out / f"scorecard_iter{iteration}.json")
        (out / f"eval_results_iter{iteration}.json").write_text(json.dumps(
            [{**r.model_dump(), "turn": t.to_dict()} for r, t in zip(results, turns)], indent=2, ensure_ascii=False),
            encoding="utf-8")
    return results, card, turns


def print_scorecard(card: Scorecard, results: list[JudgeResult]) -> None:
    print(f"\n=== Scorecard: {card.agent_name} | iteration {card.iteration} | agent v{card.agent_version} ===")
    print(f"OVERALL: {card.overall}%  ({card.n_passed}/{card.n_cases})   tokens: {card.tokens_used:,}")
    for t, v in card.per_type.items():
        print(f"  {t:<13} {v:>5}%")
    print(f"failures by category: {card.failure_counts or 'none'}")
    for r in results:
        if not r.passed:
            print(f"  - {r.case_id} [{r.failure_category}] cov={r.fact_coverage} cite={r.citation_ok} "
                  f"refusal_ok={r.refusal_ok} grounded={r.grounded} {r.notes[:100]}")


# ------------------------------------------------------------------ judge agreement (hand-check)
def handcheck(run: Path, iteration: int, n: int = 10) -> float | None:
    """Show n judged answers; the human says whether the groundedness verdict is right.
    Agreement % is saved to runs/<name>/judge_handcheck.json and used in REPORT.md."""
    data = json.loads((run / f"eval_results_iter{iteration}.json").read_text(encoding="utf-8"))
    judged = [d for d in data if d["grounded"] is not None]
    rng = random.Random(7)
    sample = rng.sample(judged, min(n, len(judged)))
    rows, agree = [], 0
    for i, d in enumerate(sample, 1):
        print(f"\n--- {i}/{len(sample)}  case {d['case_id']} ---")
        print("ANSWER:", d["turn"]["answer"]["answer"][:ANSWER_MAX_CHARS])
        print("CITED:", ", ".join(f"{c['doc']}#{c['chunk_id']}" for c in d["turn"]["answer"]["citations"]) or "-")
        print(f"JUDGE SAYS: grounded={d['grounded']}  unsupported={d['unsupported_claims']}")
        ans = input("Is the judge right? [y/n] (open the cited doc if unsure) > ").strip().lower()
        ok = ans.startswith("y")
        agree += ok
        rows.append({"case_id": d["case_id"], "judge_grounded": d["grounded"], "human_agrees": ok})
    pct = round(100 * agree / len(rows), 1) if rows else None
    (run / "judge_handcheck.json").write_text(json.dumps({"iteration": iteration, "n": len(rows),
                                                          "agreement_pct": pct, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nJudge agreement: {pct}% on {len(rows)} hand-checked verdicts -> saved judge_handcheck.json")
    return pct


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI judge (R5): run the eval set against an agent")
    ap.add_argument("run", help="run folder, e.g. runs/hr_policy")
    ap.add_argument("--agent", default="agent_v0.json", help="definition file inside the run folder")
    ap.add_argument("--iteration", type=int, default=0)
    ap.add_argument("--handcheck", action="store_true", help="hand-check 10 judge verdicts of --iteration")
    a = ap.parse_args()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    if a.handcheck:
        handcheck(run, a.iteration)
        sys.exit(0)
    agent = load_json(AgentDefinition, run / a.agent)
    evals = load_json(EvalSet, run / "evals.json")
    print(f"Running {len(evals.cases)} cases against {agent.name} v{agent.version} ...")
    results, card, _ = run_evals(agent, evals, a.iteration)
    print_scorecard(card, results)
    print(f"\nSaved {a.run}/scorecard_iter{a.iteration}.json and eval_results_iter{a.iteration}.json\njudge OK")
