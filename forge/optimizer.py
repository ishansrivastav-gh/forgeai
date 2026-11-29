"""R6 Critic-optimizer loop.

Each iteration:
  1. take the failures of the current best agent, already classified by the judge into
     retrieval_miss / wrong_refusal / hallucination / prompt_defect
  2. pick the DOMINANT category and build ONE targeted patch for it (never a full regeneration):
       retrieval_miss  -> retrieval params: raise top_k, then shift alpha, then change chunk_size
       wrong_refusal   -> LLM rewrites the refusal rules (or scope) given 3 failing examples
       hallucination   -> add a strict grounding clause; next time rewrite the grounding section
       prompt_defect   -> LLM rewrites ONE section (format or grounding) given 3 failing examples
  3. re-run the full eval set; if the score drops, REVERT the patch
  4. log {iteration, change_diff, reason, failures_targeted, score_before, score_after, tokens}
Stops after 3 iterations, when nothing fails, when an accepted patch gains < 2 points, when
no untried patch is left, or when the optional token budget is spent (stretch goal).
"""
from __future__ import annotations

import argparse
import difflib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from forge.generator import _ensure_rules
from forge.ingest import ROOT
from forge.judge import print_scorecard, run_evals
from forge.llm import LLMClient, LLMValidationError, load_prompt
from forge.schemas import (AgentDefinition, EvalSet, IterationLog, JudgeResult, Requirements, Scorecard,
                           SectionRewrite, load_json, save_json)

MAX_ITERS = 3
MIN_GAIN = 2.0
ORDER = ["retrieval_miss", "wrong_refusal", "hallucination", "prompt_defect"]  # tie-break priority

STRICT_GROUNDING = ("Every number, date, amount and limit in your answer must appear in the excerpts or "
                    "tool results, or be computed from them by the calculator or current_date tool. "
                    "Copy figures exactly as written. If you are not sure, say you don't know.")


@dataclass
class Patch:
    key: str                       # unique id so a reverted patch is never retried
    category: str
    description: str
    apply: Callable[[AgentDefinition], AgentDefinition]
    tokens: int = 0


# ------------------------------------------------------------------ helpers
def dominant_category(results: list[JudgeResult]) -> str | None:
    counts = Counter(r.failure_category for r in results if not r.passed and r.failure_category != "none")
    if not counts:
        return None
    return max(counts, key=lambda c: (counts[c], -ORDER.index(c)))


def _examples(results: list[JudgeResult], evals: EvalSet, category: str, n: int = 3) -> str:
    by_id = {c.id: c for c in evals.cases}
    rows = []
    for r in [r for r in results if not r.passed and r.failure_category == category][:n]:
        c = by_id[r.case_id]
        expected = "must REFUSE" if c.should_refuse else f"must answer with: {c.key_facts} (source: {c.expected_sources})"
        rows.append(f"- Question: {c.question}\n  Expected: {expected}\n  Agent said: {r.answer_preview[:250]!r}\n"
                    f"  Judge notes: {r.notes[:200]} {('unsupported: ' + str(r.unsupported_claims)) if r.unsupported_claims else ''}")
    return "\n".join(rows)


def _diff(a: AgentDefinition, b: AgentDefinition) -> str:
    keep = lambda d: {k: v for k, v in d.model_dump(mode="json").items() if k not in ("version", "created_at")}
    la = json.dumps(keep(a), indent=2, ensure_ascii=False).splitlines()
    lb = json.dumps(keep(b), indent=2, ensure_ascii=False).splitlines()
    return "\n".join(difflib.unified_diff(la, lb, f"agent_v{a.version}", f"agent_v{b.version}", lineterm="", n=1))


def _rewrite(section: str, direction: str, agent: AgentDefinition, results, evals, category,
             llm: LLMClient, req: Requirements) -> tuple[Callable, int]:
    sp = agent.system_prompt
    others = "\n\n".join(f"## {k}\n{getattr(sp, k)}" for k in sp.SECTION_ORDER if k != section)
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt("optimizer_rewrite_section", section=section,
                                                    current=getattr(sp, section), others=others, direction=direction,
                                                    examples=_examples(results, evals, category))}]
    before = llm.usage.total_tokens
    new = llm.complete_json(msgs, SectionRewrite, tag=f"optimizer_rewrite_{section}", max_tokens=2000).text
    if not new or len(new) > 4000:
        raise LLMValidationError(f"rewrite of {section} empty or too long ({len(new)} chars)")

    def apply(a: AgentDefinition) -> AgentDefinition:
        patched = a.system_prompt.model_copy(update={section: new})
        return a.model_copy(update={"system_prompt": _ensure_rules(patched, req)})  # guarantees survive rewrites
    return apply, llm.usage.total_tokens - before


# ------------------------------------------------------------------ patch builders
def candidate_patches(category: str, agent: AgentDefinition, results, evals, llm, req, tried: set[str]) -> list[Patch]:
    """Ordered candidates for one category; the caller applies the first untried one."""
    p = agent.retrieval
    out: list[Patch] = []
    if category == "retrieval_miss":
        k = min(12, p.top_k + 3)
        out.append(Patch(f"top_k:{k}", category, f"retrieval.top_k {p.top_k} -> {k}",
                         lambda a, k=k: a.model_copy(update={"retrieval": a.retrieval.model_copy(update={"top_k": k})})))
        al = 0.3 if p.alpha >= 0.5 else 0.7
        out.append(Patch(f"alpha:{al}", category, f"retrieval.alpha {p.alpha} -> {al} "
                         f"({'more keyword/BM25' if al < p.alpha else 'more semantic'} weight)",
                         lambda a, al=al: a.model_copy(update={"retrieval": a.retrieval.model_copy(update={"alpha": al})})))
        cs = 500 if p.chunk_size >= 800 else 1000
        out.append(Patch(f"chunk:{cs}", category, f"retrieval.chunk_size {p.chunk_size} -> {cs}, overlap -> {cs // 6}",
                         lambda a, cs=cs: a.model_copy(update={"retrieval": a.retrieval.model_copy(
                             update={"chunk_size": cs, "overlap": cs // 6})})))
    elif category == "wrong_refusal":
        wr = [r for r in results if not r.passed and r.failure_category == "wrong_refusal"]
        answered_oos = sum(1 for r in wr if r.case_type == "out_of_scope")
        if answered_oos >= len(wr) - answered_oos:
            direction = ("The assistant ANSWERED questions it must refuse. Make the refusal rules stricter and "
                         "more explicit about the topics and kinds of request it must decline.")
        else:
            direction = ("The assistant REFUSED questions that its documents do answer. Make the refusal rules "
                         "narrower: refuse only the listed topics and clearly unrelated requests; anything the "
                         "excerpts answer must be answered.")
        out.append(Patch("rewrite:refusal_rules", category, f"LLM rewrote REFUSAL RULES ({direction[:60]}...)",
                         lambda a: a))  # apply filled lazily below
        out.append(Patch("rewrite:scope", category, "LLM rewrote SCOPE to cover the refused-but-answerable subjects",
                         lambda a: a))
        for pt in out:
            pt.description += f"|{direction}"
    elif category == "hallucination":
        out.append(Patch("grounding:strict", category, "added strict figures-must-come-from-context clause to GROUNDING",
                         lambda a: a.model_copy(update={"system_prompt": a.system_prompt.model_copy(update={
                             "grounding_rules": a.system_prompt.grounding_rules.rstrip() + f"\n- {STRICT_GROUNDING}"})})))
        out.append(Patch("rewrite:grounding_rules", category, "LLM rewrote GROUNDING rules|The assistant stated facts "
                         "that are not in the excerpts. Tighten grounding.", lambda a: a))
    elif category == "prompt_defect":
        fails = [r for r in results if not r.passed and r.failure_category == "prompt_defect"]
        cite = sum("citations not in context" in r.notes or not r.citation_ok for r in fails)
        if cite > len(fails) / 2:
            out.append(Patch("rewrite:grounding_rules", category, "LLM rewrote GROUNDING rules|Answers had wrong or "
                             "missing citations. Make the citation rule concrete.", lambda a: a))
        out.append(Patch("rewrite:format_rules", category, "LLM rewrote OUTPUT FORMAT|Answers left out key facts. "
                         "Require stating the exact numbers, units, limits and conditions from the excerpts.", lambda a: a))
        out.append(Patch("rewrite:grounding_rules", category, "LLM rewrote GROUNDING rules|Answers left out or changed "
                         "key facts from the excerpts.", lambda a: a))
    return [pt for pt in out if pt.key not in tried]


def materialise(patch: Patch, agent, results, evals, llm, req) -> Patch:
    """LLM rewrite patches are only built when chosen (saves tokens)."""
    if patch.key.startswith("rewrite:"):
        section = patch.key.split(":", 1)[1]
        desc, _, direction = patch.description.partition("|")
        patch.apply, patch.tokens = _rewrite(section, direction or desc, agent, results, evals, patch.category, llm, req)
        patch.description = desc
    else:
        patch.description = patch.description.split("|")[0]
    return patch


# ------------------------------------------------------------------ the loop
def optimize(req: Requirements, agent: AgentDefinition, evals: EvalSet, base_results: list[JudgeResult],
             base_card: Scorecard, llm: LLMClient | None = None, max_iters: int = MAX_ITERS,
             token_budget: int | None = None) -> tuple[AgentDefinition, list[Scorecard], list[IterationLog]]:
    llm = llm or LLMClient("agent")
    out_dir = ROOT / "runs" / agent.name
    log_path = out_dir / "iter_logs.jsonl"
    log_path.write_text("", encoding="utf-8")
    best, best_res, best_card = agent, base_results, base_card
    cards, logs, tried = [base_card], [], set()
    spent = base_card.tokens_used
    stop_reason = f"reached {max_iters} iterations"

    for it in range(1, max_iters + 1):
        if token_budget and spent >= token_budget:
            stop_reason = f"token budget {token_budget:,} spent ({spent:,})"
            break
        cat = dominant_category(best_res)
        if cat is None:
            stop_reason = "no failures left"
            break
        cands = candidate_patches(cat, best, best_res, evals, llm, req, tried)
        if not cands:  # fall back to the next most common category with an untried patch
            for other in sorted({r.failure_category for r in best_res if not r.passed} - {cat, "none"},
                                key=lambda c: -sum(r.failure_category == c for r in best_res)):
                cands = candidate_patches(other, best, best_res, evals, llm, req, tried)
                if cands:
                    cat = other
                    break
        if not cands:
            stop_reason = "no untried targeted patch left"
            break
        try:
            patch = materialise(cands[0], best, best_res, evals, llm, req)
        except LLMValidationError as e:
            tried.add(cands[0].key)
            logs.append(IterationLog(iteration=it, category_targeted=cat, change_diff="(none)",
                                     reason=f"patch generation failed: {str(e)[:150]}", score_before=best_card.overall,
                                     score_after=best_card.overall, reverted=True))
            continue
        tried.add(patch.key)
        targeted = [r.case_id for r in best_res if not r.passed and r.failure_category == cat]
        cand = patch.apply(best).model_copy(update={"version": it})
        save_json(cand, out_dir / f"agent_v{it}.json")
        print(f"\n>>> Iteration {it}: dominant failure = {cat} ({len(targeted)} cases: {', '.join(targeted)})")
        print(f">>> Patch: {patch.description}\n>>> Re-running {len(evals.cases)} evals on agent v{it} ...")
        res, card, _ = run_evals(cand, evals, iteration=it)
        cards.append(card)
        gain = card.overall - best_card.overall
        reverted = gain <= 0  # no measured benefit -> do not keep the change
        spent += card.tokens_used + patch.tokens
        log = IterationLog(iteration=it, category_targeted=cat, change_diff=_diff(best, cand),
                           reason=f"{patch.description} -> targets {len(targeted)} {cat} failure(s)",
                           failures_targeted=targeted, score_before=best_card.overall, score_after=card.overall,
                           reverted=reverted, tokens=card.tokens_used + patch.tokens)
        logs.append(log)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(log.model_dump_json() + "\n")
        fixed = [cid for cid in targeted if any(r.case_id == cid and r.passed for r in res)]
        print(f">>> Score {best_card.overall}% -> {card.overall}% ({gain:+.1f}) | fixed {fixed or 'none'} | "
              f"{'REVERTED' if reverted else 'kept'}")
        if not reverted:
            best, best_res, best_card = cand, res, card
            if gain < MIN_GAIN:
                stop_reason = f"gain {gain:+.1f} < {MIN_GAIN} points (diminishing returns)"
                break

    final = best.model_copy(deep=True)
    save_json(final, out_dir / "agent_final.json")
    save_json(best_card, out_dir / "scorecard.json")
    (out_dir / "optimizer_summary.json").write_text(json.dumps({
        "stop_reason": stop_reason, "final_version": final.version, "final_score": best_card.overall,
        "baseline_score": base_card.overall, "patches_tried": sorted(tried), "tokens_total": spent,
    }, indent=2), encoding="utf-8")
    print(f"\n>>> Optimizer stopped: {stop_reason}. Final agent v{final.version} at {best_card.overall}% "
          f"(baseline {base_card.overall}%).")
    return final, cards, logs


def load_baseline(run: Path, agent: AgentDefinition, evals: EvalSet) -> tuple[list[JudgeResult], Scorecard]:
    res_p, card_p = run / "eval_results_iter0.json", run / "scorecard_iter0.json"
    if res_p.exists() and card_p.exists():
        data = json.loads(res_p.read_text(encoding="utf-8"))
        if len(data) == len(evals.cases):
            print("Using existing baseline (iteration 0) results.")
            return [JudgeResult.model_validate(d) for d in data], load_json(Scorecard, card_p)
    print("Running baseline evals (iteration 0) ...")
    res, card, _ = run_evals(agent, evals, iteration=0)
    return res, card


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI critic-optimizer loop (R6)")
    ap.add_argument("run", help="run folder, e.g. runs/hr_policy")
    ap.add_argument("--max-iters", type=int, default=MAX_ITERS)
    ap.add_argument("--budget", type=int, default=None, help="optional token budget for the whole loop")
    a = ap.parse_args()
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    req = load_json(Requirements, run / "requirements.json")
    agent = load_json(AgentDefinition, run / "agent_v0.json")
    evals = load_json(EvalSet, run / "evals.json")
    base_res, base_card = load_baseline(run, agent, evals)
    final, cards, logs = optimize(req, agent, evals, base_res, base_card, max_iters=a.max_iters, token_budget=a.budget)
    print("\nScore by iteration: " + " -> ".join(f"it{c.iteration}:{c.overall}%" for c in cards))
    print(f"Saved agent_final.json, scorecard.json, iter_logs.jsonl in {a.run}\noptimizer OK")
