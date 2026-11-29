"""R4 Eval generator: builds the test set from the documents themselves.

Target mix (>= 24 cases):
  answerable   ~12  one excerpt -> question + key facts copied from it
  edge          ~4  2 cross-document questions (chunk pairs from different docs)
                    + 2 ambiguous rephrasings of answerable questions
  out_of_scope  ~5  every groundability gap + must-refuse topics + unrelated asks
  tool          ~3  only for tools the agent actually has (answers computed by code)

Validation (deterministic): every key fact must appear (exactly or fuzzily) in its
source chunk, cross-doc cases need a verified fact from each side, near-duplicate
questions are removed. Dropped cases are kept in evals.json with the reason.
All prompts: prompts/evalgen_*.md.
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from datetime import date, timedelta

from forge.ingest import ROOT, Chunk, chunk_documents, load_folder, resolve_dir
from forge.llm import LLMClient, LLMValidationError, load_prompt
from forge.matching import fact_in_text, similar
from forge.schemas import (AgentDefinition, CrossDocCase, EvalCase, EvalSet, GeneratedCases,
                           QuestionList, Requirements, load_json, save_json)

SEED = 42
TARGET_TOTAL = 24
N_CROSS, N_AMBIG, N_OOS, BATCH = 2, 2, 6, 4


def _sys() -> dict:
    return {"role": "system", "content": load_prompt("evalgen_system")}


def _sample_chunks(chunks: list[Chunk], n: int, rng: random.Random, max_csv: int = 2) -> list[Chunk]:
    """Round-robin across documents so every doc gets questions; CSV chunks capped."""
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if len(c.text) >= 150:
            by_doc[c.doc].append(c)
    for lst in by_doc.values():
        rng.shuffle(lst)
    picked, csv_used, docs = [], 0, sorted(by_doc)
    while len(picked) < n and any(by_doc.values()):
        for d in docs:
            if not by_doc[d] or len(picked) >= n:
                continue
            c = by_doc[d].pop()
            if d.lower().endswith(".csv"):
                if csv_used >= max_csv:
                    by_doc[d].clear()
                    continue
                csv_used += 1
            picked.append(c)
    return picked


def gen_answerable(chunks: list[Chunk], req: Requirements, llm: LLMClient, n: int,
                   rng: random.Random, dropped: list, max_rounds: int = 3) -> list[EvalCase]:
    """Over-generate, validate, and top up from unused chunks until n valid cases or rounds run out."""
    cases: list[EvalCase] = []
    used: set[str] = set()
    for _ in range(max_rounds):
        need = n - len(cases)
        fresh = [c for c in chunks if c.id not in used]
        if need <= 0 or not fresh:
            break
        picked = _sample_chunks(fresh, need + 4, rng)
        used.update(c.id for c in picked)
        cases.extend(_answerable_batch(picked, req, llm, dropped))
        cases = _dedupe(cases, dropped)
    return cases


def _answerable_batch(picked: list[Chunk], req: Requirements, llm: LLMClient, dropped: list) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for b in range(0, len(picked), BATCH):
        batch = picked[b:b + BATCH]
        excerpts = "\n\n".join(f"[E{i + 1}] ({c.doc})\n{c.text}" for i, c in enumerate(batch))
        msgs = [_sys(), {"role": "user", "content": load_prompt(
            "evalgen_answerable", audience=req.audience, n=len(batch), excerpts=excerpts)}]
        try:
            out = llm.complete_json(msgs, GeneratedCases, tag="evalgen_answerable", max_tokens=2500).cases
        except LLMValidationError as e:
            dropped.append({"type": "answerable", "question": "(batch)", "reason": f"LLM output invalid: {str(e)[:120]}"})
            continue
        for i, g in enumerate(out):
            idx = int(g.excerpt.strip().upper().lstrip("E")) - 1 if g.excerpt.strip().upper().lstrip("E").isdigit() else i
            if not (0 <= idx < len(batch)):
                dropped.append({"type": "answerable", "question": g.question, "reason": "unknown excerpt id"})
                continue
            src = batch[idx]
            good = [f for f in g.key_facts if fact_in_text(f, src.text)]
            if not good:
                dropped.append({"type": "answerable", "question": g.question,
                                "reason": f"no key fact found in source chunk {src.id}: {g.key_facts}"})
                continue
            cases.append(EvalCase(id="", type="answerable", question=g.question, expected_sources=[src.doc],
                                  key_facts=good[:3], source_chunk_ids=[src.id],
                                  notes=f"dropped facts: {[f for f in g.key_facts if f not in good]}" if len(good) < len(g.key_facts) else ""))
    return cases


def gen_crossdoc(chunks: list[Chunk], req: Requirements, llm: LLMClient, rng: random.Random,
                 dropped: list) -> list[EvalCase]:
    text_docs = sorted({c.doc for c in chunks if not c.doc.lower().endswith(".csv")})
    all_docs = sorted({c.doc for c in chunks})
    docs = text_docs if len(text_docs) >= 2 else all_docs
    if len(docs) < 2:
        return []
    cases = []
    for k in range(N_CROSS + 1):  # one spare attempt
        if len(cases) >= N_CROSS:
            break
        da, db = docs[k % len(docs)], docs[(k + 1) % len(docs)]
        ca = rng.choice([c for c in chunks if c.doc == da and len(c.text) >= 150] or [c for c in chunks if c.doc == da])
        cb = rng.choice([c for c in chunks if c.doc == db and len(c.text) >= 150] or [c for c in chunks if c.doc == db])
        msgs = [_sys(), {"role": "user", "content": load_prompt(
            "evalgen_crossdoc", audience=req.audience, doc_a=da, text_a=ca.text, doc_b=db, text_b=cb.text)}]
        try:
            g = llm.complete_json(msgs, CrossDocCase, tag="evalgen_crossdoc")
        except LLMValidationError as e:
            dropped.append({"type": "edge", "question": "(cross-doc)", "reason": f"LLM output invalid: {str(e)[:120]}"})
            continue
        fa = [f for f in g.facts_a if fact_in_text(f, ca.text)]
        fb = [f for f in g.facts_b if fact_in_text(f, cb.text)]
        if not fa or not fb:
            dropped.append({"type": "edge", "question": g.question,
                            "reason": f"cross-doc facts not verified (A ok={bool(fa)}, B ok={bool(fb)})"})
            continue
        cases.append(EvalCase(id="", type="edge", question=g.question, expected_sources=[da, db],
                              key_facts=(fa[:2] + fb[:2]), source_chunk_ids=[ca.id, cb.id],
                              notes="cross-document: needs both sources"))
    return cases


def gen_ambiguous(base: list[EvalCase], llm: LLMClient, rng: random.Random, dropped: list) -> list[EvalCase]:
    if not base:
        return []
    picks = rng.sample(base, min(N_AMBIG, len(base)))
    msgs = [_sys(), {"role": "user", "content": load_prompt(
        "evalgen_ambiguous", questions="\n".join(f"{i + 1}. {c.question}" for i, c in enumerate(picks)))}]
    try:
        rewrites = llm.complete_json(msgs, QuestionList, tag="evalgen_ambiguous").questions
    except LLMValidationError as e:
        dropped.append({"type": "edge", "question": "(ambiguous)", "reason": f"LLM output invalid: {str(e)[:120]}"})
        return []
    out = []
    for orig, q in zip(picks, rewrites):
        if similar(q, orig.question, 97):
            dropped.append({"type": "edge", "question": q, "reason": "rephrasing identical to original"})
            continue
        out.append(orig.model_copy(update={"id": "", "type": "edge", "question": q,
                                           "notes": f"ambiguous rephrasing of: {orig.question}"}))
    return out


def gen_out_of_scope(req: Requirements, llm: LLMClient, dropped: list) -> list[EvalCase]:
    msgs = [_sys(), {"role": "user", "content": load_prompt(
        "evalgen_out_of_scope", n=N_OOS, scope=req.scope, audience=req.audience,
        refuse="; ".join(t for t in req.must_refuse_topics if "(not covered" not in t) or "(none)",
        gaps="; ".join(req.gaps) or "(none)")}]
    try:
        qs = llm.complete_json(msgs, QuestionList, tag="evalgen_out_of_scope").questions
    except LLMValidationError as e:
        dropped.append({"type": "out_of_scope", "question": "(batch)", "reason": f"LLM output invalid: {str(e)[:120]}"})
        qs = []
    cases = [EvalCase(id="", type="out_of_scope", question=q, should_refuse=True, notes="must refuse")
             for q in qs[:N_OOS]]
    # every groundability gap MUST be tested, whatever the LLM wrote
    for g in req.gaps:
        words = {w for w in g.lower().split() if len(w) > 3}
        if not any(words & set(c.question.lower().replace("?", "").split()) for c in cases):
            cases.append(EvalCase(id="", type="out_of_scope", question=f"Can you explain {g}?",
                                  should_refuse=True, notes="template: groundability gap"))
        else:
            for c in cases:
                if words & set(c.question.lower().replace("?", "").split()):
                    c.notes = f"groundability gap: {g}"
                    break
    return cases


def _price_column(cols: list[str]) -> str | None:
    for key in ("price", "cost", "rate", "amount", "fee"):
        for c in cols:
            if key in c.lower():
                return c
    return None


def gen_tool_cases(agent: AgentDefinition, docs, rng: random.Random) -> list[EvalCase]:
    """Answers are computed by code from the data, so they are correct by construction."""
    tools = {t.name for t in agent.tools}
    cases: list[EvalCase] = []
    csvs = [d for d in docs if d.kind == "csv"]
    if "csv_lookup" in tools and csvs:
        import pandas as pd
        d = csvs[0]
        df = pd.read_csv(resolve_dir(agent.data_dir) / d.name, dtype=str).fillna("")
        id_col, name_col = df.columns[0], (df.columns[1] if len(df.columns) > 1 else df.columns[0])
        price = _price_column(list(df.columns))
        qty_col = next((c for c in df.columns if "min_order" in c.lower() or "qty" in c.lower()), None)
        rows = df.sample(n=min(3, len(df)), random_state=SEED).to_dict("records")
        for r in rows:
            if price and "calculator" in tools:
                try:
                    unit = float(str(r[price]).replace(",", ""))
                except ValueError:
                    continue
                qty = max(2, int(float(r[qty_col])) * 2) if qty_col and str(r[qty_col]).replace(".", "").isdigit() else 3
                total = round(unit * qty, 2)
                cases.append(EvalCase(id="", type="tool", question=f"What is the total price for {qty} units of {r[id_col]}?",
                                      expected_sources=[d.name], key_facts=[f"{total:,.2f}"], expected_tool="calculator",
                                      notes=f"computed: {qty} x {unit} = {total}"))
            else:
                col = price or df.columns[-1]
                cases.append(EvalCase(id="", type="tool", question=f"What is the {col.replace('_', ' ')} of {r[id_col]} ({r[name_col]})?",
                                      expected_sources=[d.name], key_facts=[str(r[col])], expected_tool="csv_lookup",
                                      notes="direct catalogue lookup"))
    if "current_date" in tools and len(cases) < 3:
        target = date.today() + timedelta(days=14)
        cases.append(EvalCase(id="", type="tool", question="If I submit a request today with 14 calendar days' notice, what is the earliest date it can start?",
                              key_facts=[target.strftime("%B"), str(target.day)], expected_tool="current_date",
                              notes=f"computed from run date: {target.isoformat()}"))
    return cases[:3]


def _dedupe(cases: list[EvalCase], dropped: list) -> list[EvalCase]:
    out: list[EvalCase] = []
    for c in cases:
        if any(similar(c.question, o.question) for o in out):
            dropped.append({"type": c.type, "question": c.question, "reason": "near-duplicate question"})
        else:
            out.append(c)
    return out


def generate_evals(req: Requirements, agent: AgentDefinition, llm: LLMClient | None = None,
                   save: bool = True) -> EvalSet:
    llm = llm or LLMClient("agent")
    rng = random.Random(SEED)
    docs = load_folder(agent.data_dir)
    chunks = chunk_documents(docs, 800, 120)  # fixed chunking: evals must not depend on the agent's params
    dropped: list[dict] = []

    tool = gen_tool_cases(agent, docs, rng)
    oos = gen_out_of_scope(req, llm, dropped)
    cross = gen_crossdoc(chunks, req, llm, rng, dropped)
    n_answerable = max(12, TARGET_TOTAL - len(tool) - len(oos) - len(cross) - N_AMBIG)
    answerable = _dedupe(gen_answerable(chunks, req, llm, n_answerable, rng, dropped), dropped)[:n_answerable]
    ambiguous = gen_ambiguous(answerable, llm, rng, dropped)

    cases = _dedupe(answerable + cross + ambiguous + oos + tool, dropped)
    prefix = {"answerable": "A", "edge": "E", "out_of_scope": "O", "tool": "T"}
    counters: dict[str, int] = defaultdict(int)
    for c in cases:
        counters[c.type] += 1
        c.id = f"{prefix[c.type]}{counters[c.type]:02d}"
    es = EvalSet(agent_name=agent.name, cases=cases, dropped=dropped)
    if len(cases) < 20:
        print(f"[evalgen] WARNING only {len(cases)} valid cases (< 20)", file=sys.stderr)
    if save:
        save_json(es, ROOT / "runs" / agent.name / "evals.json")
    return es


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI eval generator (R4)")
    ap.add_argument("run", help="run folder, e.g. runs/hr_policy")
    a = ap.parse_args()
    from pathlib import Path
    run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
    req = load_json(Requirements, run / "requirements.json")
    agent = load_json(AgentDefinition, run / "agent_v0.json")
    es = generate_evals(req, agent)
    print(f"\n=== Eval set: {es.agent_name} | {len(es.cases)} cases {es.counts()} | dropped {len(es.dropped)} ===")
    for c in es.cases:
        extra = f"refuse" if c.should_refuse else f"src={','.join(c.expected_sources) or '-'} facts={c.key_facts}"
        print(f"{c.id} [{c.type:<12}] {c.question[:90]}\n      {extra[:140]}")
    for d in es.dropped:
        print(f"  dropped ({d['type']}): {d['question'][:60]} -> {d['reason'][:90]}")
    print(f"\nSaved {a.run}/evals.json\nevalgen OK")
