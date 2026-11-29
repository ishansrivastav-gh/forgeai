"""R2 Groundability guard.

For every must-answer topic: retrieve top-k chunks, ask the LLM whether the
excerpts SUPPORT the topic and to quote its evidence, then check the quote
deterministically. A SUPPORTED/PARTIAL verdict whose quote cannot be found in
the documents is downgraded to UNSUPPORTED: the model has to prove coverage.

UNSUPPORTED topics become gaps: removed from must_answer, added to must_refuse
(refuse with an explanation), and reported loudly.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz

from forge.ingest import ROOT
from forge.llm import LLMClient, LLMValidationError, load_prompt
from forge.retrieval import Hit, build_index, format_context
from forge.schemas import (GroundabilityReport, Requirements, RetrievalParams, TopicCheck,
                           TopicVerdict, load_json, save_json)

GAP_SUFFIX = " (not covered by the documents)"
MIN_QUOTE_CHARS = 20
FUZZY_THRESHOLD = 90


def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"\.\.\.|…", " ", s)
    return re.sub(r"\s+", " ", s).strip(" \"'")


def verify_quote(quote: str, chunk_id: str, hits: list[Hit]) -> tuple[bool, str, str]:
    """Return (verified, chunk_id, doc). Exact match in the cited chunk, then any retrieved
    chunk (fixing a wrong id), then a fuzzy match to tolerate PDF line-wrap noise."""
    q = _norm(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return False, chunk_id, ""
    ordered = sorted(hits, key=lambda h: h.chunk.id != chunk_id)  # cited chunk first
    for h in ordered:
        if q in _norm(h.chunk.text):
            return True, h.chunk.id, h.chunk.doc
    for h in ordered:
        if fuzz.partial_ratio(q, _norm(h.chunk.text)) >= FUZZY_THRESHOLD:
            return True, h.chunk.id, h.chunk.doc
    return False, chunk_id, ""


MIN_TOPIC_OVERLAP = 1 / 3
_TOPIC_STOP = {"and", "the", "for", "from", "with", "how", "what", "about", "policy", "rules", "rule",
               "questions", "question", "information", "details", "staff", "employee", "employees", "company"}


def _stems(text: str) -> set[str]:
    """Crude 5-char prefixes so gift/gifts and deduct/deduction match."""
    return {w[:5] for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _TOPIC_STOP}


def topic_overlap(topic: str, chunk_text: str) -> float:
    """Share of the topic's key terms present in the evidence chunk."""
    t = _stems(topic)
    return len(t & _stems(chunk_text)) / len(t) if t else 1.0


def check_topic(topic: str, data_dir: str | Path, llm: LLMClient, params: RetrievalParams) -> TopicCheck:
    hits = build_index(data_dir, params).search(topic, params.top_k)
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt("groundability_check", topic=topic,
                                                    context=format_context(hits))}]
    try:
        v = llm.complete_json(msgs, TopicVerdict, tag="groundability", max_tokens=3000)
    except LLMValidationError as e:  # fail closed: unproven coverage counts as a gap
        return TopicCheck(topic=topic, verdict="UNSUPPORTED", final_verdict="UNSUPPORTED",
                          reason=f"checker output invalid twice, treated as unsupported: {str(e)[:200]}")

    check = TopicCheck(topic=topic, **v.model_dump())
    if v.verdict == "UNSUPPORTED":
        check.final_verdict = "UNSUPPORTED"
        return check
    ok, cid, doc = verify_quote(v.evidence_quote, v.chunk_id, hits)
    check.quote_verified = ok
    evidence = next((h.chunk.text for h in hits if h.chunk.id == cid), "")
    overlap = topic_overlap(topic, evidence) if ok else 0.0
    if ok and overlap >= MIN_TOPIC_OVERLAP:
        check.chunk_id, check.source_doc = cid, doc or v.source_doc
        check.final_verdict = v.verdict
    elif ok:  # real quote, but about something else (e.g. "salary" for a tax topic)
        check.chunk_id, check.source_doc = cid, doc
        check.final_verdict = "UNSUPPORTED"
        check.reason = (f"[downgraded: evidence chunk shares only {overlap:.0%} of the topic's key terms] "
                        f"{v.reason}")
    else:
        check.final_verdict = "UNSUPPORTED"
        check.reason = f"[downgraded: evidence quote not found in the documents] {v.reason}"
    return check


def run_groundability(req: Requirements, data_dir: str | Path, llm: LLMClient | None = None,
                      params: RetrievalParams | None = None, save: bool = True) -> tuple[Requirements, GroundabilityReport]:
    llm = llm or LLMClient("judge")
    params = params or RetrievalParams(top_k=5)
    checks = [check_topic(t, data_dir, llm, params) for t in req.must_answer_topics]
    gaps = [c.topic for c in checks if c.final_verdict == "UNSUPPORTED"]

    updated = req.model_copy(deep=True)
    updated.gaps = gaps
    updated.must_answer_topics = [t for t in req.must_answer_topics if t not in gaps]
    updated.must_refuse_topics = req.must_refuse_topics + [g + GAP_SUFFIX for g in gaps
                                                           if g + GAP_SUFFIX not in req.must_refuse_topics]
    report = GroundabilityReport(requirements_name=req.name, topics=checks, gaps=gaps)
    if save:
        out = ROOT / "runs" / req.name
        save_json(report, out / "groundability.json")
        save_json(updated, out / "requirements.json")
    return updated, report


def print_report(report: GroundabilityReport) -> None:
    icon = {"SUPPORTED": "OK  ", "PARTIAL": "PART", "UNSUPPORTED": "GAP "}
    print(f"\n=== Groundability: {report.requirements_name} ===")
    for c in report.topics:
        src = f"  <- {c.chunk_id}" if c.final_verdict != "UNSUPPORTED" else ""
        print(f"[{icon[c.final_verdict]}] {c.topic}{src}")
        if c.final_verdict != "UNSUPPORTED":
            print(f"        quote: \"{c.evidence_quote[:110]}\" (verified={c.quote_verified})")
        else:
            print(f"        why:   {c.reason[:140]}")
    if report.gaps:
        print("\n!!! GAPS: the documents cannot support these topics; the agent will refuse them:")
        for g in report.gaps:
            print(f"    - {g}")
    else:
        print("\nNo gaps found.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI groundability guard (R2)")
    ap.add_argument("data_dir", help="e.g. data/hr_policy")
    ap.add_argument("--name", help="run name (default: folder name)")
    a = ap.parse_args()
    from forge.intake import default_name
    name = a.name or default_name(a.data_dir)
    req_path = ROOT / "runs" / name / "requirements.json"
    if not req_path.exists():
        sys.exit(f"{req_path} not found: run `python -m forge.intake {a.data_dir} --auto` first")
    req = load_json(Requirements, req_path)
    if req.gaps:  # re-running: start again from the intake topics
        req.must_answer_topics = req.must_answer_topics + req.gaps
        req.must_refuse_topics = [t for t in req.must_refuse_topics if not t.endswith(GAP_SUFFIX)]
        req.gaps = []
    updated, report = run_groundability(req, a.data_dir)
    print_report(report)
    print(f"\nSaved runs/{name}/groundability.json and updated runs/{name}/requirements.json\ngroundability OK")
