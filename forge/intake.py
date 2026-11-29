"""R1 Intake interviewer.

Reads the brief + a summary of the document folder, asks at most 5 clarifying
questions and writes runs/<name>/requirements.json.

Modes:
  interactive   ask in the terminal; pressing Enter on a question lets ForgeAI assume
  answers file  --answers answers.json  (list, {"answers": [...]}, or {question: answer})
  auto          --auto: the LLM answers each question with its best assumption,
                logged as an assumption (this is what makes unattended runs work)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Literal

from forge.ingest import ROOT, folder_summary, resolve_dir
from forge.llm import LLMClient, load_prompt
from forge.schemas import (Assumption, AutoAnswers, IntakeQuestions, Requirements,
                           RequirementsDraft, save_json)

Mode = Literal["interactive", "answers_file", "auto"]
MAX_QUESTIONS = 5
MAX_TOPICS = 10


def run_dir(name: str) -> Path:
    d = ROOT / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "agent"


def default_name(data_dir: str | Path) -> str:
    p = Path(data_dir)
    return slugify(p.parent.name if p.name == "docs" else p.name)


def read_brief(data_dir: str | Path, brief: str | None = None) -> str:
    """Explicit brief text/file wins; else BRIEF.md next to (or inside) the docs folder."""
    if brief:
        bp = Path(brief)
        return bp.read_text(encoding="utf-8-sig").strip() if bp.suffix and bp.exists() else brief.strip()
    docs = resolve_dir(data_dir)
    for cand in (docs.parent / "BRIEF.md", docs / "BRIEF.md", docs.parent / "brief.txt", docs / "brief.txt"):
        if cand.exists():
            return cand.read_text(encoding="utf-8-sig").strip()
    raise FileNotFoundError("no brief given: pass --brief or put BRIEF.md next to the docs folder")


def _dedupe(items: list[str], limit: int) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = re.sub(r"\W+", " ", it.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip().rstrip("."))
    return out[:limit]


_META_WORDS = {"policy", "policies", "reference", "references", "citation", "citations", "cite", "citing",
               "source", "sources", "link", "links", "format", "formatting", "tone", "style", "length",
               "answer", "answers", "response", "responses", "document", "documents", "exact",
               "section", "sections", "number", "numbers", "clear", "clearly"}


def _is_meta_topic(topic: str) -> bool:
    """'policy references' or 'answer format' describe HOW to answer, not WHAT: not a topic."""
    words = re.findall(r"[a-z]+", topic.lower())
    return bool(words) and all(w in _META_WORDS for w in words)


def _load_answers_file(path: str | Path, questions: list[str]) -> list[str | None]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and "answers" in data:
        data = data["answers"]
    if isinstance(data, list):
        vals = [str(a).strip() or None for a in data]
    elif isinstance(data, dict):  # {question text: answer}; match by text, then by order
        by_text = {k.strip().lower(): str(v).strip() for k, v in data.items()}
        ordered = list(data.values())
        vals = [by_text.get(q.strip().lower()) or (str(ordered[i]).strip() if i < len(ordered) else None)
                for i, q in enumerate(questions)]
    else:
        raise ValueError("answers file must be a list, {'answers': [...]} or {question: answer}")
    return (vals + [None] * len(questions))[: len(questions)]


def _auto_answer(llm: LLMClient, brief: str, summary: str, questions: list[str]) -> list[str]:
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt(
                "intake_autoanswer", brief=brief, folder_summary=summary,
                questions="\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions)))}]
    answers = llm.complete_json(msgs, AutoAnswers, tag="intake_autoanswer").answers
    answers = [a.strip() for a in answers] + [""] * len(questions)
    return [a or "No answer; assume the brief's wording and refuse anything the documents do not cover."
            for a in answers[: len(questions)]]


def run_intake(data_dir: str | Path, mode: Mode = "auto", answers_path: str | Path | None = None,
               brief: str | None = None, name: str | None = None,
               llm: LLMClient | None = None) -> Requirements:
    llm = llm or LLMClient("agent")
    name = name or default_name(data_dir)
    brief_text = read_brief(data_dir, brief)
    summary = folder_summary(data_dir)
    out_dir = run_dir(name)

    # 1. questions (hard cap 5, enforced in code too)
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt("intake_questions", brief=brief_text, folder_summary=summary)}]
    questions = _dedupe(llm.complete_json(msgs, IntakeQuestions, tag="intake_questions").questions, MAX_QUESTIONS)

    # 2. answers per mode; any missing answer falls back to an auto assumption
    given: list[str | None] = [None] * len(questions)
    source = {"interactive": "user", "answers_file": "answers_file", "auto": "auto"}[mode]
    if mode == "answers_file":
        if not answers_path:
            raise ValueError("--answers file required for answers_file mode")
        given = _load_answers_file(answers_path, questions)
    elif mode == "interactive":
        print("\nForgeAI has a few questions (press Enter to let it assume):\n")
        for i, q in enumerate(questions):
            given[i] = input(f"Q{i + 1}. {q}\n> ").strip() or None
    auto = _auto_answer(llm, brief_text, summary, questions) if any(a is None for a in given) else []
    assumptions = [Assumption(question=q, answer=given[i] if given[i] else auto[i],
                              source=source if given[i] else "auto")
                   for i, q in enumerate(questions)]

    # 3. requirements draft
    qa = "\n".join(f"Q{i + 1}: {a.question}\nA{i + 1} ({a.source}): {a.answer}" for i, a in enumerate(assumptions))
    msgs = [{"role": "system", "content": load_prompt("analyst_system")},
            {"role": "user", "content": load_prompt("intake_requirements", brief=brief_text,
                                                    folder_summary=summary, qa=qa or "(none)")}]
    draft = llm.complete_json(msgs, RequirementsDraft, tag="intake_requirements")

    # 4. deterministic clean-up: dedupe, cap, and keep answer/refuse lists disjoint
    answer = _dedupe([t for t in draft.must_answer_topics if not _is_meta_topic(t)], MAX_TOPICS)
    answer_keys = {t.lower() for t in answer}
    refuse = [t for t in _dedupe(draft.must_refuse_topics, 8) if t.lower() not in answer_keys]
    if not answer:
        raise ValueError("intake produced no must-answer topics; cannot build an agent")

    req = Requirements(name=name, brief=brief_text, scope=draft.scope, audience=draft.audience,
                       tone=draft.tone, must_answer_topics=answer, must_refuse_topics=refuse,
                       assumptions=assumptions)
    save_json(req, out_dir / "requirements.json")
    (out_dir / "intake_transcript.json").write_text(json.dumps({
        "mode": mode, "data_dir": str(data_dir), "questions": questions,
        "answers": [a.model_dump() for a in assumptions], "tokens": llm.usage.as_dict(),
    }, indent=2, ensure_ascii=False), encoding="utf-8-sig")
    return req


def print_requirements(req: Requirements) -> None:
    print(f"\n=== Requirements: {req.name} ===")
    print(f"Scope:    {req.scope}\nAudience: {req.audience}\nTone:     {req.tone}")
    print("Must answer:\n  - " + "\n  - ".join(req.must_answer_topics))
    print("Must refuse:\n  - " + "\n  - ".join(req.must_refuse_topics or ["(none)"]))
    print("Q&A / assumptions:")
    for a in req.assumptions:
        print(f"  [{a.source}] {a.question}\n         -> {a.answer}")
    if req.gaps:
        print("GAPS (not supported by documents):\n  - " + "\n  - ".join(req.gaps))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI intake interviewer (R1)")
    ap.add_argument("data_dir", help="e.g. data/hr_policy")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--auto", action="store_true", help="LLM answers its own questions as logged assumptions")
    g.add_argument("--answers", help="JSON file with answers")
    ap.add_argument("--brief", help="brief text or path (default: BRIEF.md beside the docs)")
    ap.add_argument("--name", help="run name (default: folder name)")
    a = ap.parse_args()
    mode: Mode = "auto" if a.auto else "answers_file" if a.answers else "interactive"
    r = run_intake(a.data_dir, mode, a.answers, a.brief, a.name)
    print_requirements(r)
    print(f"\nSaved runs/{r.name}/requirements.json  (mode={mode})\nintake OK")
