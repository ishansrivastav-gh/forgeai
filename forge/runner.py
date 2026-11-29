"""R8 Generic chat runner: loads ANY AgentDefinition and runs it.

Per question:
  1. retrieve top_k chunks with the definition's retrieval params
  2. if the agent has tools: the model plans 0-3 tool calls (JSON), code runs them,
     and only attached tools may run (no tool the factory did not attach)
  3. the model answers under the output contract (AgentReply JSON, Pydantic-validated,
     one retry); citations are checked against what was actually retrieved
The evals (R4/R5) call AgentRunner.ask() too, so what is tested is what ships.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from forge.ingest import ROOT
from forge.llm import LLMClient, LLMValidationError, load_prompt
from forge.retrieval import build_index, format_context
from forge.schemas import AgentAnswer, AgentDefinition, AgentReply, ToolPlan, load_json
from forge.tools import describe_tools, run_tool

MAX_TOOL_CALLS = 3


@dataclass
class TurnResult:
    question: str
    answer: AgentAnswer
    contract_ok: bool
    retrieved: list[dict] = field(default_factory=list)   # chunk dicts with scores
    invalid_citations: list[str] = field(default_factory=list)
    error: str = ""
    tokens: int = 0

    @property
    def retrieved_docs(self) -> list[str]:
        return list(dict.fromkeys(r["doc"] for r in self.retrieved))

    def to_dict(self) -> dict:
        return {"question": self.question, "answer": self.answer.model_dump(), "contract_ok": self.contract_ok,
                "retrieved": [{k: r[k] for k in ("id", "doc", "score")} for r in self.retrieved],
                "invalid_citations": self.invalid_citations, "error": self.error, "tokens": self.tokens}


class AgentRunner:
    def __init__(self, definition: AgentDefinition | str | Path, llm: LLMClient | None = None):
        self.defn = definition if isinstance(definition, AgentDefinition) else load_json(AgentDefinition, definition)
        self.llm = llm or LLMClient("agent", model=self.defn.agent_model or None)
        self.index = build_index(self.defn.data_dir, self.defn.retrieval)
        self.tool_names = [t.name for t in self.defn.tools]
        self.system = self.defn.system_prompt.render()
        self.ctx = {"data_dir": self.defn.data_dir}

    # ---- tools
    def _plan_and_run_tools(self, question: str, context: str) -> list[dict]:
        if not self.tool_names:
            return []
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": load_prompt("agent_tool_plan", tools=describe_tools(self.tool_names),
                                                        context=context[:3000], question=question)}]
        try:
            plan = self.llm.complete_json(msgs, ToolPlan, tag="agent_tool_plan", max_tokens=800)
        except LLMValidationError as e:
            return [{"tool": "*", "ok": False, "error": f"tool plan invalid: {str(e)[:120]}"}]
        results = []
        for call in plan.calls[:MAX_TOOL_CALLS]:
            if call.tool not in self.tool_names:  # enforce the definition, not the model's wishes
                results.append({"tool": call.tool, "args": call.args, "ok": False,
                                "error": "tool not attached to this agent"})
                continue
            out = run_tool(call.tool, call.args, self.ctx)
            results.append({"tool": call.tool, "args": call.args, **{k: v for k, v in out.items() if k != "tool"}})
        return results

    # ---- one turn
    def ask(self, question: str) -> TurnResult:
        before = self.llm.usage.total_tokens
        hits = self.index.search(question, self.defn.retrieval.top_k)
        context = format_context(hits)
        tool_results = self._plan_and_run_tools(question, context)
        tr_text = "\n".join(json.dumps(t, ensure_ascii=False)[:1500] for t in tool_results) or "(none)"
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": load_prompt("agent_turn", context=context, tool_results=tr_text,
                                                        question=question)}]
        retrieved = [h.to_dict() for h in hits]
        try:
            reply = self.llm.complete_json(msgs, AgentReply, tag="agent_turn", max_tokens=1500)
        except LLMValidationError as e:
            return TurnResult(question, AgentAnswer(answer="", confidence=0.0, tool_calls=tool_results),
                              contract_ok=False, retrieved=retrieved, error=str(e)[:300],
                              tokens=self.llm.usage.total_tokens - before)

        # normalise ids the model mangles ("x.pdf#1, page 1", "1"), then check they were in the context
        for c in reply.citations:
            cid = c.chunk_id.split(",")[0].strip().strip("[]")
            if cid.isdigit():
                cid = f"{c.doc}#{cid}"
            c.chunk_id = cid
        ids = {h.chunk.id for h in hits}
        docs = {h.chunk.doc for h in hits}
        invalid = [c.chunk_id or c.doc for c in reply.citations
                   if c.chunk_id not in ids and not (not c.chunk_id and c.doc in docs)]
        answer = AgentAnswer(**reply.model_dump(), tool_calls=tool_results)
        return TurnResult(question, answer, contract_ok=True, retrieved=retrieved, invalid_citations=invalid,
                          tokens=self.llm.usage.total_tokens - before)


def print_turn(t: TurnResult) -> None:
    a = t.answer
    tag = "REFUSED" if a.refused else "ANSWER"
    print(f"\n[{tag} | confidence {a.confidence:.2f}]" + ("" if t.contract_ok else "  !! contract violation"))
    print(a.answer or f"(no answer: {t.error})")
    if a.citations:
        print("Sources: " + ", ".join(f"{c.doc} [{c.chunk_id}]" for c in a.citations))
    if t.invalid_citations:
        print("!! citations not in retrieved context: " + ", ".join(t.invalid_citations))
    for tc in a.tool_calls:
        res = tc.get("result", tc.get("error"))
        print(f"Tool {tc.get('tool')}({json.dumps(tc.get('args', {}))}) -> {json.dumps(res)[:200]}")
    print(f"(retrieved: {', '.join(t.retrieved_docs)} | {t.tokens} tokens)")


def chat(path: str | Path, question: str | None = None) -> None:
    runner = AgentRunner(path)
    d = runner.defn
    print(f"Loaded {d.name} v{d.version} | model {runner.llm.model} | tools: {', '.join(runner.tool_names) or 'none'}"
          f" | retrieval {d.retrieval.model_dump()}")
    if question:
        print_turn(runner.ask(question))
        return
    print("Type a question (or 'exit').")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        if q:
            print_turn(runner.ask(q))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ForgeAI chat runner (R8): loads any agent definition")
    ap.add_argument("definition", help="e.g. runs/hr_policy/agent_v0.json")
    ap.add_argument("-q", "--question", help="ask one question and exit")
    a = ap.parse_args()
    p = Path(a.definition)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if not p.exists():
        sys.exit(f"definition not found: {a.definition}")
    chat(p, a.question)
