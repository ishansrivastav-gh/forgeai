"""Pydantic models for every ForgeAI artifact.

LLM-facing models are lenient on input (small models return "a, b" where we
want ["a", "b"], or "high" where we want 0.9) but strict on what they store.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

M = TypeVar("M", bound=BaseModel)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _to_list(v: Any) -> list:
    """None -> [], 'a; b' / 'a, b' / 'a\\nb' -> ['a','b'], scalar -> [scalar]."""
    if v is None:
        return []
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        for sep in ("\n", ";", ","):
            if sep in s:
                return [p.strip(" -*\t") for p in s.split(sep) if p.strip(" -*\t")]
        return [s]
    if isinstance(v, (list, tuple, set)):
        return list(v)
    return [v]


class Base(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


# =============================================================== R1 intake
class IntakeQuestions(Base):
    """LLM output: clarifying questions (hard cap 5)."""
    questions: list[str] = Field(default_factory=list, description="At most 5 clarifying questions")

    @field_validator("questions", mode="before")
    @classmethod
    def _cap(cls, v: Any) -> list[str]:
        return [str(q).strip() for q in _to_list(v) if str(q).strip()][:5]


class Assumption(Base):
    question: str
    answer: str
    source: Literal["user", "auto", "answers_file"] = "auto"


class Requirements(Base):
    name: str = Field(description="short slug, e.g. hr_policy")
    brief: str = ""
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list, description="topics the docs cannot support (filled by R2)")
    created_at: str = Field(default_factory=now_iso)

    @field_validator("must_answer_topics", "must_refuse_topics", "gaps", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return [str(x).strip() for x in _to_list(v) if str(x).strip()]


class AutoAnswers(Base):
    """LLM output in --auto mode: one best-assumption answer per question, same order."""
    answers: list[str] = Field(default_factory=list)

    @field_validator("answers", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [a.get("answer", "") if isinstance(a, dict) else str(a) for a in v]
        return [str(x) for x in _to_list(v)]


class RequirementsDraft(Base):
    """LLM output: the requirement fields (name, brief, assumptions are filled in by code)."""
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)

    @field_validator("must_answer_topics", "must_refuse_topics", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return [str(x).strip() for x in _to_list(v) if str(x).strip()]


# =============================================================== R2 groundability
Support = Literal["SUPPORTED", "PARTIAL", "UNSUPPORTED"]


class TopicVerdict(Base):
    """LLM output for one topic."""
    verdict: Support
    evidence_quote: str = ""
    source_doc: str = ""
    chunk_id: str = ""
    reason: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _upper(cls, v: Any) -> str:
        return str(v).strip().upper()

    @field_validator("chunk_id", mode="before")
    @classmethod
    def _str(cls, v: Any) -> str:
        return "" if v is None else str(v)


class TopicCheck(TopicVerdict):
    topic: str
    quote_verified: bool = False  # deterministic: quote really appears in the chunk
    final_verdict: Support = "UNSUPPORTED"  # after deterministic downgrade


class GroundabilityReport(Base):
    requirements_name: str
    topics: list[TopicCheck] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=now_iso)


# =============================================================== R3 agent definition
class RetrievalParams(Base):
    chunk_size: int = Field(800, ge=100, le=4000, description="characters per chunk")
    overlap: int = Field(120, ge=0, le=1000)
    top_k: int = Field(5, ge=1, le=20)
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="weight on embeddings; 1-alpha on BM25")

    @model_validator(mode="after")
    def _overlap_lt_chunk(self) -> "RetrievalParams":
        if self.overlap >= self.chunk_size:
            self.overlap = self.chunk_size // 5
        return self


ToolName = Literal["csv_lookup", "calculator", "weather", "current_date"]


class ToolChoice(Base):
    name: ToolName
    justification: str = ""
    requirement: str = Field("", description="which requirement/topic needs this tool")


class ToolSelection(Base):
    """LLM output: proposed tools (before deterministic gates). Unknown names are dropped."""
    tools: list[ToolChoice] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _find_list(cls, data: Any) -> Any:
        """Accept the list under any key ("selected_tools", "tool_calls"...) or bare."""
        if isinstance(data, list):
            return {"tools": data}
        if isinstance(data, dict) and "tools" not in data:
            for v in data.values():
                if isinstance(v, list):
                    return {"tools": v}
        return data

    @field_validator("tools", mode="before")
    @classmethod
    def _known(cls, v: Any) -> list:
        known = {"csv_lookup", "calculator", "weather", "current_date"}
        out = []
        for t in _to_list(v):
            if isinstance(t, str):
                t = {"name": t}
            if isinstance(t, dict):
                name = str(t.get("name", "")).strip().lower().replace(" ", "_")
                name = next((k for k in known if name.startswith(k)), name)  # "weather_api" -> weather
                if name in known:
                    out.append({**t, "name": name})
        return out


class ToolCallPlan(Base):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("args", mode="before")
    @classmethod
    def _args(cls, v: Any) -> dict:
        return v if isinstance(v, dict) else {}


class ToolPlan(Base):
    """LLM output at chat time: which tool calls (0-3) to run before answering."""
    calls: list[ToolCallPlan] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _find_list(cls, data: Any) -> Any:
        """Accept the list under any key ("selected_tools", "tool_calls"...) or bare."""
        if isinstance(data, list):
            return {"calls": data}
        if isinstance(data, dict) and "calls" not in data:
            for v in data.values():
                if isinstance(v, list):
                    return {"calls": v}
        return data


class SystemPromptSections(Base):
    role: str
    scope: str
    refusal_rules: str
    grounding_rules: str
    format_rules: str

    @field_validator("role", "scope", "refusal_rules", "grounding_rules", "format_rules", mode="before")
    @classmethod
    def _join(cls, v: Any) -> str:
        if isinstance(v, (list, tuple)):
            return "\n".join(f"- {str(x).strip()}" for x in v if str(x).strip())
        if isinstance(v, dict):
            return "\n".join(f"- {k}: {x}" for k, x in v.items())
        return str(v or "").strip()

    SECTION_ORDER: ClassVar[tuple[str, ...]] = ("role","scope", "refusal_rules", "grounding_rules", "format_rules")

    def render(self) -> str:
        titles = {"role": "ROLE", "scope": "SCOPE", "refusal_rules": "REFUSAL RULES",
                  "grounding_rules": "GROUNDING & CITATION RULES", "format_rules": "OUTPUT FORMAT"}
        return "\n\n".join(f"## {titles[k]}\n{getattr(self, k).strip()}" for k in self.SECTION_ORDER)


class OutputContract(Base):
    format: Literal["json"] = "json"
    fields: dict[str, str] = Field(default_factory=lambda: {
        "answer": "string - the reply to the user",
        "citations": "list of {doc, chunk_id} actually used",
        "refused": "bool - true if the question is out of scope or unsupported",
        "confidence": "float 0..1",
    })
    citations_required: bool = True


class Citation(Base):
    doc: str
    chunk_id: str = ""

    @field_validator("chunk_id", mode="before")
    @classmethod
    def _str(cls, v: Any) -> str:
        return "" if v is None else str(v)


_CONF_WORDS = {"low": 0.3, "medium": 0.6, "med": 0.6, "high": 0.9}


class AgentReply(Base):
    """What the agent LLM must return on every turn (the output contract)."""
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    refused: bool = False
    confidence: float = Field(0.5, ge=0.0, le=1.0)

    @field_validator("citations", mode="before")
    @classmethod
    def _cits(cls, v: Any) -> list:
        out = []
        for c in _to_list(v):
            out.append({"doc": c, "chunk_id": ""} if isinstance(c, str) else c)
        return out

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v: Any) -> float:
        if isinstance(v, str):
            s = v.strip().lower().rstrip("%")
            if s in _CONF_WORDS:
                return _CONF_WORDS[s]
            v = float(s)
        v = float(v)
        return v / 100 if v > 1 else v

    @field_validator("refused", mode="before")
    @classmethod
    def _bool(cls, v: Any) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in {"true", "yes", "1"}
        return bool(v)


class AgentAnswer(AgentReply):
    """AgentReply plus what the runner did (tool calls are recorded by code, not the model)."""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)


class AgentDefinition(Base):
    name: str
    version: int = 0
    description: str = ""
    data_dir: str = Field("", description="folder of source documents, relative to repo root")
    system_prompt: SystemPromptSections
    retrieval: RetrievalParams = Field(default_factory=RetrievalParams)
    tools: list[ToolChoice] = Field(default_factory=list)
    dropped_tools: list[dict[str, str]] = Field(default_factory=list, description="tools removed by gates + why")
    output_contract: OutputContract = Field(default_factory=OutputContract)
    gaps: list[str] = Field(default_factory=list)
    agent_model: str = ""
    created_at: str = Field(default_factory=now_iso)


# =============================================================== R4 evals
CaseType = Literal["answerable", "out_of_scope", "edge", "tool"]


class EvalCase(Base):
    id: str
    type: CaseType
    question: str
    should_refuse: bool = False
    expected_sources: list[str] = Field(default_factory=list, description="doc names; 2 for cross-doc edge cases")
    key_facts: list[str] = Field(default_factory=list)
    expected_tool: str | None = None
    source_chunk_ids: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("expected_sources", "key_facts", "source_chunk_ids", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return [str(x).strip() for x in _to_list(v) if str(x).strip()]


class GeneratedCase(Base):
    """LLM output for one generated case (ids/sources are filled in by code)."""
    excerpt: str = Field("", description="id of the excerpt the question is about, e.g. E2")
    question: str
    key_facts: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("key_facts", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return [str(x).strip() for x in _to_list(v) if str(x).strip()]


class GeneratedCases(Base):
    cases: list[GeneratedCase] = Field(default_factory=list)


class CrossDocCase(Base):
    """LLM output: one question that needs BOTH excerpts."""
    question: str
    facts_a: list[str] = Field(default_factory=list)
    facts_b: list[str] = Field(default_factory=list)

    @field_validator("facts_a", "facts_b", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        return [str(x).strip() for x in _to_list(v) if str(x).strip()]


class QuestionList(Base):
    """LLM output: a plain list of questions (out-of-scope, rephrasings)."""
    questions: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _find_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"questions": data}
        if isinstance(data, dict) and "questions" not in data:
            for v in data.values():
                if isinstance(v, list):
                    return {"questions": v}
        return data

    @field_validator("questions", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> list[str]:
        out = []
        for x in _to_list(v):
            q = x.get("question", "") if isinstance(x, dict) else x
            if str(q).strip():
                out.append(str(q).strip())
        return out


class EvalSet(Base):
    agent_name: str
    cases: list[EvalCase] = Field(default_factory=list)
    dropped: list[dict[str, str]] = Field(default_factory=list, description="invalid cases + reason")
    created_at: str = Field(default_factory=now_iso)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.cases:
            out[c.type] = out.get(c.type, 0) + 1
        return out


# =============================================================== R5 judge
FailureCategory = Literal["none", "retrieval_miss", "wrong_refusal", "hallucination", "prompt_defect"]


class ClaimVerdict(Base):
    claim: str
    supported: bool

    @field_validator("supported", mode="before")
    @classmethod
    def _bool(cls, v: Any) -> bool:
        if isinstance(v, str):
            return v.strip().lower() in {"true", "yes", "1", "supported"}
        return bool(v)


class GroundednessVerdict(Base):
    """LLM-judge output: binary per-claim rubric."""
    claims: list[ClaimVerdict] = Field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return all(c.supported for c in self.claims)

    @property
    def unsupported(self) -> list[str]:
        return [c.claim for c in self.claims if not c.supported]


class JudgeResult(Base):
    case_id: str
    case_type: CaseType
    passed: bool
    contract_ok: bool
    refusal_ok: bool
    citation_ok: bool
    fact_coverage: float = Field(0.0, ge=0.0, le=1.0)
    grounded: bool | None = None  # None = judge not run (e.g. correct refusal)
    unsupported_claims: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    failure_category: FailureCategory = "none"
    answer_preview: str = ""
    notes: str = ""


# =============================================================== R6 / R7 loop + report
class IterationLog(Base):
    iteration: int
    category_targeted: FailureCategory
    change_diff: str
    reason: str
    failures_targeted: list[str] = Field(default_factory=list, description="case ids")
    score_before: float
    score_after: float
    reverted: bool = False
    tokens: int = 0
    timestamp: str = Field(default_factory=now_iso)


class SectionRewrite(Base):
    """LLM output: new text for one system-prompt section (R6 prompt patches)."""
    text: str

    @field_validator("text", mode="before")
    @classmethod
    def _join(cls, v: Any) -> str:
        if isinstance(v, (list, tuple)):
            return "\n".join(f"- {str(x).strip()}" for x in v if str(x).strip())
        return str(v or "").strip()


class Scorecard(Base):
    agent_name: str
    iteration: int
    agent_version: int
    n_cases: int
    n_passed: int
    overall: float = Field(description="percent 0..100")
    per_type: dict[str, float] = Field(default_factory=dict, description="pass % per case type")
    failure_counts: dict[str, int] = Field(default_factory=dict)
    judge_agreement: float | None = None
    tokens_used: int = 0
    created_at: str = Field(default_factory=now_iso)


# =============================================================== IO helpers
def save_json(obj: BaseModel | list[BaseModel], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [o.model_dump(mode="json") for o in obj] if isinstance(obj, list) else obj.model_dump(mode="json")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(cls: type[M], path: str | Path) -> M:
    return cls.model_validate_json(Path(path).read_text(encoding="utf-8-sig"))


# =============================================================== self-test
if __name__ == "__main__":
    import tempfile

    req = Requirements(name="hr_policy", scope="HR policy Q&A for shore staff", audience="shore staff",
                       tone="friendly, concise", must_answer_topics="leave; travel expenses; code of conduct",
                       must_refuse_topics=None)
    assert req.must_answer_topics == ["leave", "travel expenses", "code of conduct"], req.must_answer_topics
    assert IntakeQuestions(questions=[f"q{i}" for i in range(9)]).questions == ["q0", "q1", "q2", "q3", "q4"]

    ans = AgentAnswer.model_validate({"answer": "20 days", "citations": ["leave_policy.md"],
                                      "refused": "false", "confidence": "high"})
    assert ans.confidence == 0.9 and ans.refused is False and ans.citations[0].doc == "leave_policy.md"

    assert RetrievalParams(chunk_size=200, overlap=500).overlap == 40  # auto-fixed overlap

    agent = AgentDefinition(
        name="hr_policy", data_dir="data/hr_policy",
        system_prompt=SystemPromptSections(role="HR assistant", scope="leave, travel, conduct",
                                           refusal_rules="refuse payroll tax", grounding_rules="cite docs",
                                           format_rules="JSON contract"),
        tools=[ToolChoice(name="current_date", justification="leave date maths", requirement="leave")],
    )
    with tempfile.TemporaryDirectory() as d:
        p = save_json(agent, Path(d) / "agent_v0.json")
        assert load_json(AgentDefinition, p) == agent

    gv = GroundednessVerdict.model_validate({"claims": [{"claim": "a", "supported": "yes"},
                                                        {"claim": "b", "supported": False}]})
    assert not gv.grounded and gv.unsupported == ["b"]
    print(agent.system_prompt.render()[:80].replace("\n", " | "), "...")
    print("schemas self-test PASSED")
