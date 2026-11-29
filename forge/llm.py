"""Provider wrapper for every LLM call in ForgeAI.

One OpenAI-compatible client serves both Groq and Ollama. Features:
  * temperature 0 by default (reproducible runs)
  * JSON mode + Pydantic validation: one repair retry, then a logged, loud failure
  * API-level retries with backoff for rate limits / timeouts / 5xx
  * token accounting per client and globally (for reports and budget early-stop)
  * prompts are loaded from prompts/*.md, never hard-coded
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
load_dotenv(ROOT / ".env")

T = TypeVar("T", bound=BaseModel)
Role = Literal["agent", "judge"]

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODELS = {
    "groq": {"agent": "openai/gpt-oss-20b", "judge": "qwen/qwen3.8-27b"},
    "ollama": {"agent": "llama3.1:8b", "judge": "qwen2.5:7b"},
}


class LLMValidationError(RuntimeError):
    """The model failed to produce schema-valid JSON after the repair retry."""


class QuotaExhausted(RuntimeError):
    """Provider asked us to wait far longer than a per-minute burst: a daily/plan quota is spent."""


MAX_RETRY_WAIT = float(os.getenv("FORGE_MAX_RETRY_WAIT", "120"))


# ---------------------------------------------------------------- helpers
def load_prompt(name: str, **variables: Any) -> str:
    """Load prompts/<name>.md and fill {{var}} placeholders. Missing vars raise."""
    path = PROMPTS_DIR / (name if name.endswith(".md") else f"{name}.md")
    text = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace("{{" + key + "}}", str(value))
    leftover = re.findall(r"\{\{(\w+)\}\}", text)
    if leftover:
        raise KeyError(f"prompt '{name}' has unfilled variables: {sorted(set(leftover))}")
    return text


def estimate_tokens(text: str) -> int:
    """Rough fallback (~4 chars/token) when the provider returns no usage."""
    return max(1, len(text) // 4)


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating think-tags, fences and stray prose."""
    cleaned = _THINK_RE.sub("", text or "").strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if starts and end > min(starts):
            return json.loads(cleaned[min(starts) : end + 1])
        raise


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    validation_failures: int = 0
    estimated_calls: int = 0  # calls where the provider gave no usage numbers

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, prompt: int, completion: int, estimated: bool) -> None:
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.estimated_calls += int(estimated)

    def as_dict(self) -> dict[str, int]:
        return {**asdict(self), "total_tokens": self.total_tokens}


GLOBAL_USAGE = Usage()  # summed across every client in the process


# ---------------------------------------------------------------- client
class LLMClient:
    def __init__(
        self,
        role: Role = "agent",
        model: str | None = None,
        provider: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout: float = 90.0,
        max_api_retries: int = 4,
        log_path: str | Path | None = None,
    ) -> None:
        self.role = role
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).strip().lower()
        if self.provider not in DEFAULT_MODELS:
            raise ValueError(f"LLM_PROVIDER must be 'groq' or 'ollama', got '{self.provider}'")

        if self.provider == "groq":
            env_key = "JUDGE_MODEL" if role == "judge" else "AGENT_MODEL"
            base_url = GROQ_BASE_URL
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key or api_key.startswith("gsk_your"):
                raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        else:
            env_key = "OLLAMA_JUDGE_MODEL" if role == "judge" else "OLLAMA_AGENT_MODEL"
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            api_key = "ollama"

        self.model = model or os.getenv(env_key) or DEFAULT_MODELS[self.provider][role]
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_api_retries = max_api_retries
        self.usage = Usage()
        log = log_path or os.getenv("FORGE_LLM_LOG")
        self.log_path = (ROOT / log) if log and not Path(log).is_absolute() else (Path(log) if log else None)
        # max_retries=0: we do our own retries so they are visible and logged
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)

    # ---- provider quirks
    def _extra_body(self) -> dict[str, Any]:
        if self.provider != "groq":
            return {}
        m = self.model.lower()
        if "gpt-oss" in m:
            return {"reasoning_effort": "low"}  # fast; reasoning goes to a separate field
        if "qwen" in m:
            return {"reasoning_format": "hidden"}  # keep <think> out of the JSON content
        return {}

    def _log(self, record: dict[str, Any]) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "provider": self.provider, "model": self.model, "role": self.role, **record}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _retry_after(err: Exception) -> float | None:
        resp = getattr(err, "response", None)
        headers = getattr(resp, "headers", None) or {}
        value = headers.get("retry-after") if hasattr(headers, "get") else None
        try:
            return float(value) if value else None
        except ValueError:
            return None

    # ---- raw chat
    def chat(self, messages: list[dict[str, str]], json_mode: bool = False,
             tag: str = "", max_tokens: int | None = None) -> str:
        """Single completion with API-level retries. Returns the text content."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        extra = self._extra_body()

        started = time.time()
        attempt = 0
        while True:
            try:
                resp = self.client.chat.completions.create(**kwargs, extra_body=extra or None)
                break
            except BadRequestError as e:
                if extra:  # provider rejected a reasoning param -> retry once without it
                    self._log({"event": "dropped_extra_body", "tag": tag, "extra": extra, "error": str(e)[:300]})
                    extra = {}
                    continue
                raise
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError) as e:
                attempt += 1
                if attempt > self.max_api_retries:
                    self._log({"event": "api_error", "tag": tag, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                    raise
                wait = self._retry_after(e) or min(2 ** attempt * 2, 30)
                if isinstance(e, RateLimitError) and wait > MAX_RETRY_WAIT:
                    self._log({"event": "quota_exhausted", "tag": tag, "retry_after_s": wait})
                    raise QuotaExhausted(
                        f"{self.provider} asked to wait {wait:.0f}s on {self.model}: the daily/plan token quota is "
                        f"used up. Check https://console.groq.com/settings/limits, upgrade the plan, or switch "
                        f"AGENT_MODEL/JUDGE_MODEL in .env, then re-run.") from e
                print(f"[llm] {type(e).__name__} on {self.model}; retry {attempt}/{self.max_api_retries} in {wait:.0f}s",
                      file=sys.stderr)
                time.sleep(wait)

        content = (resp.choices[0].message.content or "") if resp.choices else ""
        u = getattr(resp, "usage", None)
        if u and getattr(u, "prompt_tokens", None) is not None:
            p, c, est = int(u.prompt_tokens or 0), int(u.completion_tokens or 0), False
        else:
            p = estimate_tokens("".join(m.get("content", "") for m in messages))
            c, est = estimate_tokens(content), True
        self.usage.add(p, c, est)
        GLOBAL_USAGE.add(p, c, est)
        self._log({"event": "call", "tag": tag, "json_mode": json_mode, "prompt_tokens": p,
                   "completion_tokens": c, "estimated": est, "latency_s": round(time.time() - started, 2)})
        return content

    # ---- validated JSON
    def complete_json(self, messages: list[dict[str, str]], schema: type[T], tag: str = "",
                      max_tokens: int | None = None) -> T:
        """Call in JSON mode and validate against `schema`.
        On failure: one repair retry with the error fed back; then log and raise LLMValidationError."""
        contract = load_prompt("json_contract", schema=json.dumps(schema.model_json_schema(), ensure_ascii=False))
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] = msgs[0]["content"].rstrip() + "\n\n" + contract
        else:
            msgs.insert(0, {"role": "system", "content": contract})

        raw, last_err = "", None
        for attempt in (1, 2):
            try:
                raw = self.chat(msgs, json_mode=True, tag=tag, max_tokens=max_tokens)
                return schema.model_validate(extract_json(raw))
            except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as e:
                last_err = e
            except BadRequestError as e:  # Groq: 400 json_validate_failed when output isn't JSON
                msg = str(e)
                if not any(k in msg for k in ("json_validate_failed", "failed_generation", "called a tool",
                                              "tool_use_failed")):
                    raise  # Groq 400s for non-JSON or a native tool call are treated as invalid output
                last_err = e
            if attempt == 1:
                msgs = msgs + [
                    {"role": "assistant", "content": (raw or "(empty reply)")[:4000]},
                    {"role": "user", "content": load_prompt("json_repair", error=str(last_err)[:1500])},
                ]

        self.usage.validation_failures += 1
        GLOBAL_USAGE.validation_failures += 1
        self._log({"event": "validation_failure", "tag": tag, "schema": schema.__name__,
                   "error": str(last_err)[:1500], "raw": (raw or "")[:2000]})
        raise LLMValidationError(f"[{tag or schema.__name__}] invalid {schema.__name__} after 1 retry: {last_err}")

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self.client.models.list().data)


# ---------------------------------------------------------------- smoke test
if __name__ == "__main__":
    class _Smoke(BaseModel):
        capital: str
        population_millions: float
        confidence: Literal["low", "medium", "high"]

    agent = LLMClient("agent")
    judge = LLMClient("judge")
    print(f"provider={agent.provider}  agent={agent.model}  judge={judge.model}")

    available = set(agent.list_models())
    for c in (agent, judge):
        status = "OK" if c.model in available else "NOT FOUND - pick another from the list below"
        print(f"  {c.role:<5} model {c.model}: {status}")
    if not {agent.model, judge.model} <= available:
        print("Available models:\n  " + "\n  ".join(sorted(available)))
        sys.exit(1)

    msgs = [{"role": "system", "content": "You are a precise assistant."},
            {"role": "user", "content": load_prompt("smoke_test")}]
    for c in (agent, judge):
        out = c.complete_json(msgs, _Smoke, tag="smoke")
        print(f"  {c.role:<5} -> {out.model_dump_json()}")
    print("usage:", GLOBAL_USAGE.as_dict())
    print("LLM smoke test PASSED")
