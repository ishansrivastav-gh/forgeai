# ForgeAI: the agent that builds agents

![Python 3.11](https://img.shields.io/badge/python-3.11-blue) ![LLM: Groq open models](https://img.shields.io/badge/LLM-Groq%20open%20models-orange) [![repo](https://img.shields.io/badge/github-ishansrivastav--gh%2Fforgeai-black)](https://github.com/ishansrivastav-gh/forgeai)

ForgeAI takes a **one-paragraph brief and a folder of documents** and, without a human in the loop, builds a document-grounded assistant, writes its own test set, judges the assistant, diagnoses the failures, applies targeted fixes, and hands back an honest report.

Built for the OceanAI Jr. GenAI Engineer assignment. **Demo video:** _<https://drive.google.com/file/d/1jSpBhBIgj8A8ITdxlp_ihyXununhnGIh/view?usp=sharing>_

---

## How it works

```mermaid
flowchart LR
    B[Brief + doc folder] --> I[R1 Intake<br/>≤5 questions<br/>interactive / answers file / --auto]
    I --> G[R2 Groundability guard<br/>quote must exist in docs]
    G -->|gaps -> refuse| A[R3 Agent generator<br/>prompt + retrieval + tools + contract]
    A --> E[R4 Eval generator<br/>≥20 cases from the docs]
    E --> J[R5 Judge<br/>deterministic checks + LLM groundedness]
    J --> O[R6 Optimizer<br/>classify -> one targeted patch -> re-run -> revert if no gain]
    O --> J
    O --> R[R7 REPORT.md + agent_final.json]
    R --> C[R8 Chat runner<br/>loads any definition]
```

The core idea: **every stage runs on a small open model, so every stage is checked by code.**
- Every LLM output is validated with Pydantic, gets one repair retry, and is then logged as a failure.
- The groundability guard must quote its evidence, and the quote is verified against the documents.
- Eval key facts must exist in their source chunk, or the case is dropped.
- Tools proposed by the LLM must pass deterministic gates (no CSV means no `csv_lookup`; no weather in the brief means no `weather`).
- Refusal rules for every gap are injected by code, so a weak model cannot leave them out.

## Requirements map

| # | Requirement | Where | Status |
|---|---|---|---|
| R1 | Intake interviewer (≤5 questions, 3 modes) | `forge/intake.py`, `prompts/intake_*.md` | Done |
| R2 | Groundability guard | `forge/groundability.py` | Done: catches the planted gap in both demos |
| R3 | Agent generator + tool selection | `forge/generator.py` | Done |
| R4 | Eval generator (answerable, cross-doc, ambiguous, out-of-scope, tool) | `forge/evalgen.py`, `prompts/evalgen_*.md` | Done |
| R5 | Judge with bias defences | `forge/judge.py`, `forge/matching.py` | Done |
| R6 | Critic–optimizer loop (max 3 iterations, logged, revert on no gain) | `forge/optimizer.py` | Implemented; live run incomplete (see Results) |
| R7 | Honest report | `forge/report.py` -> `runs/*/REPORT.md` | Done |
| R8 | Generic chat runner | `forge/runner.py`, `cli.py chat` | Done |
| R9 | Two demos, artifacts committed | `runs/hr_policy/`, `runs/ship_spares/` | Partial (see Results) |

Stretch goals built into the CLI: a **human checkpoint** (`--approve`, to approve or edit the requirements before generation) and a **token budget early stop** (`--budget`).

## Quick start (Windows, Python 3.11)

```powershell
git clone https://github.com/ishansrivastav-gh/forgeai.git
cd forgeai
py -3.11 -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env      # then put your Groq key in .env
python -m forge.llm         # smoke test: checks both models exist and return valid JSON
```

## Commands

```powershell
python cli.py run data/hr_policy --auto              # full factory, unattended
python cli.py run <folder> --brief "..." --auto      # an unseen brief + folder
python cli.py run data/hr_policy --approve           # interactive intake + human checkpoint
python cli.py chat runs/hr_policy/agent_final.json   # chat with any generated agent
python cli.py eval runs/hr_policy --agent agent_v0.json
python cli.py optimize runs/hr_policy                # R6 loop on an existing run
python cli.py report runs/hr_policy                  # rebuild REPORT.md
python cli.py handcheck runs/hr_policy               # hand-check 10 judge verdicts
```

A folder can be `data/<name>/` (with the brief in `BRIEF.md` next to a `docs/` folder) or any folder of `.pdf`, `.md`, `.txt` and `.csv` files plus `--brief`.

**Runtime:** on Groq's free tier, a full run (24 evals × baseline + 3 optimizer iterations) takes close to an hour because of the per-minute and daily token limits. For a quick demo use `--max-iters 1`.

## Design choices

- **Models:** Groq's OpenAI-compatible API, with Ollama as a switchable local backend (`LLM_PROVIDER=ollama`).
  - Agent: `openai/gpt-oss-20b`. The originally planned `llama-3.1-8b-instant` was shut down on Groq's free tier in August 2026.
  - Judge: `qwen/qwen3.8-27b`. It is a deliberately **different model family** from the agent, to avoid self-preference.
- **Retrieval:** hybrid BM25 (`rank_bm25`) + MiniLM embeddings, score = α·dense + (1−α)·BM25. That gives the optimizer four real levers: `chunk_size`, `overlap`, `top_k`, `alpha`.
- **Tools:** the agent plans 0–3 tool calls as JSON, and code runs only the tools attached to that agent. Tools available: CSV lookup, a safe AST calculator, open-meteo weather, current date.
- **Output contract:** `{answer, citations[{doc, chunk_id}], refused, confidence}`. Citations are checked against the chunks that were actually retrieved.
- **Judge:** deterministic checks run first (contract, refusal, expected-source citation, key-fact coverage with numeric matching). Then an LLM checks groundedness claim by claim. Bias defences:
  - a different model family from the agent (self-preference)
  - one answer at a time, with no pairwise comparison (position bias)
  - answers truncated to a fixed length (verbosity bias)
  - temperature 0, and the judge never sees which agent version answered

  Final verdict = deterministic checks AND judge.
- **Optimizer:** each failure is classified deterministically as a retrieval miss, wrong refusal, hallucination or prompt defect. Only the dominant category gets one targeted patch: a retrieval parameter change, or one prompt section rewritten from 3 failing examples. A patch that does not raise the score is reverted. Every attempt is logged with a diff to `iter_logs.jsonl`.
- **Prompts:** every prompt lives in `prompts/*.md`, and every run artifact in `runs/<name>/`.

## Demo runs and results

| Demo | Brief | Planted gap | Tools chosen | Result |
|---|---|---|---|---|
| `hr_policy` | HR policy Q&A for shore staff (3 policy PDFs) | income tax (TDS) | `current_date` (no weather, no CSV) | Baseline **91.7% (22/24)**; see `runs/hr_policy/REPORT.md` |
| `ship_spares` | Spare-parts procurement (catalogue CSV + supplier terms) | customs duty at Indian ports | `csv_lookup`, `calculator` | Requirements, gap check and agent generated; scoring not completed |

Both planted gaps were caught by the groundability guard and are refused by the agents.

The two HR baseline failures are real ones:
- **A06, prompt defect:** the answer left out the laundry-rule wording.
- **T01, hallucination:** a date calculation the judge found unsupported.

**What is not finished, and why.** The optimizer loop is implemented and was tested end to end offline with a scripted model. Its first live iteration on HR stopped when the free-tier daily token quota on the agent model ran out; the wrapper detects this (`QuotaExhausted`) and stops instead of hanging. As a result:
- there is no live optimizer score improvement to show yet
- the ship-spares eval scores were not completed before the deadline

With a paid tier or a reset quota, `python cli.py optimize runs/hr_policy` and `python cli.py optimize runs/ship_spares` complete both.

Synthetic data and the prompts used to make it: `data/*/SYNTH_PROMPT.md`.

## Known limitations

- The eval set is generated from the same documents by an LLM, so it shares the generator's blind spots.
- Key-fact matching is lexical and numeric. A correct paraphrase can count as a miss, and a coincidental number as a hit.
- The judge is itself a small open model; its agreement should be hand-checked (`cli.py handcheck`).
- Retrieval parameters are tuned on this eval set only.
- Free-tier rate limits make full runs slow.

## Repo layout

```
forge/      llm.py, schemas.py, ingest.py, retrieval.py, intake.py, groundability.py, generator.py,
            tools/, evalgen.py, judge.py, matching.py, optimizer.py, report.py, runner.py, pipeline.py
prompts/    every prompt as a .md file
data/       hr_policy/ and ship_spares/: BRIEF.md, SYNTH_PROMPT.md, docs/
runs/       all generated artifacts: requirements, groundability, agent_v*.json, evals, scorecards, REPORT.md
cli.py      command line (Typer)
```
