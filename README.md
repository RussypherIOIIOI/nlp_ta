# nlp_ta

Multilingual analysis of text and voice transcripts. nlp_ta takes a call,
meeting or interview transcript, or the audio itself, identifies the
language, redacts personal data, and returns sentiment, entities,
keyphrases, topics, a summary and speaker statistics as one typed result.

## Status

This branch is the rebuild of the original desktop application, which now
lives in [`legacy/`](legacy/) until the rebuild matches it on English. The
rebuild follows the JARVIS Agent Foundry lifecycle:

| Phase | State |
| --- | --- |
| 0. Make main safe | Done in pull request #1 |
| 1. Define | This branch: result schema, language policy, manifest, success criteria, regression cases |
| 2. Build: text core | Next |
| 3. Build: voice | Planned |
| 4. Tune, 5. Evaluate, 6. Deploy, 7. Monitor and place | Planned |

Nothing analyses a transcript yet. What exists is the contract the Build
phase implements against.

## What the Define phase fixes in place

- **The result.** `src/nlp_ta/schema.py` defines `AnalysisResult`, the one
  typed object every interface returns. Its JSON Schema is committed in
  [`schema/analysis_result.schema.json`](schema/analysis_result.schema.json),
  and a test fails if the two drift apart. A stage that did not run for a
  language is empty with a warning, never a made-up neutral score.
- **Languages.** No open models cover every language, so the pipeline
  commits to tiers (`src/nlp_ta/languages.py`). Tier 1 targets English,
  Spanish, French, German, Portuguese, Italian, Japanese, Chinese, Russian,
  Arabic and Hindi; each keeps its place only if it passes the evaluation
  thresholds, and they are validated in the order set in `VALIDATION_ORDER`,
  English first. Other languages get the stages their providers support.
- **The manifest.** [`agent.yaml`](agent.yaml) is the agent's discovery
  record for jarvis-runtime. [`system_prompt.md`](system_prompt.md) is used
  only by the opt-in LLM stages, which receive redacted text.
- **Python 3.12 to 3.15.** Every default component installs on all four, on
  Linux and Windows, and CI requires all four. Five planned components did
  not, and were replaced; [decision 0001](docs/decisions/0001-python-3-15-stack.md)
  records why and what changed.
- **Service address.** The API listens on `127.0.0.1:8002` by default: 8000
  and 8001 belong to insight-agent and research_assistant.
- **Stage status and redaction.** Every result records a status for each
  pipeline stage (`src/nlp_ta/stages.py`), and a skipped or failed stage
  needs a warning, so a stage that found nothing is distinguishable from one
  that never ran. Redaction runs for every language tier, and a result
  without it is rejected.
- **Success criteria.** [`evals/criteria.yaml`](evals/criteria.yaml) lists
  what each later phase must pass. The six model-quality thresholds were
  confirmed on 2026-11-29 and a test pins them; the diarization threshold is
  still proposed.
- **Regression cases.** Every defect reproduced in the review is a case in
  `tests/regression/`. The legacy tests prove each defect exists in the old
  code; the rebuild tests are strict expected failures that Build must turn
  green.

## Development

Requires Python 3.12 to 3.15 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The legacy regression tests need the legacy application's dependencies and
NLTK data, so they are excluded by default:

```
python -m venv .venv-legacy && . .venv-legacy/bin/activate
pip install -r legacy/requirements-dev.txt pydantic pyyaml pytest-socket
python -m pytest -m legacy tests/regression/test_legacy_defects.py
```

After changing a model in `schema.py`, regenerate the committed schema:

```
uv run python -m nlp_ta.schema --write schema/analysis_result.schema.json
```

## Layout

```
src/nlp_ta/        package: schema.py (result contract), languages.py (tier policy)
schema/            committed JSON Schema of AnalysisResult
tests/schema/      contract tests for the schema, language policy, manifest and criteria
tests/regression/  one case per defect found in the review
evals/             success criteria; the evaluation runner arrives in Phase 5
docs/decisions/    architecture decisions, with evidence
agent.yaml         agent manifest
system_prompt.md   prompt for the opt-in LLM stages
legacy/            the original desktop application
```

## Placement

Decided by the owner on 2026-11-29: a slot inside
[agents_of_jarvis](https://github.com/RussypherIOIIOI/agents_of_jarvis) at
`agents_of_jarvis/nlp_ta`, laid out like the `research_assistant` slot. That
means a top-level `nlp_ta/` folder, a CI workflow at
`.github/workflows/nlp-ta.yml` scoped to `nlp_ta/**`, and an `nlp_ta`
service in the monorepo `docker-compose.yml` on port 8002. jarvis-runtime
discovers it through `agent.yaml`.

This repository stays the workbench until the agent meets its Definition of
Done; it then moves into the slot, with its history, in the Monitor and
place phase. Two slot conventions need a deliberate exception then:
`research_assistant` builds on a `python:3.11-slim` image and CI runs 3.12
only, while nlp_ta requires Python 3.12 or later and is tested on 3.12 to
3.15. And because transcripts carry personal data, the compose entry will
publish the port on `127.0.0.1:8002` rather than all host interfaces.

## Build Log

| Date | Who | What |
| --- | --- | --- |
| 2026-11-05 | Claude | Review of `main` at 06591b2 (runtime, security, application layer, stack research) and the overhaul plan |
| 2026-11-28 | Claude | Phase 0: removed the runtime install and TLS bypass (pull request #1, merged by the owner) |
| 2026-11-28 | Claude | Define: legacy move, result schema, language tiers, manifest, criteria, regression cases |
| 2026-11-29 | Owner, Claude | Owner confirmed thresholds, tier 1 languages, Python 3.15 support and port 8002; Claude replaced five components that lack 3.15 support (decision 0001) |
| 2026-11-29 | Owner, Claude | Owner set the diarization threshold to 11.2% strict on VoxConverse v0.3 and chose a slot in agents_of_jarvis; Claude tested pyannote on Python 3.15 (it does not run) and reopened the diarization provider in decision 0001 |
