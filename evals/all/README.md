# `evals/all/` — the concurrent cross-eval runner

Runs all three evals — **FC** (formatting), **rubric** (presence/sourcing), and **GBF**
(faithfulness/ordering) — over one Wiki Output File **simultaneously**, on a `ThreadPoolExecutor`.
They're independent and network-bound (model calls), so fanning them out turns wall-clock from
*sum(FC, rubric, GBF)* into *max(FC, rubric, GBF)*.

```bash
python -m evals.all <wof_path> [--out-dir output] [--votes N] [--no-model]
                    [--rubric PATH] [--gold PATH] [--ranks PATH]
                    [--max-workers N] [--only fc,rubric,gbf]

# grade the latest wiki run with all three, offline (no spend, every model check -> skipped):
python -m evals.all output/wiki.md --no-model
```

Each eval writes its own `<out-dir>/<eval>-<wof>.json` (e.g. `output/fc-wiki.json`,
`rubric-wiki.json`, `gbf-wiki.json`) and a combined summary table prints to stdout, each eval's
score line followed by its result's opening `overview` (see `evals/common/overview.py`). It is **pure
composition** — it does **not** change the three evals and it does **not** combine their scores (the
final-grade synthesizer is a separate future layer).

## What it does

- **Fans out over a thread pool** (`evals/all/runner.py:run_all`): one outer worker per selected eval.
  Each worker (`_job_fc` / `_job_rubric` / `_job_gbf`) loads that eval's own prereqs, resolves its own
  votes, builds its own model client, and calls its `grade_file`.
- **Degrade-never-abort:** any per-eval failure (a missing `output/rubric.yaml`, a bad WOF, a dead
  client) is caught into that eval's `EvalOutcome.error` and logged `[REVIEW]`; the other evals still
  run and write. The CLI exits **0** when every selected eval produced a result, else **1**.
- **Votes:** `--votes` overrides all evals; unset, each keeps its own default (FC/rubric **3**, GBF
  **5**), still env-overridable per eval (`WIKITIZER_<EVAL>_VOTES`).

## Concurrency note (nested pools)

GBF already fans its faithfulness calls out over an **inner** pool (`--max-workers`, default 6). So
peak concurrency is ~FC(1) + rubric(1) + GBF(6) ≈ **8** OpenRouter calls. If a provider rate-limits
(429s), lower `--max-workers` (it throttles GBF's inner width; the outer pool stays one-per-eval).

## Prerequisites

- **FC:** none beyond the WOF (its 24 mechanical checks run even under `--no-model`).
- **rubric:** `output/rubric.yaml` (the checklist).
- **GBF:** `output/gol-lore-full.md` (gold) + `output/gbf_event_ranks.yaml` (ranks).
- **Model runs (not `--no-model`):** `LLM_OPENAI_BASE_URL` / `LLM_OPENAI_API_KEY` in `.env` (the shared
  OpenAI-compat gateway); the default judge is Qwen for all three.

## Maintenance

`_job_*` deliberately **re-implements each eval's `__main__` setup** (prereq-load + votes-resolve +
client-build) — calling `main()` would only yield an exit code + stdout, not the `Result` objects the
outcomes need. Each `_job_*` is a **verbatim mirror** of its eval's `__main__`. **If an eval's
`__main__` changes how it builds its client / resolves votes / loads prereqs, update the matching
`_job_*` too.**

## Tests

Committed offline tests: `tests/test_all_runner.py` (fan-out, degrade, selection, write paths, votes
resolution, summary shape — fake jobs/writers, no network) and `tests/test_all_cli.py` (arg parsing,
`--only` validation, exit codes with `run_all` monkeypatched).
