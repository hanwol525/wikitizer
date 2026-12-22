# `evals/fc/` — the FC (Formatting-Checklist) eval

Grades one **Wiki Output File** (WOF) against the structural/formatting conventions the
golden response established — heading depths, inline anchors, kebab-case slugs, resolving
cross-links, footnote shape, `[TBD]`/`*` markers — and emits **one JSON result** conforming
to `fc-result.schema.json`.

```bash
python -m evals.fc <wof_path> [--out result.json] [--votes N] [--no-model]

# grade the golden file, no model calls:
python -m evals.fc output/gol-lore-full.md --no-model --out /tmp/fc.json
```

The JSON prints to stdout (and to `--out` when given); progress + `[REVIEW]` logs go to stderr.

## The "LLM-decides / Python-assembles" split

- **24 mechanical checks** (`fc_lint.py`) run in pure Python — deterministic structural
  linting. Python owns parsing (`evals/common/parse.py`), scoring (`evals/common/scoring.py`),
  and the output contract (the shared envelope models in `evals/common/models.py`; FC's
  `FCResult` + `emit.py` here).
- **3 model checks** run through a small LLM adjudicator (`adjudicator.py`, over the shared
  voting engine `BaseAdjudicator` in `evals/common/adjudicator.py`) on a *tiny
  pre-extracted candidate set* (the model never sees the whole file): `fc.entries.grouping-no-anchor`
  (group label vs an entry that lost its anchor), `fc.list-entries.approx-tilde` (an
  approximate figure given bare: no `~` and no hedge word like "around"), `fc.markers.tbd`
  (an unmarked stub).

**Consistency over one exact convention.** Where the golden made a style choice that has an
equally valid alternative, FC grades *consistency*, not the golden's exact choice:

- `fc.sections.consistent-depth` / `fc.entries.depth`: section headers sit at one consistent
  level, and entries one consistent level below them. Neither has to be exactly one level
  below the title. The parser reads both depths off the document.
- `fc.layout.hr-separators`: `---` before every section passes, and so does no `---` at all.
  Only a mix fails.
- `fc.slugs.non-ascii`: keeping accents in slugs (`skjöldr`) and transliterating them
  (`skjoldr`) both pass. Only a mix fails.
- `fc.slugs.disambiguation`: clashing anchors must be distinct, with a `-N` suffix on all but
  one. A kept leading article (`the-citadel` / `the-citadel-2`) is fine. Each anchor must also be
  a slug of the clashing name, in any style: accents kept or transliterated, or the pipeline's
  own slug (`skjoldr`, `fishchips` for "Fish&Chips"). Unrelated anchors (`foo-2` / `bar-3`) fail.
- `fc.list-entries.anchor-bold`: a bullet entry must open with its `**bold**` name. The anchor
  is optional (the renderer leaves it off entries nothing links to), but if there is one it
  must come first.
- `fc.list-entries.approx-tilde`: a hedge word counts as marking a figure as approximate,
  just like `~`.

**IDs are the join key.** Every criterion is a dotted `fc.*` slug; results reference the id,
never the prose. The authoritative id → prose map lives in `output/patterns-checklist.md` —
the linter hardcodes the ids and never reads the checklist at runtime.

## The result contract

`fc-result.schema.json` + the shared Pydantic v2 envelope models in `evals/common/models.py`
(assembled by FC's `FCResult` in `models.py`, which keeps `FCItem = Item` as a thin alias) are
the source of truth (a mismatch fails at emit time). Status is a **5-value** enum — `pass` / `partial` / `fail` /
`na` / `skipped`:

- **applicable-only denominator:** `applicable = pass + partial + fail` (`na` and `skipped`
  excluded); `score = pass / applicable` (`null` when nothing applies). `partial` scores as a
  fail but is counted separately.
- **`skipped` ⇒ provisional:** any `skipped` item forces `summary.complete = false`, so a run
  with the model disabled is visibly incomplete.

Every item carries `evidence` (terse on a pass, specific — line numbers + the offending value
— on a fail/partial).

**Reading a result.** The JSON opens with `overview`: one or two sentences on what failed and what
the failures have in common. Python writes the first sentence, the counts (`81 fail; 194 of 275
applicable criteria pass`). When the judge ran, it adds one sentence naming the shared thread
(e.g. every player character lacks the same marker), written from Python's pre-counted groups and
with no digits: Python owns every count, because a judge restating counts misquotes and overclaims
them. Without the judge, or when its reply is unusable (malformed, a run-on, or containing a digit,
after one retry), a template names the largest problem groups instead. `items[]` is ordered
problems-first (`fail`, `partial`, `skipped`, `na`, `pass`) and in checklist order within each
status. Both live in `evals/common/overview.py`, shared by FC, rubric, and GBF; neither
changes a status or a score.

## The model (adjudicator)

Default judge: **Qwen3.8-flash via OpenRouter**, **thinking OFF**, **non-greedy** (temp `0.6`;
Qwen3 discourages greedy decoding), forced JSON output. It reuses the pipeline's existing
OpenAI-compat `.env` path — set:

```
LLM_OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_OPENAI_API_KEY=<your OpenRouter key>
```

and (all optional, swappable) `WIKITIZER_FC_MODEL` (default `qwen/qwen3.8-flash` — confirm the
exact provider slug), `WIKITIZER_FC_TEMPERATURE` (default `0.6`), `WIKITIZER_FC_VOTES`
(default `3`, kept odd). Candidates are judged in **batches of 20**, each batch `--votes`
times, and a per-candidate majority is taken. A wrong-length vote is discarded, a batch whose
votes are all malformed is halved and re-asked (up to two levels) and only then fails the check
closed, and a split vote logs `[REVIEW]`. The batching
matters: a flash-sized judge asked for 150 verdicts in one reply miscounts, every vote is
discarded, and the check fails closed without grading anything.

**Skipped path:** with `--no-model`, or when the OpenAI-compat credentials are absent, the 3
model items are emitted as `skipped` and `complete` is `false`.

## Scope (what this is NOT)

FC takes a WOF path in and emits one result out. The `wiki.md → wiki-[datetime].md` rename,
cross-eval orchestration, the final-grade synthesizer, and the sibling rubric/GBF evals are
separate layers. The result envelope is shared (`eval` discriminates fc/rubric/gbf), but only
FC is built here.

**Deferred checklist criteria.** The brief's table defines the FC id set as exactly these 24
mechanical + 3 model checks. A few structural clauses in `output/patterns-checklist.md` are
intentionally **not** implemented (and so are silently "not graded", not passed): cross-section
"see also" parentheticals; reuse of one footnote number per source / no duplicate definitions;
editorial square-bracket insertions inside a quote (`wo[u]ld`); and appending additional sources
after the primary attribution ("Also:" / "See also:"). Add them as new `fc.*` ids if a future
rubric wants them.

## Tests

Committed in the top-level `tests/`, offline (a `FakeModelClient` feeds canned verdicts):
FC-specific tests are `tests/test_fc_*.py`; the shared-infrastructure tests (parse, slugify,
scoring, envelope models, model client, voting engine) are `tests/test_common_*.py`. `tests/test_fc_golden.py` runs the linter over `output/gol-lore-full.md`
(gitignored PII — the test `skipif`s when it's absent) and asserts all 24 mechanical checks
are `pass`/`na` — the acceptance bar. `tests/test_fc_integration.py` (`@pytest.mark.integration`,
`skipif LLM_OPENAI_API_KEY` absent) hits the real judge.
