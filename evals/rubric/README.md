# `evals/rubric/` — the rubric (presence/sourcing) eval

Grades one **Wiki Output File** (WOF) against a campaign **rubric**: does it contain the
sections, entities, PC markings, and footnote-support the rubric requires? Emits **one JSON
result** conforming to `rubric-result.schema.json`.

```bash
python -m evals.rubric <wof_path> [--out result.json] [--votes N] [--no-model] [--rubric PATH]

# grade the golden file with no model calls (offline; every criterion -> skipped):
python -m evals.rubric output/gol-lore-full.md --no-model --out /tmp/rubric.json
```

The JSON prints to stdout (and to `--out` when given); progress + `[REVIEW]` logs go to stderr.

## The "LLM-decides / Python-assembles" split

This eval is **all-model** — every criterion's verdict comes from the judge model — but the
model never sees raw markdown. Python does the narrowing:

- **`parse.py` / `resolve.py`** turn the WOF into a `ParsedWOF` and extract tiny, numbered
  candidate sets: the section titles, a section's entry names, an entry's raw heading + clipped
  body, and (for sourcing) **only the quotes an entry itself cites**.
- **`adjudicator.py`** judges each criterion over those candidates with a tight single-purpose
  prompt, forced JSON, and self-consistency voting (majority over odd `--votes`; a wrong-length
  reply is discarded as an abstain, an all-malformed batch fails closed with `[REVIEW]`, a split
  vote resolves toward the strict label + `[REVIEW]`).
- The model returns **indices** (which WOF section / which entry) and booleans; Python resolves
  the indices back to objects and assembles the items — a fuzzy name the model returns never has
  to be re-parsed. Only a real JSON `true` counts as a positive vote (a string `"false"`/`"no"`
  fails closed), and a `present: true` whose `match` isn't a valid index FAILs with `[REVIEW]`
  rather than passing with nothing mapped.

**Per-entity items** (not per-criterion): the model returns a verdict per required entity, and a
category's required entities are judged in **batches of 20** (one call per batch, each voted on
its own). Every batch sees the section's whole entry list, so a returned `match` still points into
it, and each batch numbers its own required rows from 1. A small judge asked for dozens of answers
in one reply miscounts, and a wrong-length reply is discarded, so one bad count used to fail a
whole category; now it fails closed for its own batch only. Before it does, a batch whose every
vote is malformed is halved and re-asked, up to two levels (20 → 10 → 5), because a smaller re-ask
usually lands: one live run lost a whole batch of 20 locations — 20 false presence fails and 20
sourcing checks quietly `na` — while its neighbours parsed fine. Each failed ask logs a `[REVIEW]`
line quoting the start of the judge's last unusable reply. The log shows the split, e.g.
`rubric presence locations: 53 item(s) in 3 batch(es) (20/20/13)`, and names any failed batch.
Section and PC checks are batched the same way. Player characters get **two** items each
(`pc-stated` + `pc-marked`).

## The result contract

`rubric-result.schema.json` + the Pydantic v2 models in `evals/rubric/models.py` are the source
of truth (a mismatch fails at emit time). It reuses the shared envelope from `evals/common`
(`Status` / `Evidence` / `Item` / `ModelGrader`) and specializes only `summary`:

- **Split sub-scores, no combined score.** `summary` = `{complete, presence, sourcing}`, each
  sub-score an applicable-only `{pass, partial, fail, na, applicable, score, score_display}`.
- **`complete` is run-level and derived** (`skipped == 0`): a degraded run (a check errored to
  `skipped`) reports `complete=false`, never a false "full".
- **IDs are the join key** — every criterion is a dotted `rubric.*` slug (`rubric.sections.*`,
  `rubric.presence.<category>.*`, `rubric.pc-stated.*`, `rubric.pc-marked.*`,
  `rubric.sourcing.<category>.*`); results reference the id, never the prose. The
  `rubric.sourcing.*` prefix buckets an item into sourcing; everything else is presence.

**Reading a result.** The JSON opens with `overview`: one or two sentences on what failed and what
the failures have in common. Python writes the first sentence, the counts (`81 fail; 194 of 275
applicable criteria pass`). When the judge ran, it adds one sentence naming the shared thread
(e.g. every player character lacks the same marker), written from Python's pre-counted groups and
with no digits: Python owns every count, because a judge restating counts misquotes and overclaims
them. Without the judge, or when its reply is unusable (malformed, a run-on, or containing a digit,
after one retry), a template names the largest problem groups instead. `items[]` is ordered
problems-first (`fail`, `partial`, `skipped`, `na`, `pass`) and in id order within each
status. The overview groups items by check and reason (all four PCs failing
`pc-marked` with "no trailing '*' marker" is one group) and tells the judge each group's share
of its whole check, so "every" is only said when it is true. Both live in `evals/common/overview.py`, shared by FC, rubric, and GBF; neither
changes a status or a score.

## The rubric file (`output/rubric.yaml`)

The rubric IS the checklist, so it lives in **gitignored `output/rubric.yaml`** and a **missing
file is a hard error** (not a skip). A fabricated **`example_rubric.yaml`** is committed here as
the schema reference and the offline-test fixture. A bare string coerces to `{name: …}`;
`aliases` covers other names + acceptable alternative phrasings; `pc: true` marks a player
character (under `characters`).

## The model (adjudicator)

Default judge: **Qwen3.8-flash via OpenRouter**, **thinking OFF**, **non-greedy** (temp `0.6`), forced
JSON — the same shared `build_model_client` path as FC, with the `RUBRIC` env prefix:

```
LLM_OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_OPENAI_API_KEY=<your OpenRouter key>
```

and (all optional, swappable) `WIKITIZER_RUBRIC_MODEL`, `WIKITIZER_RUBRIC_TEMPERATURE`,
`WIKITIZER_RUBRIC_VOTES` (default `3`, kept odd).

**Sourcing** feeds the model only an entity's **own cited quotes** and demands a supporting span:
present + backed → pass; present + cites-but-unsupported → fail; present + cites-nothing → fail
(no call); **absent → `na`** (its presence item already failed — don't double-penalize). Each
quote is sent **whole** (flattened to one line, never cut): a quote is the evidence itself, and a
cut can drop the very words that back the claim, even the entity's own name. Sourcing is one
entity per call, so prompts stay small.

**Skipped path:** with `--no-model`, or when the OpenAI-compat credentials are absent, every
criterion is emitted as `skipped` and `complete` is `false` (both sub-scores `0/0`).

## Scope (what this is NOT)

The rubric takes a WOF path + a rubric in and emits one result out. The `wiki.md → wiki-[datetime].md`
rename, cross-eval orchestration, the final-grade synthesizer, and the sibling FC/GBF evals are
separate layers. The result envelope is shared (`eval` discriminates fc/rubric/gbf).

## Tests

Committed in the top-level `tests/` (`tests/test_rubric_*.py`), offline (a per-file
`FakeModelClient` feeds canned JSON). `tests/test_rubric_golden.py` runs `--no-model` over
`output/gol-lore-full.md` (skips when the golden or `output/rubric.yaml` is absent).
`tests/test_rubric_integration.py` (`@pytest.mark.integration`, `skipif LLM_OPENAI_API_KEY` or the
golden/rubric files absent) hits the real judge. The shared scorer's `score_block` is tested in
`tests/test_common_scoring.py`.
