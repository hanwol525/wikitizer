# `evals/gbf/` — the GBF (Golden-Baseline-File) eval

Grades one **Wiki Output File** (WOF) against the **gold** (`output/gol-lore-full.md`): for the
entries the WOF actually contains, is its **prose faithful in meaning** to the gold, and are its
**History events in the right chronological order**? Emits **one JSON result** conforming to
`gbf-result.schema.json`.

```bash
python -m evals.gbf <wof_path> [--out result.json] [--votes N] [--no-model] [--gold PATH] [--ranks PATH] [--max-workers N]

# grade the golden file with no model calls (offline; every criterion -> skipped):
python -m evals.gbf output/gol-lore-full.md --no-model --out /tmp/gbf.json
```

The per-entity faithfulness calls are independent and network-bound, so they fan out over a thread
pool (`--max-workers`, default **6**; `1` = sequential; also `WIKITIZER_GBF_MAX_WORKERS`). The live
judge is slow per call (~20s on long entries), so the default parallelism is what keeps a full-gold
run in minutes rather than over an hour — results are identical to sequential (items are id-sorted).

The JSON prints to stdout (and to `--out` when given); progress + `[REVIEW]` logs go to stderr.

## The "LLM-decides / Python-assembles" split

GBF is **all-model** and **parses BOTH files** (WOF + gold), but the model never sees raw markdown.
Python does the narrowing and the aggregation:

- **Hybrid pairing (`pair.py`), its own pass before any meaning judgment.** Python locks the
  unambiguous matches (equal anchor slug, then equal normalized name — each *uniqueness-gated*, so a
  certain match never wastes a model call and an ambiguous name never false-locks). Only the residual
  goes to the model (`GbfAdjudicator.pair_residual`, voted), the residual gold entries in **batches of
  20**, each batch numbered from 0 with the whole WOF residual repeated as context. A gold entry with
  no WOF match → `na` faithfulness (an omission is the rubric's job, not GBF's to fail). A batch that
  returns nothing parseable is first halved and re-asked (the shared `BaseAdjudicator` rescue, up to
  two levels); one that still fails leaves only **its** gold entries unjudged (`PairMap.failed_indices` →
  `skipped`, and ordering is skipped since the map is unreliable); the other batches' pairs are kept.
  If two gold entries from **different** batches claim the same WOF entry, the first keeps it and the
  other is recorded in `PairMap.contested_indices` → `skipped` + `[REVIEW]` (neither batch saw the
  other's claim, so it isn't a considered "no match"); contested entries alone don't skip ordering.
  Which entries shared a reply is read off the real batch layout (`ResidualMapping.batch_of`), since
  a rescued batch is narrower than `batch_size`.
  A same-batch conflict is one reply's choice: its loser stays unmatched (`na`), as before. Keeping
  pairing separate means a pairing miss never hides inside a meaning verdict, and ordering reuses the
  same map (zero new calls).
- **Faithfulness (`adjudicator.py`), one gold/WOF pair per call, voted (default 5×).** The judge
  extracts the gold entry's key claims and marks each `affirmed` / `contradicted` / `omitted` in the
  WOF, plus lists WOF-only claims as `extra`. Python case/whitespace-normalizes each verdict, then
  folds each vote to a label (any contradiction → `fail`; any other off-menu or missing verdict →
  the vote abstains; all affirmed → `pass`; else → `partial`), majority-votes the labels (tie/all-malformed →
  `fail` + `[REVIEW]`, strict), and names the offending claims in the evidence. `[EXTRA]` notes are
  **orthogonal to the status** — they surface but never move the score. A WOF statement that
  *cannot* be true of the entity at the same time as the gold (a different species, age, sex or
  kinship, or a different person or role — usually a fact that belongs to another entry, as when a
  player's first-person facts land on the wrong PC) goes in a separate `conflicts` list, and any
  conflict fails the vote like a contradiction, even when the WOF also states the gold fact. Each
  conflict names the gold statement it clashes with and answers `can_both_be_true`; one the judge
  itself calls compatible is dropped. On a hand-labelled set (16 should-fail / 30 should-pass
  judgments, 5 votes) this caught 16/16 with 2 false alarms (the old prompt: 8/16, 0); both false
  alarms were one entry whose possessive kinship the flash judge misreads. It is a separate
  field rather than a looser `contradicted` because loosening the per-claim rule made the judge read
  compatible statements as contradictions; the per-claim wording is unchanged. Each judged item
  records the claim counts behind its detail in `evidence.claims` (affirmed / omitted / contradicted
  / extra / conflicting); `na`, `skipped` and fail-closed items carry none.
- **Ordering (`ordering.py`), pure Python, no model call.** The gold's `{slug: rank}` map is the
  reference; the WOF's History events are mapped to ranks via the pairing map and scored by
  **inversion count** — a pair the WOF orders opposite to the ranks. **Co-temporal events share a
  rank**, so swapping them is not an inversion. The History section is located by *normalized name*
  (so a "Timeline"-titled section still grades). The WOF's own sub-groupings count, matching every
  History shape the renderer emits: an event under **Could Not Place** is *unplaced*, not out of
  order — it is left out of the inversion count and named in the evidence — and when nothing could be
  placed (the renderer then writes a note instead of that subheading) the whole section is unplaced.
  **Every other subheading opens its own block**, compared only within itself: **Undated Events**,
  and each calendar system's `### <System>` section (the renderer orders those by event count, not
  by time). A pair can only invert when its two events have DIFFERENT ranks (co-temporal events
  share one), so the verdict rests on blocks holding such a pair. Fewer than two rankable events in
  total is `na`; fewer than two placed is `fail`; no block holding a pair of different ranks is
  `na`, or `fail` when ranked events were left unplaced; otherwise the inversion count decides, and
  a clean order with an unplaced ranked event is `partial`.

## The result contract

`gbf-result.schema.json` + the Pydantic v2 models in `evals/gbf/models.py` are the source of truth
(a mismatch fails at emit time). It reuses the shared envelope from `evals/common` (`Status` /
`Evidence` / `Item` / `SubScore` / `ModelGrader`) and specializes only `summary`:

- **Split sub-scores, no combined score.** `summary` = `{complete, faithfulness, ordering, claims,
  wof_only?}`; faithfulness and ordering are each an applicable-only `{pass, partial, fail, na,
  applicable, score, score_display}`. Faithfulness and ordering measure different things and are
  never averaged.
- **`claims.recall` is the number to track.** One omitted claim makes an entry `partial`, and the
  gold is richer than any generated wiki, so the item statuses barely move between runs.
  `summary.claims` sums each item's `evidence.claims` into `{entries, affirmed, omitted,
  contradicted, total, recall, conflicting}` with `recall = affirmed / total` (`null` under
  `--no-model`; `conflicting` is outside `total`, since those are not gold claims). It is
  approximate — the judge splits an entry into claims a little differently each time — so compare
  runs graded by the same judge.
- **`wof_only` is a review list, never scored.** The WOF entries no gold entry was paired with
  (`"<Section>: <Name>"`): lore the gold lacks, junk, duplicates left split, or an entry under the
  wrong section. GBF only grades what the gold has, so nothing else surfaces these. Absent when
  pairing never ran or residual pairing failed (some entries were then never compared, so the list
  would be wrong).
- **A `partial` earns HALF credit (GBF-only).** A partial (faithful but abridged — some gold claims
  omitted, none contradicted — or a nearly-ordered timeline) is not a meaning contradiction, so
  `score = (pass + 0.5·partial) / applicable` and `score_display` shows the weighted numerator
  (`"7.5/10"`; integer like `"3/4"` when there are no partials). The unweighted `pass/partial/fail`
  counts stay visible. This is GBF's own `evals/gbf/scoring.py`; FC and rubric keep `partial = fail`
  via the untouched shared `score_block`.
- **`complete` is run-level and derived** (`skipped == 0`): a degraded run reports `complete=false`.
- **IDs are the join key** — `gbf.faithfulness.<gold-entry-slug>` (one per gold entry, the universe)
  + the single `gbf.ordering`.
- **Item status vocabulary is the shared 5-value enum** (`pass/partial/fail/na/skipped`); the
  per-claim `affirmed/contradicted/omitted` verdicts live only inside a faithfulness item's evidence,
  never as a status.

**Reading a result.** The JSON opens with `overview`: one or two sentences on what failed and what
the failures have in common. Python writes the first sentence, the counts (`81 fail; 194 of 275
applicable criteria pass`). When the judge ran, it adds one sentence naming the shared thread
(e.g. every player character lacks the same marker), written from Python's pre-counted groups and
with no digits: Python owns every count, because a judge restating counts misquotes and overclaims
them. Without the judge, or when its reply is unusable (malformed, a run-on, or containing a digit,
after one retry), a template names the largest problem groups instead. `items[]` is ordered
problems-first (`fail`, `partial`, `skipped`, `na`, `pass`) and in id order within each
status. A faithfulness item is grouped by its verdict (a contradiction, a conflicting
wrong-entity statement, omitted claims, a grader failure, or no strict majority across the votes),
since its detail is its own claim list, and the judge sees the claims
without their gold spans or `[EXTRA]` notes. Both live in `evals/common/overview.py`, shared by FC, rubric, and GBF; neither
changes a status or a score.

## The reference files

Both are **gitignored campaign content** and **hard-error-if-missing** (they ARE the reference):

- **Gold:** `output/gol-lore-full.md` — the same reference the FC/rubric golden tests lean on.
- **Ranks:** `output/gbf_event_ranks.yaml` — `{gold-event-slug: rank}`; co-temporal events share a
  rank; rank-less events (e.g. under "Could Not Place") are excluded. A fabricated
  **`example_event_ranks.yaml`** is committed here as the schema reference + offline test fixture.

## The model (adjudicator)

Default judge: **Qwen3.8-flash (`qwen/qwen3.8-flash`)** — a newer Qwen replacing the deprecated
`qwen/qwen3-8b` (cheap, fast enough, and expected to clear the bake-off's contradiction-recall floor;
re-run the bake-off to confirm). It reaches the model over the same shared OpenAI-compat gateway
(OpenRouter is OpenAI-compatible), so there is **no new client** — just the model string:

```
LLM_OPENAI_BASE_URL=https://openrouter.ai/api/v1
LLM_OPENAI_API_KEY=<your OpenRouter key>
# unset -> qwen/qwen3.8-flash (the built-in default)
```

For a **drift-safe longitudinal eval**, pin a dated slug (never a `-latest` redirect) so the judge
can't drift between runs — e.g. DeepSeek V4 Pro:

```
WIKITIZER_GBF_MODEL=deepseek/deepseek-v4-pro-0813   # PINNED optional override
```

and (all optional, swappable) `WIKITIZER_GBF_TEMPERATURE`, `WIKITIZER_GBF_VOTES` (default **5** —
GBF runs hotter than the other evals; faithfulness is the fuzziest judgment).

**Skipped path:** with `--no-model`, or when the OpenAI-compat credentials are absent, every
criterion is emitted as `skipped` and `complete` is `false` (both sub-scores `0/0`).

## The validation set (the eval-of-the-eval)

`tests/fixtures/gbf/` holds a small **hand-labeled adversarial set** — WOF variants derived from the
gold with a *known* expected grade (`faithful` / `contradictions` / `omissions` / `reordered` /
`wrong_entity`) plus `expected.yaml`. `wrong_entity` is the failure the pipeline actually produces:
an entry that states every gold fact correctly AND carries another entry's facts (Kriggy also "a
90-year-old dwarf bodyguard"; Skjöldr cast as the prince) -- both labeled `fail`. `tests/test_gbf_bakeoff.py` (`@pytest.mark.integration`) runs candidate judges over
it and reports agreement with the labels + vote stability. This is how the judge is chosen and how
the ranks are proven before the eval is trusted.

Faithfulness agreement is scored **fail-aware**: the fixtures are abridged paraphrases of the rich
real gold, so a faithful judge legitimately returns `partial` (omitted gold claims) where a label
optimistically says `pass`. Since `pass` and `partial` are one "faithful, no contradiction" class and
only `fail` is distinct, the asserted number measures what actually matters — does the judge catch
contradictions and not hallucinate them. The strict 3-way exact-match agreement and the `partial↔pass`
"slips" are printed for calibration but never fail the build; ordering (deterministic) must stay
perfect. Since the fail-aware bar alone is clearable by a contradiction-blind judge (~20 "ok" vs 4
"fail"), the bake-off **also** asserts a **contradiction-recall floor**: the best candidate must flag
every entry labeled `fail`. Last run (with `wrong_entity`, votes=5): both `qwen/qwen3.8-flash` and
`deepseek-v4-pro` scored 24/24 fail-aware, recall 4/4, 0 false fails.

## Scope (what this is NOT)

GBF takes a WOF path + the gold/ranks in and emits one result out. Cross-eval orchestration and the
final-grade synthesizer are separate layers; the result envelope is shared (`eval` discriminates
fc/rubric/gbf).

## Tests

Committed in the top-level `tests/` (`tests/test_gbf_*.py`), offline (a per-file `FakeModelClient`
feeds canned JSON). `tests/test_gbf_golden.py` runs `--no-model` over `output/gol-lore-full.md`
(skips when the golden or `output/gbf_event_ranks.yaml` is absent). `tests/test_gbf_integration.py`
and `tests/test_gbf_bakeoff.py` (`@pytest.mark.integration`, `skipif LLM_OPENAI_API_KEY` absent) hit
the real judge. The §1 promotions (`SubScore` → `evals/common/models.py`, the record-voting engine →
`BaseAdjudicator`) are guarded by the unchanged FC + rubric suites.
