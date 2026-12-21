# wikitizer
Wikitizer reads a group chat in which friends have been inventing a fictional world together
and turns it into an organized wiki of that world's places, people, groups, objects and history.
A chain of AI agents pulls the facts out of casual conversation, merges duplicates and puts
events in order, and every fact is footnoted with the exact chat message it came from. It is
meant as a free alternative to paid worldbuilding sites such as WorldAnvil.

It needs an Anthropic API key, an OpenRouter API key, or both (see [Running it](#running-it)).

## How it works
The input is a group chat exported with
[imessage-exporter](https://github.com/ReagentX/imessage-exporter). The output is one
markdown wiki (`output/wiki.md` by default). Nine agents do the language work; everything
around them is plain Python.

1. **Parse** (Python). Each export becomes a list of messages, with every sender resolved to
   a real name through `config/speaker_map.json`.
2. **Noise filter** (1 agent; Claude Haiku by default). Labels every message `lore`,
   `mechanic`, `noise` or `ambiguous`. Only `lore` and `ambiguous` go on, so the expensive
   agents never read table talk.
3. **Extract** (6 agents in parallel; Claude Sonnet by default): Locations, Characters,
   History, Organizations, Items, and People & Cultures. Every fact must cite a chat message,
   and Python checks that the quoted text really appears in that message, dropping the fact
   if not. Batches never mix two source files, so every fact can be traced to one file.
4. **Reconcile** (1 agent; Claude Opus by default), in three passes:
   - **Dedup** within each type. Python first merges certain cases (identical names, "the
     Citadel"/"Citadel", the declared player characters), then the agent decides which of
     the remaining entries are the same thing. Python does the actual merging, so a fact is
     never reworded on the way.
   - **Cross-type resolution**: one thing extracted under two types (a people also filed as
     a place) is kept under the right type and its facts folded in. A realm that is both a
     place and a governing body keeps both pages.
   - **Timeline ordering**: the agent reads each stated date into a sortable key and places
     undated events relative to dated ones; Python assigns the positions. Each calendar
     system gets its own timeline, and `--current-year` resolves dates like "200 years ago".
5. **Prose** (1 agent; Claude Sonnet by default). Python first replaces each player's name
   with their character's name, so the agent never mixes up a person and their character.
   The agent then copyedits each entry's facts into a paragraph: it may smooth and
   de-duplicate, but not add or reassign anything. If it fails, the raw facts are used.
6. **Render** (Python). Writes the markdown wiki:
   - **Cross-links**: the first mention of another entry's name or alias becomes a link to
     it. There is no fuzzy matching, so a near-miss stays plain text rather than becoming a
     wrong link.
   - **Footnotes**: each entry ends with footnote numbers, and a list at the end of the wiki
     gives each one's verbatim quote, speaker and source file.
   - **Player characters**: each declared PC's heading gets a trailing `*`, and its entry opens
     with "X is (player)'s player character." This needs a player map: a run without one marks
     no one, because without the map who is a PC is only the model's guess. (`--no-player-map`
     only lets a run proceed without a map; if `config/player_map.json` exists it is still used.)
7. **Restricted copy** (optional). `--exclude-sources dm.txt` also writes
   `output/wiki_restricted.md`, a players' copy without anything known only from `dm.txt`.
   Entries lose the facts, quotes, aliases and names that only that file supports. History is
   re-extracted without the file, so a secret can't leak into an event description.

If a stage fails, the run continues with less: a missing section, unmerged duplicates, or
unordered events, each logged with a `[REVIEW]` tag. The one exception is the noise filter: if
it fails, the run stops, rather than sending the whole unfiltered chat to the extractors.

The models above are the defaults. Each role can be pointed at another model, including
OpenRouter models, in `.env` (see `.env.example`).

## Evaluation
`evals/` holds three graders that score one generated wiki against a hand-written gold wiki
for the same campaign. The gold wiki and the campaign checklist are private (gitignored);
results are JSON that follows `fc-result.schema.json`, `rubric-result.schema.json` and
`gbf-result.schema.json`.

| Grader | What it checks | How |
| --- | --- | --- |
| `evals/fc` | **Formatting**: the title, sections, entries, anchors, links, footnotes and list conventions follow the gold wiki's style | 24 deterministic Python checks, plus 3 judgment calls by an LLM |
| `evals/rubric` | **Presence and sourcing**: the required sections, entities and player-character markings exist, and each entity's own cited quotes actually back it up | LLM judge; Python first narrows each question to a short numbered list |
| `evals/gbf` | **Faithfulness and event order** against the gold wiki: does each entry say the same thing, and are History events in the right order? | Python pairs entries it can match with certainty and the LLM pairs the rest. The LLM marks each gold claim affirmed, contradicted or omitted. Order is counted in Python as rank inversions |

Anything that can be checked mechanically is checked in Python. The judgment calls go to an
LLM judge (by default `qwen/qwen3.8-flash` through OpenRouter) that votes several times
(3 for fc and rubric, 5 for gbf), and the majority answer counts. `--no-model` skips the judge:
those checks are marked `skipped` and the result is flagged incomplete.

```bash
python -m evals.fc output/wiki.md                          # formatting
python -m evals.rubric output/wiki.md                      # presence + sourcing
python -m evals.gbf output/wiki.md                         # faithfulness + order
python -m evals.all output/wiki.md --out-dir output/evals  # all three at once, in parallel
```

`evals.all` runs the three graders concurrently, writes one JSON file per grader, and prints a
summary table. If one grader fails, the other two still run.

Separately, `evals/extract_ab.py` tests a model swap: it runs the six extractors twice over the
same filtered messages, once with the trusted model and once with a cheaper candidate, and
reports how many entities and quotes each run kept. It makes paid API calls on your real logs
and is not part of the test suite.

```bash
python -m evals.extract_ab --logs logs/          # pick the candidate with --candidate <model>
```

## Testing
```bash
pytest
```
The default run is offline and makes no API calls (every LLM is faked). On Python 3.14 it
currently reports **1,600+ passed, 22 deselected**. The 22 deselected tests make real, paid API
calls and run only when asked for: `pytest -m integration` (they need the keys in `.env`).

## Running it
Two config files must be built **before** the pipeline (they're the ground-truth anchors for
speaker attribution and player↔character identity), so the run is a short, ordered sequence:

**0. Setup.** Wikitizer needs **Python 3.14** (not 3.15 yet: some pinned dependencies don't
support it). Create a virtualenv on it, install the dependencies, and put your key in `.env`.

macOS (the `python3` that ships with macOS is too old; install Python 3.14 first):
```bash
python3.14 -m venv --clear venv
source venv/bin/activate
pip install -r requirements.txt
```

Windows (install Python 3.14 first, e.g. `pymanager install 3.14` with the Python install manager), in PowerShell:
```powershell
py -3.14 -m venv --clear venv
venv\Scripts\activate
pip install -r requirements.txt
```
- If PowerShell refuses to run `activate` ("running scripts is disabled on this system"), run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again. Don't skip
  activating: without it, `pip` installs into a different Python.
- PowerShell and cmd don't expand `logs/*.txt` in the commands below. Put
  `(Get-ChildItem logs\*.txt).FullName` in its place, or use Git Bash, where the commands work
  as written (activate with `source venv/Scripts/activate`).

`--clear` empties an existing `venv/` first, so rebuilding an old one leaves nothing of the
previous Python behind. On a fresh clone it changes nothing.

Then the key (on Windows, create `.env` in an editor instead, saved as UTF-8, not "UTF-8 with BOM"):
```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env      # an OpenRouter backend uses LLM_OPENAI_BASE_URL + LLM_OPENAI_API_KEY instead; see .env.example
```

**1. Build the speaker map** (contact/handle → real name) from your
[imessage-exporter](https://github.com/ReagentX/imessage-exporter) TXT exports (`imessage-exporter -f txt ...`),
written to the default `config/speaker_map.json`:
```bash
python scripts/build_imessage_speaker_map.py logs/*.txt -o config/speaker_map.json
```

**2. Build the player map** — REQUIRED. Declare each player's character(s): main name (the
heading), an optional last name (paired with the main + alias names for recognition, so
"Kriggy", "Krigius", "Kriggy Krieger", "Krigius Krieger" all fold to one page — and added to a
PC headed by its bare main name, so "Aerin" renders as "Aerin Wakestrider"), optional
aliases, and pronouns (default they/them). A player may have more than one PC; non-players
(the DM, a guest) are skippable. Written to `config/player_map.json`:
```bash
python scripts/build_player_map.py
```

**3. Run the pipeline** (the pipeline refuses to run without a player map — or pass
`--no-player-map` to opt out):
```bash
python main.py --files logs/*.txt                                   # the full wiki
python main.py --files logs/*.txt --exclude-sources dm.txt          # + a restricted copy with dm.txt's secrets hidden
```

### CLI flags (`main.py`)
| Flag | Meaning | Example |
| --- | --- | --- |
| `--files` | **Required.** The chat-log file(s) to ingest (shell globs work). | `--files logs/*.txt` |
| `--output` | Where the full wiki is written (default `output/wiki.md`). | `--output output/gol.md` |
| `--exclude-sources` | Source filename(s) whose secrets are hidden from a SECOND restricted doc (a players' copy). Bare filenames. | `--exclude-sources dm.txt` |
| `--speaker-map` | Path to the speaker map (default `config/speaker_map.json`). | `--speaker-map config/sm.json` |
| `--player-map` | Path to the declared-party map (default `config/player_map.json`). | `--player-map config/party.json` |
| `--current-year` | Present-day in-world year, to resolve relative dates ("200 years ago"). | `--current-year 1424` |
| `--cache` | Reuse cached LLM responses for identical extractor/noise calls (gitignored `.llm_cache/`); cheap re-runs while debugging. | `--cache` |
| `--no-player-map` | Opt out of the REQUIRED player map (party-less/test run; PCs may duplicate or mis-attribute). | `--no-player-map` |
| `--confirm-players` | After the run, interactively assign a player to each discovered PC and save it back to `--player-map`; takes effect next run. Only the player is rewritten — each character's `main_name`/`last_name`/`aliases`/`pronouns` are preserved. (The step-2 builder is still the richer path for building one from scratch.) | `--confirm-players` |

## Input format
The pipeline ingests **imessage-exporter TXT exports** — the structured TXT the [imessage-exporter](https://github.com/ReagentX/imessage-exporter) CLI writes (`imessage-exporter -f txt ...`). Each message carries its sender on its own line, so speaker attribution is exact (no alignment guessing) and reactions/attachments/receipts are stripped structurally. The exporter's own messages (`Me`) map to the `"exporter"` key in `config/speaker_map.json`; if you export with `--custom-name`, add that name to the speaker map. Phone-number handles match E.164 speaker-map keys even when prettily formatted.

## Still to do
- Entity names aren't escaped for markdown, so a name containing `*`, `_`, `[` or a backtick
  breaks its heading.
- No combined grade yet: the three graders each report their own scores.
- Input from RCS/SMS exports, Discord exports, and plain notes documents.
- A GUI.
