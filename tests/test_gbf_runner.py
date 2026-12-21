"""Tests for evals/gbf/runner.py -- end-to-end grading + the degrade paths. Fully offline (a
content-routing FakeModelClient answers pairing vs faithfulness calls; ordering is pure Python)."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals.common.models import Status
from evals.common.overview import OVERVIEW_SYSTEM
from evals.common.parse import parse_wof
from evals.gbf.runner import grade

_NOW = datetime(2026, 9, 23, 14, 32, 10, tzinfo=timezone.utc)

_RANKS = {"ev-a": 1, "ev-b": 2}

_GOLD = """# Gold

## Locations

### <a id="aldenburg"></a>Aldenburg

A town in the north, ruled by Baron Aldric.

### <a id="citadel"></a>Citadel

An ancient fortress that anchors the world's dating.

## History

- <a id="ev-a"></a>**Event A** — the first age.
- <a id="ev-b"></a>**Event B** — the second age.
"""


def _claim(text, verdict, span=""):
    return {"claim": text, "verdict": verdict, "span": span}


def _affirmed():
    return json.dumps({"claims": [_claim("core fact", "affirmed", "same fact")], "extra": []})


def _contradicted():
    return json.dumps({"claims": [_claim("ruled by Baron Aldric", "contradicted",
                                         "ruled by a council")], "extra": []})


class RoutingFake:
    model = "fake/deepseek"; provider = "openrouter"; temperature = 0.6; thinking = False; base_url = None

    def __init__(self, pair_reply=None, faith_by_name=None, faith_default=None,
                 raise_on_pair=False, raise_faith_names=()):
        self.pair_reply = pair_reply
        self.faith_by_name = faith_by_name or {}
        self.faith_default = faith_default or _affirmed()
        self.raise_on_pair = raise_on_pair
        self.raise_faith_names = tuple(raise_faith_names)
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        if "GOLD entries (unmatched)" in user:              # residual pairing call
            if self.raise_on_pair:
                raise RuntimeError("pair boom")
            return self.pair_reply if self.pair_reply is not None else json.dumps({"results": []})
        for nm in self.raise_faith_names:                   # faithfulness call
            if f"GOLD entry: {nm!r}" in user:
                raise RuntimeError("faith boom")
        for nm, rep in self.faith_by_name.items():
            if f"GOLD entry: {nm!r}" in user:
                return rep
        return self.faith_default


def _by_id(result):
    return {it.id: it for it in result.items}


def test_happy_path_grades_all(tmp_path):
    gold = parse_wof(_GOLD)
    fake = RoutingFake(faith_by_name={"Citadel": _contradicted()})   # rest default-affirmed
    result = grade(_GOLD, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW)
    items = _by_id(result)
    # WOF == gold here: everything locks by anchor -> NO residual pairing call.
    assert not any("GOLD entries (unmatched)" in u for _s, u in fake.calls)
    assert items["gbf.faithfulness.aldenburg"].status == Status.PASS
    assert items["gbf.faithfulness.citadel"].status == Status.FAIL
    assert items["gbf.faithfulness.ev-a"].status == Status.PASS
    assert items["gbf.ordering"].status == Status.PASS
    assert result.summary.faithfulness.score_display == "3/4"     # aldenburg/ev-a/ev-b pass, citadel fail
    assert result.summary.ordering.score_display == "1/1"
    assert result.summary.complete is True


def test_no_model_all_skipped():
    gold = parse_wof(_GOLD)
    result = grade(_GOLD, "wof.md", gold, _RANKS, votes=1, use_model=False, now=_NOW)
    assert all(it.status == Status.SKIPPED for it in result.items)
    assert result.summary.complete is False
    assert result.summary.faithfulness.score_display == "0/0"
    assert result.summary.ordering.score_display == "0/0"


def test_absent_entity_is_na():
    # A WOF missing Citadel entirely: no residual WOF entry to match it -> na (not fail).
    wof = ("# WOF\n\n## Locations\n\n### <a id=\"aldenburg\"></a>Aldenburg\n\nA town.\n\n"
           "## History\n\n- <a id=\"ev-a\"></a>**Event A** — first.\n"
           "- <a id=\"ev-b\"></a>**Event B** — second.\n")
    gold = parse_wof(_GOLD)
    fake = RoutingFake()
    result = grade(wof, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW)
    items = _by_id(result)
    assert items["gbf.faithfulness.citadel"].status == Status.NA
    assert "absent" in items["gbf.faithfulness.citadel"].evidence.detail


def test_degraded_pairing_skips_faithfulness_and_ordering():
    # A WOF whose entries neither anchor- nor name-match the gold -> everything is residual; the
    # pairing call errors -> all faithfulness skipped + ordering skipped + complete False.
    wof = ("# WOF\n\n## Locations\n\n### <a id=\"xyz\"></a>Xyzabad\n\nA far city.\n\n"
           "## History\n\n- <a id=\"qqq\"></a>**Some Battle** — long ago.\n")
    gold = parse_wof(_GOLD)
    fake = RoutingFake(raise_on_pair=True)
    result = grade(wof, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW)
    items = _by_id(result)
    assert all(items[f"gbf.faithfulness.{s}"].status == Status.SKIPPED
               for s in ("aldenburg", "citadel", "ev-a", "ev-b"))
    assert items["gbf.ordering"].status == Status.SKIPPED
    assert result.summary.complete is False
    assert result.summary.wof_only is None          # never-judged entries are not "wiki-only"


def test_degraded_single_faithfulness_skips_only_that_item():
    gold = parse_wof(_GOLD)
    fake = RoutingFake(raise_faith_names=("Citadel",))
    result = grade(_GOLD, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW)
    items = _by_id(result)
    assert items["gbf.faithfulness.citadel"].status == Status.SKIPPED
    assert "[REVIEW]" in items["gbf.faithfulness.citadel"].evidence.detail
    assert items["gbf.faithfulness.aldenburg"].status == Status.PASS   # others proceed
    assert items["gbf.ordering"].status == Status.PASS
    assert result.summary.complete is False


def test_parallel_equals_sequential():
    # Concurrency must change nothing but wall-clock: the same WOF graded with 1 vs 6 workers yields
    # identical items (id -> status). The RoutingFake is content-routed, so it's order-independent.
    gold = parse_wof(_GOLD)
    seq = grade(_GOLD, "wof.md", gold, _RANKS, votes=1,
                model_client=RoutingFake(faith_by_name={"Citadel": _contradicted()}),
                now=_NOW, max_workers=1)
    par = grade(_GOLD, "wof.md", gold, _RANKS, votes=1,
                model_client=RoutingFake(faith_by_name={"Citadel": _contradicted()}),
                now=_NOW, max_workers=6)
    assert {it.id: it.status for it in seq.items} == {it.id: it.status for it in par.items}
    assert seq.summary.faithfulness.score_display == par.summary.faithfulness.score_display


def test_per_entity_error_under_parallelism_skips_only_that_item():
    gold = parse_wof(_GOLD)
    fake = RoutingFake(raise_faith_names=("Citadel",))
    result = grade(_GOLD, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW, max_workers=6)
    items = _by_id(result)
    assert items["gbf.faithfulness.citadel"].status == Status.SKIPPED
    assert items["gbf.faithfulness.aldenburg"].status == Status.PASS   # others still graded
    assert items["gbf.ordering"].status == Status.PASS
    assert result.summary.complete is False


def test_result_schema_valid():
    jsonschema = pytest.importorskip("jsonschema")
    from evals.gbf.emit import result_to_json
    schema_path = Path(__file__).resolve().parent.parent / "gbf-result.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    gold = parse_wof(_GOLD)
    result = grade(_GOLD, "wof.md", gold, _RANKS, votes=1, model_client=RoutingFake(), now=_NOW)
    jsonschema.validate(json.loads(result_to_json(result)), schema)


def test_non_ascii_entity_slug_builds_valid_id_and_schema():
    # A non-ASCII entity name (Skjöldr Aldvarðr) must flow through faithfulness id-building + schema
    # validation: the slug PRESERVES non-ASCII letters and the id pattern was widened to admit it.
    jsonschema = pytest.importorskip("jsonschema")
    from evals.gbf.emit import result_to_json
    gold_md = ("# Gold\n\n## Characters\n\n### <a id=\"skjöldr-aldvarðr\"></a>Skjöldr Aldvarðr\n\n"
               "A dwarf of the Aldward family, bodyguard to the prince.\n\n"
               "## History\n\n- <a id=\"ev-a\"></a>**Event A** — the first age.\n"
               "- <a id=\"ev-b\"></a>**Event B** — the second age.\n")
    gold = parse_wof(gold_md)
    result = grade(gold_md, "wof.md", gold, _RANKS, votes=1, model_client=RoutingFake(), now=_NOW)
    assert "gbf.faithfulness.skjöldr-aldvarðr" in {it.id for it in result.items}
    schema = json.loads((Path(__file__).resolve().parent.parent / "gbf-result.schema.json")
                        .read_text(encoding="utf-8"))
    jsonschema.validate(json.loads(result_to_json(result)), schema)


# --- batched residual pairing in a full grade -------------------------------------- #
# Aldenburg and Citadel are renamed, so both go to the residual; the History events still lock.
_RENAMED_WOF = ("# WOF\n\n## Locations\n\n### <a id=\"aldenborg\"></a>Aldenborg\n\nA northern town.\n\n"
                "### <a id=\"old-citadel\"></a>The Old Citadel\n\nAn old fortress.\n\n"
                "## History\n\n- <a id=\"ev-a\"></a>**Event A** — the first age.\n"
                "- <a id=\"ev-b\"></a>**Event B** — the second age.\n")


class PairByGoldFake(RoutingFake):
    """Answers each one-row residual batch by the gold entry it names; faithfulness as RoutingFake."""

    def __init__(self, pair_by_gold, **kw):
        super().__init__(**kw)
        self.pair_by_gold = pair_by_gold

    def complete(self, system, user):
        if "GOLD entries (unmatched)" in user:
            self.calls.append((system, user))
            for name, reply in self.pair_by_gold.items():
                if f"\n0. {name}  ::" in user:
                    return reply
            return "unrouted"
        return super().complete(system, user)


def _one_row(wof_index):
    return json.dumps({"results": [{"gold_index": 0, "wof_index": wof_index}]})


def test_failed_residual_batch_skips_only_its_entry_and_ordering(monkeypatch):
    from evals.gbf.adjudicator import GbfAdjudicator
    monkeypatch.setattr(GbfAdjudicator, "batch_size", 1)
    fake = PairByGoldFake({"Aldenburg": _one_row(0), "Citadel": "no json at all"})
    result = grade(_RENAMED_WOF, "wof.md", parse_wof(_GOLD), _RANKS, votes=1, model_client=fake, now=_NOW)
    items = _by_id(result)
    assert items["gbf.faithfulness.aldenburg"].status == Status.PASS     # its batch parsed
    assert items["gbf.faithfulness.citadel"].status == Status.SKIPPED
    assert "pairing errored" in items["gbf.faithfulness.citadel"].evidence.detail
    assert items["gbf.faithfulness.ev-a"].status == Status.PASS
    assert items["gbf.ordering"].status == Status.SKIPPED                # residual_failed -> no map
    assert result.summary.complete is False
    assert result.summary.wof_only is None          # The Old Citadel was never judged against Citadel


def test_contested_entry_is_skipped_but_ordering_still_runs(monkeypatch):
    from evals.gbf.adjudicator import GbfAdjudicator
    monkeypatch.setattr(GbfAdjudicator, "batch_size", 1)
    # Both renamed locations claim WOF #0 (Aldenborg) from different batches: Aldenburg keeps it.
    fake = PairByGoldFake({"Aldenburg": _one_row(0), "Citadel": _one_row(0)})
    result = grade(_RENAMED_WOF, "wof.md", parse_wof(_GOLD), _RANKS, votes=1, model_client=fake, now=_NOW)
    items = _by_id(result)
    assert items["gbf.faithfulness.aldenburg"].status == Status.PASS
    citadel = items["gbf.faithfulness.citadel"]
    assert citadel.status == Status.SKIPPED                               # not a false na
    assert "[REVIEW]" in citadel.evidence.detail and "another pairing batch" in citadel.evidence.detail
    assert items["gbf.ordering"].status == Status.PASS                    # contested alone: still judged
    assert result.summary.complete is False
    # Every gold row was judged, so the list stands: The Old Citadel lost no comparison.
    assert result.summary.wof_only.entries == ["Locations: The Old Citadel"]


class OverviewRoutingFake(RoutingFake):
    """RoutingFake, plus a scripted sentence for the overview call."""

    def __init__(self, sentence, **kw):
        super().__init__(**kw)
        self.sentence = sentence

    def complete(self, system, user):
        if system == OVERVIEW_SYSTEM:
            self.calls.append((system, user))
            return json.dumps({"overview": self.sentence})
        return super().complete(system, user)


def test_the_judge_writes_the_overview_and_the_failure_leads_the_items():
    gold = parse_wof(_GOLD)
    fake = OverviewRoutingFake("Only the Citadel contradicts the gold.",
                               faith_by_name={"Citadel": _contradicted()})
    result = grade(_GOLD, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW)
    assert result.items[0].id == "gbf.faithfulness.citadel"
    assert result.overview == ("1 fail; 4 of 5 applicable criteria pass. "
                               "Only the Citadel contradicts the gold.")
    overview_calls = [u for s, u in fake.calls if s == OVERVIEW_SYSTEM]
    assert len(overview_calls) == 1 and "ruled by Baron Aldric" in overview_calls[0]


# --- claim totals + the unpaired-WOF review list (schema 1.2) ----------------------- #

def test_summary_carries_claim_recall_and_the_unpaired_wof_entries():
    wof = _GOLD.replace("## History", "### <a id=\"biggus\"></a>Biggus 2.0\n\nA joke.\n\n## History")
    gold = parse_wof(_GOLD)
    fake = RoutingFake(faith_by_name={"Citadel": _contradicted()},
                       pair_reply=json.dumps({"results": []}))
    result = grade(wof, "wof.md", gold, _RANKS, votes=1, model_client=fake, now=_NOW)
    claims = result.summary.claims
    # Aldenburg, Citadel, Event A, Event B: 3 affirmed (one claim each) + Citadel's 1 contradicted
    assert (claims.entries, claims.affirmed, claims.contradicted, claims.total) == (4, 3, 1, 4)
    assert claims.recall == 0.75
    assert result.summary.wof_only.count == 1
    assert result.summary.wof_only.entries == ["Locations: Biggus 2.0"]


def test_no_model_run_has_no_claims_recall_and_no_unpaired_list():
    gold = parse_wof(_GOLD)
    result = grade(_GOLD, "wof.md", gold, _RANKS, use_model=False, now=_NOW)
    assert result.summary.claims.recall is None and result.summary.claims.entries == 0
    assert result.summary.wof_only is None
