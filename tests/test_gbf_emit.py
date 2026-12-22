"""Tests for evals/gbf/emit.py -- assembly + serialization. Fully offline."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals.common.models import Engine, Evidence, Item, Status
from evals.gbf.emit import (
    OVERVIEW_SPEC,
    build_result,
    result_to_json,
    write_result,
)

_NOW = datetime(2026, 9, 23, 14, 32, 10, tzinfo=timezone.utc)
_MODEL_CFG = dict(name="deepseek/deepseek-v4-pro-0813", provider="openrouter", temperature=0.6,
                  thinking=False, votes=5, endpoint=None)


def _items():
    return [
        Item(id="gbf.faithfulness.aldenburg", engine=Engine.MODEL, status=Status.PASS,
             evidence=Evidence(detail="all claims affirmed")),
        Item(id="gbf.ordering", engine=Engine.MODEL, status=Status.PASS,
             evidence=Evidence(detail="0 inversions")),
    ]


def test_model_grader_always_present():
    result = build_result("w.md", _items(), _NOW, _MODEL_CFG)
    assert len(result.graders) == 1
    assert result.graders[0].engine == "model"
    assert result.graders[0].name == "deepseek/deepseek-v4-pro-0813"


def test_result_to_json_readds_both_nullable_scores():
    items = [
        Item(id="gbf.faithfulness.x", engine=Engine.MODEL, status=Status.NA, evidence=Evidence(detail="d")),
        Item(id="gbf.ordering", engine=Engine.MODEL, status=Status.NA, evidence=Evidence(detail="d")),
    ]
    result = build_result("w.md", items, _NOW, _MODEL_CFG)
    data = json.loads(result_to_json(result))
    assert data["summary"]["faithfulness"]["score"] is None
    assert data["summary"]["ordering"]["score"] is None
    assert "score" in data["summary"]["faithfulness"] and "score" in data["summary"]["ordering"]


def test_result_to_json_omits_absent_optional_strings():
    result = build_result("w.md", _items(), _NOW, _MODEL_CFG)
    data = json.loads(result_to_json(result))
    assert "endpoint" not in data["graders"][0]        # endpoint None -> omitted, not null


def test_write_result_creates_parent_dir(tmp_path):
    out = tmp_path / "nested" / "g.json"
    result = build_result("w.md", _items(), _NOW, _MODEL_CFG)
    write_result(result, out)
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["eval"] == "gbf"


def test_emitted_result_validates_against_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = Path(__file__).resolve().parent.parent / "gbf-result.schema.json"
    if not schema_path.exists():
        pytest.skip("gbf-result.schema.json not found")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    result = build_result("w.md", _items(), _NOW, _MODEL_CFG)
    jsonschema.validate(json.loads(result_to_json(result)), schema)


# --- overview + problems-first order --------------------------------------- #

def _faith(slug, name, status, detail):
    return Item(id=f"gbf.faithfulness.{slug}", description=f"{name!r} faithful in meaning to the gold",
                engine=Engine.MODEL, status=status, evidence=Evidence(detail=detail))


_OMITTED = ("omitted: Aestrom is the biggest city of Owhad [span: the capital and biggest city of "
            "[Owhad](#owhad)]; omitted: Its baseball team is the Aestrom Tidecallers [span: Its "
            "baseball team is the [Aestrom Tidecallers](#aestrom-tidecallers).] | [EXTRA] one of "
            "Owhad's biggest cities")


@pytest.mark.parametrize("status, detail, reason", [
    (Status.PARTIAL, _OMITTED, "gold claims omitted, none contradicted"),
    (Status.FAIL, "omitted: a [span: x]; contradicted: He is 65. [span: he is 90]",
     "a gold claim is contradicted"),
    (Status.FAIL, "[REVIEW] model returned no parseable faithfulness verdicts; failing closed",
     "[REVIEW] model returned no parseable faithfulness verdicts; failing closed"),
    (Status.FAIL, "omitted: a [span: x] ([REVIEW] no strict majority across votes)",
     "the judge's votes had no strict majority (failed strict)"),
    (Status.SKIPPED, "[REVIEW] check errored: boom", "[REVIEW] check errored: boom"),
    (Status.FAIL, "omitted: a [span: x]; conflicting: She is a 90-year-old dwarf [span: a dwarf]",
     "a wiki statement can't be true of this entity (likely another entry's fact)"),
])
def test_a_faithfulness_item_is_grouped_by_its_verdict(status, detail, reason):
    item = _faith("x", "X", status, detail)
    assert OVERVIEW_SPEC.check(item) == "faithfulness" and OVERVIEW_SPEC.reason(item) == reason


def test_ordering_is_its_own_check_with_no_entity():
    item = Item(id="gbf.ordering", description="History events in chronological order",
                engine=Engine.MODEL, status=Status.FAIL,
                evidence=Evidence(detail="11 inversion(s) across 13 events: expected 'a' before 'b'"))
    assert OVERVIEW_SPEC.check(item) == "ordering"
    assert OVERVIEW_SPEC.reason(item) == "11 inversion(s) across 13 events"
    assert OVERVIEW_SPEC.member(item) is None


def test_the_model_sees_claims_without_spans_or_extras():
    item = _faith("aestrom", "Aestrom", Status.PARTIAL, _OMITTED)
    assert OVERVIEW_SPEC.member(item) == "Aestrom"
    assert OVERVIEW_SPEC.detail(item) == ("omitted: Aestrom is the biggest city of Owhad; "
                                          "omitted: Its baseball team is the Aestrom Tidecallers")
    # A span clipped mid-link (an unclosed inner bracket) still ends at its own "]".
    clipped = _faith("k", "K", Status.FAIL, "omitted: a [span: at [Cray Bl…]; contradicted: b [span: c]")
    assert OVERVIEW_SPEC.detail(clipped) == "omitted: a; contradicted: b"
    conflict = _faith("c", "C", Status.FAIL,
                      "omitted: a [span: x]; conflicting: b [span: y] | [EXTRA] note")
    assert OVERVIEW_SPEC.detail(conflict) == "omitted: a; conflicting: b"


def test_items_are_problems_first_and_the_json_opens_with_the_overview():
    items = _items() + [_faith("aestrom", "Aestrom", Status.PARTIAL, _OMITTED),
                        _faith("kriggy", "Kriggy Krieger*", Status.FAIL, "contradicted: x [span: y]")]
    result = build_result("w.md", items, _NOW, _MODEL_CFG)
    assert [i.id for i in result.items] == ["gbf.faithfulness.kriggy", "gbf.faithfulness.aestrom",
                                            "gbf.faithfulness.aldenburg", "gbf.ordering"]
    data = json.loads(result_to_json(result))
    assert next(iter(data)) == "overview"
    assert data["overview"].startswith("1 fail, 1 partial; 2 of 4 applicable criteria pass. Groups: "
                                       "faithfulness — 1 fail: \"a gold claim is contradicted\" "
                                       "(Kriggy Krieger*)")
