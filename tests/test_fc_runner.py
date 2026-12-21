"""Tests for evals/fc/runner.py -- the orchestration seam. Offline (fake model client)."""

import json
import re
from datetime import datetime, timezone

from evals.common.overview import OVERVIEW_SYSTEM
from evals.fc.fc_lint import MECHANICAL_IDS, MODEL_IDS
from evals.fc.models import Status
from evals.fc.runner import grade

NOW = datetime(2026, 9, 23, 14, 32, 10, tzinfo=timezone.utc)

WOF = """\
# Title

Subtitle prose.

---

## Locations

### <a id="alpha"></a>Alpha

Alpha near [Beta](#beta).[^1]

### <a id="beta"></a>Beta

Beta.[^1]

---

## Footnotes

[^1]: `q` — Matt, log.txt
"""


class BenignFake:
    """Returns the benign label for each check, sized to the request."""

    model, provider, temperature, thinking, base_url = (
        "fake/qwen", "openrouter", 0.6, False, "https://x/api/v1")

    def complete(self, system, user):
        n = len(re.findall(r"(?m)^\d+\.", user))
        label = ("group_label" if "group_label" in system
                 else "exact_ok" if "approximate_unmarked" in system else "ok")
        return json.dumps({"verdicts": [label] * n})


def test_grade_no_model_emits_three_skipped():
    result = grade(WOF, "wiki.md", use_model=False, now=NOW)
    model_items = [i for i in result.items if i.engine.value == "model"]
    assert len(model_items) == 3 and all(i.status == Status.SKIPPED for i in model_items)
    assert result.summary.complete is False
    assert [g.engine for g in result.graders] == ["mechanical"]


def test_grade_with_model_runs_all_three():
    result = grade(WOF, "wiki.md", votes=3, use_model=True, model_client=BenignFake(), now=NOW)
    model_items = [i for i in result.items if i.engine.value == "model"]
    # Benign answers -> a check with candidates passes; one with none (no grouping heading in
    # this WOF) is na. Neither is skipped, so the run stays complete and a model grader is recorded.
    assert len(model_items) == 3 and all(i.status in (Status.PASS, Status.NA) for i in model_items)
    assert result.summary.skipped == 0 and result.summary.complete is True
    assert [g.engine for g in result.graders] == ["mechanical", "model"]
    grader = [g for g in result.graders if g.engine == "model"][0]
    assert grader.name == "fake/qwen" and grader.votes == 3


def test_grade_orders_items_problems_first_then_canonical_id():
    result = grade(WOF, "wiki.md", use_model=False, now=NOW)
    ids = [i.id for i in result.items]
    assert sorted(ids) == sorted(MECHANICAL_IDS + MODEL_IDS) and len(ids) == 27
    # Problems first (fail, partial, skipped, na, pass); checklist order within each status.
    rank = {"fail": 0, "partial": 1, "skipped": 2, "na": 3, "pass": 4}
    canon = {cid: n for n, cid in enumerate(MECHANICAL_IDS + MODEL_IDS)}
    keys = [(rank[i.status.value], canon[i.id]) for i in result.items]
    assert keys == sorted(keys)
    assert result.items[-1].status == Status.PASS


def test_grade_use_model_true_but_no_client_skips():
    result = grade(WOF, "wiki.md", use_model=True, model_client=None, now=NOW)
    assert result.summary.skipped == 3 and result.summary.complete is False


def test_grade_uses_injected_now():
    result = grade(WOF, "wiki.md", use_model=False, now=NOW)
    assert result.graded_at == NOW


class FlagsTbdFake(BenignFake):
    """Benign, except every TBD candidate is flagged (so markers.tbd fails) and the overview call
    gets a scripted sentence."""

    def __init__(self, sentence):
        self.sentence = sentence
        self.systems = []

    def complete(self, system, user):
        self.systems.append(system)
        if system == OVERVIEW_SYSTEM:
            return json.dumps({"overview": self.sentence})
        if "stub_needs_tbd" in system:
            n = len(re.findall(r"(?m)^\d+\.", user))
            return json.dumps({"verdicts": ["stub_needs_tbd"] * n})
        return super().complete(system, user)


def test_the_judge_writes_the_overview_after_the_checks():
    fake = FlagsTbdFake("The only failure is an unmarked stub.")
    result = grade(WOF, "wiki.md", votes=1, use_model=True, model_client=fake, now=NOW)
    assert result.items[0].id == "fc.markers.tbd" and result.items[0].status == Status.FAIL
    assert result.overview.startswith("1 fail; ")
    assert result.overview.endswith(". The only failure is an unmarked stub.")
    assert fake.systems.count(OVERVIEW_SYSTEM) == 1 and fake.systems[-1] == OVERVIEW_SYSTEM


def test_no_model_run_gets_the_template_overview():
    result = grade(WOF, "wiki.md", use_model=False, now=NOW)
    assert result.overview.startswith("3 skipped (model disabled or unavailable); ")
