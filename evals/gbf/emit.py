"""Build and serialize the final ``GbfResult``.

Like the rubric, GBF has NO always-on mechanical grader, so ``graders`` always carries a single
``ModelGrader`` (to satisfy the schema's ``minItems: 1``); whether the model actually ran is carried
by the derived ``summary.complete`` + per-item ``skipped`` status, not by grader presence.

Serialization mirrors the rubric's ``exclude_none`` + re-add-nullable-score subtlety, re-adding
BOTH nullable-but-required sub-score ``score`` fields.

The result opens with its ``overview`` and lists ``items`` problems-first (fail, partial,
skipped, na, pass; id order within a status) -- see ``evals.common.overview``. ``OVERVIEW_SPEC``
reads a faithfulness item by its VERDICT (contradicted / a conflicting wrong-entity statement /
omitted / a grader failure / no strict majority), because each one's detail is its own claim list
and would never group by text.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from evals.common.models import ModelGrader, Status
from evals.common.overview import (
    OverviewSpec,
    entity_member,
    order_by_status,
    strip_review_notes,
    write_overview,
)
from evals.gbf.models import GbfResult, Item
from evals.gbf.scoring import build_gbf_summary

_ORDERING_ID = "gbf.ordering"

# A faithfulness claim's quoted gold span, "<claim> [span: <gold text>]". The span repeats gold
# text the claim already paraphrases, so the overview's model is shown the claims without it. The
# span may hold markdown links (nested brackets) and may be clipped mid-link, so it is matched up
# to the "]" that ends a claim (the next claim, the [EXTRA] notes, a [REVIEW] note, or the end)
# rather than by bracket balance.
_SPAN = re.compile(r" \[span: .*?\](?=; (?:omitted|contradicted|conflicting): | \(\[REVIEW\]|$)",
                   re.DOTALL)


def _gbf_check(item: Item) -> str:
    return "ordering" if item.id == _ORDERING_ID else "faithfulness"


def _gbf_reason(item: Item) -> str:
    raw = item.evidence.detail
    detail, _ = strip_review_notes(raw)
    if item.id == _ORDERING_ID:
        return detail.split(":", 1)[0]               # "11 inversion(s) across 13 events"
    if item.status == Status.SKIPPED or detail.startswith("[REVIEW]"):
        return detail                                # a grader/pairing problem, not a verdict
    if "contradicted:" in detail:
        return "a gold claim is contradicted"
    if "conflicting:" in detail:
        return "a wiki statement can't be true of this entity (likely another entry's fact)"
    if item.status == Status.FAIL and "no strict majority" in raw:
        return "the judge's votes had no strict majority (failed strict)"
    if item.status == Status.PARTIAL:
        return "gold claims omitted, none contradicted"
    return detail


def _gbf_member(item: Item) -> Optional[str]:
    return None if item.id == _ORDERING_ID else entity_member(item)


def _gbf_detail(item: Item) -> str:
    """The claims without their gold spans or the orthogonal [EXTRA] notes."""
    return _SPAN.sub("", item.evidence.detail.split(" | [EXTRA]", 1)[0])


OVERVIEW_SPEC = OverviewSpec(
    eval_name="gbf",
    context=("GBF compares each wiki entry against a hand-written gold reference. A faithfulness item "
             "is 'partial' when some gold claims are missing from the wiki entry (none contradicted) "
             "and 'fail' when a gold claim is contradicted or when the entry states something that "
             "cannot be true of that entity (a 'conflicting' statement -- usually a fact that belongs "
             "to a different entry); its detail lists those claims. 'ordering' "
             "checks that the History events are in chronological order. The group names are "
             "gold entry names (a trailing '*' marks a player character)."),
    check=_gbf_check,
    reason=_gbf_reason,
    member=_gbf_member,
    detail=_gbf_detail,
)


def build_result(wof: str, items: List[Item], now: datetime, model_cfg: dict,
                 overview: Optional[str] = None,
                 wof_only: Optional[List[str]] = None) -> GbfResult:
    """Assemble the result. ``overview`` is the runner's (possibly model-written) summary; when
    it is not given, the template summary is used, so a result always opens with one.
    ``wof_only`` is the runner's list of unpaired WOF entries (``None`` when pairing never ran)."""
    graders = [ModelGrader(**model_cfg)]
    summary = build_gbf_summary(items, wof_only)   # derives ``complete`` from the items
    return GbfResult(overview=overview or write_overview(items, OVERVIEW_SPEC), wof=wof,
                     graded_at=now, graders=graders, summary=summary,
                     items=order_by_status(items))


def result_to_json(result: GbfResult) -> str:
    """The schema-valid JSON string (2-space indent, non-ASCII preserved).

    ``exclude_none=True`` omits absent optionals (``description`` / ``expected`` / ``found`` /
    ``endpoint`` / ``claims``) rather than emitting invalid ``null``s; the required-but-nullable
    ``score`` fields and ``claims.recall`` (schema type ``["number","null"]``) are re-added
    afterward so they are always present even when ``None`` (nothing applicable / counted)."""
    data = result.model_dump(mode="json", by_alias=True, exclude_none=True)
    summ = data.setdefault("summary", {})
    summ.setdefault("faithfulness", {})["score"] = result.summary.faithfulness.score
    summ.setdefault("ordering", {})["score"] = result.summary.ordering.score
    summ.setdefault("claims", {})["recall"] = result.summary.claims.recall
    return json.dumps(data, indent=2, ensure_ascii=False)


def write_result(result: GbfResult, out_path) -> str:
    """Write the result JSON to ``out_path`` (utf-8) and return the JSON string. Creates the parent
    directory if needed."""
    text = result_to_json(result)
    out = Path(out_path)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    return text
