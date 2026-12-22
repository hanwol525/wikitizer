"""Build and serialize the final ``RubricResult``.

Unlike FC, the rubric has NO always-on mechanical grader, so ``graders`` always carries a
single ``ModelGrader`` (to satisfy the schema's ``minItems: 1``); whether the model actually
ran is carried by the derived ``summary.complete`` + per-item ``skipped`` status, not by
grader presence.

Serialization mirrors FC's ``exclude_none`` + re-add-nullable-score subtlety, but re-adds
BOTH nullable-but-required sub-score ``score`` fields.

The result opens with its ``overview`` and lists ``items`` problems-first (fail, partial,
skipped, na, pass; id order within a status) -- see ``evals.common.overview``. ``OVERVIEW_SPEC``
uses the shared per-entity defaults (``rubric.pc-marked.ned`` -> check ``pc-marked``, entity Ned).
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from evals.common.models import ModelGrader
from evals.common.overview import OverviewSpec, order_by_status, write_overview
from evals.rubric.models import Item, RubricResult
from evals.rubric.scoring import build_rubric_summary

OVERVIEW_SPEC = OverviewSpec(
    eval_name="rubric",
    context=("The rubric checks a generated campaign wiki against a required checklist: sections and "
             "entities present (sections.*, presence.<category>.*), each player character stated as a "
             "PC (pc-stated.*) and marked with a trailing '*' on its heading (pc-marked.*), and each "
             "entity's claims backed by its own cited footnote quotes (sourcing.<category>.*). The "
             "group names are entity names."),
)


def build_result(wof: str, items: List[Item], now: datetime, model_cfg: dict,
                 overview: Optional[str] = None) -> RubricResult:
    """Assemble the result. ``overview`` is the runner's (possibly model-written) summary; when
    it is not given, the template summary is used, so a result always opens with one."""
    graders = [ModelGrader(**model_cfg)]
    summary = build_rubric_summary(items)          # derives ``complete`` from the items
    return RubricResult(overview=overview or write_overview(items, OVERVIEW_SPEC), wof=wof,
                        graded_at=now, graders=graders, summary=summary,
                        items=order_by_status(items))


def result_to_json(result: RubricResult) -> str:
    """The schema-valid JSON string (2-space indent, non-ASCII preserved).

    ``exclude_none=True`` omits absent optionals (``description`` / ``expected`` / ``found`` /
    ``endpoint``) rather than emitting invalid ``null``s; the two required-but-nullable
    ``score`` fields (schema type ``["number","null"]``) are re-added afterward so they are
    always present even when ``None`` (0 applicable items in a bucket)."""
    data = result.model_dump(mode="json", by_alias=True, exclude_none=True)
    summ = data.setdefault("summary", {})
    summ.setdefault("presence", {})["score"] = result.summary.presence.score
    summ.setdefault("sourcing", {})["score"] = result.summary.sourcing.score
    return json.dumps(data, indent=2, ensure_ascii=False)


def write_result(result: RubricResult, out_path) -> str:
    """Write the result JSON to ``out_path`` (utf-8) and return the JSON string. Creates the
    parent directory if needed."""
    text = result_to_json(result)
    out = Path(out_path)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    return text
