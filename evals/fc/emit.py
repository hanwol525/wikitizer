"""Build and serialize the final ``FCResult``.

The ``graders`` list always carries the mechanical grader; it carries the MODEL grader only
when the model actually ran (≥1 model item is not ``skipped``) -- so a fully-skipped run is
honest about what executed, while the schema's ``minItems: 1`` stays satisfied by the
mechanical entry alone.

The result opens with its ``overview`` and lists ``items`` problems-first (fail, partial,
skipped, na, pass; checklist order within a status) -- see ``evals.common.overview``.
``OVERVIEW_SPEC`` is how FC items read there: each id is a whole check, so there is no entity.

Serialization uses ``by_alias=True`` so ``Summary.n_pass`` emits the schema key ``"pass"``.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from evals.common.models import MechanicalGrader, ModelGrader, Status
from evals.common.overview import OverviewSpec, default_detail, order_by_status, write_overview
from evals.common.scoring import build_summary
from evals.fc import FC_LINT_TOOL, FC_LINT_VERSION
from evals.fc.models import FCItem, FCResult

OVERVIEW_SPEC = OverviewSpec(
    eval_name="fc",
    context=("FC grades one generated wiki markdown file against formatting conventions. Each check "
             "id is one convention, judged mechanically or by a model, and each detail starts with "
             "the convention as a rule the wiki should follow. A failing check's count and 'found' "
             "values are the places that BREAK that rule: for 'approximate figures marked (~ or a "
             "hedge word)', the flagged figures are approximate ones missing the mark."),
    check=lambda it: it.id.removeprefix("fc."),
    member=lambda it: None,
    # The criterion text leads each detail: "1 of 175 candidate(s) flagged" alone doesn't say
    # whether the check flags a [TBD] marker or its absence, and the judge guessed wrong.
    detail=lambda it: (f"{it.description}: " if it.description else "") + default_detail(it),
)


def build_result(wof: str, items: List[FCItem], now: datetime,
                 model_cfg: Optional[dict] = None, overview: Optional[str] = None) -> FCResult:
    """Assemble the result. ``overview`` is the runner's (possibly model-written) summary; when
    it is not given, the template summary is used, so a result always opens with one."""
    graders = [MechanicalGrader(tool=FC_LINT_TOOL, version=FC_LINT_VERSION)]
    model_ran = any(it.engine.value == "model" and it.status != Status.SKIPPED for it in items)
    if model_ran and model_cfg is not None:
        graders.append(ModelGrader(**model_cfg))
    summary = build_summary(items)
    return FCResult(overview=overview or write_overview(items, OVERVIEW_SPEC), wof=wof,
                    graded_at=now, graders=graders, summary=summary, items=order_by_status(items))


def result_to_json(result: FCResult) -> str:
    """The schema-valid JSON string for a result (2-space indent, non-ASCII preserved).

    ``exclude_none=True`` OMITS absent optionals (``description`` / ``expected`` / ``found`` /
    ``endpoint``) rather than emitting them as explicit ``null`` -- the schema types those as
    plain strings, so a ``null`` would be INVALID. The one required-but-nullable field,
    ``summary.score`` (schema type ``["number","null"]``), is re-added afterward so it is always
    present even when the score is ``None`` (0 applicable checks)."""
    data = result.model_dump(mode="json", by_alias=True, exclude_none=True)
    data.setdefault("summary", {})["score"] = result.summary.score
    return json.dumps(data, indent=2, ensure_ascii=False)


def write_result(result: FCResult, out_path) -> str:
    """Write the result JSON to ``out_path`` (utf-8) and return the JSON string. Creates the
    parent directory if needed so ``--out some/new/dir/r.json`` doesn't crash after the result
    was already computed."""
    text = result_to_json(result)
    out = Path(out_path)
    if out.parent != Path(""):
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    return text
