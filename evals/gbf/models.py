"""The GBF result models: the ``GbfResult`` envelope + its split ``faithfulness`` / ``ordering``
sub-scores.

Reuses the shared envelope pieces (``Status`` / ``Engine`` / ``Evidence`` / ``Item`` / graders /
``SubScore``) from ``evals.common.models`` and re-exports them so ``from evals.gbf.models import
...`` call sites + tests keep working. Only the summary shape is GBF-specific: two independent
``SubScore``s under a run-level ``complete``, with no combined top score.

``SubScore`` (now shared, in ``evals.common.models``) carries the JSON key ``"pass"`` via the same
reserved-keyword fix (``Field(alias="pass")`` + ``populate_by_name=True``); serialize ``by_alias=True``.
"""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from evals.common import SCHEMA_VERSION
from evals.common.models import (  # re-exported for gbf call sites + tests
    ClaimCounts,
    Engine,
    Evidence,
    Grader,
    Item,
    MechanicalGrader,
    ModelGrader,
    Status,
    SubScore,
)

__all__ = [
    "ClaimCounts",
    "ClaimSummary",
    "Engine",
    "WofOnly",
    "Evidence",
    "Grader",
    "GbfResult",
    "GbfSummary",
    "Item",
    "MechanicalGrader",
    "ModelGrader",
    "Status",
    "SubScore",
]


class ClaimSummary(BaseModel):
    """Claim-level totals over every faithfulness item that carries ``evidence.claims``.

    The item statuses saturate: one omitted claim makes an entry ``partial``, and the gold is a
    richer write-up than any generated wiki, so most entries sit at partial whether they miss one
    claim or ten. ``recall = affirmed / (affirmed + omitted + contradicted)`` keeps moving as a
    wiki improves -- it is the faithfulness number to track run over run. It is approximate (the
    judge splits a gold entry into claims a little differently each time), so compare runs graded
    by the same judge. ``recall`` is ``None`` when no item carried counts (e.g. ``--no-model``)."""

    model_config = ConfigDict(extra="forbid")

    entries: int = Field(ge=0)
    affirmed: int = Field(ge=0)
    omitted: int = Field(ge=0)
    contradicted: int = Field(ge=0)
    total: int = Field(ge=0)
    recall: Optional[float] = None
    # WOF statements that cannot be true of their entity (outside ``total``: they are not gold
    # claims). Each fails its item; this totals them across the run.
    conflicting: int = Field(default=0, ge=0)


class WofOnly(BaseModel):
    """The WOF entries no gold entry was paired with -- a review list, never scored. GBF grades
    only what the gold has, so these are invisible to every score: lore the gold lacks, junk
    (table talk or a joke captured as an entity), duplicates the reconciler left split, or an
    entry filed under the wrong section. ``entries`` reads ``"<Section>: <Name>"``, in document
    order."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=0)
    entries: list[str] = Field(default_factory=list)


class GbfSummary(BaseModel):
    """GBF's two independent sub-scores under a run-level ``complete`` (false whenever any item was
    ``skipped``), plus the claim-level ``claims`` totals. There is deliberately NO combined top
    score -- faithfulness and ordering measure different things and must not be averaged into a
    single number."""

    model_config = ConfigDict(extra="forbid")

    complete: bool
    faithfulness: SubScore
    ordering: SubScore
    claims: ClaimSummary
    # Absent when pairing never ran (``--no-model``, or pairing errored): unknown, not empty.
    wof_only: Optional[WofOnly] = None


class GbfResult(BaseModel):
    """One GBF grading result for one WOF -- the top-level object emitted to JSON.

    ``eval`` is a ``Literal["gbf"]`` const so this validates strictly as the GBF instance of the
    shared envelope (fc/rubric are sibling schemas). ``wof`` is the join key tying the fc/rubric/gbf
    results for one run together. Every item is ``engine="model"``. ``overview`` is declared first
    so the JSON opens with it (see ``evals.common.overview``).
    """

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(min_length=1)
    eval: Literal["gbf"] = "gbf"
    schema_version: str = SCHEMA_VERSION
    wof: str
    graded_at: datetime
    graders: list[Grader]
    summary: GbfSummary
    items: list[Item]
