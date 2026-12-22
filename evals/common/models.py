"""Pydantic v2 models for the shared eval result envelope (mirrors ``fc-result.schema.json``).

These models ARE the result contract on the Python side: an emitter builds a result,
pydantic validates it on construction, and ``model_dump(mode="json", by_alias=True)``
produces the schema-valid JSON. Keeping the schema and these models in lock-step means a
mismatch fails loudly at emit time rather than silently shipping an off-spec result.

The pieces here are eval-agnostic (``Status`` / ``Engine`` / ``Evidence`` / the generic
``Item`` / the graders / ``Summary``); a per-eval result object (e.g. FC's ``FCResult``)
assembles them and lives in that eval's package.

Two shapes here are subtler than they look, both to satisfy the schema without fighting
Python:

  * ``Summary.n_pass`` -- the JSON key is ``"pass"``, but ``pass`` is a reserved Python
    keyword (you cannot write ``pass: int`` as a field, access ``summary.pass``, or put
    it in an f-string). So the field is named ``n_pass`` with ``Field(alias="pass")``;
    ``populate_by_name=True`` lets callers build it either way, and the emitter dumps
    ``by_alias=True`` so the wire key is still ``"pass"``.
  * ``Grader`` is a real discriminated union on ``engine`` -- the schema's ``oneOf`` of a
    mechanical vs a model grader. The ``Literal`` engine consts are the discriminator, so
    a grader dict is routed to the right model even if the two ever grow overlapping fields.

Typing style: ``Literal`` / ``Annotated`` from ``typing``, plus ``Optional[X]`` / ``Union``, a
holdover from the old Python 3.9 pin (no ``X | Y`` unions there). The project is on 3.14, so
``X | Y`` is fine in new code.
"""

from enum import Enum
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class Status(str, Enum):
    """Result for one criterion.

    ``pass``/``fail`` as expected. ``partial`` = partially met; it SCORES as a fail but
    is surfaced separately so a reviewer can still see it. ``na`` = the criterion does not
    apply to this WOF (excluded from the scoring denominator). ``skipped`` = not evaluated
    this run (e.g. the model pass was disabled or no key); excluded from the denominator AND
    it flips ``summary.complete`` to false, so a partial run is never mistaken for a full one.

    The ``(str, Enum)`` mix-in (the older idiom for ``StrEnum``) makes ``Status.PASS == "pass"``
    true, so it JSON-serializes to the bare string while pydantic still rejects any off-menu value.
    """

    PASS = "pass"
    PARTIAL = "partial"
    FAIL = "fail"
    NA = "na"
    SKIPPED = "skipped"


class Engine(str, Enum):
    """Which engine judged an item: deterministic Python linter vs the LLM adjudicator."""

    MECHANICAL = "mechanical"
    MODEL = "model"


class ClaimCounts(BaseModel):
    """Claim-level verdict counts behind one model judgment (GBF faithfulness: how many of the gold
    entry's claims the WOF affirmed / omitted / contradicted, how many WOF-only ``extra`` claims the
    judge noted, and how many WOF statements ``conflicting`` with the gold -- facts that cannot be
    true of this entity). Taken from the vote whose claims the item's ``detail`` reports, so the two
    always agree."""

    model_config = ConfigDict(extra="forbid")

    affirmed: int = Field(ge=0)
    omitted: int = Field(ge=0)
    contradicted: int = Field(ge=0)
    extra: int = Field(default=0, ge=0)
    conflicting: int = Field(default=0, ge=0)


class Evidence(BaseModel):
    """Why a status was assigned. Required on EVERY item, including passes (kept terse there:
    a count or "present"; specific on fails/partials: line numbers + the offending value)."""

    model_config = ConfigDict(extra="forbid")

    # Line number(s) in the WOF the finding refers to. Empty for whole-document checks.
    lines: list[int] = Field(default_factory=list)
    # Terse finding for mechanical checks (a count / the offending value); a one-line
    # rationale for model checks.
    detail: str
    # Optional, for mechanical comparisons: what was expected vs what was actually present.
    expected: Optional[str] = None
    found: Optional[str] = None
    # Optional claim-level counts (GBF faithfulness only; absent elsewhere -- every eval dumps
    # with ``exclude_none``, so FC/rubric JSON never carries the key).
    claims: Optional[ClaimCounts] = None


class Item(BaseModel):
    """One criterion's grading result. ``id`` is the ONLY join key (the dotted criterion
    slug); ``description`` is an informational, non-authoritative copy of the criterion
    prose and may be omitted."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: Optional[str] = None
    engine: Engine
    status: Status
    evidence: Evidence


class Summary(BaseModel):
    """Tally over ``items[]``. ``items`` is the source of truth; a consumer should be able
    to recompute this and flag any mismatch.

    ``n_pass`` carries the JSON key ``"pass"`` (see the module docstring). ``applicable =
    n_pass + partial + fail`` is the scoring denominator (``na`` and ``skipped`` excluded);
    ``score = n_pass / applicable`` in 0..1, or ``None`` when ``applicable == 0``.
    ``complete`` is false whenever ``skipped > 0``.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    n_pass: int = Field(alias="pass")
    partial: int
    fail: int
    na: int
    skipped: int
    applicable: int
    score: Optional[float] = None
    score_display: str
    complete: bool


class SubScore(BaseModel):
    """One bucket's applicable-only tally (mirrors ``evals.common.scoring.ScoreBlock`` field for
    field, which is why ``SubScore(**asdict(score_block(items)))`` works). It carries NO
    ``complete``/``skipped`` -- those are run-level and live on the eval's own summary (rubric's
    ``RubricSummary``, gbf's ``GbfSummary``). Shared by every eval whose summary splits into
    independent sub-scores.

    ``n_pass`` carries the JSON key ``"pass"`` -- the same reserved-keyword fix as ``Summary``
    (``Field(alias="pass")`` + ``populate_by_name=True``). Serialize ``by_alias=True`` so the wire
    key is ``"pass"``.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    n_pass: int = Field(alias="pass")
    partial: int
    fail: int
    na: int
    applicable: int
    score: Optional[float] = None
    score_display: str


class MechanicalGrader(BaseModel):
    """The deterministic linter, as recorded in a result's ``graders`` list."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["mechanical"] = "mechanical"
    tool: str
    version: str


class ModelGrader(BaseModel):
    """The LLM adjudicator, as recorded in a result's ``graders`` list. Present only when
    the model actually ran (the emitter omits it on a fully-skipped run)."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["model"] = "model"
    name: str
    provider: str
    endpoint: Optional[str] = None
    temperature: float
    thinking: bool
    votes: int


# A grader is a mechanical OR a model grader, discriminated on ``engine`` (mirrors the
# schema's ``oneOf``). The ``Literal`` engine consts above are what pydantic keys on.
Grader = Annotated[Union[MechanicalGrader, ModelGrader], Field(discriminator="engine")]
