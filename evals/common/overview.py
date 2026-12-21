"""The problems-first item order and the opening ``overview``, shared by FC / rubric / GBF.

Two reading aids layered on a finished set of graded items. Neither changes a status or a score.

* ``order_by_status`` sorts items problems-first: fail, partial, skipped, na, pass. The sort is
  STABLE, so each eval's own order (FC's checklist order, rubric/GBF's id order) still decides the
  order within a status.
* ``write_overview`` writes the one-or-two-sentence ``overview`` that opens each result JSON: what
  failed, and what the failures have in common. Python groups the problem items (fail / partial /
  skipped) by check + reason and counts them, and **Python owns every number**: the first sentence
  is its counts line ("81 fail; 194 of 275 applicable criteria pass"). When a judge model is
  available it adds ONE sentence naming the shared thread (every player character lacks the same
  marker; most partial entries omit the same kind of claim), written from the pre-counted groups
  and with no digits at all -- a judge restating counts misquotes them ("1 of 71" for 3 of 71) and
  overclaims ("all 27" when 10 of them pass), and a number guard can't catch either, because the
  numbers themselves are real. This is the same split as the timeline, where Python owns every
  ``chronological_position`` and the LLM never emits one. Without a model, or when its reply is
  unusable (not the expected JSON, too long, or containing a digit) or the call errors, the
  template follows the counts line with the largest problem groups instead. Every path returns a
  non-empty string.

Each eval supplies an ``OverviewSpec``: one line of context for the model, plus how to read an
item's check, reason, entity name and detail. The defaults fit the per-entity ids that rubric and
GBF use (``rubric.pc-marked.ned`` -> check ``pc-marked``, entity ``Ned``); FC overrides them
because each FC id is a whole check, not an entity.
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Tuple

from evals.common.adjudicator import _safe_parse
from evals.common.models import Item, Status

logger = logging.getLogger("evals.common.overview")

# Problems first; passes last. ``skipped`` (a check that did not run) reads before ``na`` (a check
# that does not apply), and both before the passes.
STATUS_ORDER = (Status.FAIL, Status.PARTIAL, Status.SKIPPED, Status.NA, Status.PASS)
PROBLEM_STATUSES = (Status.FAIL, Status.PARTIAL, Status.SKIPPED)
_RANK = {s: i for i, s in enumerate(STATUS_ORDER)}


def order_by_status(items: Iterable[Item]) -> List[Item]:
    """The items problems-first (``STATUS_ORDER``), keeping the incoming order within a status."""
    return sorted(items, key=lambda it: _RANK[it.status])


# --------------------------------------------------------------------------- #
# Reading an item
# --------------------------------------------------------------------------- #

# A parenthesized "[REVIEW]" note a judge appends to a detail: "([REVIEW] split vote)", "(15
# candidate(s) had split votes -- [REVIEW])", "([REVIEW] no strict majority across votes)". It marks
# an unsure verdict, not a different failure, so it is cut from the grouping reason (and counted)
# instead of splitting one failure into two groups. One level of nested parens is allowed, for
# "candidate(s)".
_PAREN_BODY = r"(?:[^()]|\([^()]*\))*"
_REVIEW_NOTE = re.compile(r"\s*\(" + _PAREN_BODY + r"\[REVIEW\]" + _PAREN_BODY + r"\)")

# The entity name at the head of a rubric/GBF description: "'Ned' marked as PC (trailing *)",
# "\"Crown's Nest\" present under locations" (repr picks double quotes when the name has a ').
_QUOTED_NAME = re.compile(r"""^(['"])(.+?)\1(?=\s)""")


def strip_review_notes(detail: str) -> Tuple[str, bool]:
    """``(detail without its [REVIEW] notes, whether it had one)``."""
    cleaned, n = _REVIEW_NOTE.subn("", detail or "")
    return cleaned.strip(), n > 0


def entity_check(item: Item) -> str:
    """The check an entity-level id belongs to, without the eval prefix or the entity slug:
    ``rubric.sourcing.organizations.aestrom`` -> ``sourcing.organizations``,
    ``rubric.pc-marked.ned`` -> ``pc-marked``. An id with no middle part is returned whole."""
    parts = item.id.split(".")
    return ".".join(parts[1:-1]) or item.id


def default_reason(item: Item) -> str:
    """Why the item failed, as a grouping key: its detail without any [REVIEW] note."""
    return strip_review_notes(item.evidence.detail)[0]


def entity_member(item: Item) -> Optional[str]:
    """The entity's display name from the description, else the id's last segment (its slug)."""
    if item.description:
        m = _QUOTED_NAME.match(item.description)
        if m:
            return m.group(2)
    return item.id.rsplit(".", 1)[-1]


def default_detail(item: Item) -> str:
    """The item's evidence as one line for the model: the detail, plus ``found`` when present."""
    ev = item.evidence
    return ev.detail + (f" | found: {ev.found}" if ev.found else "")


@dataclass(frozen=True)
class OverviewSpec:
    """How one eval's items read in the overview. ``context`` is one or two sentences telling the
    model what the eval grades and how its ids read; the four functions map an item to its check,
    its failure reason (the grouping key), its entity name (``None`` = no entity) and the detail
    line the model sees."""

    eval_name: str
    context: str
    check: Callable[[Item], str] = entity_check
    reason: Callable[[Item], str] = default_reason
    member: Callable[[Item], Optional[str]] = entity_member
    detail: Callable[[Item], str] = default_detail


# --------------------------------------------------------------------------- #
# Grouping + counting
# --------------------------------------------------------------------------- #

@dataclass
class Group:
    """Problem items that share a status, a check and a reason (e.g. every ``pc-marked`` fail
    whose reason is "no trailing '*' marker"). ``members`` are their entity names in item order
    (empty for checks with no entity); ``split`` counts members whose verdict carried a [REVIEW]
    split-vote note."""

    status: Status
    check: str
    reason: str
    count: int = 0
    members: List[str] = field(default_factory=list)
    split: int = 0


def group_problems(items: Iterable[Item], spec: OverviewSpec) -> List[Group]:
    """Group the fail / partial / skipped items by ``(status, check, reason)``. Ordered by status
    (``STATUS_ORDER``), then largest group first, then check and reason for a stable tiebreak."""
    groups = {}
    for it in items:
        if it.status not in PROBLEM_STATUSES:
            continue
        key = (it.status, spec.check(it), spec.reason(it))
        g = groups.get(key)
        if g is None:
            g = groups[key] = Group(status=key[0], check=key[1], reason=key[2])
        g.count += 1
        name = spec.member(it)
        if name:
            g.members.append(name)
        if strip_review_notes(it.evidence.detail)[1]:
            g.split += 1
    return sorted(groups.values(), key=lambda g: (_RANK[g.status], -g.count, g.check, g.reason))


@dataclass(frozen=True)
class Tally:
    """Status counts over every item. ``applicable`` = pass + partial + fail (na/skipped out)."""

    fail: int
    partial: int
    skipped: int
    na: int
    n_pass: int

    @property
    def applicable(self) -> int:
        return self.n_pass + self.partial + self.fail


def tally(items: Iterable[Item]) -> Tally:
    c = Counter(it.status for it in items)
    return Tally(fail=c[Status.FAIL], partial=c[Status.PARTIAL], skipped=c[Status.SKIPPED],
                 na=c[Status.NA], n_pass=c[Status.PASS])


# --------------------------------------------------------------------------- #
# The template overview (no model)
# --------------------------------------------------------------------------- #

_TEMPLATE_GROUPS = 4   # groups the template names before "plus N more"
_TEMPLATE_NAMES = 4    # entity names listed per group before "+N more"


def _names(members: List[str], limit: int) -> str:
    shown = members[:limit]
    more = len(members) - len(shown)
    return ", ".join(shown) + (f", +{more} more" if more else "")


def _headline(t: Tally) -> str:
    """"2 fail, 1 partial; 20 of 23 applicable criteria pass" (zero counts left out)."""
    parts = [f"{n} {label}" for n, label in
             ((t.fail, "fail"), (t.partial, "partial"), (t.skipped, "skipped")) if n]
    return f"{', '.join(parts)}; {t.n_pass} of {t.applicable} applicable criteria pass"


def _group_phrase(g: Group) -> str:
    phrase = f'{g.check} — {g.count} {g.status.value}: "{g.reason}"'
    if g.members:
        phrase += f" ({_names(g.members, _TEMPLATE_NAMES)})"
    return phrase


def template_overview(items: List[Item], groups: List[Group], t: Tally) -> str:
    """The overview without a model: the counts, then the largest problem groups."""
    if not items:
        return "No criteria were graded."
    if t.skipped == len(items):
        reasons = Counter(strip_review_notes(it.evidence.detail)[0] for it in items)
        return f"Not graded: all {len(items)} criteria were skipped ({reasons.most_common(1)[0][0]})."
    if not groups:
        if t.applicable == 0:
            return f"No criteria applied to this file ({t.na} na)."
        na = f" ({t.na} na)" if t.na else ""
        return f"All {t.applicable} applicable criteria pass{na}."
    if not (t.fail or t.partial):
        # Only skips: say why they were skipped once, not once per check (a --no-model run).
        reasons = Counter(strip_review_notes(it.evidence.detail)[0]
                          for it in items if it.status == Status.SKIPPED)
        why = "; ".join(r for r, _n in reasons.most_common())
        return f"{t.skipped} skipped ({why}); {t.n_pass} of {t.applicable} applicable criteria pass."
    shown = groups[:_TEMPLATE_GROUPS]
    rest = len(groups) - len(shown)
    lead = "Largest groups" if rest else ("Groups" if len(groups) > 1 else "Group")
    body = "; ".join(_group_phrase(g) for g in shown)
    tail = f"; plus {rest} smaller group(s)" if rest else ""
    return f"{_headline(t)}. {lead}: {body}{tail}."


# --------------------------------------------------------------------------- #
# The model overview
# --------------------------------------------------------------------------- #

OVERVIEW_SYSTEM = (
    "You write the second sentence of the opening summary of one evaluation report on a generated "
    "campaign wiki. The first sentence, written by code, already gives the counts. The input lists "
    "the report's problem items (fail, partial, skipped), grouped and counted. Each group also gives "
    "its share of its whole check in words (and, when the check has other problems, its share of "
    "those) and the check's totals (every item of that check, problems or not).\n"
    "Write ONE sentence, under 50 words, that says what failed and what the failures have in "
    "common. Lead with the biggest or most systematic problem. Look for a shared thread: one check "
    "failing for all or nearly all of the items it covers; a shared kind of "
    "entity among a group's names (for example, the failing organizations are all sports teams); a "
    "shared missing fact or marker (for example, every player character lacks the same marker, or "
    "most partial entries omit the same kind of claim); or a grader problem rather than a wiki "
    "problem. Be concrete: name the specific check, marker, fact or kind of entity, never a vague "
    "category such as \"formatting issues\" or \"missing entities\". If nothing is shared, say "
    "so and name the largest problems.\n"
    "Rules:\n"
    "- Use only facts in the input.\n"
    "- Write NO digits and no counts at all; the counts are stated elsewhere. For how many, use "
    "the group's share words (all, nearly all, most, about half, a minority, a few), never a "
    "stronger one, and keep each share with what it measures: a share of the whole check is not a "
    "share of the check's problems.\n"
    "- A reason starting with \"[REVIEW] model returned no parseable\" means the grader failed on "
    "those items, not the wiki; say so when such a group is large.\n"
    "- \"on a split vote\" means the judge disagreed with itself on some of those items. Mention "
    "it only as uncertainty, never as evidence that the wiki is fine and never as the main point.\n"
    "- Plain text: no markdown, no lists, no preamble.\n"
    'Output ONLY JSON: {"overview": "<one sentence>"}'
)

_PROMPT_GROUP_NAMES = 60    # entity names per group line
_PROMPT_ITEMS = 150         # problem items listed one per line
_PROMPT_DETAIL_CLIP = 280   # chars per item detail
_MAX_SENTENCE_CHARS = 400   # about sixty words; longer is a run-on, so retry, then the template

_DIGIT = re.compile(r"\d")
# A sentence break inside the reply: an end mark, an optional closing quote/bracket, whitespace,
# then a capital. (A name like "St. Ives" would trip it; the cost is one retry, then the template.)
_SENTENCE_BREAK = re.compile(r"[.!?][\"')\]]?\s+[A-Z]")
_ATTEMPTS = 2               # one retry when a reply is unusable, then the template


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _check_counts(items: List[Item], spec: OverviewSpec) -> dict:
    """``{check: Counter(status -> n)}`` over EVERY item, problems or not."""
    counts: dict = {}
    for it in items:
        counts.setdefault(spec.check(it), Counter())[it.status] += 1
    return counts


def _share(k: int, n: int) -> str:
    """How much of ``n`` the ``k`` is, in the words the model must use (it may not state counts)."""
    if k >= n:
        return "all"
    r = k / n
    if r >= 0.9:
        return "nearly all"
    if r >= 0.6:
        return "most"
    if r >= 0.4:
        return "about half"
    if r >= 0.2:
        return "a minority"
    return "a few"


def _share_of_check(g: Group, c: Counter) -> str:
    """The group's share of its whole check, so the model can tell "every player character" from
    "a few of forty" -- over the check's applicable items for a fail/partial group, over all of its
    items for a skipped one -- and, when the check has other problems too, its share of those
    ("nearly all of the check's 21 problems" for grader failures that are a minority of the check).
    ``-`` for a one-item check (every FC check), where a share says nothing."""
    total = sum(c.values())
    if total <= 1:
        return "-"
    if g.status == Status.SKIPPED:
        text = f"{_share(g.count, total)} of the whole check ({total} {g.check} items)"
    else:
        applicable = c[Status.PASS] + c[Status.PARTIAL] + c[Status.FAIL]
        text = (f"{_share(g.count, applicable)} of the whole check "
                f"({applicable} applicable {g.check} items)")
    problems = sum(c[s] for s in PROBLEM_STATUSES)
    if problems > g.count:
        text += f"; {_share(g.count, problems)} of the check's {problems} problems"
    return text


def _totals_text(c: Counter) -> str:
    """"27 fail, 5 na, 10 pass": statuses in ``STATUS_ORDER``, zero counts left out."""
    return ", ".join(f"{c[s]} {s.value}" for s in STATUS_ORDER if c[s])


def overview_prompt(items: List[Item], groups: List[Group], t: Tally, spec: OverviewSpec) -> str:
    """The user message: the eval's context, the totals, the groups (with their share of their
    check, the check's totals and the entity names) and the problem items' details (clipped),
    problems-first."""
    counts = _check_counts(items, spec)
    lines = [
        f"Eval: {spec.eval_name}. {spec.context}",
        f"Totals: {t.fail} fail, {t.partial} partial, {t.skipped} skipped, {t.n_pass} pass, "
        f"{t.na} na ({t.applicable} applicable).",
        "",
        "Problem groups, largest first "
        "(status | check | reason | count | share of the check | check totals | entity names):",
    ]
    for g in groups:
        split = f" ({g.split} on a split vote)" if g.split else ""
        names = _names(g.members, _PROMPT_GROUP_NAMES) if g.members else "-"
        c = counts.get(g.check, Counter())
        lines.append(f"- {g.status.value} | {g.check} | {g.reason} | {g.count}{split} | "
                     f"{_share_of_check(g, c)} | {_totals_text(c) or '-'} | {names}")
    problems = order_by_status(it for it in items if it.status in PROBLEM_STATUSES)
    lines += ["", "Problem items (status | id | detail):"]
    for it in problems[:_PROMPT_ITEMS]:
        lines.append(f"- {it.status.value} | {it.id} | {_clip(spec.detail(it), _PROMPT_DETAIL_CLIP)}")
    if len(problems) > _PROMPT_ITEMS:
        lines.append(f"(+{len(problems) - _PROMPT_ITEMS} more problem item(s) not shown)")
    return "\n".join(lines)


def accept_sentence(raw: str) -> Optional[str]:
    """The model's sentence as one line ending in punctuation, or ``None`` when it is unusable:
    not ``{"overview": str}``, empty, longer than ``_MAX_SENTENCE_CHARS``, more than one sentence
    (with the counts line that would make the overview run past two), or containing a digit
    (Python owns every count -- see the module docstring)."""
    parsed = _safe_parse(raw)
    text = parsed.get("overview") if isinstance(parsed, dict) else None
    if not isinstance(text, str):
        return None
    text = " ".join(text.split())
    if not text or len(text) > _MAX_SENTENCE_CHARS:
        return None
    if _DIGIT.search(text):
        logger.info("overview: the model's sentence states a number; rejected")
        return None
    if _SENTENCE_BREAK.search(text):
        logger.info("overview: the model wrote more than one sentence; rejected")
        return None
    return text if text[-1] in ".!?" else text + "."


def write_overview(items: Iterable[Item], spec: OverviewSpec, model_client=None) -> str:
    """The result's opening overview: the counts line, then the model's shared-thread sentence
    when ``model_client`` is given and something failed or was partial; otherwise (or when two
    replies in a row are unusable, or a call errors) the template's largest groups. No votes: the
    overview is advisory, and the items below it are the record."""
    items = list(items)
    groups = group_problems(items, spec)
    t = tally(items)
    template = template_overview(items, groups, t)
    if model_client is None or not (t.fail or t.partial):
        return template
    prompt = overview_prompt(items, groups, t, spec)
    for _ in range(_ATTEMPTS):
        try:
            raw = model_client.complete(OVERVIEW_SYSTEM, prompt)
        except Exception as exc:                   # noqa: BLE001 -- any client error -> template
            logger.warning("overview: the model call errored (%s); using the template", exc)
            return template
        sentence = accept_sentence(raw)
        if sentence is not None:
            return f"{_headline(t)}. {sentence}"
    logger.warning("overview: %d unusable model replies; using the template", _ATTEMPTS)
    return template
