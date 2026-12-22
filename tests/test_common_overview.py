"""Tests for evals/common/overview.py -- the problems-first order and the opening overview.

Fully offline: the model path is driven by a scripted fake client.
"""

import json

import pytest

from evals.common import overview as ov
from evals.common.models import Engine, Evidence, Item, Status
from evals.common.overview import (
    OVERVIEW_SYSTEM,
    OverviewSpec,
    entity_check,
    entity_member,
    group_problems,
    order_by_status,
    overview_prompt,
    strip_review_notes,
    tally,
    template_overview,
    write_overview,
)

SPEC = OverviewSpec(eval_name="rubric", context="Checks a wiki.")


def _it(cid, status, detail="d", desc=None, found=None):
    return Item(id=cid, description=desc, engine=Engine.MODEL, status=Status(status),
                evidence=Evidence(detail=detail, found=found))


def _pc(slug, name, status="fail", detail="no trailing '*' marker"):
    return _it(f"rubric.pc-marked.{slug}", status, detail, desc=f"{name!r} marked as PC (trailing *)")


class Scripted:
    """Replies in order (then ``"{}"``); records each (system, user) call."""

    def __init__(self, *replies, raises=None):
        self.replies = list(replies)
        self.raises = raises
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        if self.raises:
            raise self.raises
        return self.replies.pop(0) if self.replies else "{}"


def _reply(text):
    return json.dumps({"overview": text})


# --- order_by_status -------------------------------------------------------- #

def test_order_is_problems_first_and_stable_within_a_status():
    items = [_it("x.a", "pass"), _it("x.b", "na"), _it("x.c", "fail"), _it("x.d", "skipped"),
             _it("x.e", "partial"), _it("x.f", "fail"), _it("x.g", "pass")]
    assert [i.id for i in order_by_status(items)] == ["x.c", "x.f", "x.e", "x.d", "x.b", "x.a", "x.g"]


# --- reading an item --------------------------------------------------------- #

@pytest.mark.parametrize("detail, clean", [
    ("claim not supported by its cited quotes ([REVIEW] split vote)",
     "claim not supported by its cited quotes"),
    ("3 of 71 candidate(s) flagged (15 candidate(s) had split votes -- [REVIEW])",
     "3 of 71 candidate(s) flagged"),
    ("omitted: x ([REVIEW] no strict majority across votes)", "omitted: x"),
])
def test_strip_review_notes_cuts_the_unsure_note(detail, clean):
    assert strip_review_notes(detail) == (clean, True)


def test_strip_review_notes_keeps_a_review_prefix_and_plain_parens():
    detail = "[REVIEW] model returned no parseable verdicts; failing closed"
    assert strip_review_notes(detail) == (detail, False)
    assert strip_review_notes("1 clash(es) not disambiguated") == ("1 clash(es) not disambiguated", False)


def test_entity_check_drops_the_eval_prefix_and_the_entity():
    assert entity_check(_it("rubric.sourcing.organizations.aestrom", "fail")) == "sourcing.organizations"
    assert entity_check(_it("rubric.pc-marked.ned", "fail")) == "pc-marked"
    assert entity_check(_it("gbf.ordering", "fail")) == "gbf.ordering"     # no middle part: whole id


def test_entity_member_reads_the_quoted_name_else_the_slug():
    assert entity_member(_pc("ned", "Ned")) == "Ned"
    assert entity_member(_pc("cj", 'Clara Jane "CJ" Callustoe')) == 'Clara Jane "CJ" Callustoe'
    # repr picks double quotes for a name with an apostrophe
    crowns = _it("rubric.presence.locations.crowns-nest", "fail", desc="\"Crown's Nest\" present under x")
    assert entity_member(crowns) == "Crown's Nest"
    assert entity_member(_it("rubric.presence.locations.no-desc", "fail")) == "no-desc"


# --- grouping ---------------------------------------------------------------- #

def test_group_problems_merges_split_notes_counts_them_and_skips_passes():
    items = [
        _pc("ned", "Ned"),
        _pc("cj", "CJ", detail="no trailing '*' marker ([REVIEW] split vote)"),
        _pc("kriggy", "Kriggy", status="pass", detail="carries a trailing '*' marker"),
        _it("rubric.pc-marked.aerin", "na", "character absent", desc="'Aerin' marked as PC"),
        _it("rubric.sections.history", "fail", "absent", desc="section 'History' present"),
    ]
    groups = group_problems(items, SPEC)
    assert [(g.check, g.count) for g in groups] == [("pc-marked", 2), ("sections", 1)]
    pc = groups[0]
    assert pc.reason == "no trailing '*' marker" and pc.members == ["Ned", "CJ"] and pc.split == 1


def test_group_problems_orders_by_status_then_size():
    items = ([_it(f"rubric.presence.locations.p{i}", "partial", "omitted") for i in range(3)]
             + [_it("rubric.sections.a", "fail", "absent")]
             + [_it(f"rubric.sourcing.locations.s{i}", "fail", "unsupported") for i in range(2)]
             + [_it("rubric.presence.events.k", "skipped", "errored")])
    order = [(g.status.value, g.check) for g in group_problems(items, SPEC)]
    assert order == [("fail", "sourcing.locations"), ("fail", "sections"),
                     ("partial", "presence.locations"), ("skipped", "presence.events")]


# --- the template ------------------------------------------------------------ #

def _template(items):
    items = list(items)
    return template_overview(items, group_problems(items, SPEC), tally(items))


def test_template_edge_cases():
    assert _template([]) == "No criteria were graded."
    assert _template([_it("rubric.a.b", "skipped", "model disabled or unavailable")] * 3) == \
        "Not graded: all 3 criteria were skipped (model disabled or unavailable)."
    assert _template([_it("rubric.a.b", "pass"), _it("rubric.a.c", "na")]) == \
        "All 1 applicable criteria pass (1 na)."
    assert _template([_it("rubric.a.b", "na")]) == "No criteria applied to this file (1 na)."
    # only skips beside the passes: the reason once, not once per check (a --no-model FC run)
    assert _template([_it("fc.a", "skipped", "model disabled or unavailable"),
                      _it("fc.b", "skipped", "model disabled or unavailable"),
                      _it("fc.c", "pass")]) == \
        "2 skipped (model disabled or unavailable); 1 of 1 applicable criteria pass."


def test_template_names_the_shared_pc_failure():
    """The motivating case: every PC failing the same marker check reads as one group."""
    items = [_pc(s, n) for s, n in (("cj", "CJ"), ("kriggy", "Kriggy"), ("ned", "Ned"), ("sk", "Skjöldr"))]
    items.append(_it("rubric.sections.locations", "pass", "present"))
    assert _template(items) == ("4 fail; 1 of 5 applicable criteria pass. Group: pc-marked — 4 fail: "
                                "\"no trailing '*' marker\" (CJ, Kriggy, Ned, Skjöldr).")


def test_template_caps_groups_and_names():
    items = [_it(f"rubric.sourcing.organizations.o{i}", "fail", "unsupported", desc=f"'Org {i}' x")
             for i in range(6)]
    items += [_it(f"rubric.check{k}.e", "fail", f"reason {k}") for k in range(4)]
    text = _template(items)
    assert text.startswith("10 fail; 0 of 10 applicable criteria pass. Largest groups: ")
    assert '— 6 fail: "unsupported" (Org 0, Org 1, Org 2, Org 3, +2 more)' in text
    assert text.endswith("; plus 1 smaller group(s).")


# --- the model prompt -------------------------------------------------------- #

def test_prompt_carries_shares_totals_names_and_clipped_details():
    items = [_pc("ned", "Ned"), _pc("sk", "Skjöldr"),
             _it("rubric.pc-marked.aerin", "na", "character absent", desc="'Aerin' x"),
             _it("rubric.sourcing.locations.a", "fail", "x" * 500, desc="'A' x"),
             _it("rubric.sourcing.locations.b", "pass", desc="'B' x"),
             _it("rubric.sourcing.locations.c", "pass", desc="'C' x")]
    groups = group_problems(items, SPEC)
    prompt = overview_prompt(items, groups, tally(items), SPEC)
    assert prompt.startswith("Eval: rubric. Checks a wiki.\nTotals: 3 fail, 0 partial, 0 skipped, "
                             "2 pass, 1 na (5 applicable).")
    assert ("- fail | pc-marked | no trailing '*' marker | 2 | all of the whole check (2 applicable "
            "pc-marked items) | 2 fail, 1 na | Ned, Skjöldr") in prompt
    assert ("| a minority of the whole check (3 applicable sourcing.locations items) | 1 fail, 2 pass |"
            in prompt)
    detail_line = next(line for line in prompt.splitlines() if line.startswith("- fail | rubric.sourcing"))
    assert detail_line.endswith("…") and len(detail_line) < 340


def test_prompt_share_of_the_checks_problems_and_one_item_checks():
    items = ([_it(f"rubric.presence.locations.g{i}", "fail", "[REVIEW] model returned no parseable "
                  "verdicts; failing closed") for i in range(9)]
             + [_it("rubric.presence.locations.m", "fail", "not found under the section")]
             + [_it(f"rubric.presence.locations.p{i}", "pass") for i in range(20)]
             + [_it("rubric.sections.history", "fail", "absent")])
    prompt = overview_prompt(items, group_problems(items, SPEC), tally(items), SPEC)
    assert ("a minority of the whole check (30 applicable presence.locations items); nearly all of "
            "the check's 10 problems") in prompt
    assert "| absent | 1 | - | 1 fail |" in prompt          # a one-item check gets no share


def test_prompt_lists_at_most_the_item_cap(monkeypatch):
    monkeypatch.setattr(ov, "_PROMPT_ITEMS", 3)
    items = [_it(f"rubric.a.e{i}", "fail") for i in range(5)]
    prompt = overview_prompt(items, group_problems(items, SPEC), tally(items), SPEC)
    assert prompt.endswith("(+2 more problem item(s) not shown)")
    assert sum(1 for line in prompt.splitlines() if line.startswith("- fail | rubric.a.")) == 3


@pytest.mark.parametrize("k, n, word", [
    (4, 4, "all"), (9, 10, "nearly all"), (27, 37, "most"), (15, 32, "about half"),
    (20, 53, "a minority"), (5, 42, "a few"),
])
def test_share_words(k, n, word):
    assert ov._share(k, n) == word


# --- write_overview ---------------------------------------------------------- #

PCS = [_pc("ned", "Ned"), _pc("sk", "Skjöldr"), _it("rubric.sections.a", "pass", "present")]
HEADLINE = "2 fail; 1 of 3 applicable criteria pass. "


def test_without_a_client_the_template_is_used():
    assert write_overview(PCS, SPEC) == _template(PCS)


def test_no_model_call_when_nothing_failed_or_was_partial():
    client = Scripted(_reply("unused"))
    passing = [_it("rubric.a.b", "pass")]
    assert write_overview(passing, SPEC, client) == "All 1 applicable criteria pass."
    skipped_only = [_it("rubric.a.b", "skipped", "errored"), _it("rubric.a.c", "pass")]
    assert write_overview(skipped_only, SPEC, client) == _template(skipped_only)
    assert client.calls == []


def test_the_model_sentence_follows_python_counts():
    client = Scripted(_reply("Every player character lacks the trailing '*' marker."))
    assert write_overview(PCS, SPEC, client) == \
        HEADLINE + "Every player character lacks the trailing '*' marker."
    assert len(client.calls) == 1 and client.calls[0][0] == OVERVIEW_SYSTEM


def test_a_missing_end_mark_is_added():
    client = Scripted(_reply("  Every player character lacks the marker  "))
    assert write_overview(PCS, SPEC, client) == HEADLINE + "Every player character lacks the marker."


@pytest.mark.parametrize("bad", [
    _reply("All 2 player characters lack the marker."),               # a digit: Python owns counts
    _reply("Both PCs lack the marker. The rest passed."),             # two sentences
    _reply("word " * 100),                                            # a run-on
    _reply(""),                                                       # empty
    json.dumps({"summary": "wrong key"}),                             # wrong shape
    "not json at all",
])
def test_an_unusable_reply_is_retried_once(bad):
    client = Scripted(bad, _reply("Every player character lacks the marker."))
    assert write_overview(PCS, SPEC, client) == HEADLINE + "Every player character lacks the marker."
    assert len(client.calls) == 2


def test_two_unusable_replies_fall_back_to_the_template():
    client = Scripted(_reply("All 2 PCs fail."), "garbage")
    assert write_overview(PCS, SPEC, client) == _template(PCS)
    assert len(client.calls) == 2


def test_a_client_error_falls_back_to_the_template_without_retrying():
    client = Scripted(raises=RuntimeError("boom"))
    assert write_overview(PCS, SPEC, client) == _template(PCS)
    assert len(client.calls) == 1
