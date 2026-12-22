"""Tests for evals/gbf/ordering.py -- rank-based, co-temporal-aware inversion count. Fully offline
(pairing is by exact anchor, so no model call is needed)."""

from evals.common.models import Status
from evals.common.parse import parse_wof
from evals.gbf.adjudicator import GbfAdjudicator
from evals.gbf.ordering import score_ordering
from evals.gbf.pair import pair

# ev-b and ev-c are CO-TEMPORAL (share rank 2); swapping them must not count as an inversion.
_RANKS = {"ev-a": 1, "ev-b": 2, "ev-c": 2, "ev-d": 3}

# A Locations section with a level-3 entity makes parse_wof detect the title, so ``## History``
# parses as a SECTION (not an entry) -- exactly as a real renderer WOF is shaped.
_GOLD = """# Gold

## Locations

### <a id="place"></a>Place

A place.

## History

- <a id="ev-a"></a>**Event A** — the first age.
- <a id="ev-b"></a>**Event B** — the second age.
- <a id="ev-c"></a>**Event C** — also the second age.
- <a id="ev-d"></a>**Event D** — the third age.
- <a id="ev-e"></a>**Event E** — undated, could not be placed.
"""


class _NoModel:
    model = "x"; provider = "openrouter"; temperature = 0.6; thinking = False; base_url = None
    def complete(self, system, user):                    # pragma: no cover - never called
        raise AssertionError("ordering tests must not call the model")


def _score(wof_md, ranks=None):
    gold = parse_wof(_GOLD)
    wof = parse_wof(wof_md)
    pm = pair(wof, gold, GbfAdjudicator(_NoModel(), votes=1))
    return score_ordering(gold, wof, pm, ranks if ranks is not None else _RANKS)


def _hist(*bullets, title="History"):
    # The Locations section (with a level-3 entity) triggers title detection so ``## {title}``
    # parses as a section; "Place" also pairs by anchor with the gold.
    body = "\n".join(bullets)
    return ("# WOF\n\n## Locations\n\n### <a id=\"place\"></a>Place\n\nA place.\n\n"
            f"## {title}\n\n{body}\n")


_A = '- <a id="ev-a"></a>**Event A** — first.'
_B = '- <a id="ev-b"></a>**Event B** — second.'
_C = '- <a id="ev-c"></a>**Event C** — second too.'
_D = '- <a id="ev-d"></a>**Event D** — third.'


def test_in_order_passes():
    item = _score(_hist(_A, _B, _C, _D))
    assert item.id == "gbf.ordering"
    assert item.status == Status.PASS
    assert "0 inversions" in item.evidence.detail


def test_non_cotemporal_reversal_fails():
    # D (rank 3) placed first -> inverts against A, B, C (3 inversions, n=4 -> fail)
    item = _score(_hist(_D, _A, _B, _C))
    assert item.status == Status.FAIL
    assert "inversion" in item.evidence.detail
    assert "ev-d" in item.evidence.detail and "ev-a" in item.evidence.detail


def test_single_inversion_is_partial():
    # swap only D and C-position: A, B, D, C -> D(3) before C(2) = 1 inversion; n=4 -> partial
    item = _score(_hist(_A, _B, _D, _C))
    assert item.status == Status.PARTIAL


def test_cotemporal_swap_adds_no_inversion():
    # B and C share rank 2; swapping them is NOT an inversion.
    item = _score(_hist(_A, _C, _B, _D))
    assert item.status == Status.PASS
    assert "0 inversions" in item.evidence.detail


def test_fewer_than_two_ranked_events_is_na():
    item = _score(_hist(_A))
    assert item.status == Status.NA
    assert "nothing to order" in item.evidence.detail


def test_rankless_event_is_excluded():
    # Event E has no rank; including it must not affect the (in-order) A,B,C,D verdict.
    e = '- <a id="ev-e"></a>**Event E** — undated.'
    item = _score(_hist(_A, _B, e, _C, _D))
    assert item.status == Status.PASS


def test_history_located_by_normalized_name_timeline():
    # A WOF that titles the section "Timeline" (not "History") must still grade.
    item = _score(_hist(_A, _B, _C, _D, title="Timeline"))
    assert item.status == Status.PASS


def test_missing_history_section_is_na():
    wof = "# WOF\n\n## Locations\n\n### <a id=\"somewhere\"></a>Somewhere\n\nA place.\n"
    item = _score(wof)
    assert item.status == Status.NA


# --- the WOF's own sub-groupings: Could Not Place is unplaced, Undated Events is its own block -- #

_CNP = "\n### Could Not Place\n"
_UNDATED = "\n### Undated Events\n"


def test_an_event_under_could_not_place_is_unplaced_not_inverted():
    # The renderer lists Could Not Place alphabetically; D sitting there after A, B, C used to read
    # as in order by luck -- and an EARLY event there as inversions. Either way it is unplaced.
    item = _score(_hist(_B, _C, _D, _CNP, _A))
    assert item.status == Status.PARTIAL                  # clean order, but the gold places A
    assert "0 inversions" in item.evidence.detail
    assert "1 ranked event(s) unplaced" in item.evidence.detail and "'ev-a'" in item.evidence.detail


def test_unplaced_events_do_not_hide_real_inversions():
    item = _score(_hist(_D, _B, _CNP, _A))
    assert item.status == Status.PARTIAL                  # 1 inversion of 2 placed: a small minority
    assert "1 inversion(s) across 2 events" in item.evidence.detail
    assert "unplaced" in item.evidence.detail


def test_undated_events_are_ordered_only_among_themselves():
    # D is dated-timeline; A, B sit in Undated Events after it. Comparing across blocks would
    # count D-before-A and D-before-B as inversions; within the undated block A, B are in order.
    item = _score(_hist(_C, _D, _UNDATED, _A, _B))
    assert item.status == Status.PASS
    assert "0 inversions" in item.evidence.detail


def test_inversions_inside_the_undated_block_still_count():
    item = _score(_hist(_A, _UNDATED, _D, _B))
    assert "1 inversion(s)" in item.evidence.detail


def test_everything_unplaced_but_one_fails():
    item = _score(_hist(_A, _CNP, _B, _D))
    assert item.status == Status.FAIL
    assert "only 1 of 3 ranked event(s) placed" in item.evidence.detail


def test_order_inside_could_not_place_never_counts():
    item = _score(_hist(_A, _B, _CNP, _D, _C))            # D before C, but both unplaced
    assert "0 inversions" in item.evidence.detail
    assert "2 ranked event(s) unplaced" in item.evidence.detail


# --- the real renderer shapes (render_history output, not hand-written markdown) ------------ #

def _rendered_wof(events):
    from models.lore import HistoryEvent, Scope
    from renderer.crosslink import build_crosslink_map
    from renderer.footnotes import FootnoteRegistry
    from renderer.markdown import render_history

    evs = [HistoryEvent(name=n, description=f"{n} happened.", scope=Scope.WORLD,
                        calendar_system=sys_, chronological_position=pos)
           for n, sys_, pos in events]
    history = render_history(evs, build_crosslink_map([], events=evs), FootnoteRegistry())
    return "# WOF\n\n## Locations\n\n### <a id=\"place\"></a>Place\n\nA place.\n\n" + history + "\n"


def test_a_history_where_nothing_could_be_placed_is_all_unplaced():
    # The renderer writes a note INSTEAD of "### Could Not Place" when that bucket is everything,
    # and lists the events alphabetically -- D, A, B, C order must not read as inversions.
    wof = _rendered_wof([("Event D", None, None), ("Event A", None, None),
                         ("Event B", None, None), ("Event C", None, None)])
    assert "### Could Not Place" not in wof and "listed alphabetically" in wof
    item = _score(wof)
    assert item.status == Status.FAIL
    assert "only 0 of 4 ranked event(s) placed" in item.evidence.detail
    assert "inversion" not in item.evidence.detail


def test_each_calendar_system_is_its_own_block():
    # Two systems: the renderer orders the system SECTIONS by event count, not time, so the
    # bigger "Late" system (B, C, D) is listed before "Early" (A). Each is in order on its own.
    wof = _rendered_wof([("Event A", "Early", 0),
                         ("Event B", "Late", 0), ("Event C", "Late", 1), ("Event D", "Late", 2)])
    assert wof.index("### Late") < wof.index("### Early")
    item = _score(wof)
    assert item.status == Status.PASS
    assert "0 inversions" in item.evidence.detail


def test_inversions_inside_one_calendar_system_still_count():
    wof = _rendered_wof([("Event A", "Early", 0), ("Event B", "Early", 1),
                         ("Event D", "Late", 0), ("Event C", "Late", 1), ("Event E", "Late", 2)])
    item = _score(wof, ranks={**_RANKS, "ev-e": 4})
    assert "1 inversion(s)" in item.evidence.detail and "within 2 timeline blocks" in item.evidence.detail


def test_no_two_ranked_events_sharing_a_block_is_na():
    item = _score(_hist(_A, "\n### Undated Events\n", _D))
    assert item.status == Status.NA
    assert "no two of the 2 placed ranked events of different ranks share a timeline block" \
        in item.evidence.detail


def test_no_shared_block_with_unplaced_events_fails():
    item = _score(_hist(_A, "\n### Undated Events\n", _D, "\n### Could Not Place\n", _B))
    assert item.status == Status.FAIL
    assert "nothing to compare" in item.evidence.detail and "1 ranked event(s) unplaced" in item.evidence.detail


def test_a_block_of_only_co_temporal_events_is_not_comparable():
    # B and C share rank 2, so their block can never hold an inversion: D, then B + C under
    # Undated Events, must not read as a fully checked, clean order (it used to PASS).
    item = _score(_hist(_D, _UNDATED, _B, _C))
    assert item.status == Status.NA
    assert "nothing to compare" in item.evidence.detail


def test_the_threshold_counts_only_events_in_comparable_blocks():
    # A 10-event block with ONE inversion (a small minority -> PARTIAL) beside a stray single
    # event: counting the stray one would not change the verdict here, but the detail and the
    # threshold must use the 10 compared events.
    ranks = {f"e{i}": i for i in range(10)} | {"stray": 99}
    bullets = [f'- <a id="e{i}"></a>**E{i}** — x.' for i in (1, 0, 2, 3, 4, 5, 6, 7, 8, 9)]
    gold = _GOLD + "".join(f'- <a id="e{i}"></a>**E{i}** — x.\n' for i in range(10)) + \
        '- <a id="stray"></a>**Stray** — x.\n'
    from evals.common.parse import parse_wof as _pw
    wof = _pw(_hist(*bullets, "\n### Undated Events\n", '- <a id="stray"></a>**Stray** — x.'))
    pm = pair(wof, _pw(gold), GbfAdjudicator(_NoModel(), votes=1))
    item = score_ordering(_pw(gold), wof, pm, ranks)
    assert item.status == Status.PARTIAL
    assert item.evidence.detail.startswith("1 inversion(s) across 10 events:")
    assert "timeline blocks" not in item.evidence.detail          # only ONE block was comparable


def test_a_rankless_entry_does_not_make_a_block_comparable():
    e = '- <a id="ev-e"></a>**Event E** — undated.'                  # in the gold, but unranked
    item = _score(_hist(_A, _UNDATED, _D, e))
    assert item.status == Status.NA


def test_the_nothing_placed_note_makes_the_whole_section_unplaced():
    note = ("**Important Note:** None of these events have a stated date or any clue to their order, "
            "so they couldn't be placed in a timeline. They're listed alphabetically.")
    item = _score(_hist(note, "", _A, _UNDATED, _B, _D))
    assert item.status == Status.FAIL
    assert "only 0 of 3 ranked event(s) placed" in item.evidence.detail
    assert "(could not be placed)" in item.evidence.detail and "Could Not Place" not in item.evidence.detail
