"""Rank-based, co-temporal-aware ordering check -- pure Python, no model call (its verdict rests on
the model-produced pairing, so the emitted item is still ``engine="model"``).

The gold's chronological ranks are the reference (``output/gbf_event_ranks.yaml`` -> ``{slug: rank}``;
co-temporal events SHARE a rank; rank-less events, e.g. "Could Not Place", are excluded). We read the
WOF's History events in document order, map each to its gold rank via the pairing map, and count
INVERSIONS: a pair the WOF orders opposite to the ranks. Same-rank (co-temporal) pairs never count --
swapping them is not an error.

The WOF History section is located by NORMALIZED name (FIX #3 spirit -- never an exact title-string
match), so a WOF that titles it "Timeline" still grades.

The WOF's own sub-groupings are honoured, matching every History shape the renderer emits:

* An event under a ``Could Not Place`` subheading is UNPLACED, not out of order -- the renderer
  lists that bucket alphabetically on purpose -- so it is left out of the inversion count and
  reported as unplaced instead (one stranded event used to read as 8 inversions). When NOTHING
  could be placed the renderer writes a note ("...couldn't be placed... listed alphabetically")
  instead of that subheading; a section carrying the note before its first event is all-unplaced.
* Every other subheading opens its own BLOCK, and pairs are compared only within a block:
  ``Undated Events`` is ordered among itself but not against the dated timeline, and with 2+
  calendar systems each ``### <System>`` section is a separate timeline that the renderer orders
  by event count, not by time ("events in different systems can't be reliably ordered").
* The verdict rests on the pairs that could actually be out of order -- two events in one block
  with DIFFERENT ranks (co-temporal events share a rank and can never invert). Fewer than 2 rankable
  events in total is ``na``; fewer than 2 placed (with unplaced ones) is ``fail``; no such pair in
  any block is ``na`` when nothing was left unplaced and ``fail`` otherwise.
"""

import logging
from typing import Dict, List, Optional, Tuple

from evals.common.models import Engine, Evidence, Item, Status
from evals.common.parse import ParsedWOF
from evals.gbf.pair import PairMap, gold_slug, norm_name

logger = logging.getLogger("evals.gbf.ordering")

_ORDERING_ID = "gbf.ordering"
_ORDERING_DESC = "History events in chronological order"
_MAX_PAIRS_SHOWN = 8
_MAX_UNPLACED_SHOWN = 8

# Normalized sub-grouping title of the unplaced bucket inside a History section.
_UNPLACED_TITLES = {"could not place"}
# The renderer's "nothing could be placed" note, which replaces the Could Not Place subheading when
# it would be the only content (renderer/markdown.py _COULD_NOT_PLACE_ONLY_NOTE). Matched loosely
# (casefolded, either apostrophe) so a reworded note that keeps these phrases still counts.
_UNPLACED_NOTE_PHRASES = ("couldn't be placed", "could not be placed", "listed alphabetically")


def _status(n_ranked: int, inversions: int, unplaced: int = 0) -> Status:
    """0 inversions -> PASS; a small minority (``<= max(1, n//10)``) -> PARTIAL; else FAIL. A twin of
    ``evals.fc.fc_lint.status_from_counts`` (kept local so GBF doesn't reach into another eval).
    An otherwise-clean order with a ranked event left unplaced is PARTIAL: the gold places it."""
    if inversions == 0:
        return Status.PARTIAL if unplaced else Status.PASS
    if inversions <= max(1, n_ranked // 10):
        return Status.PARTIAL
    return Status.FAIL


def _history_titles(gold: ParsedWOF, ranks: Dict[str, int]) -> set:
    """Normalized titles that count as the History section: the always-accepted "history"/"timeline"
    (the renderer emits one of those), plus the normalized title of whatever gold section actually
    holds ranked events (so a gold that named it differently still anchors the lookup)."""
    titles = {"history", "timeline"}
    for s in gold.sections:
        if any(gold_slug(e) in ranks for e in s.entries if not e.is_grouping):
            titles.add(norm_name(s.title))
    return titles


def _opens_with_unplaced_note(section) -> bool:
    """True when the section's text before its first entry carries the renderer's
    nothing-could-be-placed note (see ``_UNPLACED_NOTE_PHRASES``)."""
    first = min((e.lineno for e in section.entries), default=None)
    for lineno, line in section.body:
        if first is not None and lineno >= first:
            break
        text = line.casefold().replace("\u2019", "'")
        if any(p in text for p in _UNPLACED_NOTE_PHRASES):
            return True
    return False


def _wof_history_blocks(wof: ParsedWOF, titles: set) -> Tuple[List[List], List]:
    """The WOF History section's events as (ordered blocks, unplaced events), in document order.
    Events before any subheading form the first block; every subheading except ``Could Not
    Place`` opens a new block; everything under ``Could Not Place`` -- or the whole section, when
    it opens with the renderer's nothing-could-be-placed note -- is unplaced."""
    for s in wof.sections:
        if norm_name(s.title) not in titles:
            continue
        blocks: List[List] = [[]]
        unplaced: List = []
        if _opens_with_unplaced_note(s):
            # The renderer writes this note only when NOTHING could be placed, so the whole
            # section is unplaced -- whatever subheadings follow.
            return [], [e for e in s.entries if not e.is_grouping]
        mode = "block"
        for e in s.entries:
            if e.is_grouping:
                if norm_name(e.name) in _UNPLACED_TITLES:
                    mode = "unplaced"
                else:
                    mode = "block"
                    blocks.append([])
                continue
            (unplaced if mode == "unplaced" else blocks[-1]).append(e)
        return [b for b in blocks if b], unplaced
    return [], []


def score_ordering(gold: ParsedWOF, wof: ParsedWOF, pair_map: PairMap,
                   ranks: Dict[str, int]) -> Item:
    """Grade the WOF's History ordering against the gold ranks (see the module docstring):
    fewer than 2 rankable events in total (placed + unplaced) -> ``na``; fewer than 2 placed ->
    ``fail``; no block holding two placed events of DIFFERENT ranks -> ``na`` when nothing was left
    unplaced, else ``fail``. Otherwise the inversion count within blocks decides (0 -> ``pass``, or
    ``partial`` when ranked events were left unplaced)."""
    id_to_slug = pair_map.wof_id_to_slug()
    blocks, unplaced_events = _wof_history_blocks(wof, _history_titles(gold, ranks))

    def _rank(e) -> Optional[int]:
        slug = id_to_slug.get(id(e))
        return None if slug is None else ranks.get(slug)

    # (entry, rank) for each WOF history event that paired to a ranked gold event, per block, in
    # document order; and the ranked events the WOF left unplaced.
    ranked_blocks: List[List[Tuple[object, int]]] = [
        [(e, r) for e in block if (r := _rank(e)) is not None] for block in blocks]
    ranked = [pair for block in ranked_blocks for pair in block]
    unplaced = [e for e in unplaced_events if _rank(e) is not None]

    if len(ranked) + len(unplaced) < 2:
        return Item(id=_ORDERING_ID, description=_ORDERING_DESC, engine=Engine.MODEL,
                    status=Status.NA,
                    evidence=Evidence(lines=[], detail=f"only {len(ranked) + len(unplaced)} rankable "
                                                       "event(s) present; nothing to order"))

    unplaced_note = ""
    if unplaced:
        names = [repr(id_to_slug.get(id(e))) for e in unplaced[:_MAX_UNPLACED_SHOWN]]
        extra = len(unplaced) - len(names)
        unplaced_note = (f"; {len(unplaced)} ranked event(s) unplaced (could not be placed): "
                         + ", ".join(names) + (f" (+{extra} more)" if extra > 0 else ""))
    unplaced_lines = {e.lineno for e in unplaced if getattr(e, "lineno", None)}

    if len(ranked) < 2:
        return Item(id=_ORDERING_ID, description=_ORDERING_DESC, engine=Engine.MODEL,
                    status=Status.FAIL,
                    evidence=Evidence(lines=sorted(unplaced_lines),
                                      detail=f"only {len(ranked)} of {len(ranked) + len(unplaced)} "
                                             "ranked event(s) placed on a timeline" + unplaced_note))

    # A block can only hold an inversion if it has two events of DIFFERENT ranks (same-rank,
    # co-temporal events never invert), so only such blocks take part in the verdict.
    comparable = [b for b in ranked_blocks if len({r for _, r in b}) >= 2]
    if not comparable:
        # Ranked events exist, but no block can hold an inversion (one event per calendar system,
        # or only co-temporal events together). Nothing to order -- unless the WOF also left ranked
        # events unplaced.
        placed_lines = {e.lineno for e, _ in ranked if getattr(e, "lineno", None)}
        return Item(id=_ORDERING_ID, description=_ORDERING_DESC, engine=Engine.MODEL,
                    status=Status.FAIL if unplaced else Status.NA,
                    evidence=Evidence(lines=sorted(placed_lines | unplaced_lines) if unplaced else [],
                                      detail=f"no two of the {len(ranked)} placed ranked events of "
                                             "different ranks share a timeline block; nothing to "
                                             "compare" + unplaced_note))

    inversions: List[Tuple[object, int, object, int]] = []
    for block in ranked_blocks:                   # pairs are compared only within one block
        for a in range(len(block)):
            ea, ra = block[a]
            for b in range(a + 1, len(block)):
                eb, rb = block[b]
                if ra != rb and ra > rb:          # a is before b in the WOF but ranks later
                    inversions.append((ea, ra, eb, rb))

    n = sum(len(b) for b in comparable)          # the events that took part in a comparison
    status = _status(n, len(inversions), len(unplaced))
    blocks_note = f" within {len(comparable)} timeline blocks" if len(comparable) > 1 else ""
    lines = sorted({e.lineno for e, _ in ranked if getattr(e, "lineno", None)})
    if not inversions:
        return Item(id=_ORDERING_ID, description=_ORDERING_DESC, engine=Engine.MODEL, status=status,
                    evidence=Evidence(lines=sorted(set(lines) | unplaced_lines) if unplaced else lines,
                                      detail=f"{n} events in chronological order{blocks_note} "
                                             "(0 inversions)" + unplaced_note))

    shown = inversions[:_MAX_PAIRS_SHOWN]
    parts = [f"expected {id_to_slug.get(id(eb))!r} before {id_to_slug.get(id(ea))!r}, "
             f"WOF had {id_to_slug.get(id(ea))!r} before {id_to_slug.get(id(eb))!r}"
             for ea, _ra, eb, _rb in shown]
    more = f" (+{len(inversions) - len(shown)} more)" if len(inversions) > len(shown) else ""
    inv_lines = sorted({ln for ea, _ra, eb, _rb in inversions
                        for ln in (getattr(ea, "lineno", None), getattr(eb, "lineno", None)) if ln}
                       | unplaced_lines)
    return Item(id=_ORDERING_ID, description=_ORDERING_DESC, engine=Engine.MODEL, status=status,
                evidence=Evidence(lines=inv_lines,
                                  detail=f"{len(inversions)} inversion(s) across {n} events"
                                         f"{blocks_note}: " + "; ".join(parts) + more + unplaced_note))
