"""Hybrid entry pairing -- the GBF spine, run as its own pass BEFORE any meaning judgment.

For each gold entry we find the WOF entry that is the same entity, or ``None``. Two stages:
  1. **Python exact locks** (deterministic, no model): equal anchor slug, then equal normalized
     name. Each fires ONLY when the key is unique on both sides (an ambiguous key never false-locks;
     a certain match never wastes a model call -- a model can only add error to ``aldenburg <->
     aldenburg``).
  2. **Model residual** (voted, gold entries in batches of 20 with the whole WOF residual as
     context): the still-unmatched gold + WOF entries go to the judge, which matches same-entity
     pairs. A residual gold entry the model can't place stays unmatched. A batch that returns
     nothing parseable leaves only ITS gold entries unjudged (``failed_indices``), and a gold entry
     that loses its WOF match to an entry from a DIFFERENT batch is recorded as contested
     (``contested_indices``) -- neither batch could see the other's claim, so it isn't judged.

Keeping pairing a separate pass means a pairing miss never hides inside a meaning verdict, and the
ordering check reuses the exact same map (zero extra calls). Layering: GBF does not import from
``evals/rubric/`` -- the tiny name-normalizer + slug-id are reimplemented here as local twins of
``rubric.resolve.section_key`` / ``entity_slug`` (see ``norm_name`` / ``_slug_id``).
"""

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from evals.common.parse import Entry, ParsedWOF
from evals.common.slugify import slugify

logger = logging.getLogger("evals.gbf.pair")

_WS = re.compile(r"\s+")


def norm_name(name: str) -> str:
    """Normalized join key for an exact-name lock (a local twin of ``rubric.resolve.section_key``):
    strip, casefold, treat ``&`` as ``and``, collapse whitespace. So "The Kraken Clan" folds only
    with an identically-worded name -- articles are NOT stripped here (that would over-merge e.g. a
    Location "Citadel" with an Organization "The Citadel")."""
    s = (name or "").strip().casefold().replace("&", " and ")
    return _WS.sub(" ", s).strip()


def _slug_id(name: str) -> str:
    """A criterion-id slug for a gold entry name (a local twin of ``rubric.resolve.entity_slug``):
    the shared golden-convention slugifier, with a stable ``unnamed-<hash>`` fallback for a
    letterless name so an id never ends in a schema-invalid trailing dot."""
    s = slugify(name)
    if s:
        return s
    return "unnamed-" + hashlib.sha1((name or "").encode("utf-8")).hexdigest()[:8]


def gold_slug(entry: Entry) -> str:
    """The slug identifying a gold entry: its authored anchor when it has one (unique in the gold,
    and the key the ranks YAML uses), else a slug of its name."""
    return entry.anchor_id or _slug_id(entry.name)


def real_entries(parsed: ParsedWOF) -> List[Entry]:
    """Every real content entry across the document, in section-then-document order, EXCLUDING the
    footnotes section (identity check -- it is also present in ``parsed.sections``) and grouping
    headings (``is_grouping`` labels like "Could Not Place", which are not entities)."""
    out: List[Entry] = []
    for sec in parsed.sections:
        if sec is parsed.footnotes_section:
            continue
        for e in sec.entries:
            if not e.is_grouping:
                out.append(e)
    return out


class ResidualMapping(dict):
    """``GbfAdjudicator.pair_residual``'s result: ``{local gold index: local wof index or None}``,
    plus ``batch_of`` -- ``{local gold index: the number of the batch it was judged in}``. The
    batches are not always ``batch_size`` wide (a failed batch is halved and re-asked), so
    ``pair()`` reads which entries shared a reply from here rather than from ``batch_size``."""

    def __init__(self, mapping=(), batch_of: Optional[Dict[int, int]] = None):
        super().__init__(mapping)
        self.batch_of: Dict[int, int] = dict(batch_of or {})


class ResidualPairingError(RuntimeError):
    """Raised by ``GbfAdjudicator.pair_residual`` when at least one residual batch returned no
    parseable verdicts. It carries what DID parse, so ``pair()`` keeps those pairs and only the
    failed batch's gold entries go unjudged: ``mapping`` is ``{local gold index: local wof index or
    None}`` for the batches that parsed, ``failed`` the local gold indices whose batch did not, and
    ``batch_of`` the batch each local gold index was judged in (see ``ResidualMapping``)."""

    def __init__(self, mapping: Dict[int, Optional[int]], failed,
                 batch_of: Optional[Dict[int, int]] = None):
        self.mapping = ResidualMapping(mapping, batch_of)
        self.failed = tuple(failed)
        super().__init__(f"residual pairing: no parseable verdicts for {len(self.failed)} gold "
                         f"entr(y/ies)")


@dataclass
class PairMap:
    """The result of pairing. All lists are parallel by gold-entry index.

    ``matched[i]`` is the WOF ``Entry`` gold entry ``i`` paired to, or ``None``.
    ``residual_indices`` are the gold indices that were sent to the model. Of those:
      * ``failed_indices`` could not be judged -- their residual batch returned nothing parseable,
        or the call itself errored (then every residual index). The runner marks them ``skipped``
        (we couldn't judge, not "absent"). ``residual_failed`` is ``bool(failed_indices)``: pairing
        is then unreliable, so the runner also skips ordering.
      * ``contested_indices`` lost their WOF match to a gold entry judged in a DIFFERENT batch
        (first match wins). Neither batch saw the other's claim, so the runner marks them
        ``skipped`` + ``[REVIEW]`` rather than a false ``na``; they do NOT skip ordering.
    A same-batch conflict is a considered choice by one reply: its loser stays a plain unmatched
    entry (``na``)."""

    gold_entries: List[Entry]
    gold_slugs: List[str]
    matched: List[Optional[Entry]]
    residual_failed: bool = False
    residual_indices: Tuple[int, ...] = field(default_factory=tuple)
    failed_indices: Tuple[int, ...] = field(default_factory=tuple)
    contested_indices: Tuple[int, ...] = field(default_factory=tuple)

    def wof_id_to_slug(self) -> Dict[int, str]:
        """``{id(wof_entry): gold_slug}`` for the matched pairs -- ordering uses object identity to
        map a WOF History entry back to its gold slug (WOF entries are unhashable dataclasses, and
        first-wins pairing guarantees each WOF entry appears at most once)."""
        return {id(w): s for w, s in zip(self.matched, self.gold_slugs) if w is not None}


def _lock_by_key(key_fn, gold_es, wof_es, matched, used_wof):
    """Fill ``matched`` for any still-unmatched gold entry whose ``key_fn`` value is unique among
    still-unmatched gold AND among still-unmatched WOF (uniqueness-gated, so an ambiguous key is
    left for the model). Mutates ``matched`` + ``used_wof`` in place."""
    gold_unmatched = [i for i in range(len(gold_es)) if matched[i] is None]
    wof_unmatched = [j for j in range(len(wof_es)) if j not in used_wof]

    gold_by_key: Dict[str, List[int]] = {}
    for i in gold_unmatched:
        k = key_fn(gold_es[i])
        if k:
            gold_by_key.setdefault(k, []).append(i)
    wof_by_key: Dict[str, List[int]] = {}
    for j in wof_unmatched:
        k = key_fn(wof_es[j])
        if k:
            wof_by_key.setdefault(k, []).append(j)

    for k, gis in gold_by_key.items():
        wjs = wof_by_key.get(k)
        if len(gis) == 1 and wjs is not None and len(wjs) == 1:
            matched[gis[0]] = wof_es[wjs[0]]
            used_wof.add(wjs[0])


def pair(parsed_wof: ParsedWOF, gold: ParsedWOF, adj) -> PairMap:
    """Pair each gold entry to a WOF entry (or ``None``). Python exact locks first, then the voted,
    batched model residual. The residual call is guarded here (co-located with the pairing it
    serves): a batch that returned nothing parseable (``ResidualPairingError``) leaves just its gold
    entries unjudged and keeps every other batch's pairs; any other error leaves the whole residual
    unjudged. Either way those entries land in ``failed_indices`` for the runner to mark ``skipped``
    (never a false ``na``). A gold entry that loses its WOF match to one from another batch lands in
    ``contested_indices``."""
    gold_es = real_entries(gold)
    wof_es = real_entries(parsed_wof)
    gold_slugs = [gold_slug(e) for e in gold_es]
    matched: List[Optional[Entry]] = [None] * len(gold_es)
    used_wof: set = set()

    # Stage 1: exact locks, anchor first (most certain), then normalized name.
    _lock_by_key(lambda e: (e.anchor_id or "").strip(), gold_es, wof_es, matched, used_wof)
    _lock_by_key(lambda e: norm_name(e.name), gold_es, wof_es, matched, used_wof)

    # Stage 2: model residual over what's left on both sides.
    residual_gold_idx = [i for i in range(len(gold_es)) if matched[i] is None]
    residual_wof_idx = [j for j in range(len(wof_es)) if j not in used_wof]
    residual_indices: Tuple[int, ...] = ()
    failed_indices: Tuple[int, ...] = ()
    contested: List[int] = []

    if residual_gold_idx and residual_wof_idx:
        residual_indices = tuple(residual_gold_idx)
        gold_residual = [gold_es[i] for i in residual_gold_idx]
        wof_residual = [wof_es[j] for j in residual_wof_idx]
        mapping: Dict[int, Optional[int]] = {}
        try:
            mapping = adj.pair_residual(gold_residual, wof_residual)
        except ResidualPairingError as exc:          # some batches parsed: keep their pairs
            mapping = exc.mapping
            failed_indices = tuple(residual_gold_idx[local] for local in exc.failed
                                   if 0 <= local < len(residual_gold_idx))
            logger.warning("[REVIEW] gbf residual pairing: %d of %d gold entr(y/ies) could not be "
                           "judged (a batch returned no parseable verdicts); keeping the other pairs",
                           len(failed_indices), len(residual_gold_idx))
        except Exception as exc:                     # noqa: BLE001 -- degrade, never abort
            logger.warning("[REVIEW] gbf residual pairing errored (%s); leaving %d gold entr(y/ies) "
                           "unpaired", exc, len(residual_gold_idx))
            failed_indices = residual_indices
        # Which batch each residual gold row was judged in: read off the adjudicator's result when
        # it says (a rescued batch is split into smaller ones, so batch_size alone can be wrong);
        # otherwise the rows were batched consecutively by batch_size, so local // batch_size.
        # Without a usable batch_size either, everything was one batch.
        batch_of = getattr(mapping, "batch_of", None) or {}
        batch_size = getattr(adj, "batch_size", None)
        if type(batch_size) is not int or batch_size < 1:
            batch_size = max(1, len(residual_gold_idx))

        def _batch(local: int) -> int:
            return batch_of.get(local, local // batch_size)
        claimed_by: Dict[int, int] = {}              # wof index -> local gold index that won it
        for local_g, local_w in sorted(mapping.items()):
            if local_w is None:
                continue
            if not (0 <= local_g < len(residual_gold_idx)) or not (0 <= local_w < len(residual_wof_idx)):
                continue
            gi = residual_gold_idx[local_g]
            wj = residual_wof_idx[local_w]
            if matched[gi] is not None or wj in used_wof:
                owner = claimed_by.get(wj)
                if owner is not None and _batch(owner) != _batch(local_g):
                    # Judged in different batches, so neither reply could see the other's claim:
                    # first match wins, and the loser is recorded as contested (skipped, not na).
                    contested.append(gi)
                    logger.warning("[REVIEW] gbf residual pairing: gold #%d and gold #%d were judged "
                                   "in different batches and both matched wof #%d; keeping the first, "
                                   "marking gold #%d contested", residual_gold_idx[owner], gi, wj, gi)
                else:
                    logger.warning("[REVIEW] gbf residual pairing proposed a conflicting match "
                                   "(gold #%d / wof #%d); keeping the first", gi, wj)
                continue
            matched[gi] = wof_es[wj]
            used_wof.add(wj)
            claimed_by[wj] = local_g

    unmatched = sum(1 for m in matched if m is None)
    extra_wof = len(wof_es) - len(used_wof)
    if extra_wof:
        logger.info("gbf pairing: %d WOF entr(y/ies) not present in the gold (ignored for scoring)",
                    extra_wof)
    logger.info("gbf pairing: %d/%d gold entries matched (%d unmatched)",
                len(gold_es) - unmatched, len(gold_es), unmatched)
    return PairMap(gold_es, gold_slugs, matched, bool(failed_indices), residual_indices,
                   failed_indices, tuple(contested))


def majority_index(mapping_votes: List[Dict[int, Optional[int]]], n: int,
                   offset: int = 0) -> Dict[int, Optional[int]]:
    """Fold per-index integer votes (residual pairing) into a per-index majority. For each of the
    ``n`` residual gold indices, take the most common non-negative ``wof_index`` across the votes;
    a tie, an all-``None`` column, or no votes -> ``None`` (leave unmatched) + a ``[REVIEW]`` log.
    ``offset`` only shifts the index the tie log names (a batch's first residual index), so the log
    points at the right entry; the returned keys are always ``0 .. n-1``."""
    out: Dict[int, Optional[int]] = {}
    for i in range(n):
        col = [v.get(i) for v in mapping_votes]
        choices = [c for c in col if isinstance(c, int) and not isinstance(c, bool) and c >= 0]
        if not choices:
            out[i] = None
            continue
        counts = Counter(choices).most_common()
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            logger.warning("[REVIEW] gbf residual pairing: tie for residual gold #%d; leaving "
                           "unmatched", i + offset)
            out[i] = None
        else:
            out[i] = counts[0][0]
    return out
