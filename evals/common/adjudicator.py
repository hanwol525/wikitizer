"""The self-consistency voting engine shared by every eval's LLM adjudicator.

An eval's adjudicator subclasses ``BaseAdjudicator`` and adds its own tiny single-purpose
prompts + candidate payloads + label vocab; the voting machinery lives here. Each check
judges its candidate set in batches of ``batch_size``, each batch ``votes`` times, and takes a
per-candidate majority; the verdicts fold into ONE ``Item`` (``engine="model"``).

FIX #5 (vote hygiene): a vote that returns the wrong number of verdicts is discarded as an
abstain, so misaligned indices can never silently corrupt the per-candidate majority; if
EVERY vote is malformed the check fails CLOSED with a ``[REVIEW]`` note (never a false pass);
``votes`` is odd so a per-candidate majority rarely ties, and a tie is resolved toward the
"needs a human" (bad) label and flagged ``[REVIEW]``.

Both reply shapes are batched the same way: the flat ``{"verdicts":[...]}`` path in ``_judge``
and the record ``{"results":[{...}, ...]}`` path in ``_vote_record_batches``. A small judge asked
for dozens of answers in one reply miscounts, and a wrong-length vote is discarded, so without
batching one bad count could fail every item of a check; with it, a failed batch fails closed
for its own items only.
"""

import json
import logging
from collections import Counter
from typing import List, NamedTuple, Optional, Tuple

from agents.base import loads_tolerant

from evals.common.models import Engine, Evidence, Item, Status

logger = logging.getLogger("evals.common.adjudicator")


def _safe_parse(raw: str):
    """Parse a model reply into a dict, tolerating fences/preambles; None on failure."""
    try:
        parsed = loads_tolerant(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


class RecordBatch(NamedTuple):
    """One batch of a batched record vote: items ``start`` .. ``stop - 1`` (global indices) and
    that batch's valid votes, as ``_vote_records`` returns them (``None`` when every vote in the
    batch was malformed, so its items fail closed)."""

    start: int
    stop: int
    votes: Optional[List[List[dict]]]


class BaseAdjudicator:
    """Runs voted model checks against an injected ``model_client`` (anything with
    ``complete(system, user) -> str``). Subclasses add the eval-specific ``judge_*`` methods;
    they get ``_vote`` / ``_judge`` for free and override ``describe`` to attach criterion
    prose to the emitted items."""

    # Max candidates per judge call (``_judge`` and ``_vote_record_batches``): small enough that a
    # flash-sized judge reliably returns exactly one verdict per numbered item.
    batch_size = 20

    def __init__(self, model_client, votes: int = 3):
        self.model_client = model_client
        self.votes = max(1, votes)

    # --- item construction -------------------------------------------------- #

    def describe(self, cid: str) -> Optional[str]:
        """The criterion prose for an item id. Default: none; a subclass overrides this to
        inject its own id->prose map so the folded ``Item`` carries a description."""
        return None

    def _model_item(self, cid: str, status: Status, evidence: Evidence) -> Item:
        return Item(id=cid, description=self.describe(cid), engine=Engine.MODEL,
                    status=status, evidence=evidence)

    # --- voting ------------------------------------------------------------- #

    def _vote(self, system: str, user: str, n: int, allowed: set,
              bad_label: str) -> Tuple[Optional[List[str]], List[int]]:
        """Return (per-candidate majority labels, disagreement indices). ``labels`` is None
        when EVERY vote was malformed (caller fails closed). FIX #5 lives here."""
        valid_votes: List[List[str]] = []
        for _ in range(self.votes):
            raw = self.model_client.complete(system, user)
            parsed = _safe_parse(raw)
            verdicts = parsed.get("verdicts") if isinstance(parsed, dict) else None
            if not isinstance(verdicts, list) or len(verdicts) != n:
                logger.debug("discarding a malformed vote (verdicts=%r)", verdicts)
                continue
            valid_votes.append([str(v).strip() for v in verdicts])
        if not valid_votes:
            return None, list(range(n))

        labels: List[str] = []
        disagreements: List[int] = []
        for i in range(n):
            col = [v[i] for v in valid_votes if v[i] in allowed]
            if not col:
                labels.append(bad_label)
                disagreements.append(i)
                continue
            counts = Counter(col).most_common()
            if len(counts) > 1 and counts[0][1] == counts[1][1]:
                labels.append(bad_label)          # tie -> surface for review
                disagreements.append(i)
            else:
                labels.append(counts[0][0])
                if len(set(col)) > 1:
                    disagreements.append(i)       # a non-unanimous but decided split
        return labels, disagreements

    def _judge(self, cid: str, system: str, rows: List[str], candidates: List[dict],
               allowed: set, bad_label: str, offender_label: str) -> Item:
        """Fold a voted judgment over ``candidates`` into ONE ``Item``: fail-closed when the
        model returned nothing parseable, pass when no candidate is an offender, else fail
        with the offenders in the evidence.

        ``rows`` is one un-numbered text row per candidate. They are judged in batches of
        ``batch_size`` (each batch numbered 1..k and voted ``votes`` times on its own), because
        a small judge asked for 100+ verdicts in one reply routinely miscounts -- and a
        wrong-length vote is discarded (FIX #5), so one big prompt could lose EVERY vote."""
        labels: List[str] = []
        disagreements: List[int] = []
        failed_batches = 0
        unjudged_lines: List[int] = []
        n_batches = 0
        for start in range(0, len(candidates), self.batch_size):
            n_batches += 1
            batch_rows = rows[start:start + self.batch_size]
            batch = candidates[start:start + self.batch_size]
            user = "Items:\n" + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(batch_rows))
            b_labels, b_dis = self._vote(system, user, len(batch), allowed, bad_label)
            if b_labels is None:
                failed_batches += 1
                unjudged_lines.extend(c.get("lineno") for c in batch if c.get("lineno"))
                continue
            labels.extend(b_labels)
            disagreements.extend(start + i for i in b_dis)
        if failed_batches:
            return self._model_item(cid, Status.FAIL, Evidence(
                lines=unjudged_lines,
                detail=(f"[REVIEW] model returned no parseable verdicts for {failed_batches} of "
                        f"{n_batches} batch(es); failing closed")))
        offenders = [c for c, lab in zip(candidates, labels) if lab == offender_label]
        note = ""
        if disagreements:
            note = f" ({len(disagreements)} candidate(s) had split votes -- [REVIEW])"
            logger.warning("[REVIEW] %s: %d candidate(s) had split votes across %d votes",
                           cid, len(disagreements), self.votes)
        if not offenders:
            return self._model_item(cid, Status.PASS, Evidence(
                lines=[], detail=f"{len(candidates)} candidate(s) judged, none flagged" + note))
        off_lines = [c.get("lineno") for c in offenders if c.get("lineno")]
        names = [c.get("label") or c.get("name") or c.get("figure") or "?" for c in offenders]
        return self._model_item(cid, Status.FAIL, Evidence(
            lines=off_lines,
            detail=f"{len(offenders)} of {len(candidates)} candidate(s) flagged" + note,
            found="; ".join(str(x) for x in names[:8])))

    # --- record voting ({"results":[{...}, ...]} replies) ------------------- #
    # The record-shaped sibling of ``_vote`` (which folds a flat ``{"verdicts":[...]}`` label
    # list). Evals whose per-candidate reply is a dict-per-record (rubric's present/match, gbf's
    # pairing) share this hygiene here rather than each redefining it. ``_fold_bool`` / ``_companion``
    # fold one field across the votes; a subclass adds any label-specific resolution on top.

    def _vote_records(self, system: str, user: str, n: int) -> Optional[List[List[dict]]]:
        """Call the model ``self.votes`` times; parse each as ``{"results":[...]}`` of length
        ``n``. Discard a reply whose length != n (or with a non-dict record) as an abstain.
        Return the list of valid vote-record-lists, or ``None`` if every reply was malformed."""
        valid: List[List[dict]] = []
        for _ in range(self.votes):
            parsed = _safe_parse(self.model_client.complete(system, user))
            results = parsed.get("results") if isinstance(parsed, dict) else None
            if not isinstance(results, list) or len(results) != n:
                logger.debug("discarding a malformed record vote (results=%r)", results)
                continue
            if not all(isinstance(r, dict) for r in results):
                logger.debug("discarding a record vote with a non-dict record")
                continue
            valid.append(results)
        return valid or None

    def _vote_record_batches(self, system: str, rows: List[str], *, head: str = "",
                             tail: str = "", base: int = 1, label: str = "") -> List[RecordBatch]:
        """Record-vote over ``rows`` in batches of ``batch_size``, the record twin of ``_judge``'s
        batching, so one miscounted reply costs at most one batch, never a whole check.

        ``rows`` are UN-numbered: every batch numbers its own rows from ``base`` (1 for a 1-based
        list, 0 for a 0-based one), so an item's position in a reply is always batch-local. The
        context the items are matched against goes in ``head`` / ``tail`` and is repeated whole in
        every batch, so an index INTO that context (a ``match``, a ``wof_index``) stays global.
        Each batch runs through the unchanged ``_vote_records``: a wrong-length vote abstains
        within its batch (FIX #5), and a batch whose every vote is malformed comes back with
        ``votes=None``. With ``len(rows) <= batch_size`` this is exactly one ``_vote_records``
        call with the same prompt the unbatched code sent.

        ``label`` names the check in the logs: one INFO line with the batch sizes, and a
        ``[REVIEW]`` warning for each failed batch."""
        batches: List[RecordBatch] = []
        for start in range(0, len(rows), self.batch_size):
            chunk = rows[start:start + self.batch_size]
            user = head + "\n".join(f"{base + k}. {r}" for k, r in enumerate(chunk)) + tail
            batches.append(RecordBatch(start, start + len(chunk),
                                       self._vote_records(system, user, len(chunk))))
        name = label or "record vote"
        if batches:
            logger.info("%s: %d item(s) in %d batch(es) (%s)", name, len(rows), len(batches),
                        "/".join(str(b.stop - b.start) for b in batches))
        for number, b in enumerate(batches, 1):
            if b.votes is None:
                logger.warning("[REVIEW] %s: no parseable verdicts for batch %d of %d (items %d-%d); "
                               "failing closed for those", name, number, len(batches),
                               b.start + 1, b.stop)
        return batches

    @staticmethod
    def _per_item_votes(batches: List[RecordBatch]) -> List[Tuple[Optional[List[List[dict]]], int]]:
        """One ``(votes, k)`` per item, in item order: its batch's valid votes (``None`` if that
        batch failed) and its batch-local index ``k``, which is what ``_fold_bool`` /
        ``_companion`` (and a subclass's own folds) index a vote with."""
        return [(b.votes, k) for b in batches for k in range(b.stop - b.start)]

    @staticmethod
    def _fold_bool(votes: List[List[dict]], i: int, field: str) -> Tuple[bool, bool]:
        """(majority, split) for ``results[*][i][field]`` read as bool. A tie resolves to
        ``False`` (the strict/bad direction). ``split`` flags a non-unanimous decision. Only a
        real JSON ``true`` counts as positive -- ``bool("false")`` is ``True``, so a stringly
        ``"false"``/``"no"`` must not be read with ``bool()``; anything non-``True`` fails closed."""
        decisions = [v[i].get(field) is True for v in votes]
        trues = sum(decisions)
        total = len(decisions)
        majority = trues * 2 > total
        split = 0 < trues < total
        return majority, split

    @staticmethod
    def _companion(votes: List[List[dict]], i: int, field: str, companion: str, majority: bool):
        """The companion value (``match`` index / ``span`` text) from the first vote whose
        decision matches the resolved majority."""
        for v in votes:
            if (v[i].get(field) is True) == majority:
                return v[i].get(companion)
        return None
