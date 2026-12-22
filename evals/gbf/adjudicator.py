"""The GBF model checks, run through the shared voting engine.

Two model methods, each over a tiny ``ParsedWOF``-narrowed candidate set (never raw markdown, never
the whole file):

  * ``pair_residual`` -- match the entries Python couldn't confidently lock, over the shared
    record-voting engine, the gold rows in batches of ``batch_size``
    (``_vote_record_batches`` -> ``pair.majority_index`` per batch).
  * ``judge_faithfulness`` -- ONE gold/WOF pair per call, voted (default 5x, the fuzziest judgment;
    never batched -- batching invites the exhaustive-context degradation we design around). The reply
    is claim-level (``affirmed``/``contradicted``/``omitted`` per gold claim + WOF-only ``extra``),
    folded DETERMINISTICALLY in Python into one ``Item`` status.

Claim counts vary per vote, so ``judge_faithfulness`` cannot use the fixed-length ``_vote_records``;
it uses a small local ``_vote_dicts`` loop and folds per vote. ``[EXTRA]`` notes are orthogonal to
the status -- they surface WOF claims the gold is silent on but never move the score.

``conflicts`` is a separate, narrow list: WOF statements that CANNOT be true of the entity at the
same time as the gold (a different species / age / sex / kinship, or a different person or role --
typically a fact that belongs to ANOTHER entry, as when a player's first-person facts land on the
wrong PC's page). Such a statement used to be filed as an ``[EXTRA]`` note and the entry passed;
now any conflict fails the vote, like a contradiction, even when the WOF also states the gold fact.
It is a separate field, rather than a looser ``contradicted``, on purpose: widening the per-claim
rule ("even if the WOF also says the gold fact") made the judge read compatible statements ("one
of its biggest cities" vs "Wulfrath is the biggest") as contradictions, while a dedicated list with
an explicit "could both be true? then not a conflict" test kept the calibrated per-claim verdicts
as they were. Each conflict carries the judge's own self-check (``gold`` = the gold statement it
clashes with, ``can_both_be_true``), and ``_conflicts`` drops one the judge itself calls compatible.
On a hand-labelled set (16 should-fail / 30 should-pass judgments: real wiki entries + the bake-off
fixtures, 5 votes each) this caught 16/16 with 2 false alarms, against 8/16 and 0 for the old
prompt. Both false alarms were the same entry, where the flash judge (thinking off) reads "Kriggy's
younger brother was named heir" as incompatible with "Kriggy is the older brother" despite the
prompt's own example -- a judge-capability limit, not a wording one. Each judged item also
carries the claim-level counts (``evidence.claims``) behind its detail; the fail-closed item (no
usable vote) carries none.
"""

import logging
from collections import Counter
from typing import Dict, List, Optional

from evals.common.adjudicator import BaseAdjudicator, _safe_parse
from evals.common.models import ClaimCounts, Engine, Evidence, Item, Status
from evals.gbf.pair import ResidualMapping, ResidualPairingError, gold_slug, majority_index

logger = logging.getLogger("evals.gbf.adjudicator")

_BODY_CLIP = 2000        # faithfulness needs the substance; per-pair narrowing keeps context bounded
_SNIPPET_CLIP = 200      # residual pairing only needs enough to recognize the same entity
_SPAN_CLIP = 160

PAIR_SYSTEM = (
    "You are matching entries between two versions of the same fantasy-wiki: a GOLD reference and a "
    "candidate (WOF). You are given the GOLD entries and the WOF entries that could NOT be matched "
    "automatically. For EACH gold entry, decide which WOF entry (if any) describes the SAME entity "
    "(same place/person/group/thing/event), allowing spelling and phrasing variants. Judge ONLY the "
    "provided names and snippets; do not invent entries. "
    'Output ONLY JSON: {"results":[{"gold_index":<int>,"wof_index":<int or null>}, ...]} with one '
    "object per GOLD entry, in the given order, using the 0-based indices shown. No prose."
)

FAITHFULNESS_SYSTEM = (
    "You are checking whether a candidate fantasy-wiki entry (WOF) is FAITHFUL IN MEANING to the "
    "GOLD entry for the same entity. Judge ONLY the two prose bodies provided -- use no outside "
    "knowledge. Steps:\n"
    "1. Extract the GOLD entry's key factual claims (the substantive assertions, not filler).\n"
    "2. For each gold claim, decide its status in the WOF body:\n"
    "   - 'affirmed'    : the WOF states the same fact, even if worded differently, more briefly, or "
    "using a different name/alias/spelling/title/cover identity for the same entity (quote the "
    "supporting WOF span in 'span').\n"
    "   - 'contradicted': the WOF asserts something that CANNOT both be true with the gold claim -- a "
    "direct factual conflict, e.g. a different place, person, number, outcome, or family/role "
    "relationship (quote the conflicting WOF span).\n"
    "   - 'omitted'     : the WOF does not state the claim, OR states only a weaker, partial, or more "
    "general version of it (quote the GOLD span in 'span').\n"
    "3. List any WOF claims the GOLD is silent on as 'extra' (these are notes only).\n"
    "4. Separately, list in 'conflicts' any WOF statement that CANNOT be true of this entity at the "
    "same time as the gold: it gives the entity a different species, age, sex, or family "
    "relationship than the gold states, or makes it a different person or role (gold: a "
    "princess's bodyguard -> WOF: 'she is the princess'). This applies EVEN IF the WOF elsewhere "
    "also states the gold fact -- a WOF that says both 'she is 12' and 'she is a 90-year-old "
    "dwarf' conflicts with the gold's '12-year-old halfling': a fact about some other entity has "
    "been attached to this one. For each candidate, quote the gold statement it clashes with in "
    "'gold', then ask whether both statements could be true at the same time, and record the "
    "answer in 'can_both_be_true': 'one of the largest towns' and 'another town is the largest' "
    "CAN both be true; 'her younger brother became heir' and 'she is his older sister' CAN both be "
    "true; 'she is 12' and 'she is 90' CANNOT. Only candidates with can_both_be_true=false are "
    "conflicts. A different name, alias, title, spelling, or cover identity for the same entity is "
    "never a conflict. Most entries have no conflicts: then return an empty list. A WOF that "
    "contradicts ITSELF -- stating the gold's fact AND its opposite, e.g. calling the same sibling "
    "both older and younger -- also has a conflict: list the statement that disagrees with the "
    "gold.\n"
    "The WOF is a shorter wiki and will usually say LESS than the gold: an abridgment, a dropped "
    "nuance, a more general phrasing, or a different name/alias for the same entity is 'omitted' or "
    "'affirmed', NEVER 'contradicted'. When both describe the SAME event or action, a participant, "
    "companion, or detail the WOF does not mention is 'omitted', EVEN IF the WOF adds its own details "
    "about that event (a cover identity, a motive, a method) -- added and omitted details coexist and "
    "are not a conflict. A contradiction needs the WOF to state the OPPOSITE (gold: 'fled with her "
    "brother' -> WOF: 'fled in disguise' still merely OMITS the brother; only WOF: 'fled alone' "
    "contradicts). Reserve 'contradicted' for a genuine factual conflict; when unsure whether a "
    "difference is a contradiction or just brevity, do NOT mark 'contradicted'.\n"
    'Output ONLY JSON: {"claims":[{"claim":"<gold claim>","verdict":"affirmed|contradicted|omitted",'
    '"span":"<quoted span>"}], "extra":["<wof-only claim>", ...], '
    '"conflicts":[{"claim":"<wof statement>","span":"<quoted WOF span>",'
    '"gold":"<gold statement it clashes with>","can_both_be_true":<true|false>}]}. No prose.'
)


def _clip(text: str, n: int = _BODY_CLIP) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= n else text[: n - 1] + "…"


_VERDICTS = ("affirmed", "contradicted", "omitted")


def _norm_verdict(verdict) -> str:
    """Case/whitespace-fold a claim verdict so a harmless ``"Affirmed "`` compares equal to
    ``"affirmed"``. No synonym mapping -- anything still off-menu is treated as unusable."""
    return str(verdict).strip().lower()


def _says_true(value) -> bool:
    """A judge's yes for a self-check flag: JSON ``true`` or a ``"true"``/``"yes"`` string."""
    return value is True or (isinstance(value, str) and value.strip().lower() in ("true", "yes"))


def _conflicts(vote: dict) -> List[dict]:
    """The usable ``conflicts`` of one vote as ``[{"claim", "span"}]``. Accepts records or bare
    strings (a small judge sometimes returns the latter); anything without claim text is dropped,
    and a missing or non-list field means no conflicts. A record whose own self-check says the two
    statements CAN both be true (``can_both_be_true``) is not a conflict and is dropped -- the
    judge sometimes lists a compatible statement while noting it is compatible."""
    raw = vote.get("conflicts")
    if not isinstance(raw, list):
        return []
    out = []
    for c in raw:
        if isinstance(c, dict):
            if _says_true(c.get("can_both_be_true")):
                continue
            claim, span = str(c.get("claim") or "").strip(), str(c.get("span") or "").strip()
        elif isinstance(c, str):
            claim, span = c.strip(), ""
        else:
            continue
        if claim or span:
            out.append({"claim": claim or span, "span": span})
    return out


def _body(entry) -> str:
    """An entry's prose for meaning judgment: its body, falling back to the raw heading line when the
    body is empty (a name-only entry still gives the model something to compare)."""
    return (entry.body or "").strip() or (entry.raw or "").strip()


class GbfAdjudicator(BaseAdjudicator):
    """Runs the GBF model checks against an injected ``model_client``. Inherits
    ``__init__(model_client, votes)`` + the record-voting engine from ``BaseAdjudicator``. Builds
    ``Item``s directly (per-pair inline ``description``), like ``RubricAdjudicator``."""

    def _item(self, cid: str, description: str, status: Status, evidence: Evidence) -> Item:
        return Item(id=cid, description=description, engine=Engine.MODEL, status=status,
                    evidence=evidence)

    # --- residual pairing --------------------------------------------------- #

    def pair_residual(self, gold_residual, wof_residual) -> Dict[int, Optional[int]]:
        """Voted, the gold rows in batches of ``batch_size``. Returns ``{gold_local_index:
        wof_local_index or None}`` over the residual gold list (indices are 0-based into the lists
        passed in). Every batch numbers its gold rows from 0 and repeats the WHOLE WOF residual as
        context, so ``wof_index`` stays global and only ``gold_index`` is batch-local; each batch's
        majority is shifted back to global gold indices. Empty residual on either side -> no call,
        all ``None``.

        A batch whose every vote is unparseable or wrong-length is an infra/parse failure, NOT a
        considered "no match": if any batch fails this raises ``ResidualPairingError`` carrying the
        mapping from the batches that DID parse plus the failed local indices, so ``pair()`` keeps
        the good pairs and the runner skips only the failed batch's entries (never a false na on a
        "complete" run). A genuine model-said-no-match is a valid vote with ``wof_index=null`` ->
        majority None -> left unmatched -> na; that path is unaffected."""
        n = len(gold_residual)
        if n == 0 or not wof_residual:
            return {i: None for i in range(n)}
        g_rows = [f"{e.name}  ::  {_clip(_body(e), _SNIPPET_CLIP)}" for e in gold_residual]
        w_rows = "\n".join(f"{j}. {e.name}  ::  {_clip(_body(e), _SNIPPET_CLIP)}"
                           for j, e in enumerate(wof_residual))
        tail = (f"\n\nWOF entries (unmatched):\n{w_rows}\n\n"
                "For each GOLD entry, give the 0-based WOF index of the SAME entity, or null.")
        batches = self._vote_record_batches(PAIR_SYSTEM, g_rows, head="GOLD entries (unmatched):\n",
                                            tail=tail, base=0, label="gbf residual pairing")
        mapping: Dict[int, Optional[int]] = {}
        failed: List[int] = []
        batch_of = {i: number for number, b in enumerate(batches) for i in range(b.start, b.stop)}
        for b in batches:
            k = b.stop - b.start
            if b.votes is None:
                failed.extend(range(b.start, b.stop))
                continue
            mapping_votes: List[Dict[int, Optional[int]]] = []
            for v in b.votes:
                d: Dict[int, Optional[int]] = {}
                for pos, rec in enumerate(v):
                    gi = rec.get("gold_index")
                    gi = gi if (type(gi) is int and 0 <= gi < k) else pos   # batch-local index, else position
                    d[gi] = rec.get("wof_index")
                mapping_votes.append(d)
            for local, wof_index in majority_index(mapping_votes, k, offset=b.start).items():
                mapping[b.start + local] = wof_index
        if failed:
            raise ResidualPairingError(mapping, failed, batch_of)
        return ResidualMapping(mapping, batch_of)

    # --- faithfulness ------------------------------------------------------- #

    def _vote_dicts(self, system: str, user: str) -> List[dict]:
        """Call the model ``self.votes`` times, keeping each reply that parses to a dict. Used for
        the faithfulness reply whose ``claims`` length varies per vote (so ``_vote_records``' fixed-n
        guard doesn't apply)."""
        out: List[dict] = []
        for _ in range(self.votes):
            parsed = _safe_parse(self.model_client.complete(system, user))
            if isinstance(parsed, dict):
                out.append(parsed)
        return out

    @staticmethod
    def _vote_label(vote: dict) -> Optional[Status]:
        """Derive one vote's faithfulness label from its claim verdicts, or ``None`` (abstain) when
        the vote yields NO usable claim verdicts -- a missing/non-list ``claims``, an empty list, or
        a list with no dict records. Verdicts are normalized first (``_norm_verdict``). Any
        contradiction, or any usable ``conflicts`` entry, -> FAIL (decisive, checked BEFORE validity
        so a real contradiction beside a junk verdict still counts); any verdict still off-menu
        (junk, missing, ...) -> abstain; all affirmed -> PASS; else (some omitted, none contradicted)
        -> PARTIAL. An abstain is filtered
        before the fold, so a judge that systematically extracts nothing usable fails CLOSED
        (all-abstain -> the no-verdicts path) rather than being recorded as a quiet PARTIAL on a
        ``complete`` run."""
        claims = vote.get("claims")
        if not isinstance(claims, list):
            return None
        verdicts = [_norm_verdict(c.get("verdict")) for c in claims if isinstance(c, dict)]
        if not verdicts:
            return None
        if any(v == "contradicted" for v in verdicts) or _conflicts(vote):
            return Status.FAIL
        if any(v not in _VERDICTS for v in verdicts):
            return None
        if all(v == "affirmed" for v in verdicts):
            return Status.PASS
        return Status.PARTIAL

    def judge_faithfulness(self, gold_entry, wof_entry) -> Item:
        """One gold/WOF pair, voted. Folds per-vote labels into a majority Item status
        (tie/all-malformed -> FAIL + ``[REVIEW]``, strict). Evidence names the contradicted/omitted
        gold claims (with spans), then any ``conflicting:`` WOF statements, and appends any WOF-only
        ``extra`` as ``[EXTRA]`` notes (which never change the status)."""
        slug = gold_slug(gold_entry)
        cid = f"gbf.faithfulness.{slug}"
        desc = f"{gold_entry.name!r} faithful in meaning to the gold"
        lines = [wof_entry.lineno] if getattr(wof_entry, "lineno", None) else []
        user = (f"GOLD entry: {gold_entry.name!r}\nGOLD body:\n{_clip(_body(gold_entry))}\n\n"
                f"WOF entry: {wof_entry.name!r}\nWOF body:\n{_clip(_body(wof_entry))}")

        votes = self._vote_dicts(FAITHFULNESS_SYSTEM, user)
        labelled = [(v, self._vote_label(v)) for v in votes]
        labelled = [(v, lab) for v, lab in labelled if lab is not None]
        if not labelled:
            return self._item(cid, desc, Status.FAIL, Evidence(
                lines=lines,
                detail="[REVIEW] model returned no parseable faithfulness verdicts; failing closed"))

        labels = [lab for _v, lab in labelled]
        top_label, top_count = Counter(labels).most_common(1)[0]
        # Require a STRICT majority (> half of the usable votes), mirroring _fold_bool's
        # ``trues*2 > total``. A mere plurality (e.g. 2 PASS vs 1 FAIL + 1 PARTIAL on an even
        # usable-vote count from an abstain) is NOT enough and fails CLOSED, so a dissenting
        # contradiction is never silently outvoted by a non-majority PASS.
        no_majority = top_count * 2 <= len(labels)
        majority = Status.FAIL if no_majority else top_label
        if no_majority:
            logger.warning("[REVIEW] gbf faithfulness %s: no strict majority across votes -> failing strict",
                           slug)

        # Prefer a vote matching the resolved label; on the strict-fallback FAIL (which may have no
        # FAIL vote) surface the most concerning dissent so its claims land in the evidence.
        chosen = next((v for v, lab in labelled if lab == majority), None)
        if chosen is None:
            chosen = (next((v for v, lab in labelled if lab == Status.FAIL), None)
                      or next((v for v, lab in labelled if lab == Status.PARTIAL), None)
                      or labelled[0][0])
        claims = [c for c in (chosen.get("claims") or []) if isinstance(c, dict)]
        verdict_counts = Counter(_norm_verdict(c.get("verdict")) for c in claims)
        bad = []
        for c in claims:
            verd = _norm_verdict(c.get("verdict"))
            if verd in ("contradicted", "omitted"):
                txt = str(c.get("claim") or "").strip()
                span = str(c.get("span") or "").strip()
                piece = f"{verd}: {txt}" if txt else verd
                if span:
                    piece += f" [span: {_clip(span, _SPAN_CLIP)}]"
                bad.append(piece)
        conflicts = _conflicts(chosen)
        for c in conflicts:
            piece = f"conflicting: {c['claim']}"
            if c["span"]:
                piece += f" [span: {_clip(c['span'], _SPAN_CLIP)}]"
            bad.append(piece)
        raw_extra = chosen.get("extra")
        extras = [str(x).strip() for x in (raw_extra if isinstance(raw_extra, list) else [])
                  if str(x).strip()]
        counts = ClaimCounts(affirmed=verdict_counts["affirmed"], omitted=verdict_counts["omitted"],
                             contradicted=verdict_counts["contradicted"], extra=len(extras),
                             conflicting=len(conflicts))

        if majority == Status.PASS:
            detail = f"all {len(claims)} gold claim(s) affirmed in the WOF"
        elif bad:
            detail = "; ".join(bad)
        else:
            detail = f"faithfulness: {majority.value}"
        if extras:
            detail += " | " + " ".join(f"[EXTRA] {e}" for e in extras)
        if no_majority:
            detail += " ([REVIEW] no strict majority across votes)"
        return self._item(cid, desc, majority, Evidence(lines=lines, detail=detail, claims=counts))
