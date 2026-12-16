"""Tests for evals/common/adjudicator.py -- the shared self-consistency voting engine.

Exercises ``BaseAdjudicator._vote`` / ``_judge`` directly through a tiny concrete subclass
and a FakeModelClient: the FIX #5 length-guard (a wrong-count vote is discarded as an
abstain), the fail-closed-when-all-malformed path, per-candidate majority + ``[REVIEW]``
flagging on a split, and allowed-set filtering falling to the bad label. Fully offline. The
FC-specific judges built on this engine are tested in tests/test_fc_adjudicator.py.
"""

import json
import logging

from evals.common.adjudicator import BaseAdjudicator
from evals.common.models import Status


class FakeModelClient:
    """Pops one queued reply per ``complete`` call and records the prompts it saw."""

    model = "fake/qwen"
    provider = "openrouter"
    temperature = 0.6
    thinking = False
    base_url = "https://example/api/v1"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.replies.pop(0) if self.replies else ""


def verdicts(*labels):
    return json.dumps({"verdicts": list(labels)})


class _Judge(BaseAdjudicator):
    """A minimal concrete adjudicator: one generic judge that drives the shared ``_judge``
    over an arbitrary candidate set + label vocab. The eval-specific prompt text is
    irrelevant to the voting machinery under test."""

    def judge(self, cid, candidates, allowed, bad_label, offender_label):
        rows = [str(c) for c in candidates]
        return self._judge(cid, "system", rows, candidates, allowed, bad_label, offender_label)


# Two representative label vocabularies (mirroring FC's tbd / grouping checks).
_TBD = ({"stub_needs_tbd", "ok"}, "stub_needs_tbd", "stub_needs_tbd")
_GROUP = ({"group_label", "missing_anchor"}, "missing_anchor", "missing_anchor")


def test_wrong_length_vote_is_discarded_as_abstain():
    # Two candidates; one vote returns the wrong count (abstain), the other two decide.
    cands = [{"name": "A", "body": "x", "lineno": 1}, {"name": "B", "body": "y", "lineno": 2}]
    fake = FakeModelClient([
        verdicts("ok"),                       # wrong length (1, not 2) -> discarded
        verdicts("ok", "ok"),
        verdicts("ok", "ok"),
    ])
    item = _Judge(fake, votes=3).judge("c.tbd", cands, *_TBD)
    assert item.status == Status.PASS


def test_all_malformed_votes_fail_closed():
    fake = FakeModelClient(["not json", "{}", verdicts("ok", "ok")])   # none valid for 1 candidate
    item = _Judge(fake, votes=3).judge("c.tbd", [{"name": "A", "body": "x", "lineno": 1}], *_TBD)
    assert item.status == Status.FAIL
    assert "[REVIEW]" in item.evidence.detail


def test_split_vote_is_decided_by_majority_and_flagged(caplog):
    caplog.set_level(logging.WARNING)
    # 2 ok vs 1 stub -> majority ok (pass), but the split is flagged [REVIEW].
    fake = FakeModelClient([verdicts("ok"), verdicts("stub_needs_tbd"), verdicts("ok")])
    item = _Judge(fake, votes=3).judge("c.tbd", [{"name": "A", "body": "x", "lineno": 1}], *_TBD)
    assert item.status == Status.PASS
    assert "[REVIEW]" in item.evidence.detail
    assert any("[REVIEW]" in r.getMessage() for r in caplog.records)


class SizedFake(FakeModelClient):
    """Answers every call with one label per numbered item in the prompt -- sized to the batch."""

    def __init__(self, label_for=lambda user, i: "ok"):
        super().__init__([])
        self.label_for = label_for

    def complete(self, system, user):
        self.calls.append((system, user))
        n = sum(1 for line in user.splitlines() if line[:1].isdigit())
        return verdicts(*[self.label_for(user, i) for i in range(n)])


def test_large_candidate_sets_are_judged_in_numbered_batches():
    # 45 candidates at batch_size 20 -> 3 batches (20/20/5), each voted `votes` times and each
    # numbered from 1, so the judge never has to count out 45 verdicts in one reply.
    cands = [{"name": f"E{i}", "body": "x", "lineno": i + 1} for i in range(45)]
    fake = SizedFake()
    item = _Judge(fake, votes=3).judge("c.tbd", cands, *_TBD)
    assert item.status == Status.PASS
    assert len(fake.calls) == 9
    batch_users = [u for _, u in fake.calls[::3]]
    assert [sum(1 for ln in u.splitlines() if ln[:1].isdigit()) for u in batch_users] == [20, 20, 5]
    assert all(u.splitlines()[1].startswith("1. ") for u in batch_users)


def test_batched_offenders_map_back_to_the_right_candidates():
    # Flag only the 3rd item of the 2nd batch -> global candidate index 22 (lineno 23).
    cands = [{"name": f"E{i}", "body": "x", "lineno": i + 1} for i in range(25)]
    fake = SizedFake(lambda user, i: "stub_needs_tbd" if ("E22" in user and i == 2) else "ok")
    item = _Judge(fake, votes=3).judge("c.tbd", cands, *_TBD)
    assert item.status == Status.FAIL
    assert item.evidence.lines == [23] and item.evidence.found == "E22"


def test_one_unparseable_batch_fails_closed_and_names_its_lines():
    cands = [{"name": f"E{i}", "body": "x", "lineno": i + 1} for i in range(25)]

    class SecondBatchBroken(SizedFake):
        def complete(self, system, user):
            return "not json" if "E20" in user else super().complete(system, user)

    item = _Judge(SecondBatchBroken(), votes=3).judge("c.tbd", cands, *_TBD)
    assert item.status == Status.FAIL
    assert "[REVIEW]" in item.evidence.detail and "1 of 2 batch" in item.evidence.detail
    assert item.evidence.lines == list(range(21, 26))


def test_unknown_labels_ignored_then_fail_closed_when_all_unknown():
    fake = FakeModelClient([verdicts("weird"), verdicts("also_weird"), verdicts("nope")])
    item = _Judge(fake, votes=3).judge("c.group", [{"label": "X", "lineno": 3}], *_GROUP)
    # No recognized label for the candidate -> resolved to the bad label -> fail.
    assert item.status == Status.FAIL


# --- record voting now lives on BaseAdjudicator (promoted from rubric; Brief C §1b) --------- #

def _records(*objs):
    return json.dumps({"results": list(objs)})


def test_record_voting_methods_live_on_base():
    # Both rubric + gbf adjudicators inherit these; the engine itself is on the base class.
    for name in ("_vote_records", "_fold_bool", "_companion"):
        assert hasattr(BaseAdjudicator, name)


def test_vote_records_discards_wrong_length_and_folds_bool():
    base = BaseAdjudicator(FakeModelClient([
        _records({"present": True, "match": 1}),                 # valid (len 1)
        _records({"present": True}, {"present": False}),         # wrong length (2) -> discarded
        _records({"present": True, "match": 1}),                 # valid
    ]), votes=3)
    votes = base._vote_records("sys", "user", 1)
    assert votes is not None and len(votes) == 2                 # the wrong-length reply was dropped
    majority, split = base._fold_bool(votes, 0, "present")
    assert majority is True and split is False
    assert base._companion(votes, 0, "present", "match", True) == 1


def test_vote_records_all_malformed_returns_none():
    base = BaseAdjudicator(FakeModelClient(["not json", "[]"]), votes=2)
    assert base._vote_records("sys", "user", 1) is None


def test_fold_bool_tie_resolves_false():
    votes = [[{"flag": True}], [{"flag": False}]]                # 1 vs 1 tie
    majority, split = BaseAdjudicator._fold_bool(votes, 0, "flag")
    assert majority is False and split is True                   # tie -> strict False, flagged split
