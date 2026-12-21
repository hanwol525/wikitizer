"""Tests for evals/gbf/pair.py -- the hybrid pairing spine. Fully offline (a FakeModelClient feeds
canned residual-pairing JSON; the exact-lock tests assert NO model call is made)."""

import json

from evals.common.parse import parse_wof
from evals.gbf.adjudicator import GbfAdjudicator
from evals.gbf.pair import PairMap, majority_index, norm_name, pair, real_entries


class FakeModelClient:
    """Pops one queued reply per ``complete`` call and records the prompts it saw."""

    model = "fake/deepseek"
    provider = "openrouter"
    temperature = 0.6
    thinking = False
    base_url = None

    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.replies.pop(0) if self.replies else ""


def R(*objs):
    return json.dumps({"results": list(objs)})


_GOLD = """# The Lore

## Locations

### <a id="aldenburg"></a>Aldenburg

A town in the north.

## Characters

### <a id="kriggius-krieger"></a>Kriggius Krieger

The lost prince, also called Kriggy.

### <a id="old-maggie"></a>Old Maggie

A hedge witch.
"""


def _adj(*replies, votes=1):
    return GbfAdjudicator(FakeModelClient(replies), votes=votes)


def test_exact_anchor_lock_makes_no_model_call():
    gold = parse_wof(_GOLD)
    wof = parse_wof(_GOLD)             # identical anchors on both sides
    fake = FakeModelClient([])
    adj = GbfAdjudicator(fake, votes=1)
    pm = pair(wof, gold, adj)
    assert isinstance(pm, PairMap)
    assert all(m is not None for m in pm.matched)      # every gold entry locked
    assert fake.calls == []                            # certain matches never hit the model


def test_exact_name_lock_when_anchor_differs():
    gold = parse_wof(_GOLD)
    # Same names, DIFFERENT anchors -> anchor lock misses, normalized-name lock catches it.
    wof = parse_wof(_GOLD.replace('id="aldenburg"', 'id="aldenburg-2"')
                         .replace('id="old-maggie"', 'id="old-maggie-9"')
                         .replace('id="kriggius-krieger"', 'id="kriggius-krieger-x"'))
    fake = FakeModelClient([])
    pm = pair(wof, gold, GbfAdjudicator(fake, votes=1))
    assert all(m is not None for m in pm.matched)
    assert fake.calls == []


def test_residual_variant_pairs_via_model_not_false_na():
    gold = parse_wof(_GOLD)
    # WOF: Aldenburg locks by anchor; "Kriggy" is a name variant of gold "Kriggius Krieger"
    # (no anchor/name lock) -> must resolve via the residual model pass, not a false na.
    wof = parse_wof(
        "# The Lore\n\n## Locations\n\n### <a id=\"aldenburg\"></a>Aldenburg\n\nA town.\n\n"
        "## Characters\n\n### <a id=\"kriggy\"></a>Kriggy\n\nThe prince incognito.\n"
    )
    gold_es = real_entries(gold)
    kriggius_i = next(i for i, e in enumerate(gold_es) if e.name == "Kriggius Krieger")
    maggie_i = next(i for i, e in enumerate(gold_es) if e.name == "Old Maggie")
    # residual gold order is by index: [Kriggius (local 0), Old Maggie (local 1)]; one WOF residual (Kriggy).
    fake = FakeModelClient([R({"gold_index": 0, "wof_index": 0},
                              {"gold_index": 1, "wof_index": None})])
    pm = pair(wof, gold, GbfAdjudicator(fake, votes=1))
    assert len(fake.calls) == 1                          # the residual pass ran once
    assert pm.matched[kriggius_i] is not None and pm.matched[kriggius_i].name == "Kriggy"
    assert pm.matched[maggie_i] is None                 # genuinely unmatched -> None (na downstream)


def test_unmatched_when_no_wof_residual_is_none_without_model_call():
    gold = parse_wof(_GOLD)
    # WOF holds only Aldenburg -> Kriggius + Old Maggie are unmatched, but there is no WOF residual
    # to match against, so no model call is made and they stay None.
    wof = parse_wof("# The Lore\n\n## Locations\n\n### <a id=\"aldenburg\"></a>Aldenburg\n\nA town.\n")
    fake = FakeModelClient([])
    pm = pair(wof, gold, GbfAdjudicator(fake, votes=1))
    assert fake.calls == []
    matched_names = {e.name for e, m in zip(pm.gold_entries, pm.matched) if m is not None}
    assert matched_names == {"Aldenburg"}


def test_residual_call_error_sets_residual_failed():
    class Boom:
        model = "x"; provider = "openrouter"; temperature = 0.6; thinking = False; base_url = None
        def complete(self, system, user):
            raise RuntimeError("boom")

    gold = parse_wof(_GOLD)
    wof = parse_wof("# The Lore\n\n## Characters\n\n### <a id=\"kriggy\"></a>Kriggy\n\nIncognito.\n")
    pm = pair(wof, gold, GbfAdjudicator(Boom(), votes=1))
    assert pm.residual_failed is True
    assert set(pm.residual_indices)                      # the unmatched-residual gold indices


def test_residual_all_malformed_sets_residual_failed():
    # A residual pairing call that returns UNPARSEABLE output for every vote is an infra/parse failure,
    # NOT a considered "no match": it must set residual_failed (-> skipped downstream), never silently
    # leave entries unmatched as a false na on a complete run.
    gold = parse_wof(_GOLD)
    wof = parse_wof("# The Lore\n\n## Characters\n\n### <a id=\"kriggy\"></a>Kriggy\n\nIncognito.\n")
    fake = FakeModelClient(["not parseable prose, no json here"])
    pm = pair(wof, gold, GbfAdjudicator(fake, votes=1))
    assert fake.calls                                    # the residual pass was attempted
    assert pm.residual_failed is True
    assert all(m is None for i, m in enumerate(pm.matched) if i in set(pm.residual_indices))


def test_ambiguous_name_is_not_locked_and_goes_to_model():
    # Uniqueness gate: two gold entries share a normalized name, so the name key is ambiguous and must
    # NOT be deterministically locked -- it goes to the model residual instead (a regression to
    # "lock the first candidate" would make NO model call and mis-pair).
    dup_gold = ("# Gold\n\n## Locations\n\n"
                "### <a id=\"d1\"></a>Dup\n\nFirst dup.\n\n"
                "### <a id=\"d2\"></a>Dup\n\nSecond dup.\n")
    dup_wof = "# WOF\n\n## Locations\n\n### <a id=\"w1\"></a>Dup\n\nA dup.\n"
    gold = parse_wof(dup_gold)
    wof = parse_wof(dup_wof)
    fake = FakeModelClient([R({"gold_index": 0, "wof_index": None},
                              {"gold_index": 1, "wof_index": None})])
    pm = pair(wof, gold, GbfAdjudicator(fake, votes=1))
    assert len(fake.calls) == 1                          # ambiguous name went to the model, not locked
    assert all(m is None for m in pm.matched)            # model declined both -> none mis-locked


def test_norm_name_folds_case_ampersand_ws():
    assert norm_name("People & Cultures") == norm_name("people  and   cultures")
    assert norm_name("The Citadel") != norm_name("Citadel")   # articles NOT stripped


def test_majority_index_ties_and_out_of_range():
    # gold 0: 2 votes for 1, 1 for 2 -> majority 1
    # gold 1: tie 1 vs 2 -> None
    votes = [{0: 1, 1: 1}, {0: 1, 1: 2}, {0: 2, 1: 2}]
    # actually make gold1 a clean tie: 1,2,?(none)
    votes = [{0: 1, 1: 1}, {0: 1, 1: 2}, {0: 2, 1: None}]
    out = majority_index(votes, 2)
    assert out[0] == 1
    assert out[1] is None                               # 1 vs 2 tie -> None


def test_wof_id_to_slug_maps_matched_pairs():
    gold = parse_wof(_GOLD)
    wof = parse_wof(_GOLD)
    pm = pair(wof, gold, GbfAdjudicator(FakeModelClient([]), votes=1))
    id_to_slug = pm.wof_id_to_slug()
    # each matched WOF entry's id() maps to its gold slug
    for w, slug in zip(pm.matched, pm.gold_slugs):
        if w is not None:
            assert id_to_slug[id(w)] == slug


_KRIGGY_WOF = ("# The Lore\n\n## Locations\n\n### <a id=\"aldenburg\"></a>Aldenburg\n\nA town.\n\n"
               "## Characters\n\n### <a id=\"kriggy\"></a>Kriggy\n\nThe prince incognito.\n")


def test_residual_prompt_is_pinned():
    # Pinned before batching: a residual of 20 or fewer must still send exactly this prompt.
    fake = FakeModelClient([R({"gold_index": 0, "wof_index": 0}, {"gold_index": 1, "wof_index": None})])
    pair(parse_wof(_KRIGGY_WOF), parse_wof(_GOLD), GbfAdjudicator(fake, votes=1))
    assert fake.calls[0][1] == (
        "GOLD entries (unmatched):\n0. Kriggius Krieger  ::  The lost prince, also called Kriggy.\n"
        "1. Old Maggie  ::  A hedge witch.\n\nWOF entries (unmatched):\n0. Kriggy  ::  The prince "
        "incognito.\n\nFor each GOLD entry, give the 0-based WOF index of the SAME entity, or null.")


# --- batched residual pairing ---------------------------------------------------- #
# Gold and WOF names differ, so nothing locks and all three go to the model residual.
_ABC_GOLD = ("# Gold\n\n## Locations\n\n### <a id=\"a\"></a>Alpha\n\nFirst.\n\n"
             "### <a id=\"b\"></a>Bravo\n\nSecond.\n\n### <a id=\"c\"></a>Charlie\n\nThird.\n")
_ABC_WOF = ("# WOF\n\n## Locations\n\n### <a id=\"x\"></a>Alfa\n\nOne.\n\n"
            "### <a id=\"y\"></a>Brava\n\nTwo.\n\n### <a id=\"z\"></a>Charly\n\nThree.\n")


def _batched_pair(replies, batch_size, votes=1):
    fake = FakeModelClient(replies)
    adj = GbfAdjudicator(fake, votes=votes)
    adj.batch_size = batch_size
    gold, wof = parse_wof(_ABC_GOLD), parse_wof(_ABC_WOF)
    return pair(wof, gold, adj), fake


def _names(pm):
    return [m.name if m is not None else None for m in pm.matched]


def test_batched_residual_numbers_gold_per_batch_and_keeps_wof_global():
    pm, fake = _batched_pair([R({"gold_index": 0, "wof_index": 0}, {"gold_index": 1, "wof_index": 1}),
                              R({"gold_index": 0, "wof_index": 2})], batch_size=2)
    assert _names(pm) == ["Alfa", "Brava", "Charly"]
    second = fake.calls[1][1]
    assert second.startswith("GOLD entries (unmatched):\n0. Charlie  ::  Third.\n\n")
    assert "0. Alfa" in second and "2. Charly" in second          # the whole WOF list, global indices
    assert pm.failed_indices == () and pm.contested_indices == () and not pm.residual_failed


def test_batched_gold_index_is_batch_local_with_positional_fallback():
    pm, _ = _batched_pair([R({"gold_index": 1, "wof_index": 1}, {"gold_index": 0, "wof_index": 0}),
                           R({"gold_index": 5, "wof_index": 2})],   # 5 is out of range -> position 0
                          batch_size=2)
    assert _names(pm) == ["Alfa", "Brava", "Charly"]


def test_one_failed_batch_skips_only_its_own_gold_entries():
    pm, _ = _batched_pair([R({"gold_index": 0, "wof_index": 0}, {"gold_index": 1, "wof_index": 1}),
                           "not parseable"], batch_size=2)
    assert _names(pm) == ["Alfa", "Brava", None]                  # batch 1's pairs are kept
    assert pm.failed_indices == (2,) and pm.residual_failed is True
    assert pm.residual_indices == (0, 1, 2)                       # still "sent to the model"


def test_total_failure_marks_every_residual_entry_failed():
    pm, _ = _batched_pair(["junk", "junk"], batch_size=2)
    assert pm.failed_indices == pm.residual_indices == (0, 1, 2)
    assert pm.residual_failed is True and _names(pm) == [None, None, None]


def test_cross_batch_conflict_marks_the_loser_contested():
    pm, _ = _batched_pair([R({"gold_index": 0, "wof_index": 0}), R({"gold_index": 0, "wof_index": 0}),
                           R({"gold_index": 0, "wof_index": None})], batch_size=1)
    assert _names(pm) == ["Alfa", None, None]                     # first match wins
    assert pm.contested_indices == (1,)                           # Bravo lost Alfa across batches
    assert pm.failed_indices == () and pm.residual_failed is False


def test_same_batch_conflict_behaves_as_before():
    pm, _ = _batched_pair([R({"gold_index": 0, "wof_index": 0}, {"gold_index": 1, "wof_index": 0},
                             {"gold_index": 2, "wof_index": None})], batch_size=20)
    assert _names(pm) == ["Alfa", None, None]
    assert pm.contested_indices == () and pm.failed_indices == ()  # plain unmatched -> na


def test_a_rescued_batch_reports_its_real_layout_for_contested_matches():
    # batch_size 3 puts all three gold rows in ONE batch. Its first reply is unusable, so it is
    # halved: Alpha+Bravo, then Charlie alone. Bravo and Charlie both claim Brava -- judged in
    # different (rescued) batches, so neither reply saw the other: the loser is contested, which
    # batch_size alone (one batch) would have called a plain same-batch conflict.
    pm, fake = _batched_pair(["not json",
                              R({"gold_index": 0, "wof_index": 0}, {"gold_index": 1, "wof_index": 1}),
                              R({"gold_index": 0, "wof_index": 1})], batch_size=3)
    assert len(fake.calls) == 3
    assert _names(pm) == ["Alfa", "Brava", None]
    assert pm.contested_indices == (2,) and pm.failed_indices == ()


def test_the_real_batch_layout_survives_the_pairing_error_path():
    # batch_size 4 over five residual gold rows. [Alpha..Delta] is unusable -> halved: [Alpha,
    # Bravo] unusable -> halved again: Alpha -> Alfa, Bravo unusable (depth spent -> failed);
    # [Charlie, Delta]: Charlie ALSO claims Alfa (a different rescued batch -> contested), Delta ->
    # Delt; [Echo] -> Ekko. The batch layout must reach pair() through ResidualPairingError, or
    # Charlie silently becomes a plain unmatched (na) instead of contested (skipped).
    import re as _re
    gold_md = "# Gold\n\n## Locations\n\n" + "".join(
        f"### <a id=\"{n.lower()}\"></a>{n}\n\n{n} body.\n\n"
        for n in ("Alpha", "Bravo", "Charlie", "Delta", "Echo"))
    wof_md = "# WOF\n\n## Locations\n\n" + "".join(
        f"### <a id=\"w-{n.lower()}\"></a>{n}\n\n{n} text.\n\n"
        for n in ("Alfa", "Brava", "Charly", "Delt", "Ekko"))
    replies = {
        ("Alpha", "Bravo", "Charlie", "Delta"): "not json",
        ("Alpha", "Bravo"): "not json",
        ("Alpha",): R({"gold_index": 0, "wof_index": 0}),
        ("Bravo",): "not json",
        ("Charlie", "Delta"): R({"gold_index": 0, "wof_index": 0}, {"gold_index": 1, "wof_index": 3}),
        ("Echo",): R({"gold_index": 0, "wof_index": 4}),
    }

    class ByGoldRows(FakeModelClient):
        def complete(self, system, user):
            self.calls.append((system, user))
            gold_part = user.split("WOF entries")[0]
            names = tuple(_re.findall(r"^\d+\. (\w+)  ::", gold_part, _re.M))
            return replies.get(names, "unrouted")

    adj = GbfAdjudicator(ByGoldRows(), votes=1)
    adj.batch_size = 4
    pm = pair(parse_wof(wof_md), parse_wof(gold_md), adj)
    assert pm.failed_indices == (1,)                               # Bravo: unjudged -> skipped
    assert pm.contested_indices == (2,)                            # Charlie: lost Alfa across batches
    assert _names(pm) == ["Alfa", None, None, "Delt", "Ekko"]
