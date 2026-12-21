"""Declared-surname completion on PC headings (Reconciler.complete_declared_surnames).

The declared party (config/player_map.json) is ground truth for a PC's full name: a PC headed by
its bare declared MAIN NAME ("Aerin") gets the declared last name ("Aerin Wakestrider"), the old
heading kept as an alias with its own sources. The orchestrator runs this AFTER cross-type
resolution, on every run. Conservative: cover names, nickname aliases, already-full names,
accent/apostrophe variants of the surname, ambiguous matches and player-named phantoms are left
alone. Offline, pure (no model call).
"""

from agents.reconciler import Reconciler, _complete_declared_surname
from models.lore import Alias, Character


class _NoCall:
    class messages:                                   # never used: the pass makes no LLM call
        @staticmethod
        def create(**kwargs):
            raise AssertionError("complete_declared_surnames must not call the model")


def _rec(party):
    return Reconciler(client=_NoCall(), player_map=party)


def ch(name, sources=("a.txt",), aliases=(), alias_sources=("a.txt",)):
    return Character(name=name, name_sources=list(sources), is_pc=True,
                     aliases=[Alias(text=a, source_files=list(alias_sources)) for a in aliases])


_PARTY = [{"player": "Colin", "main_name": "Aerin", "last_name": "Wakestrider"},
          {"player": "Sam", "main_name": "Kriggy", "last_name": "Krieger",
           "aliases": ["Kriggius", "Ambrose", "Ambrose Chamberlain"]},
          {"player": "Hannah", "main_name": "CJ", "last_name": "Callustoe", "aliases": ["Clara Jane"]},
          {"player": "Ryan", "main_name": "Ned"}]


def test_a_pc_headed_by_its_main_name_gains_the_declared_surname():
    out = _rec(_PARTY).complete_declared_surnames([ch("Aerin", sources=("party.txt",))])
    assert [c.name for c in out] == ["Aerin Wakestrider"]
    # The old heading survives as an alias with ITS sources; the new heading keeps them too,
    # so the --exclude-sources carve treats it exactly as it treated "Aerin".
    assert [(a.text, a.source_files) for a in out[0].aliases] == [("Aerin", ["party.txt"])]
    assert out[0].name_sources == ["party.txt"]


def test_an_alias_spelling_the_new_heading_is_absorbed_with_its_sources():
    c = ch("Aerin", sources=("party.txt",), aliases=["Aerin Wakestrider"], alias_sources=("dm.txt",))
    out = _rec(_PARTY).complete_declared_surnames([c])[0]
    assert out.name == "Aerin Wakestrider"
    assert [a.text for a in out.aliases] == ["Aerin"]                 # never aliases itself
    assert out.name_sources == ["party.txt", "dm.txt"]                # the absorbed alias's file too


def test_already_full_cover_and_nickname_headings_are_left_alone():
    rec = _rec(_PARTY)
    for name in ("Krigius Krieger", "Clara Jane Callustoe", "Ambrose Chamberlain", "Clara Jane",
                 "Kriggius"):
        assert rec.complete_declared_surnames([ch(name, aliases=["Kriggy"] if "Krig" in name or
                                                  "Ambrose" in name else ["CJ"])])[0].name == name


def test_the_surname_check_folds_accents_and_apostrophes():
    party = [{"player": "Conrad", "main_name": "Skjöldr", "last_name": "Aldvarðr",
              "aliases": ["Skjoldr"]}]
    rec = _rec(party)
    # An accent-folded spelling of the main name IS the main name -> completed, in the DECLARED
    # spelling (the chat's "Skjoldr" stays an alias).
    out = rec.complete_declared_surnames([ch("Skjoldr")])[0]
    assert out.name == "Skjöldr Aldvarðr" and [a.text for a in out.aliases] == ["Skjoldr"]
    # A heading that already carries a surname -- exactly, recased, or as an ASCII variant -- is
    # not the bare main name, so it is never given the surname twice ("Skjöldr Aldvardr Aldvarðr"
    # was the old bug).
    for full in ("Skjöldr Aldvarðr", "Skjöldr ALDVARÐR", "Skjöldr Aldvardr"):
        assert rec.complete_declared_surnames([ch(full, aliases=["Skjöldr"])])[0].name == full
    # The helper's own whole-word check folds case (and apostrophes and decomposable accents --
    # but "ð" is dropped by the fold, so an ASCII "Aldvardr" is caught only by the gate above).
    for full in ("Skjöldr Aldvarðr", "Skjöldr ALDVARÐR"):
        assert _complete_declared_surname(ch(full), "Aldvarðr").name == full


def test_no_declared_surname_ambiguity_or_party_is_a_no_op():
    assert _rec(_PARTY).complete_declared_surnames([ch("Ned")])[0].name == "Ned"
    twins = [{"player": "A", "main_name": "Robin", "last_name": "Hood"},
             {"player": "B", "main_name": "Robin", "last_name": "Banks"}]
    assert _rec(twins).complete_declared_surnames([ch("Robin")])[0].name == "Robin"
    assert _rec([]).complete_declared_surnames([ch("Aerin")])[0].name == "Aerin"


def test_a_player_named_phantom_is_never_given_a_surname():
    # "Colin" is the player's own name: even if it somehow sits in the recognition set (a player
    # who named their PC after themselves), a heading equal to a player name is not completed.
    party = [{"player": "Colin", "main_name": "Colin", "last_name": "Wakestrider"}]
    assert _rec(party).complete_declared_surnames([ch("Colin")])[0].name == "Colin"


def test_non_pcs_and_unrecognized_characters_pass_through_untouched():
    jim = Character(name="Jim", name_sources=["a.txt"])
    out = _rec(_PARTY).complete_declared_surnames([jim, ch("Aerin")])
    assert out[0] is jim and out[1].name == "Aerin Wakestrider"


def test_the_completed_heading_uses_the_declared_spelling():
    # A lowercase chat heading must not survive as "aerin Wakestrider" (mixed case defeats the
    # renderer's display-name normalizer). The chat spelling stays an alias.
    out = _rec(_PARTY).complete_declared_surnames([ch("aerin")])[0]
    assert out.name == "Aerin Wakestrider"
    assert [a.text for a in out.aliases] == ["aerin"]


def test_accent_and_apostrophe_variants_keep_their_own_link_surface():
    # The cross-linker matches surfaces exactly, so "Skjoldr" and "Skjöldr" are both needed.
    party = [{"player": "Conrad", "main_name": "Skjöldr", "last_name": "Aldvarðr", "aliases": ["Skjoldr"]}]
    out = _rec(party).complete_declared_surnames([ch("Skjöldr", aliases=["Skjoldr"])])[0]
    assert out.name == "Skjöldr Aldvarðr"
    assert sorted(a.text for a in out.aliases) == ["Skjoldr", "Skjöldr"]
    curly = [{"player": "Ann", "main_name": "Ka'reth", "last_name": "Vale"}]
    out2 = _rec(curly).complete_declared_surnames([ch("Ka\u2019reth", aliases=["Ka'reth"])])[0]
    assert out2.name == "Ka'reth Vale"
    assert sorted(a.text for a in out2.aliases) == ["Ka'reth", "Ka\u2019reth"]


def test_a_variant_spelling_of_the_full_name_stays_an_alias_and_proves_it_public():
    c = ch("Aerin", sources=("dm.txt",), aliases=["Aërin Wakestrider"], alias_sources=("pub.txt",))
    out = _rec(_PARTY).complete_declared_surnames([c])[0]
    assert out.name == "Aerin Wakestrider"
    assert "Aërin Wakestrider" in [a.text for a in out.aliases]      # its own surface, kept
    assert out.name_sources == ["dm.txt", "pub.txt"]                 # and it proves the name public


def test_a_non_latin_name_is_compared_by_exact_text_not_an_empty_fold():
    party = [{"player": "Sam", "main_name": "太郎", "last_name": "山田", "aliases": ["タロ"]}]
    rec = _rec(party)
    assert rec.complete_declared_surnames([ch("タロ", aliases=["太郎"])])[0].name == "タロ"   # alias heading
    full = rec.complete_declared_surnames([ch("太郎 山田")])[0]
    assert full.name == "太郎 山田"                                    # never twice
    out = rec.complete_declared_surnames([ch("太郎", aliases=["タロ"], alias_sources=("pub.txt",))])[0]
    assert out.name == "太郎 山田"
    assert "タロ" in [a.text for a in out.aliases]                    # an unrelated alias survives
    assert out.name_sources == ["a.txt"]                              # and adds no sources


def test_a_name_shared_with_another_entity_is_left_alone():
    # Completing would demote "Aerin" to an alias and hand every bare "Aerin" to the village.
    rec = _rec(_PARTY)
    assert rec.complete_declared_surnames([ch("Aerin")], other_names=["Aerin"])[0].name == "Aerin"
    npc = Character(name="Aerin", name_sources=["b.txt"])
    out = rec.complete_declared_surnames([ch("Aerin"), npc])
    assert [c.name for c in out] == ["Aerin", "Aerin"]


def test_a_name_claimed_with_a_leading_the_is_left_alone():
    # The cross-linker strips a leading "the": "The Sparrow" (a tavern) claims the surface "Sparrow".
    party = [{"player": "Colin", "main_name": "Sparrow", "last_name": "Smith"}]
    rec = _rec(party)
    assert rec.complete_declared_surnames([ch("Sparrow")], other_names=["The Sparrow"])[0].name == "Sparrow"
    raven = [{"player": "Colin", "main_name": "Raven", "last_name": "Blackwood"}]
    other = Character(name="The Raven", name_sources=["b.txt"])
    assert _rec(raven).complete_declared_surnames([ch("Raven"), other])[0].name == "Raven"


def test_a_bare_name_held_as_another_entitys_alias_is_left_alone():
    assert _rec(_PARTY).complete_declared_surnames([ch("Aerin")], other_names=["Aerinholt", "Aerin"])[0].name == "Aerin"
    other = Character(name="Gaerin", name_sources=["b.txt"], aliases=[Alias(text="Aerin", source_files=["b.txt"])])
    assert _rec(_PARTY).complete_declared_surnames([ch("Aerin"), other])[0].name == "Aerin"


def test_a_completed_heading_already_taken_elsewhere_is_left_alone():
    dupe = Character(name="Aerin Wakestrider", name_sources=["b.txt"])
    out = _rec(_PARTY).complete_declared_surnames([ch("Aerin"), dupe])
    assert [c.name for c in out] == ["Aerin", "Aerin Wakestrider"]


def test_a_surname_that_is_a_players_name_is_never_written():
    # The prose pass rewrites player names inside headings: "Aerin Morgan" -> "Aerin Kriggy".
    party = [{"player": "Morgan", "main_name": "Kriggy"},
             {"player": "Colin", "main_name": "Aerin", "last_name": "Morgan"}]
    assert _rec(party).complete_declared_surnames([ch("Aerin")])[0].name == "Aerin"
    own = [{"player": "Ryan", "main_name": "Ned", "last_name": "Ryan"}]
    assert _rec(own).complete_declared_surnames([ch("Ned")])[0].name == "Ned"


def test_a_mixed_script_surname_alias_does_not_make_the_full_name_public():
    # The fold drops the non-Latin first name, so a bare "Smith" alias must not count as a variant
    # of "太郎 Smith" -- its (public) source would make a dm.txt-only name look public.
    party = [{"player": "Sam", "main_name": "太郎", "last_name": "Smith"}]
    c = ch("太郎", sources=("dm.txt",), aliases=["Smith"], alias_sources=("pub.txt",))
    out = _rec(party).complete_declared_surnames([c])[0]
    assert out.name == "太郎 Smith" and out.name_sources == ["dm.txt"]


def test_a_case_variant_of_the_old_heading_stays_its_own_alias_with_its_own_sources():
    # The linker is case-sensitive for short names and lowercase mentions, so "Aerin" and
    # "AERIN" are two link surfaces: both stay, each with its own provenance.
    c = ch("Aerin", sources=("party.txt",), aliases=["AERIN"], alias_sources=("dm.txt",))
    out = _rec(_PARTY).complete_declared_surnames([c])[0]
    assert out.name == "Aerin Wakestrider"
    assert {(a.text, tuple(a.source_files)) for a in out.aliases} == {
        ("Aerin", ("party.txt",)), ("AERIN", ("dm.txt",))}


def test_an_exact_twin_of_the_old_heading_gets_the_headings_sources():
    c = ch("Aerin", sources=("party.txt",), aliases=["Aerin"], alias_sources=("dm.txt",))
    out = _rec(_PARTY).complete_declared_surnames([c])[0]
    assert [(a.text, a.source_files) for a in out.aliases] == [("Aerin", ["dm.txt", "party.txt"])]


def test_an_all_lowercase_config_name_is_title_cased():
    party = [{"player": "Colin", "main_name": "aerin", "last_name": "wakestrider"}]
    assert _rec(party).complete_declared_surnames([ch("Aerin")])[0].name == "Aerin Wakestrider"
    keep = [{"player": "Colin", "main_name": "Aerin", "last_name": "von Krieg"}]
    assert _rec(keep).complete_declared_surnames([ch("Aerin")])[0].name == "Aerin von Krieg"


def test_the_helper_never_doubles_a_surname_it_can_see():
    assert _complete_declared_surname(ch("太郎 山田"), "山田").name == "太郎 山田"          # non-Latin
    assert _complete_declared_surname(ch("太郎"), "山田", base="太郎").name == "太郎 山田"
    assert _complete_declared_surname(ch("Finn O\u2019Dell"), "O'Dell").name == "Finn O\u2019Dell"


def test_a_player_name_joined_into_the_surname_is_never_written():
    # De-conflation matches a player name at any non-word boundary: hyphens and apostrophes count.
    for players, last in ((["Morgan"], "Morgan-Smith"), (["Ryan"], "O'Ryan"), (["Morgan"], "von Morgan"),
                          (["Ann Lee"], "Ann Lee"), (["Morgan"], "morgan-smith"), (["Ryan"], "o'ryan")):
        party = [{"player": players[0], "main_name": "Kriggy"} if players[0] != "Ryan" else
                 {"player": "Ryan", "main_name": "Kriggy"},
                 {"player": "Colin", "main_name": "Aerin", "last_name": last}]
        assert _rec(party).complete_declared_surnames([ch("Aerin")])[0].name == "Aerin", last


def test_a_partly_non_latin_main_name_is_compared_exactly():
    # "Kim 太郎" folds to just "kim": a "Kim" nickname must not count as the main name.
    party = [{"player": "Sam", "main_name": "Kim 太郎", "last_name": "Lee", "aliases": ["Kim"]}]
    rec = _rec(party)
    assert rec.complete_declared_surnames([ch("Kim", aliases=["Kim 太郎"])])[0].name == "Kim"
    assert rec.complete_declared_surnames([ch("Kim 太郎")])[0].name == "Kim 太郎 Lee"


def test_a_non_latin_last_name_disables_the_variant_rule():
    party = [{"player": "Sam", "main_name": "Aerin", "last_name": "山田"}]
    c = ch("Aerin", sources=("dm.txt",), aliases=["Aërin 山田"], alias_sources=("pub.txt",))
    out = _rec(party).complete_declared_surnames([c])[0]
    assert out.name == "Aerin 山田" and out.name_sources == ["dm.txt"]


def test_the_claim_check_mirrors_the_linkers_article_rule():
    taro = [{"player": "Sam", "main_name": "太郎", "last_name": "山田"}]
    assert _rec(taro).complete_declared_surnames([ch("太郎")], other_names=["The 太郎"])[0].name == "太郎"
    an = [{"player": "Sam", "main_name": "An Lushan", "last_name": "Kang"}]
    assert _rec(an).complete_declared_surnames([ch("An Lushan")], other_names=["The An Lushan"])[0].name \
        == "An Lushan"
    # ...but "a"/"an" are NOT stripped by the linker, so "A Raven" does not claim "Raven".
    raven = [{"player": "Sam", "main_name": "Raven", "last_name": "Blackwood"}]
    assert _rec(raven).complete_declared_surnames([ch("Raven")], other_names=["A Raven"])[0].name \
        == "Raven Blackwood"


def test_two_pcs_never_complete_to_the_same_heading():
    # Different bare headings ("Ro", "Ro Bin") whose completions coincide ("Ro Bin Hood"): the
    # first completion claims the heading, so the second PC is left alone.
    party = [{"player": "Sam", "main_name": "Ro", "last_name": "Bin Hood"},
             {"player": "Ann", "main_name": "Ro Bin", "last_name": "Hood"}]
    a = ch("Ro")
    b = Character(name="Ro Bin", name_sources=["b.txt"], is_pc=True)
    out = _rec(party).complete_declared_surnames([a, b])
    assert [c.name for c in out] == ["Ro Bin Hood", "Ro Bin"]


def test_lowercase_apostrophe_names_capitalize_like_the_renderer():
    party = [{"player": "Ann", "main_name": "ka'reth", "last_name": "mary-vale"}]
    assert _rec(party).complete_declared_surnames([ch("Ka'reth")])[0].name == "Ka'reth Mary-Vale"


def test_a_latin_alias_never_proves_a_partly_non_latin_full_name_public():
    # "Kim 太郎 Lee" folds to "kim lee" -- the same key as the public alias "Kim Lee" -- but 太郎
    # was stated only in dm.txt, so that alias must not lend its public source to the heading.
    party = [{"player": "Sam", "main_name": "Kim 太郎", "last_name": "Lee"}]
    c = ch("Kim 太郎", sources=("dm.txt",), aliases=["Kim Lee"], alias_sources=("pub.txt",))
    out = _rec(party).complete_declared_surnames([c])[0]
    assert out.name == "Kim 太郎 Lee" and out.name_sources == ["dm.txt"]
    from exclusion import filter_entities
    carved = filter_entities([out.model_copy(update={"details": []})], {"dm.txt"})
    assert all("太郎" not in e.name for e in carved)


def test_a_case_only_spelling_of_the_new_heading_stays_and_proves_it_public():
    c = ch("Aerin", sources=("dm.txt",), aliases=["aerin wakestrider"], alias_sources=("pub.txt",))
    out = _rec(_PARTY).complete_declared_surnames([c])[0]
    assert out.name == "Aerin Wakestrider"
    assert ("aerin wakestrider", ["pub.txt"]) in [(a.text, a.source_files) for a in out.aliases]
    assert out.name_sources == ["dm.txt", "pub.txt"]
