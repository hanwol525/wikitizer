"""The first-person ownership guard in CharactersExtractor (tuning phase B3).

A player's "I"/"my" message describes THAT player's character. The extractor never sees who sent a
message, so it once credited Skjöldr's player's "Then ima be 90" to Kriggy and "Im 25 years older
... as a 90 year old dwarf" to CJ. The guard drops a detail on a declared PC whose quote is in the
first person and was written by a DIFFERENT declared player. Offline (fake client).
"""

import json
import logging
from datetime import datetime

from agents.characters_extractor import CharactersExtractor
from models.message import Message

_PARTY = [{"player": "Sam", "main_name": "Kriggy", "last_name": "Krieger"},
          {"player": "Conrad", "main_name": "Skjöldr"}]
_ROSTER = ["Sam", "Conrad", "Matt"]


class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Resp:
    stop_reason = "end_turn"

    def __init__(self, text):
        self.content = [_Block(text)]


class _Messages:
    def __init__(self, replies):
        self.replies = list(replies)

    def create(self, **kwargs):
        return _Resp(self.replies.pop(0))


class _Client:
    def __init__(self, replies):
        self.messages = _Messages(replies)


def _msg(content, sender):
    return Message(sender=sender, timestamp=datetime(2024, 1, 1, 12), content=content,
                   source_file="party.txt")


def _extract(messages, details, name="Kriggy", party=_PARTY):
    reply = json.dumps([{"name": name, "aliases": [], "is_pc": True, "player_name": None,
                         "details": details}])
    agent = CharactersExtractor(client=_Client([reply]), player_names=_ROSTER, player_map=party)
    return agent.extract(messages)


def test_another_players_first_person_fact_is_dropped(caplog):
    msgs = [_msg("Then ima be 90", "Conrad"), _msg("Kriggy wants the throne", "Sam")]
    with caplog.at_level(logging.WARNING, logger="agents.characters_extractor"):
        out = _extract(msgs, [{"detail": "He is 90 years old", "quote": "Then ima be 90", "source_id": 0},
                              {"detail": "He wants the throne", "quote": "Kriggy wants the throne",
                               "source_id": 1}])
    assert [d.text for d in out[0].details] == ["He wants the throne"]
    assert [q.text for q in out[0].supporting_quotes] == ["Kriggy wants the throne"]
    assert any("[REVIEW]" in r.getMessage() and "Conrad" in r.getMessage() for r in caplog.records)


def test_the_characters_own_player_speaking_in_the_first_person_is_kept():
    msgs = [_msg("I respect my guard and told him I was leaving", "Sam")]
    out = _extract(msgs, [{"detail": "He respects his guard",
                           "quote": "I respect my guard and told him I was leaving", "source_id": 0}])
    assert [d.text for d in out[0].details] == ["He respects his guard"]


def test_the_dm_speaking_in_the_first_person_is_kept():
    # Matt is not a declared player, so his "I" is narration, not a character's voice.
    msgs = [_msg("I'd say Kriggy is about 65", "Matt")]
    out = _extract(msgs, [{"detail": "He is about 65", "quote": "I'd say Kriggy is about 65",
                           "source_id": 0}])
    assert len(out[0].details) == 1


def test_another_player_in_the_third_person_is_kept():
    msgs = [_msg("Kriggy is Tiberius's older brother", "Conrad")]
    out = _extract(msgs, [{"detail": "Older brother of Tiberius",
                           "quote": "Kriggy is Tiberius's older brother", "source_id": 0}])
    assert len(out[0].details) == 1


def test_an_undeclared_character_is_never_guarded():
    msgs = [_msg("i saw him at the docks", "Conrad")]
    out = _extract(msgs, [{"detail": "Seen at the docks", "quote": "i saw him at the docks",
                           "source_id": 0}], name="Jim")
    assert len(out[0].details) == 1


def test_no_declared_party_means_no_guard():
    msgs = [_msg("Then ima be 90", "Conrad")]
    out = _extract(msgs, [{"detail": "He is 90", "quote": "Then ima be 90", "source_id": 0}],
                   party=None)
    assert len(out[0].details) == 1


def test_the_first_person_pattern_on_real_chat_spellings():
    from agents.characters_extractor import _FIRST_PERSON
    for text in ("Then ima be 90", "I'ma be 90", "I\u2019ma be 90", "I'mma be 90", "imma be 90",
                 "i body guarded our young prince", "Im 25 years older", "I\u2019m his bodyguard",
                 "I've known him for years", "Ive been 90 for a while", "my shield to the empire",
                 "trust me", "I did it myself"):
        assert _FIRST_PERSON.search(text), text
    for text in ("The dwarves work the mine at Ferrid", "the capitals, i.e. the big cities",
                 "Imperium troops", "Kriggy's horse", "Mimi is here", "Tiberius is in charge now",
                 "the ill king and his id"):
        assert not _FIRST_PERSON.search(text), text
