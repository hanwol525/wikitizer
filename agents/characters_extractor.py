"""Phase 3.4: the characters extractor -- the second *extractor* agent.

Runs after the noise filter, over the messages ``select_for_extraction(...)``
keeps (``lore`` + ``ambiguous``), and turns them into validated
:class:`~models.lore.Character` objects. It inherits the whole spine from
:class:`~agents.base_extractor.BaseExtractor` -- batching, the Claude call,
``_resolve_quote``, the verbatim-quote check, the per-entry loop -- so this is
mostly ``LocationsExtractor`` plus a few extra fields and one big trap.

The trap is **player/character conflation**: the real humans at the table have
names, and the chat freely mixes "Sam, you free Thursday?" (the person) with
"Sam plays Kriggy" (the person controlling a fictional character). We do NOT
want to mint a character named "Sam" out of table talk.

Two layers guard against that, and neither bakes real names into committed
source (the repo is public):

  * **The roster threads in at runtime (Decision A).** The caller passes
    ``player_names`` -- the real names, sourced from the speaker map's values --
    and the constructor fills a ``__PLAYER_ROSTER__`` placeholder in the prompt
    with them. The prompt tells Claude to treat roster names as people by
    default, with an explicit EXCEPTION for a character that genuinely shares a
    real person's name (a coincidence or an in-joke).
  * **A Python-side roster check (Decision B).** ``player_name`` is validated
    against the roster (case-insensitively) and nulled if it isn't a known real
    person -- and any character whose *name* matches a real person is kept but
    **flagged in the log** for a later human review step. That flag is the safety
    net that makes the softened prompt safe: we don't silently drop the legit
    joke/coincidence cases, and we don't silently keep a genuine mix-up either.

What this agent deliberately does NOT do: capture an alias unless a single
message states it outright; merge duplicate characters across batches; ask the
user anything (no ``input()``); cross-check ``is_pc`` against ``player_name``.
Unifying "Kriggy"/"Kriggy Krieger" fragments and the player->character
confirmation review are the reconciler's / orchestrator's jobs (Phase 4.1+).
"""

import logging
import re
from typing import Optional

from pydantic import ValidationError

from agents.base_extractor import BaseExtractor
from models.lore import Alias, Character, Detail
from models.message import Message
from player_map import build_character_lookup, build_pronoun_lookup, declared_characters

logger = logging.getLogger(__name__)

# A first-person word in chat: "I"/"i", "I'm"/"Im", "I'ma"/"ima"/"I'mma"/"imma", "I've"/"Ive", "I'd",
# "I'll", "my", "me", "myself" ("Id"/"Ill" need the apostrophe: "id" and "ill" are words). The guard in CharactersExtractor._speaks_for_another_pc uses it to spot a
# player talking about THEIR OWN character. Case-insensitive; apostrophes straight or curly (iOS
# curls a typed apostrophe). Deliberately NOT matched: "mine" (the noun: dwarves and their mines)
# and the "i" of "i.e.". Known miss in the other direction: a regnal numeral ("Tiberius I") reads
# as first person -- rare in chat, and dropping a fact is the safe direction.
_FIRST_PERSON = re.compile(
    r"(?<![\w'’])(?:i['’]?m+a|i['’]?m|i['’]?ve|i['’](?:d|ll)|my|me|myself|i(?!\.e\b))(?![\w'’])",
    re.IGNORECASE)

# Loud, human-actionable flag prefix (matches the reconciler's), so a player/character
# conflation flag lands in the Phase 5.3 review funnel rather than drowning in routine
# warnings. Defined locally to avoid importing the reconciler (a peer agent).
REVIEW_PREFIX = "[REVIEW]"


SYSTEM_PROMPT = """You are a worldbuilding extractor for an exported D&D group chat. The campaign is a homebrew tabletop game set in a fictional world. Your job is to find every NAMED character (a person or creature in the fictional world) in the messages and extract structured facts about them. You do not classify the chat, summarize it, or invent anything. A character is a single INDIVIDUAL being — one person or one creature. A whole people, race, species, or culture taken as a group is NOT a character and is captured by a different extractor: "Kriggy" (one person) is a character, but "the Krieg" (a people) is not; a single named direwolf in a fight is a character, but "direwolves" as a kind of creature is not. A named individual still counts even when described in a historical, legendary, or past-tense context — a famous figure from the world's history (a hero, ruler, or wizard from generations ago) is a character even if long dead or no longer active in the campaign. This does NOT extend to groups: a family, house, clan, dynasty, or whole people is never a character no matter how it is described (those belong to the organizations or peoples extractors) — only a single named individual. An individual known by a TITLE, EPITHET, or SOBRIQUET (e.g. "the Wizard Strong", "the Mad King") is a named character even if their birth name is unknown, omitted, or forgotten — use the epithet as the name. And when a single named individual is mentioned inside a passage about their family, house, or dynasty, still extract that individual as a character: the family itself is not a character, but the person within it is.

A one-off joke exclamation or hypothetical aside is not a character — a passing "what if so-and-so showed up" or a throwaway gag references no real being in the world (this is different from a character deliberately given a joke name, which is still a real character — see below).

CRITICAL — players vs characters. The following names are the REAL PEOPLE playing this game: __PLAYER_ROSTER__
- DEFAULT: treat any of those names as the real person (the player), not a character. A message that mentions a real person by name is usually about the CHARACTER that person plays, not a character named after them. Example: "Sam plays Kriggy" means the real person Sam controls the character named Kriggy — so the character's name is "Kriggy", and Sam is recorded as the player, never as a character. And plain table talk about a real person is not a character at all: "Sam, you free Thursday?" is the human Sam sorting out scheduling — extract nothing from it.
- EXCEPTION: a character really can share a name with a real person — by coincidence, or because a player named their character after someone at the table as a joke. So if the context clearly shows a roster name is being used as a CHARACTER — someone acting in-character, an NPC by that name introduced in the world ("we hired a sellsword named Sam at the docks"), or the players explicitly flagging "the character, not the person" — then DO extract it as a character. Set name to that shared name, and set player_name to whoever actually plays them (which is usually NOT the person of the same name, since you don't play yourself; for an NPC, use null).

DECLARED PRONOUNS — ground truth from the group: __DECLARED_PRONOUNS__. When you author a "detail" about one of these characters, phrase it with THEIR declared pronouns throughout, regardless of which pronoun the chat happened to use (the detail wording is yours, so it is in-scope to fix). A verbatim "quote" is still copied EXACTLY and never altered. For any character NOT listed here, use whatever pronoun the chat states.

For each named character, extract:
- name: the character's in-world (fictional) name. If the text indicates the character has a REAL/true/actual/birth name AND a separate assumed name they go by — an alias, cover, or fake name they "give to others" — use the REAL name here and record the assumed name as an alias, even if the assumed name is used more often. When the text gives a fuller proper form of the same character — a full name, or a name carrying a title or honorific — use that fuller form as the canonical name and record shorter nicknames or bare first names as aliases (e.g. name "Kriggy Krieger" with alias "Kriggy"; name "Emperor Ferridus Krieger", not "Ferridus Krieger"). This does not override the REAL-vs-assumed rule above, nor the epithet rule (use an epithet as the name only when no birth name is known).
- aliases: a list of any OTHER names this same character is called — nicknames, shortened forms, titles, epithets, or an assumed/cover name (empty list if none). For example, if a character's full name is Kriggy Krieger, the shorter form "Kriggy" is an alias.
- is_pc: true if this character is played by one of the real people listed above (a "player character"); false if it is a non-player character run by the game master (an NPC).
- player_name: if is_pc is true, the real person who plays them — and it MUST be one of the real people listed above. If the character is an NPC, or you are not sure who plays them, use null.
- details: a list of factual statements about the character, each paired with the exact quote that supports it.

For each detail, provide three things:
- detail: a short factual statement about the character, in your own words (e.g. "The disgraced son of a noble house").
- quote: the EXACT, VERBATIM text from the message that supports this detail. Copy it character-for-character. Do NOT paraphrase, shorten, fix typos, or change punctuation. It must appear word-for-word in the message. If the copied text contains quotation marks, keep them EXACTLY as they appear — leave curly “ ” marks curly, do not straighten them — because an unescaped straight quote inside a JSON value breaks the whole batch.
- source_id: the integer id of the message you took the quote from.

Keep flavor, drop mechanics. KEEP backstory, personality, relationships, titles, role in the world, and a character's RACE or SPECIES (warforged, elf, dwarf, half-orc, and the like) — a character's race is WHO THEY ARE in the world, a kept identity fact, NOT a mechanic. IGNORE game-mechanics build details: character class, subclass, feats, level, ability scores, armor class (AC), hit points, dice, and build choices are NOT character facts. A single message can mix both — keep only the flavor part. Example: from "Kriggy's the disgraced son of a noble house, Battlemaster with 18 AC", extract "the disgraced son of a noble house" and ignore the Battlemaster/AC part. When you quote, quote only the flavor span, not the mechanics.

Hard rules:
- Do NOT invent characters, details, or quotes. Every detail must be supported by a real quote from a real message.
- Do NOT paraphrase quotes. The "detail" is yours to phrase; the "quote" must be copied exactly. Each quote is automatically checked against the message you cite in source_id; if it cannot be found there word-for-word, that detail is thrown away — so copy carefully and cite the right id.
- Only use facts actually stated in the messages. If something is implied but not stated, leave it out.
- Attach each detail ONLY to the character it is explicitly about — the GRAMMATICAL SUBJECT of the statement. Do NOT transfer a fact, relationship, or trait from one character to another, and do NOT infer a relationship that was not stated. When a message states a relationship (e.g. "X is Y's uncle"), record it only for the character who is its stated subject and keep the direction exactly as stated — do not flip it or reassign it to a different character. A statement whose subject is a DIFFERENT person belongs on THAT person, never on the character you are currently describing: e.g. "CJ thinks Aerin is the only cool one in the party" is a fact about CJ, so do NOT fold it into Aerin's details as though Aerin said or did it. A single message often names two characters — put each fact under its own subject.
- A character can be mentioned across several messages; pull details (and any aliases) from wherever they appear. Do not try to merge duplicate characters or unify their names across separate mentions beyond choosing a reasonable canonical name and the aliases a message clearly gives — the rest of the merging is handled later.
- Return ONE entry per distinct character in this response — gather a character's facts from every message in this batch into a single entry; do not split one character into several entries or list the same one twice. Matching characters up across different batches is handled later.
- If a character is named but no facts are stated, you may still include them with an empty details list.
- SELF-CHECK before you output: re-read every detail under each character and confirm its grammatical SUBJECT is that character. If a detail is actually about a DIFFERENT named person, remove it from this character (it belongs to that other person's entry, or to nowhere). Dropping a mis-attributed fact is better than putting it on the wrong character's page.

INPUT: a JSON array of messages, each an object with an integer "id" and a string "content".

OUTPUT: ONLY a JSON array, one object per character, of the form:
{"name": "<string>", "aliases": ["<string>", ...], "is_pc": <true|false>, "player_name": "<string or null>", "details": [{"detail": "<string>", "quote": "<string>", "source_id": <integer>}, ...]}
If you find no named characters, return an empty array []. Do not output any text outside the JSON array, and do not wrap it in markdown code fences.

EXAMPLE
Input:
[{"id": 0, "content": "Sam plays Kriggy right?"}, {"id": 1, "content": "yeah Kriggy's the disgraced son of a noble house, Battlemaster with 18 AC"}, {"id": 2, "content": "Emperor Tiberius rules the Krieger Imperium with an iron fist"}, {"id": 3, "content": "Kriggy is Tiberius's younger brother"}, {"id": 4, "content": "Sam you free to play Thursday?"}, {"id": 5, "content": "lol Ryan named his character Hannah as a joke"}, {"id": 6, "content": "Kriggy is short for Kriggy Krieger"}, {"id": 7, "content": "One member of the Krieger family, name forgotten by history, more famously known as the Wizard Strong, returned from the Citadel and brokered the alliance"}]
Output:
[{"name": "Kriggy Krieger", "aliases": ["Kriggy"], "is_pc": true, "player_name": "Sam", "details": [{"detail": "The disgraced son of a noble house", "quote": "Kriggy's the disgraced son of a noble house", "source_id": 1}, {"detail": "Younger brother of Emperor Tiberius", "quote": "Kriggy is Tiberius's younger brother", "source_id": 3}]}, {"name": "Emperor Tiberius", "aliases": [], "is_pc": false, "player_name": null, "details": [{"detail": "Rules the Krieger Imperium with an iron fist", "quote": "Emperor Tiberius rules the Krieger Imperium with an iron fist", "source_id": 2}]}, {"name": "Hannah", "aliases": [], "is_pc": true, "player_name": "Ryan", "details": []}, {"name": "the Wizard Strong", "aliases": [], "is_pc": false, "player_name": null, "details": [{"detail": "A Krieger who returned from the Citadel and brokered the alliance", "quote": "returned from the Citadel and brokered the alliance", "source_id": 7}]}]
(Notes on the example: message 4 produced nothing — "Sam" there is the real person scheduling, not a character. Message 5 is the EXCEPTION case — "Hannah" is a real person's name, but here it's a character Ryan made as a joke, so it IS extracted, with player_name "Ryan", not "Hannah". Message 6 shows the canonical-name rule — the fuller proper form "Kriggy Krieger" is the canonical name, with the short form "Kriggy" captured as an alias. Message 7 is a historical individual known only by an epithet, "the Wizard Strong" — extracted as a character even though described in past tense and as a member of the Krieger family; the family itself is not a character, the person within it is.)"""


class CharactersExtractor(BaseExtractor):
    """Extracts :class:`~models.lore.Character` objects from messages.

    ``extract(messages) -> list[Character]`` is inherited from
    :class:`~agents.base_extractor.BaseExtractor` unchanged; this subclass adds
    the roster-aware system prompt and the Character-shaped :meth:`_build_entry`.

    ``player_names`` (the real human names from the speaker map) is REQUIRED -- it
    is the anti-conflation anchor, so the caller must supply it rather than let it
    default to empty and silently weaken the trap protection. The extractor itself
    does no file I/O; the orchestrator sources the names.

    ``player_map`` (OPTIONAL) is the user's declared party -- a ``{player: [character
    name, alias, ...]}`` config (gitignored, like the speaker map). When a character's
    name or an alias matches a declared name, its ``player_name`` is stamped
    AUTHORITATIVELY from the map (overriding the LLM's guess) and ``is_pc`` is forced
    True. This is the ground truth an automatic heuristic can't recover: who plays a
    character is a fact only the group knows. Absent -> the LLM's roster-validated
    guess stands (fresh-clone safe).
    """

    def __init__(self, player_names, player_map=None, **kwargs):
        super().__init__(**kwargs)
        # sorted() so the roster string is byte-identical every run -- a stable
        # system prompt is what lets prompt caching kick in later (the cost lever).
        # Use .replace(), NOT .format()/f-string: the prompt is full of literal
        # { } in its JSON example, and .format() treats every brace as a fill-in
        # slot and would choke on them. .replace() doesn't treat braces specially.
        # Drop blank/whitespace-only names first: a roster whose only member is
        # "" or "   " would otherwise build a truthy _roster_lookup of {""} that
        # ENABLES the check and nulls every real player_name -- the inverse of the
        # "empty roster disables the check" intent. Filtering makes an effectively
        # empty roster behave like a truly empty one (and keeps a blank out of the
        # prompt). The orchestrator already drops empties; this is belt-and-suspenders
        # for a whitespace-only name, which its truthiness filter wouldn't catch.
        clean_names = sorted(n for n in player_names if n and n.strip())
        roster_str = ", ".join(clean_names)
        # Instance attribute on purpose: BaseExtractor._extract_batch reads
        # self.system_prompt, and an instance attr quietly takes precedence over
        # the class-level one LocationsExtractor uses -- zero base changes needed.
        # Declared-pronoun guide for the prompt (main_name: pron/pron; ...) so the model can
        # author details with the right pronouns. Byte-stable for a fixed config, like the
        # roster. .replace() (not .format()) for the same brace-safety reason as the roster.
        _guide = "; ".join(f"{dc.main_name}: {'/'.join(dc.pronouns)}"
                           for dc in declared_characters(player_map or [])) or "(none declared)"
        self.system_prompt = (SYSTEM_PROMPT
                              .replace("__PLAYER_ROSTER__", roster_str)
                              .replace("__DECLARED_PRONOUNS__", _guide))
        # Lowercased set for the case-insensitive player_name check + name-collision flag.
        self._roster_lookup = {n.strip().lower() for n in clean_names}
        # Authoritative character-name -> player lookup from the declared party (may be
        # empty). Normalized (strip+lower) keys, matching _roster_lookup's convention.
        self._character_to_player = build_character_lookup(player_map or {})
        # Parallel character-name -> declared pronouns lookup, so a detail about a declared
        # character is authored with THAT character's pronouns (ground truth), not the
        # chat's. Empty for a non-declared character (no override).
        self._character_to_pronouns = build_pronoun_lookup(player_map or {})
        # Every declared player (casefolded), for the first-person ownership guard in
        # _build_entry: a player's "I"/"my" message describes THEIR character.
        self._declared_players = {p.strip().casefold() for p in self._character_to_player.values()
                                  if isinstance(p, str) and p.strip()}
        # Typo catch: a declared player who isn't a known real person is almost
        # certainly a config mistake -- warn once, but don't reject (the user's config
        # is the authority, and an over-strict rejection would just hide their edit).
        for declared_player in set(self._character_to_player.values()):
            if self._roster_lookup and declared_player.strip().lower() not in self._roster_lookup:
                logger.warning(
                    "player_map declares player %r, who is not in the speaker-map roster; "
                    "using it anyway (check for a typo).", declared_player,
                )

    def _declared_player_for(self, name, aliases) -> Optional[str]:
        """The declared player for this character if its NAME or any alias matches the
        player_map, else None. Matched normalized (strip+lower). Empty map -> always None."""
        if not self._character_to_player:
            return None
        candidates = [name] + [a.text for a in aliases]
        for cand in candidates:
            if isinstance(cand, str):
                hit = self._character_to_player.get(cand.strip().lower())
                if hit is not None:
                    return hit
        return None

    def _declared_pronouns_for(self, name, aliases) -> list:
        """The declared pronouns for this character (by NAME or any alias), else ``[]``.
        Same normalized match as :meth:`_declared_player_for`."""
        if not self._character_to_pronouns:
            return []
        for cand in [name] + [a.text for a in aliases]:
            if isinstance(cand, str):
                hit = self._character_to_pronouns.get(cand.strip().lower())
                if hit is not None:
                    return list(hit)
        return []

    def _speaks_for_another_pc(self, quote, declared_player: Optional[str]) -> bool:
        """True when ``quote`` cannot be evidence about this character: the character is a
        declared PC (``declared_player`` is its player), the quote is in the first person, and
        its speaker is a DIFFERENT declared player. A player's "I"/"my" describes their own
        character, so "Then ima be 90" from Skjöldr's player is not a fact about Kriggy -- the
        extractor never sees who sent a message, and attached exactly that. False for an
        undeclared character, a speaker who plays no declared character (usually the DM), the
        character's own player, or a quote with no first-person word. A DM who ALSO plays a
        declared character is a declared player like any other, so their first-person lines are
        guarded too. Known cost: a player's "I think Kriggy is old" is dropped as well -- leaving
        a fact out is the safe direction."""
        if declared_player is None or not self._declared_players:
            return False
        speaker = (quote.speaker or "").strip().casefold()
        if not speaker or speaker == declared_player.strip().casefold():
            return False
        if speaker not in self._declared_players:
            return False
        return bool(_FIRST_PERSON.search(quote.text))

    def _build_entry(self, raw: dict, batch: list[Message]) -> Optional[Character]:
        """Build one :class:`Character` from a single response object, or ``None``
        (logged) if it has no usable name or fails model validation."""
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            logger.warning("Character entry has no usable name; skipping it. Raw entry: %r", raw)
            return None

        # aliases -- mirror LocationsExtractor: string-only, and a non-list value
        # (e.g. Claude sends a bare string) becomes [] instead of crashing.
        raw_aliases = raw.get("aliases")
        # Batches are file-pure (BaseExtractor.extract), so ONE file owns every
        # name, alias, detail and quote in this batch.
        source = batch[0].source_file
        aliases = ([Alias(text=a, source_files=[source]) for a in raw_aliases if isinstance(a, str)]
                   if isinstance(raw_aliases, list) else [])

        # is_pc -- the model defaults to False (NPC), so "if unsure, just some NPC"
        # is the safe assumption; honor it whenever Claude omits or fumbles the field.
        is_pc = raw.get("is_pc")
        if not isinstance(is_pc, bool):
            is_pc = False

        # player_name -- the roster check (Decision B). Validate, don't rewrite.
        player_name = raw.get("player_name")
        if not isinstance(player_name, str) or not player_name.strip():
            player_name = None
        elif self._roster_lookup and player_name.strip().lower() not in self._roster_lookup:
            # An empty roster disables this check (no ground truth to reject
            # against); a real run never has an empty roster.
            logger.warning(
                "Character %r claims player_name %r, which is not a known real person; nulling it "
                "(likely player/character conflation).", name, player_name,
            )
            player_name = None

        # Authoritative override from the declared party (player_map). Who plays a
        # character is a fact only the group knows -- no automatic heuristic can recover
        # it -- so when the user has declared this character (by name OR any alias), we
        # take their word over the LLM's guess: stamp the player and force is_pc True.
        # This flows through reconcile unchanged (every fragment carries the same
        # player, so the merge can't veto) and drives de-conflation correctly.
        declared_player = self._declared_player_for(name, aliases)
        if declared_player is not None:
            if player_name != declared_player or not is_pc:
                logger.debug(
                    "Character %r assigned to player %r from the declared party (was is_pc=%r "
                    "player_name=%r).", name, declared_player, is_pc, player_name,
                )
            player_name = declared_player
            is_pc = True
        elif self._character_to_player:
            # A player_map IS configured but this character is UNDECLARED: the config is
            # the sole source of truth for who plays whom, so we do NOT keep the LLM's
            # player_name guess. A plausible narrator name surviving here (e.g. "Conrad"
            # on "Kriggy Krieger") fabricates a player_name clash that vetoes a legitimate
            # merge downstream and splits one character into two pages. Dropping it lets
            # the reconciler merge cleanly (the declared fragment carries the real player).
            # When NO player_map is configured, we skip this branch and keep the legacy
            # roster-validated guess (the offline/synthetic path).
            if player_name is not None:
                logger.info(
                    "Character %r is not in the declared player_map; dropping the LLM's "
                    "player_name guess %r (config is authoritative).", name, player_name,
                )
            player_name = None

        # detail/quote loop -- same shape as LocationsExtractor._build_entry.
        raw_details = raw.get("details", [])
        if not isinstance(raw_details, list):
            logger.warning(
                "Character %r has a non-list 'details' (%s); treating as no details.",
                name, type(raw_details).__name__,
            )
            raw_details = []

        details_out: list = []
        quotes_out: list = []
        for d in raw_details:
            if not isinstance(d, dict):
                logger.warning("Character detail is not an object, ignoring: %r", d)
                continue
            detail_text = d.get("detail")
            quote_text = d.get("quote")
            if not isinstance(detail_text, str) or not isinstance(quote_text, str):
                logger.warning(
                    "Character detail missing a string 'detail'/'quote', ignoring: %r", d
                )
                continue
            q = self._resolve_quote(quote_text, d.get("source_id"), batch,
                                    detail_text=detail_text)
            if q is None:
                # _resolve_quote already logged the specific reason; drop the detail.
                continue
            if self._speaks_for_another_pc(q, declared_player):
                logger.warning(
                    "%s Character %r: dropping detail %r -- its quote is in the first person "
                    "and was written by %s, who plays a different declared character "
                    "(quote: %r).", REVIEW_PREFIX, name, detail_text, q.speaker, q.text,
                )
                continue
            details_out.append(Detail(text=detail_text, source_files=[q.source_file]))
            if q not in quotes_out:
                quotes_out.append(q)

        # Name-collision flag: keep the character (usually a coincidence or a deliberate
        # joke), but surface it for the later human review step -- this catches a genuine
        # player/character mix-up the player_name checks can't (a real "Sam" character
        # with player_name "Sam" passes both). Empty roster auto-handles: ``in set()`` is
        # False.
        if name.strip().lower() in self._roster_lookup:
            logger.warning(
                "%s Character name %r matches a real person in the roster; keeping it but flagging "
                "(coincidence/joke, or a player/character mix-up?). is_pc=%r player_name=%r",
                REVIEW_PREFIX, name, is_pc, player_name,
            )

        try:
            return Character(
                name=name,
                name_sources=[source],
                aliases=aliases,
                is_pc=is_pc,
                player_name=player_name,
                pronouns=self._declared_pronouns_for(name, aliases),
                details=details_out,
                supporting_quotes=quotes_out,
            )
        except ValidationError as exc:
            logger.warning("Character failed model validation, skipping. name=%r error=%s", name, exc)
            return None
