"""Phase 4.5: the pipeline orchestrator -- the traffic cop that runs every stage
in order, hands each stage's output to the next, and keeps the run alive when a
non-critical agent fails. It does NO LLM work of its own; all the clever stuff
lives in the agents. Its job is sequencing, parallelism, and error policy.

The error policy in one line: every stage DEGRADES (log loudly, substitute a
safe fallback, keep going) EXCEPT the noise filter, which is the sole hard-stop.
That mirrors the "degrade toward less-complete, never corrupt" spirit the
reconciler's timeline weave already follows -- an incomplete wiki beats a fake one.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from agents.llm_client import LLMBackendResolver
from models.message import Message
from parsers.ingest import parse_messages
from agents.noise_filter import NoiseFilterAgent, select_for_extraction
from agents.locations_extractor import LocationsExtractor
from agents.characters_extractor import CharactersExtractor
from agents.history_extractor import HistoryExtractor
from agents.organization_extractor import OrganizationExtractor
from agents.item_extractor import ItemExtractor
from agents.people_and_cultures_extractor import PeopleAndCulturesExtractor
from agents.reconciler import Reconciler, flag_subject_bleed
from agents.prose_agent import (
    ProseAgent, build_deconflation_map, deconflate_entities, deconflate_events)
from renderer.markdown import render_wiki
from exclusion import validate_exclusions, filter_entities
from player_map import declared_characters
from text_norm import name_key

# The five noun entity types (History is handled separately: extracted in the parallel
# fan-out, ordered by the timeline pass). Fixed order so the concatenated inbound-mention
# index slicing lines up per type.
NOUN_TYPES = ("locations", "characters", "organizations", "items", "people")

logger = logging.getLogger(__name__)

# Same convention as the agents/renderer: every loud, human-actionable flag
# carries this prefix so the Phase 5 review pass can funnel them out of routine
# log noise. Only the degrade-and-continue logs use it -- an abort (a crash) is
# unmissable on its own and doesn't need flagging.
REVIEW_PREFIX = "[REVIEW]"


def _declared_surfaces(declared) -> tuple:
    """(exact lowercased names, ``name_key`` folds) of every declared recognition name."""
    exact = {n for dc in declared for n in dc.recognition}
    return exact, {name_key(n) for n in exact} - {""}


def _undeclared_indices(characters, surfaces) -> set:
    """Positions of the characters that carry a player but whose name and aliases include no
    declared name (exact lowercase, or ``name_key`` fold). With no declared names at all, every
    character carrying a player -- a model's guess has no provenance, so nothing proves it public.

    Why: a PC known publicly only under a disguise ("the Hooded Stranger", tied to the declared
    "Kriggy" only in an excluded file) keeps its player_name -- and the declared pronouns -- through
    the carve. Left alone, the restricted copy would star and label it, and its prose pass would
    rewrite "Sam's character" into the disguise and re-gender it to the declared pronouns. The
    decision is made on names BEFORE a prose pass (de-conflation may rewrite them) and applied by
    position (both prose stages keep order and length)."""
    exact, folded = surfaces
    out = set()
    for i, c in enumerate(characters):
        if not getattr(c, "player_name", None):
            continue
        if exact:
            names = [c.name] + [a.text for a in c.aliases]
            if any(n.strip().lower() in exact or (name_key(n) and name_key(n) in folded)
                   for n in names):
                continue
        out.add(i)
    return out


def _clear_players(characters, indices) -> list:
    """Copies with the player AND the declared pronouns cleared at ``indices`` (``is_pc`` kept)."""
    return [c.model_copy(update={"player_name": None, "pronouns": []}) if i in indices else c
            for i, c in enumerate(characters)]


def _unmark_undeclared(characters, player_map) -> list:
    """Clear the player and declared pronouns from every character whose names include no
    declared name -- or, with no declared party, from every character carrying a player (see
    ``_undeclared_indices``). Never mutates; ``is_pc`` is kept (``--confirm-players`` reads the
    full doc's own, unmodified list)."""
    surfaces = _declared_surfaces(declared_characters(player_map or []))
    return _clear_players(characters, _undeclared_indices(characters, surfaces))


def _history_pipeline(messages, history_extractor, reconciler, current_year=None):
    """Run History's three steps (extract -> reconcile -> order_history) over
    `messages`, degrading exactly like the main run: a failed step logs a loud
    [REVIEW] line and falls back to a safe partial result instead of crashing.
    Returns the ordered events (timeline fields filled), or a less-ordered/empty
    list if a step failed.

    Used only for the restricted doc's second History pass. The MAIN run doesn't
    call this -- there, History extraction is entangled with the 6-way parallel
    fan-out and its reconcile with the per-type loop -- so we leave the main path
    exactly as it is and only reuse this for the one extra pass.

    `current_year` is the campaign reference year threaded into order_history so the
    restricted timeline resolves present-relative dates the same way the full one does.
    """
    try:
        raw = history_extractor.extract(messages)
    except Exception as exc:
        logger.error("%s restricted history extract failed; empty history. %s", REVIEW_PREFIX, exc)
        return []
    try:
        deduped = reconciler.reconcile(raw)
    except Exception as exc:
        logger.error("%s restricted history reconcile failed; using un-reconciled. %s", REVIEW_PREFIX, exc)
        deduped = raw
    try:
        return reconciler.order_history(deduped, current_year=current_year)
    except Exception as exc:
        logger.error("%s restricted history order_history failed; events -> 'Could Not "
                     "Place'. %s", REVIEW_PREFIX, exc)
        return deduped   # unordered -> renders under Could Not Place


def _apply_prose(prose_agent, noun_dict, events):
    """Two stages, both returning NEW objects: (1) DETERMINISTIC de-conflation replaces
    player-name tokens with the character name in every detail/description/title; (2) the
    LLM copyeditor cleans the (de-conflated) bodies into readable prose. Returns
    (new_noun_dict, new_events).

    The stages are separate so de-conflation SURVIVES a polish failure: if stage 2 (the
    LLM) dies, we still return the de-conflated set, and the renderer's raw-details
    fallback is already player-name-free. Each stage DEGRADES independently -- a failure
    logs a loud [REVIEW] line and returns the pre-stage objects -- the pipeline's
    "less-complete, never corrupt" rule.

    Called on POST-carve entities in the restricted doc, so it only ever sees facts that
    survived the exclusion, and the de-conflation map is built from the carved (public)
    characters -- leak-safe by construction, like the History re-run. That holds even
    when stage 2 FAILS, because `filter_entities` clears each carved entity's `prose`:
    the fallback body is the carved details, never the full doc's polished paragraph.
    `noun_dict` is keyed by NOUN_TYPES; `events` is the ordered HistoryEvent list.
    """
    # --- Stage 1: deterministic de-conflation (pure; never an LLM call). ---
    try:
        deconf = build_deconflation_map(noun_dict["characters"])
        base = dict(noun_dict)   # preserve any non-noun keys (e.g. "history")
        for t in NOUN_TYPES:
            base[t] = deconflate_entities(noun_dict[t], deconf)
        base_events = deconflate_events(events, deconf)
    except Exception as exc:
        logger.error("%s de-conflation failed; using raw objects. %s", REVIEW_PREFIX, exc)
        base, base_events = dict(noun_dict), events

    # --- Stage 2: LLM copyedit on the de-conflated objects; degrade to that set. ---
    try:
        polished = dict(base)
        for t in NOUN_TYPES:
            polished[t] = prose_agent.polish_entities(base[t])
        return polished, prose_agent.polish_events(base_events)
    except Exception as exc:
        logger.error("%s prose copyedit failed; rendering de-conflated (un-polished) "
                     "bodies. %s", REVIEW_PREFIX, exc)
        return base, base_events


@dataclass
class PipelineConfig:
    """Everything the pipeline needs to run, loaded ONCE by main.py before any
    agent is built -- so a broken config fails fast, before any paid LLM call.

    speaker_map / crosslink_words arrive already-loaded (plain dicts), not paths,
    so the orchestrator does no config-file I/O and tests can build a config inline
    with nothing on disk. max_workers caps the extractor fan-out (also the natural
    rate-limit throttle; dial down if you ever hit 429s).
    """
    speaker_map: dict[str, str]
    crosslink_words: dict
    max_workers: int = 6
    # The campaign's "present-day" reference year (e.g. 1424), used by the timeline
    # pass to resolve present-relative dates ("200 years ago" -> 1224). None (the
    # default) means: let order_history auto-detect it from the lore, or leave
    # relative-offset events undated if none is found. A set value OVERRIDES the
    # auto-detected one.
    current_year: Optional[int] = None
    # The declared party: {player: [character name, alias, ...]} (loaded by main.py
    # from config/player_map.json, gitignored). Empty {} (default) means no party
    # declared -> the characters extractor falls back to the LLM's roster-validated
    # guess. When set, it authoritatively assigns player_name and merges the names
    # grouped under one player as a single character.
    player_map: dict = field(default_factory=dict)


@dataclass
class WikiOutput:
    """What run() hands back. `full` is always the complete wiki. `restricted` is
    the secrets-hidden wiki when exclude_sources was given, or None when it wasn't --
    which is DIFFERENT from an empty string (that would mean 'you asked, but every
    scrap of content was in an excluded file, so nothing public was left'). main.py
    uses that difference to decide whether to write the second file at all.
    """
    full: str
    restricted: Optional[str] = None
    # The reconciled player characters (is_pc) with their assigned players, surfaced
    # so `--confirm-players` can show the user what was discovered and build the
    # config from the real (post-merge) names/aliases. Empty for a normal run.
    characters: list = field(default_factory=list)


class Orchestrator:
    """Runs the whole ingest-to-wiki pipeline. Build once, call run().

    `client`, when injected (tests pass a fake), is used for EVERY agent, so nothing
    hits the network. In production it's None and each agent's backend is resolved per
    role from env (`LLMBackendResolver`): unset -> the current Anthropic models on one
    shared Anthropic client; a `WIKITIZER_<ROLE>_MODEL` with an `openrouter:`/`openai:`
    prefix routes that role to an OpenAI-compatible endpoint (e.g. GLM-5.2) instead.
    """

    def __init__(self, client=None, cache=False):
        # Kept as the injected override (a fake in tests, or None in production). The
        # resolver uses it for every role when set, so one injected client still wires
        # all agents; when None, the resolver builds real per-provider clients on demand.
        self.client = client
        self._resolver = LLMBackendResolver(override_client=client)
        # Turn on the agents' dev disk cache (main.py's --cache flag). It lives in
        # call_claude_json, so it skips identical extractor + noise-filter calls on a
        # re-run of the same logs -- the big saver while debugging. The reconciler /
        # timeline use call_claude (deliberately cache-free), so those re-run.
        self.cache = cache

    def _build_agents(self, config: PipelineConfig):
        """Construct every agent, its backend resolved PER ROLE. Its own method so a
        test can subclass and swap in stub agents to exercise sequencing/error-handling
        without any real Claude calls.

        Each role -> `(client, model)` via `self._resolver.resolve(ROLE)`. With no env
        set (or an injected fake), every role gets the same client + its current
        Anthropic model, so behaviour is unchanged; a `WIKITIZER_<ROLE>_MODEL` with an
        `openrouter:`/`openai:` prefix routes just that role to a cheaper model.
        """
        # `cache=self.cache` flows to BaseAgent via **kwargs and turns on the disk
        # cache when --cache is set (default off -> unchanged behaviour).
        noise_client, noise_model = self._resolver.resolve("NOISE")
        # max_workers fans the noise batches out over a thread pool (this is the
        # highest-volume, otherwise-sequential stage). It reuses the extractor cap --
        # the noise filter runs before extraction, so the two never overlap.
        noise_filter = NoiseFilterAgent(client=noise_client, model=noise_model,
                                        max_workers=config.max_workers, cache=self.cache)
        # The six extractors share one role/backend (EXTRACT). The characters extractor
        # additionally needs the real player names so table-talk about a real person
        # ("Sam, you free Thursday?") isn't minted as a character -- the roster is the
        # speaker map's VALUES (every real person, incl. the exporter).
        ex_client, ex_model = self._resolver.resolve("EXTRACT")
        extractors = {
            "locations": LocationsExtractor(client=ex_client, model=ex_model, cache=self.cache),
            "characters": CharactersExtractor(
                client=ex_client,
                model=ex_model,
                player_names=list(config.speaker_map.values()),
                player_map=config.player_map,
                cache=self.cache,
            ),
            "history": HistoryExtractor(client=ex_client, model=ex_model, cache=self.cache),
            "organizations": OrganizationExtractor(client=ex_client, model=ex_model, cache=self.cache),
            "items": ItemExtractor(client=ex_client, model=ex_model, cache=self.cache),
            "people": PeopleAndCulturesExtractor(client=ex_client, model=ex_model, cache=self.cache),
        }
        # The reconciler needs the declared party too, for the deterministic
        # declared-merge floor (names grouped under one player -> one character).
        rec_client, rec_model = self._resolver.resolve("RECONCILE")
        reconciler = Reconciler(client=rec_client, model=rec_model, cache=self.cache,
                                player_map=config.player_map)
        # The prose agent runs AFTER reconcile/carve to polish bodies + descriptions.
        pr_client, pr_model = self._resolver.resolve("PROSE")
        # max_workers fans the prose batches out too: a thinking model can take minutes
        # per batch, and prose runs after extraction, so the two never overlap.
        prose_agent = ProseAgent(client=pr_client, model=pr_model,
                                 max_workers=config.max_workers, cache=self.cache)
        return noise_filter, extractors, reconciler, prose_agent

    def run(self, files, config: PipelineConfig, exclude_sources=None) -> "WikiOutput":
        """Walk the full pipeline and return a WikiOutput (full + optional restricted).

        parse+filter each file -> concat -> noise-filter -> select ->
        extract (6 in parallel) -> reconcile per type + order_history -> render.

        When exclude_sources is given, ALSO builds a restricted doc: entities carved
        by filter_entities (confidential-only facts, quotes, and aliases stripped,
        and a secret-only canonical name re-headed to a surviving public alias --
        Part 3), and History RE-RUN over the messages minus the excluded files --
        leak-proof by construction, since the History extractor never sees the
        secret messages.
        """
        # Fail fast on a bad exclude name BEFORE any work. A name that matches
        # nothing would silently leave those messages in the "restricted" doc.
        if exclude_sources:
            validate_exclusions(exclude_sources, files)

        # --- 1. Parse every file, concatenate in pass-order. ---
        # Pure Python, no LLM, so it's cheap and sequential. A parse failure is left
        # to RAISE (abort): it's before any paid call, and silently skipping a file
        # the caller asked for would mean silently-missing lore. source_file rides on
        # every Message, so concatenating loses no provenance (4.6 exclusion needs it).
        # The imessage-exporter parser strips reactions/attachments/receipts structurally,
        # so there's nothing to post-filter.
        all_messages: list[Message] = []
        for filepath in files:
            all_messages.extend(parse_messages(filepath, config.speaker_map))

        if not all_messages:
            logger.warning("No messages parsed from %d file(s); wiki will be empty.", len(files))
            # render_wiki returns "" for an empty world, so we let it fall through.

        noise_filter, extractors, reconciler, prose_agent = self._build_agents(config)

        # --- 2. Noise filter -> select. This is the ONE hard-stop. ---
        # The noise filter is the funnel the whole rest of the pipeline eats. Content
        # failures are already contained inside it (labeled 'ambiguous'); only a
        # sustained HTTP failure reaches us. The only way to "continue" past a dead
        # noise filter is to send the whole UNFILTERED chat to the six Sonnet
        # extractors, which quietly multiplies the bill ~6x on a run that's probably
        # already broken. So we log with context and abort.
        try:
            classified = noise_filter.classify(all_messages)
        except Exception as exc:
            logger.error("Noise filter failed; aborting run. %s", exc)
            raise
        filtered = select_for_extraction(classified)

        # --- 3. Extract: six agents in parallel over the same filtered list. ---
        # Threads (not processes) because each extractor is mostly WAITING on the
        # network -- the case threads speed up -- and they share nothing but the
        # thread-safe client. future.result() re-raises whatever blew up inside the
        # thread, so a dead extractor is caught HERE and DEGRADES: log it loudly and
        # drop just that one section, keeping the rest of the wiki.
        extracted: dict[str, list] = {}
        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            futures = {
                lore_type: pool.submit(ext.extract, filtered)
                for lore_type, ext in extractors.items()
            }
            for lore_type, future in futures.items():
                try:
                    extracted[lore_type] = future.result()
                except Exception as exc:
                    logger.error(
                        "%s %s extractor failed; omitting that section. %s",
                        REVIEW_PREFIX, lore_type, exc,
                    )
                    extracted[lore_type] = []

        # --- 4. Reconcile each type, then order the history timeline. ---
        # Both DEGRADE on failure (not hard-stops): a failed reconcile falls back to
        # the un-reconciled list (duplicate pages -- the harmless under-merge direction
        # the reconciler itself already takes on a JSON failure), and a failed
        # order_history leaves the events unordered so they render under "Could Not
        # Place" (exactly what _weave_and_stamp already produces internally).
        #
        # The per-type reconciles are independent (each is one global LLM call over one
        # type's list; the reconciler holds no per-call mutable state), so they fan out
        # over the same thread pool as the extractors -- a wall-clock win, identical
        # results. This stage runs AFTER the extractor fan-out, so its concurrency does
        # not stack on it; order_history still runs after, since it needs the merged
        # history list. Log LINES may interleave, but each already names its type.
        reconciled: dict[str, list] = {}
        with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
            futures = {
                lore_type: (pool.submit(reconciler.reconcile, entries), entries)
                for lore_type, entries in extracted.items()
            }
            for lore_type, (future, entries) in futures.items():
                try:
                    reconciled[lore_type] = future.result()
                except Exception as exc:
                    logger.error(
                        "%s %s reconcile failed; using un-reconciled entries. %s",
                        REVIEW_PREFIX, lore_type, exc,
                    )
                    reconciled[lore_type] = entries

        # --- 4b. Cross-type resolution: one real entity captured under several types (a
        #         people also extracted as a location) -> an LLM arbiter picks the correct
        #         type(s), folds the losers' facts into the winner, drops the wrong-type
        #         pages. A Location+Organization dual (a realm) is left intact. Degrades to
        #         a no-op (all types kept) on any failure. Runs before prose+render so both
        #         the full and restricted docs render the deduplicated set. ---
        try:
            reconciled = reconciler.resolve_cross_type(reconciled)
        except Exception as exc:
            logger.error("%s cross-type resolution failed; keeping all types as-is. %s",
                         REVIEW_PREFIX, exc)

        # Declared-surname completion: a PC headed by its bare declared main name ("Aerin")
        # gets its declared last name ("Aerin Wakestrider"). Deterministic, and AFTER the
        # cross-type pass on purpose, which groups entities on the names the chat used. Runs
        # even when a type had a single entry (reconcile() short-circuits those). Contained:
        # a failure keeps the headings as they were.
        try:
            reconciled["characters"] = reconciler.complete_declared_surnames(
                reconciled["characters"],
                other_names=[s for t, es in reconciled.items() if t != "characters"
                             for e in es for s in [e.name] + [a.text for a in e.aliases]])
        except Exception as exc:
            logger.error("%s declared-surname completion failed; keeping headings as-is. %s",
                         REVIEW_PREFIX, exc)

        # Log-only [REVIEW] flag for a character detail whose leading subject is a DIFFERENT
        # character (the CJ-on-Aerin backstory bleed) -- now that the full roster is known.
        # Never drops; a bad flag pass must not sink the run, so it's contained.
        try:
            flag_subject_bleed(reconciled["characters"])
        except Exception as exc:
            logger.error("subject-bleed flagging failed (non-fatal): %s", exc)

        events = reconciled["history"]
        try:
            events = reconciler.order_history(events, current_year=config.current_year)
        except Exception as exc:
            logger.error(
                "%s order_history failed; history will render under "
                "'Could Not Place'. %s", REVIEW_PREFIX, exc,
            )
            # leave `events` as the reconciled-but-unordered list (timeline fields None)

        # The declared party, parsed once (``_build_agents`` already validated the config).
        # Whether the run HAS one comes from the parsed party, never the raw config's truthiness
        # ({"Sam": []} is truthy but declares no one). It gates all PC markup.
        declared = declared_characters(config.player_map or [])
        has_party = bool(declared)
        surfaces = _declared_surfaces(declared)

        # The reconciled set BEFORE the full doc's prose pass, for the restricted carve below:
        # the full pass's de-conflation rewrites player names into character names using links
        # an excluded file may be the only source of, so the restricted copy must start from
        # the un-rewritten text and run its own de-conflation over what survived the carve.
        pre_prose = dict(reconciled)
        # Which full-doc characters lose their PC markup: decided on the names BEFORE the prose
        # pass (de-conflation may rewrite a name), applied to the polished list by position.
        full_unmark = _undeclared_indices(reconciled["characters"], surfaces) if has_party else set()

        # --- 5. Prose polish (full doc): rewrite terse/redundant bodies into clean,
        #        de-duplicated, de-conflated prose. Runs AFTER reconcile+order_history.
        #        Degrades to un-polished on failure (renderer falls back to the join). ---
        reconciled, events = _apply_prose(prose_agent, reconciled, events)

        # --- 6. Render the FULL doc. ---
        full = render_wiki(
            locations=reconciled["locations"],
            characters=_clear_players(reconciled["characters"], full_unmark),
            events=events,
            organizations=reconciled["organizations"],
            items=reconciled["items"],
            people=reconciled["people"],
            common_words=config.crosslink_words,
            mark_pcs=has_party,
        )

        # --- 7. If exclusions were requested, build the RESTRICTED doc too. ---
        # Entities are CARVED from the reconciled lore as it stood BEFORE the full doc's prose
        # pass (`pre_prose`; no re-extraction), so no full-doc de-conflation rewrite reaches it. History is
        # RE-RUN over the messages minus the excluded files -- so a secret can't be
        # woven into a description, because the extractor never sees it. The prose pass
        # runs on the CARVED entities (post-exclusion), so it can only ever polish facts
        # that survived -- leak-safe by construction, like the History re-run. The carve
        # also CLEARS each entity's full-doc `prose`, so a failed restricted polish falls
        # back to the carved details rather than re-rendering the secret paragraph.
        restricted = None
        if exclude_sources:
            excluded = set(exclude_sources)   # bare filenames; validated above
            restricted_messages = [m for m in filtered if m.source_file not in excluded]
            carved = {t: filter_entities(pre_prose[t], excluded) for t in NOUN_TYPES}
            # A PC whose surviving names include no declared name (its tie to the party came only
            # from an excluded file) loses its player BEFORE the restricted prose pass, so that
            # pass's de-conflation can't state the tie either ("Sam's character" -> the disguise).
            carved["characters"] = _clear_players(
                carved["characters"], _undeclared_indices(carved["characters"], surfaces))
            r_events = _history_pipeline(restricted_messages, extractors["history"],
                                         reconciler, current_year=config.current_year)
            carved, r_events = _apply_prose(prose_agent, carved, r_events)
            restricted = render_wiki(
                locations=carved["locations"],
                characters=carved["characters"],
                events=r_events,
                organizations=carved["organizations"],
                items=carved["items"],
                people=carved["people"],
                common_words=config.crosslink_words,
                mark_pcs=has_party,
            )

        # Surface the discovered player characters (post-merge names/aliases + assigned
        # players) so `--confirm-players` can build the config from the real names.
        player_characters = [c for c in reconciled["characters"] if getattr(c, "is_pc", False)]
        return WikiOutput(full=full, restricted=restricted, characters=player_characters)
