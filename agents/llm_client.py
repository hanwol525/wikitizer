"""Pluggable LLM backend: run the agents on Anthropic (default) OR any OpenAI-compatible
endpoint (OpenRouter, Fireworks, ...) for a cheaper model like GLM-5.2 -- chosen per agent
by config, with Anthropic as the untouched default.

The whole app talks to the model through ONE method, ``BaseAgent.call_claude``, which calls
``self.client.messages.create(... system=[{...cache_control...}] ...)`` and reads
``response.content[i].text``. That is the Anthropic client surface. To swap providers WITHOUT
rewriting ``call_claude`` (and without breaking the ~700 tests whose fakes sit exactly at the
``messages.create`` boundary), we present that same tiny surface here and translate to the
OpenAI Chat Completions shape *below* it: ``AnthropicCompatClient`` exposes
``.messages.create(...) -> .content[].text`` but drives an OpenAI-compatible client inside.

Model + provider are one env var per role: ``WIKITIZER_<ROLE>_MODEL``. A value prefixed
``openrouter:`` or ``openai:`` routes to the OpenAI-compat endpoint (``LLM_OPENAI_BASE_URL`` /
``LLM_OPENAI_API_KEY``) with the bare slug; no prefix -> Anthropic. Unset -> the current
Anthropic defaults, so a run with no config behaves exactly as before.

**Both real clients stream under the hood.** ``.messages.create(...)`` still returns one
finished response, but the request itself streams, so the read timeout measures the longest
silence between chunks instead of the time the whole reply takes. That is what lets the
reply ceiling (``DEFAULT_REPLY_MAX_TOKENS``) be large enough for a thinking model: a long
reply never times out while tokens (or the provider's keep-alives) keep arriving, and a
stalled connection still fails within the timeout. It also matters for cost: OpenRouter
bills an abandoned NON-streaming request in full, so a timed-out non-streaming call and its
three SDK retries could each be billed for a complete reply.
"""

import json
import logging
import os
from types import SimpleNamespace

import httpx

logger = logging.getLogger(__name__)

# Per-request read timeout (seconds). Every request streams (see the module docstring), so
# this is the longest the client waits between two chunks, NOT a cap on the whole reply. It
# bounds a STALLED request so it fails and gets retried in minutes, rather than hanging on
# the SDK's 600s default read (a single stuck request otherwise freezes the whole
# ThreadPoolExecutor stage); a long but live reply is unaffected. The connect timeout stays
# short. Overridable via WIKITIZER_LLM_TIMEOUT for a one-off tune.
DEFAULT_LLM_TIMEOUT_SECONDS = 300.0

# The reply ceiling (max_tokens) for the agents that can be routed to a thinking model:
# NOISE, EXTRACT and PROSE. Thinking tokens count against max_tokens (on Anthropic and on
# OpenRouter alike), so this has to hold the thinking PLUS the JSON reply, which on its own
# needed up to 8192. 32768 is the smallest per-provider output cap among the OpenRouter
# providers of the current EXTRACT/PROSE model and its upgrade candidates; OpenRouter only
# routes to providers that support the requested length, so a higher value would quietly
# shrink the provider pool. Every Claude model takes at least 64k. It's a ceiling, not a
# cost: billing is per token actually generated. (The reconciler sets its own.)
DEFAULT_REPLY_MAX_TOKENS = 32768


# Single source of truth for the per-role default models (imported by base.py / noise_filter
# so the literals can't drift). "Big" = careful reasoning + verbatim quotes; "cheap" = the
# high-volume classifier.
DEFAULT_BIG_MODEL = "claude-sonnet-4-6"
DEFAULT_CHEAP_MODEL = "claude-haiku-4-5-20251001"
# The reconciler (merges + cross-type arbiter + timeline) does the pipeline's hardest
# JUDGMENT work -- deciding what is the same entity, on one shot over the whole list --
# and it's only ~9 calls/run (vs. the extractors that dominate spend), so it earns the
# stronger model. Extraction stays "big" (Sonnet); the classifier stays "cheap" (Haiku).
DEFAULT_RECONCILE_MODEL = "claude-opus-5-5"
DEFAULT_MODELS = {
    "NOISE": DEFAULT_CHEAP_MODEL,
    "PROSE": DEFAULT_BIG_MODEL,
    "EXTRACT": DEFAULT_BIG_MODEL,
    "RECONCILE": DEFAULT_RECONCILE_MODEL,
}

# Claude models that still accept a custom temperature. Newer Claude models (4.7 onward,
# including Opus 5.5) only take the default, and Opus 5.5 returns a 400 if one is sent.
# Allowlist, not blocklist, on purpose: an unknown Claude model gets NO temperature, so a
# future model upgrade can't fail this way. Non-Claude slugs (OpenRouter etc.) always get it.
TEMPERATURE_OK_MODELS = frozenset({"claude-sonnet-4-6", "claude-haiku-4-5-20251001"})


def sends_temperature(model: str) -> bool:
    """True if a request for ``model`` should include ``temperature``."""
    return not model.startswith("claude-") or model in TEMPERATURE_OK_MODELS


# A model value starting with one of these routes to the OpenAI-compatible endpoint.
_OPENAI_PREFIXES = ("openrouter:", "openai:")


# --------------------------------------------------------------------------- #
# The Anthropic-shaped wrapper over an OpenAI-compatible endpoint.
# --------------------------------------------------------------------------- #

class _TextBlock:
    """One Anthropic-style text content block (what call_claude reads: .type / .text)."""

    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Response:
    """Mimics an Anthropic Messages response: a .content list of typed blocks, plus the
    Anthropic-style ``stop_reason`` that ``call_claude`` checks for an early stop."""

    def __init__(self, text, stop_reason=None):
        self.content = [_TextBlock(text)]
        self.stop_reason = stop_reason


# OpenAI finish_reason -> the Anthropic stop_reason call_claude warns on. Only the cut-off is
# mapped: "length" means the reply hit max_tokens, which json_repair may otherwise quietly
# "complete" into a valid but shorter result.
_FINISH_TO_STOP_REASON = {"length": "max_tokens"}


def _warn_stream_broke(model, exc):
    logger.warning(
        "%s: the reply stream broke partway (%s: %s); discarding the partial reply so the "
        "caller's retry asks again.", model, type(exc).__name__, exc,
    )


def _flatten_system(system):
    """Anthropic passes the system prompt as a list of content blocks (with cache_control);
    OpenAI wants a single system string. Concatenate the text of every text block and drop
    the cache_control (no OpenAI equivalent). Tolerates a bare string too."""
    if isinstance(system, str):
        return system
    if not isinstance(system, list):
        return ""
    parts = []
    for block in system:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


def _message_field(message, name):
    """Read ``name`` off an openai-SDK message object OR its ``model_extra``. Provider extras
    like ``reasoning`` / ``reasoning_content`` (OpenRouter reasoning models) aren't declared
    fields on the SDK's message model, so they may live in ``model_extra`` rather than as a
    plain attribute -- check both."""
    val = getattr(message, name, None)
    if val is not None:
        return val
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict):
        return extra.get(name)
    return None


def _extract_text(resp):
    """Pull the assistant's text out of an OpenAI-compatible completion, robustly.

    The happy path is ``choices[0].message.content``. But GLM-5.2 (and other reasoning models
    over OpenRouter) can leave ``content`` empty and put the answer -- or, when the token budget
    is spent on reasoning, only the chain-of-thought -- in a non-standard ``reasoning_content`` /
    ``reasoning`` field. Reading only ``content`` then silently yields ``""`` and burns the full
    3-attempt JSON retry loop upstream (the ``char 0`` warning storm). So: try ``content``, then
    those reasoning fields; and when it's STILL empty, log the ``finish_reason`` so a genuine
    ``length`` truncation is VISIBLE instead of an invisible empty-string retry.
    """
    choices = getattr(resp, "choices", None) or []
    if not choices:
        logger.warning("LLM response had no choices; treating as empty.")
        return ""
    message = choices[0].message
    for field in ("content", "reasoning_content", "reasoning"):
        val = _message_field(message, field)
        if isinstance(val, str) and val.strip():
            return val
    finish = getattr(choices[0], "finish_reason", None)
    logger.warning(
        "LLM response had empty content (finish_reason=%r); returning empty string -- this "
        "triggers the JSON re-ask upstream. finish_reason='length' means the token budget was "
        "exhausted (likely on reasoning), which a robust read alone can't recover.",
        finish,
    )
    return ""


def _collect_stream(stream, model):
    """Read an OpenAI-compatible chat-completion STREAM to the end and fold its chunks into
    the shape of one non-streamed completion (``choices[0].message`` with ``content`` /
    ``reasoning_content`` / ``reasoning``, plus ``finish_reason``), so ``_extract_text``
    reads it exactly as it reads a non-streamed one.

    Returns ``None`` if the stream breaks partway: a provider error sent mid-stream (the
    openai SDK raises it as ``APIError`` while iterating, and does not retry it) or a
    connection that went silent for longer than the read timeout. The partial reply is
    dropped rather than returned, because a JSON reply cut off mid-way can be "repaired" into
    a valid but shorter result and lose lore without a trace; an empty reply instead makes
    the caller's JSON retry ask again. An error raised when the request is first SENT is not
    caught here: it comes from ``create`` itself, after the SDK's own retries, as before.
    """
    import openai   # lazy, like build_llm_client: only reached on the OpenAI-compat path

    parts = {"content": [], "reasoning_content": [], "reasoning": []}
    finish_reason = None
    saw_choice = False
    try:
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue                      # e.g. a trailing usage-only chunk
            saw_choice = True
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            if delta is not None:
                for name, pieces in parts.items():
                    piece = _message_field(delta, name)
                    if isinstance(piece, str) and piece:
                        pieces.append(piece)
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
    except (openai.APIError, httpx.HTTPError) as exc:
        _warn_stream_broke(model, exc)
        return None
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()                           # release the connection on every path
    if not saw_choice:
        return SimpleNamespace(choices=[])
    message = SimpleNamespace(model_extra=None,
                              **{name: "".join(pieces) or None for name, pieces in parts.items()})
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


class _Messages:
    """The `.messages` namespace: a single `.create(...)` matching the Anthropic call site."""

    def __init__(self, openai_client, extra_body=None):
        self._openai = openai_client
        # Optional OpenAI ``extra_body`` (e.g. a reasoning-disable payload) sent on every call.
        # None -> the request is byte-identical to before this knob existed.
        self._extra_body = extra_body

    def create(self, *, model, max_tokens, system, messages, temperature=None):
        # temperature is optional: BaseAgent omits it for models that reject it (see
        # sends_temperature), and then it must be left out of the request too.
        # Anthropic system-block-list -> one OpenAI system message; user turns pass through
        # (the {"role","content"} shape is already OpenAI-compatible).
        oai_messages = []
        system_text = _flatten_system(system)
        if system_text:
            oai_messages.append({"role": "system", "content": system_text})
        for m in messages:
            oai_messages.append({"role": m["role"], "content": m["content"]})
        # stream=True: see the module docstring (the read timeout becomes a stall detector).
        kwargs = dict(model=model, max_tokens=max_tokens, messages=oai_messages, stream=True)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if self._extra_body:                       # only when set, so the None path is unchanged
            kwargs["extra_body"] = self._extra_body
        stream = self._openai.chat.completions.create(**kwargs)
        resp = _collect_stream(stream, model)
        if resp is None:                           # broke partway; already logged
            return _Response("")
        # Read the text robustly (content, else a reasoning field; log finish_reason if empty)
        # and wrap it back into the Anthropic block shape so the caller's
        # `"".join(b.text for b in resp.content if b.type == "text")` is unchanged.
        text = _extract_text(resp)
        finish_reason = resp.choices[0].finish_reason if resp.choices else None
        return _Response(text, stop_reason=_FINISH_TO_STOP_REASON.get(finish_reason))


class AnthropicCompatClient:
    """Presents the slice of the ``anthropic.Anthropic`` surface that ``BaseAgent`` uses
    (``.messages.create(...) -> .content[].text``), backed by an OpenAI-compatible client.
    Inject the inner client for tests; production builds a real ``openai.OpenAI``.
    ``extra_body`` (optional) is forwarded on every call -- used to disable GLM's reasoning."""

    def __init__(self, openai_client, extra_body=None):
        self.messages = _Messages(openai_client, extra_body)
        # Folded into BaseAgent's dev-cache key; build_llm_client stamps provider|setting.
        self.cache_tag = ""


class _StreamingAnthropicMessages:
    """``.messages.create(**kwargs)`` that streams the request and returns the finished
    ``Message`` -- the same object a non-streamed ``create`` returns, so ``call_claude`` reads
    it unchanged. A stream that breaks partway is handled like the OpenAI-compat path
    (``_collect_stream``): logged, and returned as an empty reply so the caller re-asks.
    ``request_options`` (e.g. ``output_config`` for the role's effort) are added to every
    request; a field the caller passes itself wins."""

    def __init__(self, client, request_options=None):
        self._client = client
        self._request_options = dict(request_options or {})

    def create(self, **kwargs):
        import anthropic   # lazy; the wrapped client already proves it is installed

        request = {**self._request_options, **kwargs}
        with self._client.messages.stream(**request) as stream:
            try:
                return stream.get_final_message()
            except (anthropic.APIError, httpx.HTTPError) as exc:
                _warn_stream_broke(kwargs.get("model"), exc)
                return _Response("")


class StreamingAnthropicClient:
    """A real ``anthropic.Anthropic`` whose ``.messages.create`` streams under the hood (see
    the module docstring). Everything else (``timeout``, ...) is the wrapped client's."""

    def __init__(self, client, request_options=None):
        self._client = client
        self.messages = _StreamingAnthropicMessages(client, request_options)
        # Folded into BaseAgent's dev-cache key; build_llm_client stamps provider|setting.
        self.cache_tag = ""

    def __getattr__(self, name):
        if name == "_client":            # not set yet (e.g. mid-copy): don't recurse
            raise AttributeError(name)
        return getattr(self._client, name)


# --------------------------------------------------------------------------- #
# Building clients + resolving per-role backends.
# --------------------------------------------------------------------------- #

def _parse_model_spec(raw):
    """('anthropic'|'openai', bare_model) from a WIKITIZER_<ROLE>_MODEL value. A prefix of
    ``openrouter:``/``openai:`` selects the OpenAI-compat path with the remaining slug; no
    prefix -> Anthropic with the value verbatim."""
    for prefix in _OPENAI_PREFIXES:
        if raw.startswith(prefix):
            return "openai", raw[len(prefix):].strip()
    return "anthropic", raw


# --------------------------------------------------------------------------- #
# Per-role thinking settings.
#
# Each role can set how hard its model thinks with WIKITIZER_<ROLE>_REASONING (NOISE,
# EXTRACT, PROSE, RECONCILE). On the OpenAI-compat path an unset per-role value falls back
# to the older global WIKITIZER_OPENAI_REASONING, so an existing .env behaves as before.
# One global switch can't serve a mixed lineup: a model whose reasoning is mandatory
# (Amazon Ergo) rejects the "off" payload with a 400, while a cheap classifier should stay
# off. "default" sends nothing, i.e. the model's own default, and also stops the global
# value from applying to that role.
# --------------------------------------------------------------------------- #

_OFF_WORDS = ("off", "false", "0", "no", "disable", "disabled", "none")
_DEFAULT_WORDS = ("default",)
# OpenRouter's unified effort levels (a model may support only some of them; see its
# reasoning.supported_efforts in /api/v1/models).
_OPENAI_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
# Claude's output_config.effort levels.
_ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _reasoning_setting(role, provider):
    """The raw thinking setting for one role: ``WIKITIZER_<ROLE>_REASONING`` when set; else,
    on the OpenAI-compat path only, the global ``WIKITIZER_OPENAI_REASONING``; else ``""``."""
    if role:
        raw = os.environ.get(f"WIKITIZER_{role}_REASONING", "").strip()
        if raw:
            return raw
    if provider == "openai":
        return os.environ.get("WIKITIZER_OPENAI_REASONING", "").strip()
    return ""


def _reasoning_extra_body(raw=None):
    """Build the OpenAI ``extra_body`` that controls a reasoning model's thinking, from a
    setting (``raw``; ``None`` reads the global ``WIKITIZER_OPENAI_REASONING``). Applies ONLY
    to the OpenAI-compat path; Anthropic roles use :func:`_anthropic_request_options`.

    Values:
      - unset/empty/default        -> None (no extra_body: the model's own default)
      - off/false/0/no/none/disable(d)
                                   -> disable thinking, sending BOTH the OpenRouter unified param
                                      AND the provider-native chat_template toggle (the one the
                                      Wafer provider named), for the best odds one is honored.
                                      A model whose reasoning is mandatory rejects this (400).
      - minimal/low/medium/high/xhigh/max
                                   -> set reasoning effort (use a level the model lists)
      - a value starting with '{'  -> parsed as raw JSON and used verbatim (escape hatch, e.g.
                                      just chat_template_kwargs if a provider 400s on `reasoning`)
    A malformed or unknown value logs a warning and returns None -- a config typo must never
    crash a run.
    """
    if raw is None:
        raw = os.environ.get("WIKITIZER_OPENAI_REASONING", "")
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning(
                "Reasoning setting looks like JSON but did not parse (%s); ignoring it.", exc,
            )
            return None
    low = raw.lower()
    if low in _DEFAULT_WORDS:
        return None
    if low in _OFF_WORDS:
        return {"reasoning": {"enabled": False},
                "chat_template_kwargs": {"enable_thinking": False}}
    if low in _OPENAI_EFFORTS:
        return {"reasoning": {"effort": low}}
    logger.warning(
        "Reasoning setting %r is not recognized (use off / default / low|medium|high|xhigh|max "
        "/ a JSON object); ignoring it.", raw,
    )
    return None


def _anthropic_request_options(raw):
    """Extra Messages-request fields for an Anthropic role, from its thinking setting: an
    effort level -> ``output_config={"effort": level}``. Effort is how Claude's thinking depth
    is set (on Opus 5.5, whose default is ``medium``, thinking can't be turned off at all), so
    ``off`` and raw JSON don't apply here; they are logged and ignored. Older models that
    don't take effort (Haiku 4.5) reject it with a 400, so leave their role unset."""
    low = (raw or "").strip().lower()
    if not low or low in _DEFAULT_WORDS:
        return {}
    if low in _ANTHROPIC_EFFORTS:
        return {"output_config": {"effort": low}}
    logger.warning(
        "Reasoning setting %r does not apply to a Claude model (use low|medium|high|xhigh|max "
        "or default); ignoring it.", raw,
    )
    return {}


def _request_timeout():
    """The per-request timeout for both SDK clients: a generous read (default 300s, or
    WIKITIZER_LLM_TIMEOUT) with a short connect, so a stalled request fails fast and retries
    instead of hanging on the SDK's 600s default. A bad env value falls back to the default."""
    try:
        read = float(os.environ.get("WIKITIZER_LLM_TIMEOUT", "") or DEFAULT_LLM_TIMEOUT_SECONDS)
    except ValueError:
        logger.warning("WIKITIZER_LLM_TIMEOUT is not a number; using the %ss default.",
                       DEFAULT_LLM_TIMEOUT_SECONDS)
        read = DEFAULT_LLM_TIMEOUT_SECONDS
    return httpx.Timeout(read, connect=10.0)


def _cache_tag(provider, setting):
    """The provider + thinking setting a client sends, for BaseAgent's dev-cache key: the
    setting changes the request body (extra_body / output_config) without changing the model
    name, so without this a --cache re-run with a different setting would replay old replies."""
    return f"{provider}|{(setting or '').strip().lower()}"


def build_llm_client(provider, role=None):
    """Build a real client for a provider, carrying ``role``'s thinking setting (see
    :func:`_reasoning_setting`; no role -> the global setting, as before). SDKs are imported
    lazily so this module (and the translation logic) import without either SDK installed,
    and an Anthropic-only user never needs ``openai`` present."""
    setting = _reasoning_setting(role, provider)
    if provider == "anthropic":
        import anthropic
        client = StreamingAnthropicClient(
            anthropic.Anthropic(max_retries=3, timeout=_request_timeout()),
            request_options=_anthropic_request_options(setting))
        client.cache_tag = _cache_tag(provider, setting)
        return client
    if provider == "openai":
        import openai
        base_url = os.environ.get("LLM_OPENAI_BASE_URL")
        api_key = os.environ.get("LLM_OPENAI_API_KEY")
        if not base_url:
            raise ValueError(
                "An agent is routed to an OpenAI-compatible model (openrouter:/openai: prefix) "
                "but LLM_OPENAI_BASE_URL is not set. Add it (and LLM_OPENAI_API_KEY) to .env."
            )
        client = AnthropicCompatClient(
            openai.OpenAI(base_url=base_url, api_key=api_key, max_retries=3,
                          timeout=_request_timeout()),
            extra_body=_reasoning_extra_body(setting),
        )
        client.cache_tag = _cache_tag(provider, setting)
        return client
    raise ValueError(f"Unknown LLM provider: {provider!r}")


class LLMBackendResolver:
    """Resolves ``(client, model)`` per agent role from env, caching one client per distinct
    (provider, thinking setting) so roles that ask for the same thing share a connection. An
    ``override_client`` (a test fake or an explicitly-injected client) short-circuits provider
    selection and is used for every role -- which is how injecting one fake into the
    Orchestrator still wires all agents (thinking settings are then not applied)."""

    def __init__(self, override_client=None):
        self._override = override_client
        self._cache = {}   # (provider, thinking setting) -> client

    def resolve(self, role):
        raw = os.environ.get(f"WIKITIZER_{role}_MODEL", DEFAULT_MODELS[role])
        provider, model = _parse_model_spec(raw)
        if self._override is not None:
            return self._override, model
        setting = _reasoning_setting(role, provider)
        key = (provider, setting.lower())
        client = self._cache.get(key)
        if client is None:
            client = build_llm_client(provider, role=role)
            self._cache[key] = client
        logger.info("%s -> %s via %s (thinking: %s)", role, model, provider,
                    setting or "model default")
        return client, model
