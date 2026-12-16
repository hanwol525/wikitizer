"""Tests for agents/base.py (Phase 3.1: the shared BaseAgent class).

Every test injects a fake Anthropic client, so the suite makes ZERO real API
calls and needs no API key. The fake mimics the real response shape -- an object
with a ``.content`` list of blocks, each block carrying ``.type`` and (for text
blocks) ``.text`` -- and records the kwargs of every ``messages.create`` call so
we can assert both the request we sent and how many times we sent it.

Coverage:
  * strip_code_fences: no fence, ```json fence, bare ``` fence, surrounding
    whitespace -- plus the don't-mangle edge cases (unclosed fence, inline
    backticks).
  * call_claude: returns the text; concatenates multiple text blocks; ignores
    non-text blocks; sends the right request params.
  * call_claude_json: parses a dict and a list; strips a fence then parses;
    retries-then-succeeds (proving the retry fired via call count); and raises
    after exactly max_json_retries attempts with the last raw text attached.
  * the dev-only on-disk cache: a repeat call is served from disk, not the API.
  * temperature only where the model accepts one: omitted for Opus 5.5 (the rest of
    the request unchanged), sent for a non-Claude slug, and the skip logged once per
    model name.
  * the early-stop warning: max_tokens / refusal each warn once and still return the
    text; end_turn and a response with no stop_reason at all stay quiet; a reply cut
    off by thinking still goes through call_claude_json's normal retry.
"""

import json
import logging

import pytest

import agents.base as base_module
from agents.base import BaseAgent, ClaudeJSONError, strip_code_fences
from agents.llm_client import _Response


# --- fake client ------------------------------------------------------------
# Shaped exactly like the bits of the real SDK response BaseAgent touches.

class FakeTextBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class FakeNonTextBlock:
    """A non-text block (e.g. thinking/tool_use). Deliberately has NO .text, so
    if BaseAgent ever forgot to filter on type=="text" it would crash here."""

    def __init__(self, block_type="thinking"):
        self.type = block_type


class FakeResponse:
    """``stop_reason`` mirrors the real SDK Message's optional field. The default
    ``None`` (what every older test gets) never triggers the early-stop warning."""

    def __init__(self, blocks, stop_reason=None):
        self.content = blocks
        self.stop_reason = stop_reason


class FakeMessages:
    """``messages`` namespace exposing ``create``.

    ``responses`` is a list of specs consumed one per call; once a single spec
    remains it is returned for every further call (so a one-element list models
    "always returns the same thing"). A spec is either a ``str`` (-> one text
    block), an explicit list of block objects, or a ready-made response object
    (e.g. a ``FakeResponse`` carrying a ``stop_reason``), returned as-is.
    """

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []  # recorded kwargs, one entry per create() call

    def create(self, **kwargs):
        self.calls.append(kwargs)
        spec = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if not isinstance(spec, (str, list)):
            return spec  # a ready-made response object
        blocks = [FakeTextBlock(spec)] if isinstance(spec, str) else spec
        return FakeResponse(blocks)


class FakeClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)

    @property
    def call_count(self):
        return len(self.messages.calls)


def make_agent(responses, **kwargs):
    return BaseAgent(client=FakeClient(responses), **kwargs)


@pytest.fixture(autouse=True)
def fresh_temperature_skip_log(monkeypatch):
    # The once-per-model "temperature skipped" log is module-level state. Give every test
    # its own empty set so test order can't decide whether a line was already logged.
    monkeypatch.setattr(base_module, "_temperature_skip_logged", set())


# --- strip_code_fences ------------------------------------------------------

def test_strip_fences_plain_json_unchanged():
    text = '{"name": "Lake Mundi"}'
    assert strip_code_fences(text) == text


def test_strip_fences_json_language_hint():
    assert strip_code_fences('```json\n{"name": "Lake Mundi"}\n```') == '{"name": "Lake Mundi"}'


def test_strip_fences_bare_fence():
    assert strip_code_fences('```\n{"name": "Lake Mundi"}\n```') == '{"name": "Lake Mundi"}'


def test_strip_fences_with_surrounding_whitespace():
    fenced = '  \n```json\n{"name": "Lake Mundi"}\n```\n  '
    assert strip_code_fences(fenced) == '{"name": "Lake Mundi"}'


def test_strip_fences_unclosed_fence_left_unchanged():
    # No trailing fence line -> not a clean wrapper; don't mangle it.
    text = '```json\n{"name": "Lake Mundi"}'
    assert strip_code_fences(text) == text


def test_strip_fences_inline_backticks_left_unchanged():
    # Backticks mid-string (not a leading fence) are ordinary content.
    text = 'the spell is `fireball`'
    assert strip_code_fences(text) == text


# --- call_claude ------------------------------------------------------------

def test_call_claude_returns_text():
    agent = make_agent(["the royal family is human"])
    assert agent.call_claude("sys", "usr") == "the royal family is human"


def test_call_claude_concatenates_multiple_text_blocks():
    agent = make_agent([[FakeTextBlock("Lake "), FakeTextBlock("Mundi")]])
    assert agent.call_claude("sys", "usr") == "Lake Mundi"


def test_call_claude_ignores_non_text_blocks():
    blocks = [FakeTextBlock("Lake "), FakeNonTextBlock(), FakeTextBlock("Mundi")]
    agent = make_agent([blocks])
    assert agent.call_claude("sys", "usr") == "Lake Mundi"


def test_call_claude_sends_expected_request_params():
    client = FakeClient(["ok"])
    agent = BaseAgent(client=client, model="claude-sonnet-4-6", temperature=0.2, max_tokens=4096)
    agent.call_claude("you are a lore extractor", "extract from: Lake Mundi is huge")

    assert client.call_count == 1
    sent = client.messages.calls[0]
    assert sent["model"] == "claude-sonnet-4-6"
    assert sent["temperature"] == 0.2
    assert sent["max_tokens"] == 4096
    # system is now a content-block list carrying an ephemeral cache_control marker
    # (prompt caching); the prompt text is unchanged.
    assert sent["system"] == [
        {"type": "text", "text": "you are a lore extractor",
         "cache_control": {"type": "ephemeral"}}
    ]
    assert sent["messages"] == [
        {"role": "user", "content": "extract from: Lake Mundi is huge"}
    ]


# --- call_claude: temperature only where the model accepts one ---------------

def test_call_claude_omits_temperature_for_opus_5_5():
    # Opus 5.5 returns a 400 for ANY temperature, so the request must not carry one,
    # and nothing else may change: same model, max_tokens, cached system block, message.
    client = FakeClient(["ok"])
    agent = BaseAgent(client=client, model="claude-opus-5-5", temperature=0.2, max_tokens=16384)
    agent.call_claude("you are a reconciler", "merge these")

    sent = client.messages.calls[0]
    assert set(sent) == {"model", "max_tokens", "system", "messages"}  # no temperature, no thinking
    assert sent["model"] == "claude-opus-5-5"
    assert sent["max_tokens"] == 16384
    assert sent["system"] == [
        {"type": "text", "text": "you are a reconciler",
         "cache_control": {"type": "ephemeral"}}
    ]
    assert sent["messages"] == [{"role": "user", "content": "merge these"}]


def _temperature_skip_lines(caplog):
    return [r for r in caplog.records
            if "does not accept a custom temperature" in r.getMessage()]


@pytest.mark.parametrize("slug", ["z-ai/glm-5.2", "deepseek/deepseek-v4.1-flash-1017"])
def test_call_claude_sends_temperature_for_non_claude_slug(caplog, slug):
    # OpenRouter-style slugs always get the agent's temperature, and must not log a
    # misleading "temperature skipped" line while it is in fact being sent.
    client = FakeClient(["ok"])
    agent = BaseAgent(client=client, model=slug, temperature=0.2)
    with caplog.at_level(logging.INFO, logger="agents.base"):
        agent.call_claude("sys", "usr")
    assert client.messages.calls[0]["temperature"] == 0.2
    assert _temperature_skip_lines(caplog) == []


def test_temperature_skip_is_logged_once_per_model(caplog):
    # 0.0 (the noise filter's value, not BaseAgent's 0.2 default) so the line provably
    # reports the agent's own temperature.
    first = make_agent(["ok"], model="claude-opus-5-5", temperature=0.0)
    second = make_agent(["ok"], model="claude-opus-5-5", temperature=0.0)
    with caplog.at_level(logging.INFO, logger="agents.base"):
        first.call_claude("sys", "usr")
        first.call_claude("sys", "usr")   # same agent again -> no second line
        second.call_claude("sys", "usr")  # another agent, same model -> still none
    lines = _temperature_skip_lines(caplog)
    assert len(lines) == 1
    assert lines[0].levelno == logging.INFO
    assert "claude-opus-5-5" in lines[0].getMessage()
    assert "0.0" in lines[0].getMessage()  # names the temperature that was NOT applied


def test_temperature_skip_log_is_per_model_not_global(caplog):
    # Once per model NAME: a second skipping model gets its own line, and a model that
    # accepts temperature never logs one.
    with caplog.at_level(logging.INFO, logger="agents.base"):
        make_agent(["ok"], model="claude-opus-5-5").call_claude("sys", "usr")
        make_agent(["ok"], model="claude-opus-4-8").call_claude("sys", "usr")
        make_agent(["ok"], model="claude-sonnet-4-6").call_claude("sys", "usr")
    logged = [r.getMessage() for r in _temperature_skip_lines(caplog)]
    assert len(logged) == 2
    assert any("claude-opus-5-5" in m for m in logged)
    assert any("claude-opus-4-8" in m for m in logged)
    assert not any("claude-sonnet-4-6" in m for m in logged)


# --- call_claude: early-stop warning (max_tokens / refusal) ------------------

class NamedAgent(BaseAgent):
    """A subclass, so the warning provably names type(self), not a hardcoded BaseAgent."""


def _base_warnings(caplog):
    return [r for r in caplog.records
            if r.name == "agents.base" and r.levelno == logging.WARNING]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_early_stop_logs_one_warning_and_still_returns_text(caplog, stop_reason):
    cut_off = FakeResponse([FakeTextBlock('{"merges": [')], stop_reason=stop_reason)
    client = FakeClient([cut_off])
    agent = NamedAgent(client=client, model="claude-opus-5-5")
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        text = agent.call_claude("sys", "usr")
    assert text == '{"merges": ['  # warn only: the text comes back unchanged...
    assert client.call_count == 1  # ...and call_claude does not retry on its own
    warnings = _base_warnings(caplog)
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert stop_reason in msg
    assert "claude-opus-5-5" in msg
    assert "NamedAgent" in msg


def test_end_turn_logs_no_warning(caplog):
    done = FakeResponse([FakeTextBlock("done")], stop_reason="end_turn")
    agent = BaseAgent(client=FakeClient([done]))
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        assert agent.call_claude("sys", "usr") == "done"
    assert _base_warnings(caplog) == []


def test_response_without_stop_reason_logs_no_warning(caplog):
    # A response (e.g. a test fake) with no stop_reason attribute at all: reading it must
    # neither crash nor warn.
    class _Bare:
        content = [FakeTextBlock("done")]
    agent = BaseAgent(client=FakeClient([_Bare()]))
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        assert agent.call_claude("sys", "usr") == "done"
    assert _base_warnings(caplog) == []


def test_compat_response_finished_normally_logs_no_warning(caplog):
    resp = _Response("done")                      # the OpenAI-compat wrapper's response
    assert resp.stop_reason is None
    agent = BaseAgent(client=FakeClient([resp]))
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        assert agent.call_claude("sys", "usr") == "done"
    assert _base_warnings(caplog) == []


def test_compat_response_cut_off_at_max_tokens_warns(caplog):
    # finish_reason="length" on the OpenAI-compat path becomes stop_reason="max_tokens", so
    # a reply cut off at the ceiling is flagged there too (json_repair could otherwise turn
    # it into a valid but shorter result without a trace).
    resp = _Response('[{"name": "Riv', stop_reason="max_tokens")
    agent = BaseAgent(client=FakeClient([resp]))
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        agent.call_claude("sys", "usr")
    assert any("stop_reason=max_tokens" in r.getMessage() for r in _base_warnings(caplog))


def test_reply_cut_off_by_thinking_warns_and_json_retry_still_recovers(caplog):
    # Opus 5.5 shape: thinking blocks come first and count against max_tokens. If the
    # thinking eats the whole budget there is no text block at all -> "" -> the normal
    # call_claude_json re-ask (unchanged), now with the cause visible in the log.
    thinking_only = FakeResponse([FakeNonTextBlock("thinking")], stop_reason="max_tokens")
    complete = FakeResponse([FakeNonTextBlock("thinking"), FakeTextBlock('{"merges": []}')],
                            stop_reason="end_turn")
    client = FakeClient([thinking_only, complete])
    agent = BaseAgent(client=client, model="claude-opus-5-5", cache=False)  # a disk hit would skip the calls
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        assert agent.call_claude_json("sys", "usr") == {"merges": []}
    assert client.call_count == 2
    warnings = [r.getMessage() for r in _base_warnings(caplog)]
    assert any("stop_reason=max_tokens" in m for m in warnings)
    # Exactly one parse-failure re-ask: call_claude returned the empty text and
    # call_claude_json retried, rather than call_claude retrying by itself.
    assert sum("invalid JSON" in m for m in warnings) == 1


# --- call_claude_json -------------------------------------------------------

def test_call_claude_json_parses_dict():
    agent = make_agent(['{"name": "Lake Mundi", "details": ["central lake"]}'])
    assert agent.call_claude_json("sys", "usr") == {
        "name": "Lake Mundi",
        "details": ["central lake"],
    }


def test_call_claude_json_parses_list():
    # The extractors return JSON lists, so a top-level array must parse too.
    agent = make_agent(['[{"name": "Lake Mundi"}, {"name": "Gol"}]'])
    assert agent.call_claude_json("sys", "usr") == [
        {"name": "Lake Mundi"},
        {"name": "Gol"},
    ]


def test_call_claude_json_strips_fence_then_parses():
    agent = make_agent(['```json\n{"name": "Lake Mundi"}\n```'])
    assert agent.call_claude_json("sys", "usr") == {"name": "Lake Mundi"}


def test_call_claude_json_retries_then_succeeds():
    # Junk first, valid JSON second: the result is correct AND the client was
    # called exactly twice, which is only possible if the retry fired.
    client = FakeClient(["not json at all", '{"ok": true}'])
    agent = BaseAgent(client=client)
    assert agent.call_claude_json("sys", "usr") == {"ok": True}
    assert client.call_count == 2


def test_call_claude_json_raises_after_exhausting_retries():
    client = FakeClient(["still not json"])  # one spec -> returned every call
    agent = BaseAgent(client=client, max_json_retries=3)
    with pytest.raises(ClaudeJSONError) as excinfo:
        agent.call_claude_json("sys", "usr")
    # Tried exactly max_json_retries times...
    assert client.call_count == 3
    # ...and the raised error carries the last raw response for debugging.
    assert excinfo.value.raw == "still not json"
    assert "still not json" in str(excinfo.value)


def test_call_claude_json_respects_custom_retry_count():
    client = FakeClient(["nope"])
    agent = BaseAgent(client=client, max_json_retries=2)
    with pytest.raises(ClaudeJSONError):
        agent.call_claude_json("sys", "usr")
    assert client.call_count == 2


def test_parse_retry_logs_a_warning_per_attempt(caplog):
    # Brief items 3 & 4: each parse-retry must emit a warning *via logging* (not
    # print). One WARNING record per failed attempt -> max_json_retries total
    # when every attempt fails. Guards against the warning being dropped or
    # silently downgraded to print().
    client = FakeClient(["still not json"])
    agent = BaseAgent(client=client, max_json_retries=3)
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        with pytest.raises(ClaudeJSONError):
            agent.call_claude_json("sys", "usr")
    warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "invalid JSON" in r.getMessage()
    ]
    assert len(warnings) == 3


# --- dev-only response cache (lives in call_claude_json) --------------------

def test_cache_serves_repeat_call_from_disk(tmp_path):
    # With one spec, the fake would keep "answering"; the cache should mean the
    # second identical call never reaches the client at all.
    client = FakeClient(['{"cached": true}'])
    agent = BaseAgent(client=client, cache=True, cache_dir=str(tmp_path / ".llm_cache"))

    first = agent.call_claude_json("sys", "usr")
    second = agent.call_claude_json("sys", "usr")

    assert first == second == {"cached": True}
    assert client.call_count == 1  # second call was served from disk


def test_cache_distinguishes_different_prompts(tmp_path):
    client = FakeClient(['{"a": 1}', '{"b": 2}'])
    agent = BaseAgent(client=client, cache=True, cache_dir=str(tmp_path / ".llm_cache"))

    assert agent.call_claude_json("sys", "first") == {"a": 1}
    assert agent.call_claude_json("sys", "second") == {"b": 2}  # different key -> new call
    assert client.call_count == 2


def test_cache_key_includes_client_cache_tag(tmp_path):
    # Same model/prompt but a different provider|thinking setting (stamped on the client
    # by build_llm_client) changes the request body, so it must not share a cache entry.
    a, b = FakeClient(['{"a": 1}']), FakeClient(['{"b": 2}'])
    a.cache_tag, b.cache_tag = "openai|off", "openai|high"
    cache_dir = str(tmp_path / ".llm_cache")
    agent_a = BaseAgent(client=a, cache=True, cache_dir=cache_dir)
    agent_b = BaseAgent(client=b, cache=True, cache_dir=cache_dir)
    assert agent_a._cache_key("sys", "usr") != agent_b._cache_key("sys", "usr")
    assert agent_a.call_claude_json("sys", "usr") == {"a": 1}
    assert agent_b.call_claude_json("sys", "usr") == {"b": 2}   # not replayed from a's entry
    assert b.call_count == 1


def test_cache_key_unchanged_for_client_without_cache_tag(tmp_path):
    # A client with no cache_tag (test fakes) behaves like an empty tag.
    plain, tagged = FakeClient(['{}']), FakeClient(['{}'])
    tagged.cache_tag = ""
    assert (BaseAgent(client=plain)._cache_key("s", "u")
            == BaseAgent(client=tagged)._cache_key("s", "u"))


def test_cache_off_by_default(tmp_path):
    # Default agent (no cache flag) hits the client every time.
    client = FakeClient(['{"x": 1}'])
    agent = BaseAgent(client=client)
    agent.call_claude_json("sys", "usr")
    agent.call_claude_json("sys", "usr")
    assert client.call_count == 2


def test_cache_does_not_poison_the_json_retry(tmp_path):
    # Regression guard for the cache+retry interaction: a malformed first
    # response must NOT be cached, or the retry would just replay it from disk
    # and never re-ask. With the cache ON, junk-then-valid must still succeed by
    # genuinely calling Claude twice.
    client = FakeClient(["not json", '{"ok": true}'])
    agent = BaseAgent(client=client, cache=True, cache_dir=str(tmp_path / ".llm_cache"))

    assert agent.call_claude_json("sys", "usr") == {"ok": True}
    assert client.call_count == 2  # retry actually re-asked, wasn't served the junk
