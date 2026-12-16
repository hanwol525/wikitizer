"""The Anthropic-shaped wrapper over an OpenAI-compatible endpoint (agents/llm_client.py).

Offline: a fake inner "OpenAI" client is injected, so no network and no `openai` package
behavior is exercised. We verify the translation both ways -- the Anthropic-format request
(system block-list + user turns, cache_control dropped) becomes OpenAI chat messages, and the
OpenAI response (`.choices[0].message.content`) is wrapped back into the Anthropic
`.content[].text` shape base.py reads.

Also here: `sends_temperature` (which models get a custom temperature), the RECONCILE
default pin, and BaseAgent driven end to end through the wrapper.
"""

import logging

import pytest

from agents.base import BaseAgent
from agents.llm_client import (
    AnthropicCompatClient,
    DEFAULT_MODELS,
    _flatten_system,
    sends_temperature,
)
from tests.fixtures.openai_stream import as_stream


# --- fake OpenAI inner client ---------------------------------------------- #
class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Completion:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self, content):
        self._content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return as_stream(_Completion(self._content))   # the adapter streams


class _Chat:
    def __init__(self, content):
        self.completions = _Completions(content)


class FakeOpenAI:
    def __init__(self, content="OUT"):
        self.chat = _Chat(content)


ANTHROPIC_SYSTEM = [{"type": "text", "text": "SYS PROMPT",
                    "cache_control": {"type": "ephemeral"}}]
USER = [{"role": "user", "content": "hello there"}]


def call(inner, **over):
    client = AnthropicCompatClient(inner)
    kwargs = dict(model="z-ai/glm-5.2", max_tokens=8192, temperature=0.2,
                  system=ANTHROPIC_SYSTEM, messages=USER)
    kwargs.update(over)
    return client.messages.create(**kwargs)


# --- response shape (what call_claude reads) -------------------------------- #
def test_response_is_wrapped_into_anthropic_text_block():
    resp = call(FakeOpenAI("the answer"))
    assert resp.content[0].type == "text"
    assert resp.content[0].text == "the answer"
    # base.py's exact join must yield the same string
    assert "".join(b.text for b in resp.content if b.type == "text") == "the answer"


def test_none_content_becomes_empty_string():
    resp = call(FakeOpenAI(None))
    assert resp.content[0].text == ""


# --- request translation ---------------------------------------------------- #
def test_request_flattens_system_and_preserves_user_turn():
    inner = FakeOpenAI()
    call(inner)
    sent = inner.chat.completions.calls[0]
    assert sent["model"] == "z-ai/glm-5.2"
    assert sent["max_tokens"] == 8192
    assert sent["temperature"] == 0.2
    # system block-list -> one OpenAI system message; user turn preserved after it
    assert sent["messages"] == [
        {"role": "system", "content": "SYS PROMPT"},
        {"role": "user", "content": "hello there"},
    ]


def test_cache_control_is_dropped():
    inner = FakeOpenAI()
    call(inner)
    sent = inner.chat.completions.calls[0]
    # no Anthropic-only field leaks into the OpenAI payload
    assert "cache_control" not in repr(sent["messages"])


def test_empty_system_omits_the_system_message():
    inner = FakeOpenAI()
    call(inner, system=[])
    sent = inner.chat.completions.calls[0]
    assert sent["messages"] == [{"role": "user", "content": "hello there"}]


# --- _flatten_system helper ------------------------------------------------- #
def test_flatten_system_variants():
    assert _flatten_system([{"type": "text", "text": "A"},
                            {"type": "text", "text": "B"}]) == "AB"
    assert _flatten_system("plain string") == "plain string"
    assert _flatten_system(None) == ""
    assert _flatten_system([{"type": "image", "text": "ignored"}]) == ""   # non-text block skipped


# --- sends_temperature: which models get a custom temperature --------------- #
# Hardcoded, not derived from TEMPERATURE_OK_MODELS: accidentally dropping a model from the
# allowlist must turn this red, not quietly shrink the parametrize list.
@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-haiku-4-5-20251001"])
def test_allowlisted_claude_models_send_temperature(model):
    assert sends_temperature(model) is True


@pytest.mark.parametrize("model", [
    "claude-opus-5-5",           # the RECONCILE default: any temperature is a 400
    "claude-opus-4-8",           # 4.7 onward only take the default too
    "claude-some-future-model",  # allowlist, not blocklist: unknown Claude -> no temperature
])
def test_other_claude_models_do_not_send_temperature(model):
    assert sends_temperature(model) is False


@pytest.mark.parametrize("model", ["deepseek/deepseek-v4.1-flash-1017", "z-ai/glm-5.2"])
def test_non_claude_slugs_always_send_temperature(model):
    assert sends_temperature(model) is True


def test_reconcile_default_is_opus_5_5():
    # The literal on purpose: test_model_resolution.py compares against the constant,
    # so it would follow a silent default change instead of catching it.
    assert DEFAULT_MODELS["RECONCILE"] == "claude-opus-5-5"


# --- BaseAgent end to end through the wrapper ------------------------------- #
def test_base_agent_over_compat_client_still_sends_temperature(caplog):
    # A non-Claude slug must still get temperature through the wrapper; and the wrapper's response has no stop_reason, which must neither crash
    # call_claude nor trigger its early-stop warning.
    inner = FakeOpenAI("the answer")
    agent = BaseAgent(client=AnthropicCompatClient(inner), model="z-ai/glm-5.2", temperature=0.2)
    with caplog.at_level(logging.WARNING, logger="agents.base"):
        assert agent.call_claude("SYS PROMPT", "hello there") == "the answer"
    assert inner.chat.completions.calls[0]["temperature"] == 0.2
    assert [r for r in caplog.records if r.name == "agents.base"] == []


def test_base_agent_over_compat_client_omits_temperature_for_claude_models():
    # BaseAgent leaves temperature out for a claude-* model sends_temperature rejects
    # (e.g. openai:claude-opus-5-5 on a gateway that takes bare Claude names). The
    # wrapper must accept that and send no temperature key, not raise TypeError.
    inner = FakeOpenAI("the answer")
    agent = BaseAgent(client=AnthropicCompatClient(inner), model="claude-opus-5-5")
    assert agent.call_claude("SYS PROMPT", "hello there") == "the answer"
    assert "temperature" not in inner.chat.completions.calls[0]


def test_compat_create_without_temperature_omits_it():
    inner = FakeOpenAI()
    client = AnthropicCompatClient(inner)
    client.messages.create(model="z-ai/glm-5.2", max_tokens=10,
                           system=ANTHROPIC_SYSTEM, messages=USER)
    assert "temperature" not in inner.chat.completions.calls[0]
