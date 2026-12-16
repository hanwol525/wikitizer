"""Per-role thinking settings (agents/llm_client.py) and the wiring that rides with them.

Offline. One global switch (WIKITIZER_OPENAI_REASONING) can't serve a mixed lineup: a model
whose reasoning is mandatory (Amazon Ergo) rejects the "off" payload with a 400, a cheap
classifier should stay off, and a Claude role sets its depth with output_config.effort.
So each role reads WIKITIZER_<ROLE>_REASONING first.

Pinned here:
  * precedence: the role's own value, then (OpenAI-compat only) the global one;
    "default" sends nothing AND keeps the global value from applying;
  * the OpenAI payloads (off / effort levels / JSON) and the Claude effort field;
  * a Claude role's effort really reaches the request body (real SDK, MockTransport);
  * the resolver shares a client only between roles that ask for the same thing;
  * the reconciler's larger default ceiling, and the prose batches running concurrently
    and in order;
  * the extractor A/B harness's per-run thinking flags.
"""

import json
import logging
import threading

import anthropic
import httpx
import pytest

from agents.llm_client import (
    AnthropicCompatClient,
    LLMBackendResolver,
    StreamingAnthropicClient,
    _anthropic_request_options,
    _reasoning_extra_body,
    _reasoning_setting,
    build_llm_client,
)
from agents.prose_agent import ProseAgent
from agents.reconciler import RECONCILE_MAX_TOKENS, Reconciler
from models.lore import Detail, Location

OFF_PAYLOAD = {"reasoning": {"enabled": False},
               "chat_template_kwargs": {"enable_thinking": False}}
ROLES = ("NOISE", "EXTRACT", "PROSE", "RECONCILE")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for role in ROLES:
        monkeypatch.delenv(f"WIKITIZER_{role}_REASONING", raising=False)
        monkeypatch.delenv(f"WIKITIZER_{role}_MODEL", raising=False)
    monkeypatch.delenv("WIKITIZER_OPENAI_REASONING", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")         # lazy; no network at build
    monkeypatch.setenv("LLM_OPENAI_BASE_URL", "https://example.invalid/api/v1")
    monkeypatch.setenv("LLM_OPENAI_API_KEY", "test-key")


# --- precedence ------------------------------------------------------------- #

def test_role_value_wins_over_the_global_one(monkeypatch):
    monkeypatch.setenv("WIKITIZER_OPENAI_REASONING", "off")
    monkeypatch.setenv("WIKITIZER_PROSE_REASONING", "high")
    assert _reasoning_setting("PROSE", "openai") == "high"
    assert _reasoning_setting("NOISE", "openai") == "off"        # unset role -> global


def test_global_value_never_reaches_a_claude_role(monkeypatch):
    monkeypatch.setenv("WIKITIZER_OPENAI_REASONING", "off")
    assert _reasoning_setting("RECONCILE", "anthropic") == ""


def test_blank_role_value_falls_back(monkeypatch):
    monkeypatch.setenv("WIKITIZER_OPENAI_REASONING", "low")
    monkeypatch.setenv("WIKITIZER_EXTRACT_REASONING", "   ")
    assert _reasoning_setting("EXTRACT", "openai") == "low"


def test_default_shields_a_mandatory_reasoning_model_from_the_global_off(monkeypatch):
    # The live failure this guards: Ergo 400s on the off payload ("Reasoning is mandatory").
    monkeypatch.setenv("WIKITIZER_OPENAI_REASONING", "off")
    monkeypatch.setenv("WIKITIZER_EXTRACT_REASONING", "default")
    client = build_llm_client("openai", role="EXTRACT")
    assert isinstance(client, AnthropicCompatClient)
    assert client.messages._extra_body is None
    assert build_llm_client("openai", role="NOISE").messages._extra_body == OFF_PAYLOAD


def test_no_role_keeps_the_old_global_behavior(monkeypatch):
    monkeypatch.setenv("WIKITIZER_OPENAI_REASONING", "off")
    assert build_llm_client("openai").messages._extra_body == OFF_PAYLOAD


# --- OpenAI-compat payloads -------------------------------------------------- #

@pytest.mark.parametrize("val", ["default", "DEFAULT", "", "  "])
def test_default_or_blank_sends_nothing(val):
    assert _reasoning_extra_body(val) is None


@pytest.mark.parametrize("val", ["none", "None"])
def test_none_disables_thinking(val):
    assert _reasoning_extra_body(val) == OFF_PAYLOAD


@pytest.mark.parametrize("val", ["minimal", "xhigh", "max", "MAX"])
def test_every_openrouter_effort_level(val):
    assert _reasoning_extra_body(val) == {"reasoning": {"effort": val.lower()}}


def test_unknown_setting_is_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="agents.llm_client"):
        assert _reasoning_extra_body("turbo") is None
    assert any("not recognized" in r.getMessage() for r in caplog.records)


# --- Claude effort ----------------------------------------------------------- #

@pytest.mark.parametrize("val", ["low", "medium", "high", "xhigh", "max", "High"])
def test_claude_effort_levels(val):
    assert _anthropic_request_options(val) == {"output_config": {"effort": val.lower()}}


@pytest.mark.parametrize("val", ["", "default", None])
def test_claude_default_sends_nothing(val):
    assert _anthropic_request_options(val) == {}


@pytest.mark.parametrize("val", ["off", "minimal", '{"x": 1}'])
def test_claude_inapplicable_setting_is_ignored_with_a_warning(val, caplog):
    with caplog.at_level(logging.WARNING, logger="agents.llm_client"):
        assert _anthropic_request_options(val) == {}
    assert any("does not apply to a Claude model" in r.getMessage() for r in caplog.records)


def _sse(*events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


_DONE_STREAM = _sse(
    ("message_start", {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0,
                             "content_block": {"type": "text", "text": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                             "delta": {"type": "text_delta", "text": "{}"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("message_delta", {"type": "message_delta",
                       "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                       "usage": {"output_tokens": 2}}),
    ("message_stop", {"type": "message_stop"}),
)


def _recording_anthropic(sent):
    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=_DONE_STREAM.encode("utf-8"))
    return anthropic.Anthropic(api_key="test-key", max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_claude_effort_reaches_the_request_body():
    sent = []
    client = StreamingAnthropicClient(_recording_anthropic(sent),
                                      request_options={"output_config": {"effort": "high"}})
    client.messages.create(model="claude-opus-5-5", max_tokens=RECONCILE_MAX_TOKENS,
                           system=[{"type": "text", "text": "S"}],
                           messages=[{"role": "user", "content": "u"}])
    assert sent[0]["output_config"] == {"effort": "high"}
    assert sent[0]["max_tokens"] == RECONCILE_MAX_TOKENS
    assert "temperature" not in sent[0]


def test_a_field_the_caller_passes_wins_over_the_role_option():
    sent = []
    client = StreamingAnthropicClient(_recording_anthropic(sent),
                                      request_options={"output_config": {"effort": "high"}})
    client.messages.create(model="claude-opus-5-5", max_tokens=100,
                           output_config={"effort": "low"},
                           messages=[{"role": "user", "content": "u"}])
    assert sent[0]["output_config"] == {"effort": "low"}


def test_built_claude_client_carries_the_role_effort(monkeypatch):
    monkeypatch.setenv("WIKITIZER_RECONCILE_REASONING", "high")
    client = build_llm_client("anthropic", role="RECONCILE")
    assert client.messages._request_options == {"output_config": {"effort": "high"}}
    assert build_llm_client("anthropic", role="NOISE").messages._request_options == {}


# --- resolver ---------------------------------------------------------------- #

def test_roles_share_a_client_only_when_they_ask_for_the_same_thing(monkeypatch):
    monkeypatch.setenv("WIKITIZER_NOISE_MODEL", "openrouter:deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("WIKITIZER_EXTRACT_MODEL", "openrouter:amazon/ergo-1.0-20261201")
    monkeypatch.setenv("WIKITIZER_PROSE_MODEL", "openrouter:moonshotai/kimi-k3.1-pro-20261023")
    monkeypatch.setenv("WIKITIZER_OPENAI_REASONING", "off")
    monkeypatch.setenv("WIKITIZER_EXTRACT_REASONING", "default")
    monkeypatch.setenv("WIKITIZER_PROSE_REASONING", "high")
    monkeypatch.setenv("WIKITIZER_RECONCILE_REASONING", "high")
    r = LLMBackendResolver()
    noise, _ = r.resolve("NOISE")
    extract, extract_model = r.resolve("EXTRACT")
    prose, _ = r.resolve("PROSE")
    reconcile, reconcile_model = r.resolve("RECONCILE")
    assert extract_model == "amazon/ergo-1.0-20261201"
    assert reconcile_model == "claude-opus-5-5"
    assert noise.messages._extra_body == OFF_PAYLOAD
    assert extract.messages._extra_body is None
    assert prose.messages._extra_body == {"reasoning": {"effort": "high"}}
    assert reconcile.messages._request_options == {"output_config": {"effort": "high"}}
    assert len({id(c) for c in (noise, extract, prose, reconcile)}) == 4
    assert r.resolve("PROSE")[0] is prose                       # cached per setting


def test_resolver_logs_each_roles_thinking(monkeypatch, caplog):
    monkeypatch.setenv("WIKITIZER_RECONCILE_REASONING", "high")
    with caplog.at_level(logging.INFO, logger="agents.llm_client"):
        LLMBackendResolver().resolve("RECONCILE")
        LLMBackendResolver().resolve("EXTRACT")
    lines = [r.getMessage() for r in caplog.records]
    assert any("RECONCILE" in m and "thinking: high" in m for m in lines)
    assert any("EXTRACT" in m and "thinking: model default" in m for m in lines)


def test_an_injected_client_ignores_thinking_settings(monkeypatch):
    monkeypatch.setenv("WIKITIZER_RECONCILE_REASONING", "high")
    fake = object()
    assert LLMBackendResolver(override_client=fake).resolve("RECONCILE")[0] is fake


# --- reconciler ceiling ------------------------------------------------------- #

def test_reconciler_default_ceiling_leaves_room_for_higher_effort():
    assert RECONCILE_MAX_TOKENS == 64000
    assert Reconciler(client=object()).max_tokens == RECONCILE_MAX_TOKENS


# --- prose batches run concurrently, results stay in order ------------------- #

class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Reply:
    def __init__(self, text):
        self.content = [_Block(text)]


class _BarrierClient:
    """Each call waits until `parties` calls are in flight at once, so the test can only
    pass if the batches really run concurrently. Replies "<name>!" for every item."""

    def __init__(self, parties):
        self._barrier = threading.Barrier(parties, timeout=5)
        self.messages = self

    def create(self, **kwargs):
        self._barrier.wait()
        items = json.loads(kwargs["messages"][0]["content"])["items"]
        return _Reply(json.dumps([{"id": it["id"], "body": it["name"] + "!"} for it in items]))


def _loc(name):
    return Location(name=name, details=[Detail(text=f"{name} fact.", source_files=["a.txt"])])


def test_prose_batches_run_concurrently_and_keep_input_order():
    entities = [_loc(n) for n in ("Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot")]
    agent = ProseAgent(client=_BarrierClient(parties=3), batch_size=2, max_workers=3)
    out = agent.polish_entities(entities)
    assert [e.name for e in out] == [e.name for e in entities]
    assert [e.prose for e in out] == [e.name + "!" for e in entities]


def test_prose_defaults_to_sequential_and_rejects_zero_workers():
    assert ProseAgent(client=object()).max_workers == 1
    with pytest.raises(ValueError):
        ProseAgent(client=object(), max_workers=0)


def test_orchestrator_gives_prose_the_worker_cap():
    from orchestrator import Orchestrator, PipelineConfig
    config = PipelineConfig(speaker_map={}, crosslink_words={}, max_workers=4)
    *_, prose_agent = Orchestrator(client=object())._build_agents(config)
    assert prose_agent.max_workers == 4


# --- extractor A/B harness: per-run thinking ----------------------------------- #

def test_ab_harness_per_run_reasoning_flags():
    from evals.extract_ab import _extract_reasoning_for, parse_args
    args = parse_args(["--logs", "logs", "--candidate", "openrouter:amazon/ergo-1.0-20261201",
                       "--candidate-reasoning", "default"])
    assert args.candidate_reasoning == "default"
    assert args.baseline_reasoning is None
    assert _extract_reasoning_for(args.candidate, args.candidate_reasoning) == "default"
    # Unset flag: the harness's original rule.
    assert _extract_reasoning_for("openrouter:deepseek/deepseek-v4.1-flash-1017", None) == "off"
    assert _extract_reasoning_for("claude-sonnet-5-5", None) is None
