"""Both real clients stream under the hood (agents/llm_client.py), so a long reply -- e.g.
a thinking model's reasoning plus its JSON -- can't trip the read timeout, which now only
measures silence between chunks. That is what lets the reply ceiling be
DEFAULT_REPLY_MAX_TOKENS.

Offline. The fakes elsewhere sit at ``messages.create``; these tests go one layer down and
drive the REAL ``openai`` / ``anthropic`` SDK clients against canned server-sent-event
bodies through ``httpx.MockTransport`` -- so the chunk shapes and the exception a mid-stream
provider error raises are the SDKs' own, not a guess baked into a fake.

Pinned here:
  * the request asks for a stream; chunks are joined back into one reply;
  * a reply cut off at max_tokens is reported as stop_reason="max_tokens" on both paths;
  * a stream that breaks partway (provider error event, or a stalled read) yields "" --
    never the partial JSON -- and the caller's JSON retry asks again;
  * an error raised when the request is first sent still propagates (the SDK's own
    retries cover that, as before);
  * the default reply ceiling for NOISE / EXTRACT / PROSE.
"""

import json
import logging

import anthropic
import httpx
import openai
import pytest

from agents.base import BaseAgent
from agents.llm_client import (
    DEFAULT_REPLY_MAX_TOKENS,
    AnthropicCompatClient,
    StreamingAnthropicClient,
    build_llm_client,
)
from agents.locations_extractor import LocationsExtractor
from agents.noise_filter import NoiseFilterAgent
from agents.prose_agent import ProseAgent
from tests.fixtures.openai_stream import chunk


SYSTEM = [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
USER = [{"role": "user", "content": "hi"}]


def _sse_response(body):
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          content=body.encode("utf-8"))


class _Server:
    """A MockTransport handler that replays one canned SSE body per request, in order,
    and records each request's JSON body."""

    def __init__(self, *bodies):
        self._bodies = list(bodies)
        self.requests = []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        body = self._bodies.pop(0)
        if isinstance(body, Exception):
            raise body
        return _sse_response(body)


# --------------------------------------------------------------------------- #
# OpenAI-compatible path (OpenRouter), real openai SDK.
# --------------------------------------------------------------------------- #

def _oai_chunk(delta=None, finish_reason=None, **top):
    choices = [] if delta is None else [{"index": 0, "delta": delta,
                                         "finish_reason": finish_reason}]
    data = {"id": "gen-1", "object": "chat.completion.chunk", "created": 0,
            "model": "deepseek/deepseek-v4.1-flash-1017", "choices": choices, **top}
    return "data: " + json.dumps(data) + "\n\n"


def _oai_body(*events):
    return "".join(events) + "data: [DONE]\n\n"


def _compat_client(server):
    inner = openai.OpenAI(base_url="https://example.invalid/api/v1", api_key="test-key",
                          max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(server)))
    return AnthropicCompatClient(inner)


def _compat_call(client, max_tokens=DEFAULT_REPLY_MAX_TOKENS):
    return client.messages.create(model="deepseek/deepseek-v4.1-flash-1017",
                                  max_tokens=max_tokens, temperature=0.2,
                                  system=SYSTEM, messages=USER)


def _text(resp):
    return "".join(b.text for b in resp.content if b.type == "text")


GOOD_STREAM = _oai_body(
    _oai_chunk({"role": "assistant", "content": "", "reasoning": "Let me think. "}),
    _oai_chunk({"content": "", "reasoning": "Two lore lines."}),
    ": OPENROUTER PROCESSING\n\n",                       # keep-alive comment
    _oai_chunk({"content": '[{"id": 0, '}),
    _oai_chunk({"content": '"label": "lore"}]'}, finish_reason="stop"),
    _oai_chunk(None, usage={"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}),
)


def test_compat_request_streams_and_joins_the_chunks():
    server = _Server(GOOD_STREAM)
    resp = _compat_call(_compat_client(server))
    assert _text(resp) == '[{"id": 0, "label": "lore"}]'   # content wins over reasoning
    assert resp.stop_reason is None                          # finished normally
    sent = server.requests[0]
    assert sent["stream"] is True
    assert sent["max_tokens"] == DEFAULT_REPLY_MAX_TOKENS


def test_compat_reasoning_only_stream_falls_back_to_the_reasoning_text():
    body = _oai_body(_oai_chunk({"content": None, "reasoning": "the answer"}, "stop"))
    assert _text(_compat_call(_compat_client(_Server(body)))) == "the answer"


def test_compat_cut_off_reply_reports_max_tokens():
    body = _oai_body(_oai_chunk({"content": '[{"id": 0, "lab'}, finish_reason="length"))
    resp = _compat_call(_compat_client(_Server(body)))
    assert _text(resp) == '[{"id": 0, "lab'
    assert resp.stop_reason == "max_tokens"


def test_compat_mid_stream_provider_error_drops_the_partial_reply(caplog):
    # OpenRouter reports a provider failure after the 200 as an SSE chunk with "error".
    body = _oai_body(
        _oai_chunk({"content": '[{"id": 0, "label": "lo'}),
        _oai_chunk({"content": ""}, finish_reason="error",
                   error={"code": 502, "message": "Provider disconnected"}),
    )
    with caplog.at_level(logging.WARNING, logger="agents.llm_client"):
        resp = _compat_call(_compat_client(_Server(body)))
    assert _text(resp) == ""                 # never the partial JSON
    assert any("stream broke partway" in r.getMessage() and "Provider disconnected"
               in r.getMessage() for r in caplog.records)


def test_compat_error_before_the_stream_starts_still_raises():
    def refuse(request):
        return httpx.Response(400, json={"error": {"message": "bad request"}})
    inner = openai.OpenAI(base_url="https://example.invalid/api/v1", api_key="test-key",
                          max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(openai.BadRequestError):
        _compat_call(AnthropicCompatClient(inner))


def test_compat_stream_without_any_choice_is_empty(caplog):
    body = _oai_body(_oai_chunk(None, usage={"prompt_tokens": 1, "completion_tokens": 0,
                                             "total_tokens": 1}))
    with caplog.at_level(logging.WARNING, logger="agents.llm_client"):
        assert _text(_compat_call(_compat_client(_Server(body)))) == ""
    assert any("no choices" in r.getMessage() for r in caplog.records)


class _BreakingStream:
    """A chunk iterable that raises partway, recording whether it was closed."""

    def __init__(self, exc):
        self._exc = exc
        self.closed = False

    def __iter__(self):
        yield chunk(content='[{"id": 0,')
        raise self._exc

    def close(self):
        self.closed = True


class _OneStream:
    def __init__(self, stream):
        self.chat = self
        self.completions = self
        self._stream = stream

    def create(self, **kwargs):
        return self._stream


def test_compat_stalled_read_drops_the_reply_and_closes_the_stream(caplog):
    stream = _BreakingStream(httpx.ReadTimeout("no bytes for 300s"))
    with caplog.at_level(logging.WARNING, logger="agents.llm_client"):
        resp = _compat_call(AnthropicCompatClient(_OneStream(stream)))
    assert _text(resp) == ""
    assert stream.closed
    assert any("ReadTimeout" in r.getMessage() for r in caplog.records)


def test_compat_bug_in_the_stream_is_not_swallowed():
    # Only provider/transport failures are turned into an empty reply; anything else is a
    # bug and must surface.
    with pytest.raises(ZeroDivisionError):
        _compat_call(AnthropicCompatClient(_OneStream(_BreakingStream(ZeroDivisionError()))))


def test_broken_stream_then_good_one_recovers_through_the_json_retry():
    broken = _oai_body(
        _oai_chunk({"content": '{"ok": tr'}),
        _oai_chunk({"content": ""}, finish_reason="error",
                   error={"code": 502, "message": "Provider disconnected"}),
    )
    good = _oai_body(_oai_chunk({"content": '{"ok": true}'}, finish_reason="stop"))
    server = _Server(broken, good)
    agent = BaseAgent(client=_compat_client(server), model="deepseek/deepseek-v4.1-flash-1017")
    assert agent.call_claude_json("sys", "usr") == {"ok": True}
    assert len(server.requests) == 2


# --------------------------------------------------------------------------- #
# Anthropic path, real anthropic SDK.
# --------------------------------------------------------------------------- #

def _ant_event(name, data):
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _ant_body(texts, stop_reason="end_turn", error=None):
    events = [
        _ant_event("message_start", {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant",
            "model": "claude-sonnet-5-5", "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        _ant_event("content_block_start", {"type": "content_block_start", "index": 0,
                                           "content_block": {"type": "text", "text": ""}}),
        _ant_event("ping", {"type": "ping"}),
    ]
    for text in texts:
        events.append(_ant_event("content_block_delta", {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": text}}))
    if error is not None:
        events.append(_ant_event("error", {"type": "error", "error": error}))
        return "".join(events)
    events += [
        _ant_event("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _ant_event("message_delta", {"type": "message_delta",
                                     "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                     "usage": {"output_tokens": 7}}),
        _ant_event("message_stop", {"type": "message_stop"}),
    ]
    return "".join(events)


def _streaming_anthropic(server):
    inner = anthropic.Anthropic(api_key="test-key", max_retries=0,
                                http_client=httpx.Client(transport=httpx.MockTransport(server)))
    return StreamingAnthropicClient(inner)


def _ant_call(client, max_tokens=DEFAULT_REPLY_MAX_TOKENS):
    return client.messages.create(model="claude-sonnet-5-5", max_tokens=max_tokens,
                                  system=SYSTEM, messages=USER)


def test_anthropic_request_streams_and_returns_the_final_message():
    server = _Server(_ant_body(['{"ok": ', "true}"]))
    resp = _ant_call(_streaming_anthropic(server))
    assert _text(resp) == '{"ok": true}'
    assert resp.stop_reason == "end_turn"
    sent = server.requests[0]
    assert sent["stream"] is True
    assert sent["max_tokens"] == DEFAULT_REPLY_MAX_TOKENS
    assert sent["system"] == SYSTEM                    # cache_control block passes through


def test_anthropic_cut_off_reply_keeps_its_max_tokens_stop_reason():
    resp = _ant_call(_streaming_anthropic(_Server(_ant_body(['{"ok": '], "max_tokens"))))
    assert resp.stop_reason == "max_tokens"


def test_anthropic_mid_stream_error_drops_the_partial_reply(caplog):
    body = _ant_body(['{"ok": '], error={"type": "overloaded_error", "message": "Overloaded"})
    with caplog.at_level(logging.WARNING, logger="agents.llm_client"):
        resp = _ant_call(_streaming_anthropic(_Server(body)))
    assert _text(resp) == ""
    assert any("stream broke partway" in r.getMessage() for r in caplog.records)


def test_anthropic_error_before_the_stream_starts_still_raises():
    def refuse(request):
        return httpx.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": "bad"}})
    inner = anthropic.Anthropic(api_key="test-key", max_retries=0,
                                http_client=httpx.Client(transport=httpx.MockTransport(refuse)))
    with pytest.raises(anthropic.BadRequestError):
        _ant_call(StreamingAnthropicClient(inner))


def test_anthropic_large_ceiling_needs_no_streaming_opt_in():
    # The SDK refuses a NON-streaming create whose max_tokens implies >10 minutes (about
    # 21k tokens) on a default-timeout client. Streaming has no such check, so the ceiling
    # can go well past it.
    server = _Server(_ant_body(["{}"]))
    inner = anthropic.Anthropic(api_key="test-key", max_retries=0,
                                http_client=httpx.Client(transport=httpx.MockTransport(server)))
    resp = StreamingAnthropicClient(inner).messages.create(
        model="claude-sonnet-5-5", max_tokens=64000, system=SYSTEM, messages=USER)
    assert _text(resp) == "{}"


def test_built_anthropic_client_streams_and_delegates(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")   # lazy; no network at construction
    client = build_llm_client("anthropic")
    assert isinstance(client, StreamingAnthropicClient)
    assert isinstance(client._client, anthropic.Anthropic)
    assert client.timeout is client._client.timeout       # everything else is delegated


# --------------------------------------------------------------------------- #
# The reply ceiling the thinking-capable roles get by default.
# --------------------------------------------------------------------------- #

class _NoCalls:
    messages = None


def test_default_reply_ceiling_value():
    assert DEFAULT_REPLY_MAX_TOKENS == 32768


@pytest.mark.parametrize("agent_cls", [NoiseFilterAgent, LocationsExtractor, ProseAgent])
def test_thinking_capable_roles_default_to_the_shared_ceiling(agent_cls):
    assert agent_cls(client=_NoCalls()).max_tokens == DEFAULT_REPLY_MAX_TOKENS


@pytest.mark.parametrize("agent_cls", [NoiseFilterAgent, LocationsExtractor, ProseAgent])
def test_an_explicit_ceiling_still_wins(agent_cls):
    assert agent_cls(client=_NoCalls(), max_tokens=2048).max_tokens == 2048
