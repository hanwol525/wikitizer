"""The thin OpenAI-compatible model-client adapter the eval adjudicators call.

It deliberately REUSES the pipeline's existing OpenAI-compatible ``.env`` path
(``LLM_OPENAI_BASE_URL`` + ``LLM_OPENAI_API_KEY``, the OpenRouter gateway) and the already-
pinned ``openai`` SDK -- it does NOT stand up a new endpoint or auth scheme. A dedicated
adapter (rather than reusing ``agents.llm_client.AnthropicCompatClient``) is unavoidable
only because the judge needs two things that surface can't pass per call: a
``response_format`` (forced JSON) and Qwen3's thinking-off ``extra_body``.

The client is INJECTABLE -- the adjudicator takes any object with a ``complete(system,
user) -> str`` method, so the offline tests pass a fake client and never touch the
network or need a key (the same dependency-injection shape ``BaseAgent`` uses).

Default judge: Qwen3.8-flash, thinking OFF, non-greedy (Qwen3 discourages greedy decoding),
``response_format={"type": "json_object"}``. FIX #6: not every OpenRouter provider honors
``response_format`` -- if it's REJECTED (HTTP 400) we retry once without it (the tolerant
parser upstream then handles a plain reply); if it's merely IGNORED the tolerant parser
already covers it.

``build_model_client(env, prefix="FC")`` reads ``WIKITIZER_<prefix>_MODEL`` /
``WIKITIZER_<prefix>_TEMPERATURE`` plus the shared ``LLM_OPENAI_*`` gateway, so each eval
gets its own overridable judge config (FC uses the default ``"FC"`` prefix; the rubric
passes ``"RUBRIC"``). ``default_model`` lets an eval pin its own judge when
``WIKITIZER_<prefix>_MODEL`` is unset -- e.g. a dated slug for a drift-safe longitudinal eval;
all three evals currently default to the shared Qwen (GBF included).
"""

import logging
import os
import re
from typing import Optional

from evals.common import DEFAULT_MODEL, DEFAULT_PROVIDER, DEFAULT_TEMPERATURE

logger = logging.getLogger("evals.common.model_client")

# The shared OpenAI-compat gateway env vars (reused from the pipeline's .env path).
ENV_OPENAI_BASE_URL = "LLM_OPENAI_BASE_URL"
ENV_OPENAI_API_KEY = "LLM_OPENAI_API_KEY"

# The extra_body that turns a reasoning model's thinking OFF -- sent BOTH the OpenRouter
# unified param and the provider-native chat_template toggle, for the best odds one is
# honored (mirrors agents.llm_client._reasoning_extra_body("off")).
_THINKING_OFF = {"reasoning": {"enabled": False},
                 "chat_template_kwargs": {"enable_thinking": False}}

# The pipeline's routing prefixes (agents.llm_client._OPENAI_PREFIXES). The eval judge is ALWAYS
# on the OpenAI-compat path, so a prefix carries no routing info here -- but .env values are
# naturally written in the pipeline's style, and the gateway rejects the prefixed string as an
# invalid model ID, so it is stripped before use.
_ROUTING_PREFIXES = ("openrouter:", "openai:")


def strip_routing_prefix(model: str) -> str:
    """Drop a leading ``openrouter:``/``openai:`` so a pipeline-style model value works here."""
    for p in _ROUTING_PREFIXES:
        if model.startswith(p):
            return model[len(p):]
    return model


# A leading "<think>...</think>" block Qwen3 can still emit even with thinking nominally off.
_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def strip_think(text: str) -> str:
    """Defensively drop a leading ``<think>...</think>`` block before JSON parsing."""
    return _THINK_BLOCK.sub("", text or "")


class OpenAICompatModelClient:
    """An OpenAI-compatible chat client specialized for the eval judge. ``complete`` sends one
    system+user turn and returns the assistant text (think-block stripped)."""

    def __init__(self, model: str, temperature: float, thinking: bool = False,
                 provider: str = DEFAULT_PROVIDER, base_url: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: float = 60.0):
        import openai  # lazy: an Anthropic-only user (or an offline test) never imports it
        self._openai = openai
        self.model = model
        self.temperature = temperature
        self.thinking = thinking
        self.provider = provider
        self.base_url = base_url
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key,
                                     max_retries=3, timeout=timeout)

    def _create(self, messages, use_response_format: bool):
        kwargs = dict(model=self.model, temperature=self.temperature, messages=messages)
        if not self.thinking:
            kwargs["extra_body"] = _THINKING_OFF
        if use_response_format:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(**kwargs)

    def complete(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        try:
            resp = self._create(messages, use_response_format=True)
        except self._openai.BadRequestError as exc:
            # FIX #6: the provider rejected response_format -> retry once without it. A 400 can
            # also mean something else (e.g. an invalid model ID), so log the actual reason.
            logger.warning("[REVIEW] provider returned 400 (%s); retrying without response_format",
                           exc)
            resp = self._create(messages, use_response_format=False)
        choices = getattr(resp, "choices", None) or []
        if not choices:
            logger.warning("[REVIEW] model response had no choices; returning empty string")
            return ""
        content = getattr(choices[0].message, "content", None) or ""
        return strip_think(content)


def build_model_client(env=None, prefix: str = "FC",
                       default_model: Optional[str] = None) -> Optional[OpenAICompatModelClient]:
    """Build the eval judge client from the environment, or return None when the OpenAI-compat
    credentials aren't set (which drives the runner's SKIPPED path -- same spirit as the
    integration tests' ``skipif`` on a missing key). The model/temperature are read from
    ``WIKITIZER_<prefix>_MODEL`` / ``WIKITIZER_<prefix>_TEMPERATURE`` so the judge is swappable
    per eval via .env (``prefix="FC"`` by default; the rubric passes ``prefix="RUBRIC"``). An eval
    can pass its own ``default_model`` -- used when ``WIKITIZER_<prefix>_MODEL`` is unset/blank -- to
    pin a judge (e.g. a dated slug for a drift-safe longitudinal eval); unset, it falls back to the
    shared ``DEFAULT_MODEL`` (all three evals currently default to that shared Qwen)."""
    env = os.environ if env is None else env
    base_url = env.get(ENV_OPENAI_BASE_URL)
    api_key = env.get(ENV_OPENAI_API_KEY)
    if not base_url or not api_key:
        return None
    env_model = f"WIKITIZER_{prefix}_MODEL"
    env_temperature = f"WIKITIZER_{prefix}_TEMPERATURE"
    model = strip_routing_prefix(env.get(env_model) or default_model or DEFAULT_MODEL)
    raw_temp = env.get(env_temperature)
    try:
        temperature = float(raw_temp) if raw_temp else DEFAULT_TEMPERATURE
    except ValueError:
        logger.warning("%s=%r is not a number; using %.2f", env_temperature, raw_temp,
                       DEFAULT_TEMPERATURE)
        temperature = DEFAULT_TEMPERATURE
    return OpenAICompatModelClient(model=model, temperature=temperature, thinking=False,
                                   base_url=base_url, api_key=api_key)
