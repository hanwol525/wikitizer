"""Fake OpenAI chat-completion STREAMS for the OpenAI-compat adapter tests.

agents/llm_client.py now sends ``stream=True`` and reads chunks, so a fake
``chat.completions.create`` has to hand back an iterable of chunks rather than one completion.

``as_stream(completion)`` replays a fake non-streamed completion as a one-chunk stream: its
``choices[0].message`` becomes the chunk's ``delta`` (the adapter reads the same fields off a
delta that it used to read off a message, ``model_extra`` included) with the same
``finish_reason``. ``chunk(...)`` builds a single chunk for tests that split a reply across
several.
"""

from types import SimpleNamespace


def chunk(content=None, reasoning_content=None, reasoning=None, finish_reason=None):
    """One stream chunk whose delta carries the given fields."""
    delta = SimpleNamespace(content=content, reasoning_content=reasoning_content,
                            reasoning=reasoning, model_extra=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


def as_stream(completion):
    """A fake completion (``.choices[0].message`` + ``finish_reason``) as a chunk list."""
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return [SimpleNamespace(choices=[])]
    choice = choices[0]
    return [SimpleNamespace(choices=[SimpleNamespace(
        delta=choice.message, finish_reason=getattr(choice, "finish_reason", None))])]
