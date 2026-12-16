"""Repo-root conftest.

Two jobs, both about keeping the developer's real ``.env`` out of the test run
except for the credentials the live tests need:

1. At collection time, copy ONLY the gating credentials (``_GATING_KEYS``:
   ``ANTHROPIC_API_KEY`` for the pipeline-agent live tests, and
   ``LLM_OPENAI_API_KEY`` + ``LLM_OPENAI_BASE_URL`` for the FC / rubric / GBF
   live tests and the GBF bake-off) out of ``.env``, so those tests can see them
   *before* their module-level ``skipif`` is evaluated. conftest is imported
   before any test module, so the keys are already in ``os.environ`` when the
   skip conditions run. Without this, a key sitting only in ``.env`` would
   produce a confusing false skip even though it's right there. A no-op when
   there's no ``.env``. Every live test is ``@pytest.mark.integration``, so a
   plain ``pytest`` still deselects them and spends nothing.

2. For every test, stub out ``dotenv.load_dotenv`` (the ``_no_dotenv`` autouse
   fixture below). The eval CLIs (``evals/{fc,rubric,gbf,all}/__main__.py``)
   call ``load_dotenv()`` inside ``main()``, so a test that drives one of them
   would otherwise copy the WHOLE ``.env`` into ``os.environ`` for the rest of
   the session, undoing job 1's allowlist.
"""

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values

# Only load the credentials needed for integration-test gating, to avoid `.env`
# side-effects on unit tests (e.g. WIKITIZER_LLM_CACHE). A value already in the
# shell wins over the file.
_GATING_KEYS = (
    "ANTHROPIC_API_KEY",      # tests/test_*_integration.py for the pipeline agents
    "LLM_OPENAI_API_KEY",     # FC / rubric / GBF integration tests + the GBF bake-off
    "LLM_OPENAI_BASE_URL",
)
_env_path = Path(__file__).with_name(".env")
if _env_path.exists():
    _file_values = dotenv_values(_env_path)
    for _key in _GATING_KEYS:
        if not os.getenv(_key) and _file_values.get(_key):
            os.environ[_key] = _file_values[_key]


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """Keep every test hermetic from the developer's real ``.env``.

    ``load_dotenv`` writes ``os.environ`` directly, so neither ``monkeypatch``
    teardown nor test order can undo it: once one eval-CLI test ran ``main()``,
    ``WIKITIZER_LLM_CACHE`` switched the agents' dev disk cache on for every
    later test (writing fixture replies into the real ``.llm_cache/`` and
    replaying them on the next run), and ``WIKITIZER_<ROLE>_MODEL`` re-routed
    agents away from the fake clients. Each eval CLI imports ``load_dotenv``
    inside ``main()``, so patching the attribute on the ``dotenv`` module
    reaches it. ``main.py`` binds ``load_dotenv`` at import, so
    ``tests/test_main.py`` keeps stubbing ``main.load_dotenv`` itself.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
