"""Tests never read the developer's real ``.env`` (guards the ``_no_dotenv`` fixture in the
repo-root ``conftest.py``). Fully offline.

The regression: each eval CLI's ``main()`` calls ``load_dotenv()``, which copies the whole ``.env``
into ``os.environ`` for the rest of the session. With a typical dev ``.env`` that switched on
``WIKITIZER_LLM_CACHE`` and the ``WIKITIZER_<ROLE>_MODEL`` routing for every later test, so ~75
pipeline tests failed only when an eval-CLI test happened to run before them (and the fake
replies they wrote into ``.llm_cache/`` made the next run worse).
"""

import os

import pytest

from evals.all import __main__ as all_cli
from evals.fc import __main__ as fc_cli
from evals.gbf import __main__ as gbf_cli
from evals.rubric import __main__ as rubric_cli

_SENTINEL = "WIKITIZER_TEST_DOTENV_SENTINEL"

_WOF = """\
## Locations

### <a id="alpha"></a>Alpha

Alpha.[^1]

## Footnotes

[^1]: `q` — Matt, log.txt
"""


def test_load_dotenv_is_a_no_op_inside_tests(tmp_path):
    # Fails whether or not a real .env exists, so a deleted fixture can't pass on a fresh clone.
    import dotenv

    env = tmp_path / ".env"
    env.write_text(f"{_SENTINEL}=1\n", encoding="utf-8")
    try:
        dotenv.load_dotenv(env)
        assert _SENTINEL not in os.environ
    finally:
        os.environ.pop(_SENTINEL, None)


def _argv(name, tmp_path):
    wof = tmp_path / "wiki.md"
    wof.write_text(_WOF, encoding="utf-8")
    missing = str(tmp_path / "missing")
    # Each set of args exits early and offline, AFTER main() has reached its load_dotenv() call.
    return {
        "fc": [str(wof), "--no-model"],
        "rubric": [str(wof), "--no-model", "--rubric", missing],
        "gbf": ["--no-model", "--gold", missing, "--ranks", missing, str(wof)],
        "all": [str(wof), "--no-model", "--out-dir", str(tmp_path), "--rubric", missing,
                "--gold", missing, "--ranks", missing],
    }[name]


@pytest.mark.parametrize("name, cli", [
    ("fc", fc_cli), ("rubric", rubric_cli), ("gbf", gbf_cli), ("all", all_cli),
])
def test_eval_cli_main_leaves_os_environ_untouched(name, cli, tmp_path, capsys):
    before = dict(os.environ)
    cli.main(_argv(name, tmp_path))
    capsys.readouterr()
    assert dict(os.environ) == before
