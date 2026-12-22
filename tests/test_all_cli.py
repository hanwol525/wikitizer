"""Tests for evals/all/__main__.py -- the cross-eval CLI. Fully offline: run_all is monkeypatched to
canned outcomes, so no eval code / network / key is touched."""

import pytest

from evals.all import EVAL_NAMES
from evals.all import __main__ as cli
from evals.all.runner import EvalOutcome

main = cli.main
parse_args = cli.parse_args


# --- parse_args ------------------------------------------------------------- #

def test_defaults():
    ns = parse_args(["output/wiki.md"])
    assert ns.wof_path == "output/wiki.md"
    assert ns.out_dir == "output" and ns.votes is None and ns.no_model is False
    assert ns.max_workers is None and ns.selected == EVAL_NAMES


def test_flags_parse():
    ns = parse_args(["w.md", "--out-dir", "/tmp/o", "--votes", "1", "--no-model",
                     "--max-workers", "2", "--rubric", "r.yaml", "--gold", "g.md", "--ranks", "k.yaml"])
    assert ns.out_dir == "/tmp/o" and ns.votes == 1 and ns.no_model is True
    assert ns.max_workers == 2 and ns.rubric == "r.yaml" and ns.gold == "g.md" and ns.ranks == "k.yaml"


def test_only_subset_canonicalized():
    assert parse_args(["w.md", "--only", "gbf,fc"]).selected == ("fc", "gbf")   # canonical order
    assert parse_args(["w.md", "--only", " FC , FC "]).selected == ("fc",)      # trim/lower/dedup


def test_only_unknown_is_argparse_error():
    with pytest.raises(SystemExit) as exc:
        parse_args(["w.md", "--only", "bogus"])
    assert exc.value.code == 2                              # argparse usage error


def test_only_empty_is_argparse_error():
    with pytest.raises(SystemExit) as exc:
        parse_args(["w.md", "--only", " , "])
    assert exc.value.code == 2


# --- main ------------------------------------------------------------------- #

def _patch_run_all(monkeypatch, outcomes, spy=None):
    def fake_run_all(wof_path, **kwargs):
        if spy is not None:
            spy.update(kwargs); spy["wof_path"] = wof_path
        return outcomes
    monkeypatch.setattr(cli, "run_all", fake_run_all)


def test_main_all_ok_returns_0(monkeypatch, capsys):
    outcomes = {
        "fc": EvalOutcome("fc", result=object(), out_path="output/fc-wiki.json"),
        "rubric": EvalOutcome("rubric", result=object(), out_path="output/rubric-wiki.json"),
        "gbf": EvalOutcome("gbf", result=object(), out_path="output/gbf-wiki.json"),
    }
    # summarize_outcome reads .summary; give each a benign one so the table renders.
    from types import SimpleNamespace
    outcomes["fc"].result = SimpleNamespace(summary=SimpleNamespace(score_display="1/1", complete=True))
    outcomes["rubric"].result = SimpleNamespace(summary=SimpleNamespace(
        presence=SimpleNamespace(score_display="1/1"), sourcing=SimpleNamespace(score_display="1/1"),
        complete=True))
    outcomes["gbf"].result = SimpleNamespace(summary=SimpleNamespace(
        faithfulness=SimpleNamespace(score_display="1/1"), ordering=SimpleNamespace(score_display="1/1"),
        complete=True))
    _patch_run_all(monkeypatch, outcomes)
    rc = main(["output/wiki.md"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "eval suite: output/wiki.md" in out and "output/gbf-wiki.json" in out


def test_main_returns_1_when_an_eval_errored(monkeypatch):
    outcomes = {
        "fc": EvalOutcome("fc", error="FileNotFoundError: gold"),   # summarize handles error w/o .summary
        "rubric": EvalOutcome("rubric", error="ValueError: empty"),
        "gbf": EvalOutcome("gbf", error="FileNotFoundError: ranks"),
    }
    _patch_run_all(monkeypatch, outcomes)
    assert main(["output/wiki.md"]) == 1


def test_main_passes_flags_through_to_run_all(monkeypatch):
    spy = {}
    _patch_run_all(monkeypatch, {}, spy=spy)
    main(["w.md", "--no-model", "--only", "fc", "--out-dir", "/tmp/o", "--max-workers", "4"])
    assert spy["wof_path"] == "w.md" and spy["use_model"] is False
    assert spy["selected"] == ("fc",) and spy["out_dir"] == "/tmp/o" and spy["gbf_max_workers"] == 4


def test_main_prints_each_overview_under_its_row(monkeypatch, capsys):
    from types import SimpleNamespace
    summary = SimpleNamespace(score_display="1/2", complete=True)
    long = "1 fail; 1 of 2 applicable criteria pass. " + "The one failure is a missing marker. " * 4
    outcomes = {
        "fc": EvalOutcome("fc", result=SimpleNamespace(summary=summary, overview=long.strip())),
        "rubric": EvalOutcome("rubric", error="FileNotFoundError: output/rubric.yaml"),
    }
    _patch_run_all(monkeypatch, outcomes)
    main(["output/wiki.md", "--only", "fc,rubric"])
    lines = capsys.readouterr().out.splitlines()
    row = next(i for i, line in enumerate(lines) if line.startswith("  fc "))
    assert lines[row + 1].startswith(" " * 10 + "1 fail; 1 of 2 applicable criteria pass.")
    assert all(len(line) <= 100 for line in lines[row + 1:row + 3])        # wrapped
    assert lines[-1].startswith("  rubric  ERROR:")                          # an errored eval: no overview
