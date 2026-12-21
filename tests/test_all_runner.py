"""Tests for evals/all/runner.py -- the concurrent cross-eval fan-out. Fully offline: fake jobs +
writers are injected, so no eval code, no network, no key is touched."""

from types import SimpleNamespace

from evals.all.runner import (
    EvalConfig, EvalOutcome, run_all, summarize_outcome, _resolve_votes,
    _job_fc, _job_rubric, _job_gbf, _JOBS,
)
from evals.gbf import DEFAULT_GBF_MODEL


# --- fakes ------------------------------------------------------------------ #

def _fake_result(name):
    """A stand-in Result whose .summary carries just the fields summarize_outcome reads per eval."""
    if name == "fc":
        return SimpleNamespace(summary=SimpleNamespace(score_display="22/24", complete=True))
    if name == "rubric":
        return SimpleNamespace(summary=SimpleNamespace(
            presence=SimpleNamespace(score_display="40/71"),
            sourcing=SimpleNamespace(score_display="30/71"), complete=False))
    return SimpleNamespace(summary=SimpleNamespace(
        faithfulness=SimpleNamespace(score_display="7.5/10"),
        ordering=SimpleNamespace(score_display="1/1"), complete=True))


def _ok_jobs():
    return {n: (lambda c, n=n: _fake_result(n)) for n in ("fc", "rubric", "gbf")}


# --- fan-out ---------------------------------------------------------------- #

def test_all_three_run_and_key_by_name():
    out = run_all("output/wiki.md", jobs=_ok_jobs(), write=False)
    assert set(out) == {"fc", "rubric", "gbf"}
    assert all(o.error is None and o.result is not None for o in out.values())
    assert out["gbf"].result.summary.ordering.score_display == "1/1"


def test_one_eval_failure_degrades_only_that_eval():
    def boom(_cfg):
        raise FileNotFoundError("output/rubric.yaml missing")
    jobs = _ok_jobs(); jobs["rubric"] = boom
    out = run_all("output/wiki.md", jobs=jobs, write=False)
    assert out["rubric"].result is None
    assert "FileNotFoundError" in out["rubric"].error and "rubric.yaml" in out["rubric"].error
    assert out["fc"].result is not None and out["gbf"].result is not None   # others still ran


def test_selection_runs_only_requested():
    out = run_all("output/wiki.md", jobs=_ok_jobs(), write=False, selected=("fc", "gbf"))
    assert set(out) == {"fc", "gbf"}                       # rubric skipped entirely


def test_selection_normalizes_to_canonical_order_and_dedups():
    out = run_all("output/wiki.md", jobs=_ok_jobs(), write=False, selected=("gbf", "fc", "gbf"))
    assert list(out) == ["fc", "gbf"]                      # canonical order, deduped


def test_empty_selection_returns_empty():
    assert run_all("output/wiki.md", jobs=_ok_jobs(), write=False, selected=()) == {}


def test_write_calls_writer_with_expected_path(tmp_path):
    calls = []
    writers = {n: (lambda res, path, n=n: calls.append((n, path))) for n in ("fc", "rubric", "gbf")}
    out = run_all("some/dir/wiki.md", out_dir=str(tmp_path), jobs=_ok_jobs(), writers=writers, write=True)
    got = dict(calls)
    assert got["fc"] == str(tmp_path / "fc-wiki.json")     # <name>-<stem>.json under out_dir
    assert got["rubric"] == str(tmp_path / "rubric-wiki.json")
    assert got["gbf"] == str(tmp_path / "gbf-wiki.json")
    assert all(o.out_path == got[o.name] for o in out.values())


def test_write_false_sets_no_out_path():
    out = run_all("output/wiki.md", jobs=_ok_jobs(), write=False)
    assert all(o.out_path is None for o in out.values())


# --- votes resolution ------------------------------------------------------- #

def test_resolve_votes_override_wins(monkeypatch):
    monkeypatch.setenv("WIKITIZER_GBF_VOTES", "9")
    assert _resolve_votes(3, "WIKITIZER_GBF_VOTES", 5) == 3          # explicit override beats env


def test_resolve_votes_env_then_default(monkeypatch):
    monkeypatch.delenv("WIKITIZER_GBF_VOTES", raising=False)
    assert _resolve_votes(None, "WIKITIZER_GBF_VOTES", 5) == 5       # unset -> default
    monkeypatch.setenv("WIKITIZER_GBF_VOTES", "7")
    assert _resolve_votes(None, "WIKITIZER_GBF_VOTES", 5) == 7       # env used
    monkeypatch.setenv("WIKITIZER_GBF_VOTES", "nope")
    assert _resolve_votes(None, "WIKITIZER_GBF_VOTES", 5) == 5       # bad env -> default


# --- summary ---------------------------------------------------------------- #

def test_summarize_per_eval_shape():
    assert summarize_outcome(EvalOutcome("fc", result=_fake_result("fc"))) == "score 22/24  complete=True"
    assert summarize_outcome(EvalOutcome("rubric", result=_fake_result("rubric"))) == \
        "presence 40/71 sourcing 30/71  complete=False"
    assert summarize_outcome(EvalOutcome("gbf", result=_fake_result("gbf"))) == \
        "faithfulness 7.5/10 ordering 1/1  complete=True"


def test_summarize_gbf_shows_claim_recall_and_wiki_only_count_when_present():
    s = SimpleNamespace(faithfulness=SimpleNamespace(score_display="75.5/140"),
                        ordering=SimpleNamespace(score_display="0/1"), complete=True,
                        claims=SimpleNamespace(recall=0.4123), wof_only=SimpleNamespace(count=61))
    assert summarize_outcome(EvalOutcome("gbf", result=SimpleNamespace(summary=s))) == \
        "faithfulness 75.5/140 (claim recall 41%) ordering 0/1  wiki-only entries 61  complete=True"


def test_summarize_errored_outcome():
    assert summarize_outcome(EvalOutcome("rubric", error="FileNotFoundError: x")) == \
        "ERROR: FileNotFoundError: x"


def test_evalconfig_defaults():
    c = EvalConfig(wof_path="w.md")
    assert c.votes is None and c.use_model is True and c.gbf_max_workers is None


# --- the __main__-mirror invariant (the REAL _job_* / _build_client, not fakes) ------------------ #
# These call run_all with jobs=None so the actual _JOBS run, with each eval's grade_file /
# build_model_client / loaders monkeypatched to capture args. They guard the "verbatim mirror of
# __main__" contract: a wrong prefix, wrong votes/default_model, ignored gbf_max_workers, dropped
# empty-checklist guard, or changed grade_file signature would otherwise ship green.

def _patch_mirror(monkeypatch, gf, bmc, rubric_obj=None):
    for var in ("WIKITIZER_FC_VOTES", "WIKITIZER_RUBRIC_VOTES", "WIKITIZER_GBF_VOTES",
                "WIKITIZER_GBF_MAX_WORKERS"):
        monkeypatch.delenv(var, raising=False)                 # deterministic defaults

    def rec(name):
        def _f(*a, **k):
            gf[name] = (a, k)
            return f"{name}_RESULT"
        return _f
    monkeypatch.setattr("evals.fc.runner.grade_file", rec("fc"))
    monkeypatch.setattr("evals.rubric.runner.grade_file", rec("rubric"))
    monkeypatch.setattr("evals.gbf.runner.grade_file", rec("gbf"))

    def fake_bmc(prefix="FC", default_model=None, **k):
        bmc.append((prefix, default_model))
        return object()                                        # non-None -> use_model stays True
    monkeypatch.setattr("evals.common.model_client.build_model_client", fake_bmc)

    rubric_obj = rubric_obj if rubric_obj is not None else SimpleNamespace(
        sections=["Locations"], locations=[], characters=[], organizations=[],
        people_and_cultures=[], events=[])
    monkeypatch.setattr("evals.rubric.loader.load_rubric", lambda p: rubric_obj)
    monkeypatch.setattr("evals.gbf.reference.load_gold", lambda p: "GOLD")
    monkeypatch.setattr("evals.gbf.reference.load_ranks", lambda p: "RANKS")


def test_jobs_mirror_main_prefixes_votes_and_grade_file_args(monkeypatch):
    gf, bmc = {}, []
    _patch_mirror(monkeypatch, gf, bmc)
    out = run_all("output/wiki.md", jobs=None, write=False, use_model=True)
    assert all(o.error is None for o in out.values())          # real jobs ran to completion

    # client prefixes + default_model (GBF pins its own default, == the shared Qwen now)
    assert set(bmc) == {("FC", None), ("RUBRIC", None), ("GBF", DEFAULT_GBF_MODEL)}

    # FC: grade_file(wof, votes=3, use_model, model_client)
    (a, k) = gf["fc"]
    assert a == ("output/wiki.md",) and k["votes"] == 3 and k["use_model"] is True and k["model_client"] is not None
    # rubric: grade_file(wof, rubric, votes=3, ...)
    (a, k) = gf["rubric"]
    assert a[0] == "output/wiki.md" and hasattr(a[1], "sections") and k["votes"] == 3
    # GBF: grade_file(wof, gold, ranks, votes=5, max_workers=6, ...)
    (a, k) = gf["gbf"]
    assert a == ("output/wiki.md", "GOLD", "RANKS")
    assert k["votes"] == 5 and k["max_workers"] == 6 and k["model_client"] is not None


def test_votes_override_applies_to_all_and_does_not_clobber_gbf_max_workers(monkeypatch):
    gf, bmc = {}, []
    _patch_mirror(monkeypatch, gf, bmc)
    run_all("w.md", jobs=None, write=False, votes=1)           # override votes only
    assert gf["fc"][1]["votes"] == 1 and gf["rubric"][1]["votes"] == 1 and gf["gbf"][1]["votes"] == 1
    assert gf["gbf"][1]["max_workers"] == 6                    # max_workers still its own default


def test_gbf_max_workers_override_is_honored(monkeypatch):
    gf, bmc = {}, []
    _patch_mirror(monkeypatch, gf, bmc)
    run_all("w.md", jobs=None, write=False, gbf_max_workers=2)
    assert gf["gbf"][1]["max_workers"] == 2 and gf["gbf"][1]["votes"] == 5   # workers != votes


def test_no_model_builds_no_client_and_grades_skipped(monkeypatch):
    gf, bmc = {}, []
    _patch_mirror(monkeypatch, gf, bmc)
    run_all("w.md", jobs=None, write=False, use_model=False)
    assert bmc == []                                           # no client built under --no-model
    assert all(gf[n][1]["use_model"] is False for n in ("fc", "rubric", "gbf"))
    assert gf["fc"][1]["model_client"] is None


def test_rubric_empty_checklist_guard_degrades_only_rubric(monkeypatch):
    gf, bmc = {}, []
    empty = SimpleNamespace(sections=[], locations=[], characters=[], organizations=[],
                            people_and_cultures=[], events=[])
    _patch_mirror(monkeypatch, gf, bmc, rubric_obj=empty)
    out = run_all("w.md", jobs=None, write=False)
    assert out["rubric"].result is None and "empty checklist" in out["rubric"].error
    assert out["fc"].error is None and out["gbf"].error is None   # others unaffected


def test_jobs_registry_maps_each_name_to_its_own_job():
    assert _JOBS == {"fc": _job_fc, "rubric": _job_rubric, "gbf": _job_gbf}


def test_writer_failure_degrades_only_that_eval(tmp_path):
    def boom_writer(_res, _path):
        raise OSError("disk full")
    writers = {"fc": boom_writer,
               "rubric": lambda r, p: None, "gbf": lambda r, p: None}
    out = run_all("wiki.md", out_dir=str(tmp_path), jobs=_ok_jobs(), writers=writers, write=True)
    assert out["fc"].result is None and "OSError" in out["fc"].error   # write failure -> degrade
    assert out["rubric"].result is not None and out["gbf"].result is not None
