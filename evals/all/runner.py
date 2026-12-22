"""The cross-eval fan-out: run FC + rubric + GBF concurrently over one WOF.

Each eval is an independent, network-bound job, so ``run_all`` submits one worker per selected eval to a
``ThreadPoolExecutor`` and collects the results. Every worker is wrapped so ANY failure (a missing
prereq like ``output/rubric.yaml``, a bad WOF, a dead client) degrades to a single ``EvalOutcome`` with
an ``error`` -- the other evals still complete (degrade-never-abort, the pipeline's spirit).

**Setup duplication is deliberate.** Each ``_job_*`` re-implements its eval's ``__main__`` setup
(prereq-load + votes-resolve + client-build) because calling ``main()`` would only hand back an exit
code + stdout, not the ``Result`` object an outcome needs. So each ``_job_*`` is a VERBATIM mirror of
its eval's ``__main__`` -- same calls, same order. If an eval's ``__main__`` changes how it builds its
client / resolves votes / loads its prereqs, update the matching ``_job_*`` here too.

Nested pools: GBF fans its own faithfulness calls out over an inner pool (``gbf_max_workers``, default
6), so peak concurrency is ~FC(1) + rubric(1) + GBF(6) ≈ 8 OpenRouter calls. Throttle via the GBF
inner width if a provider rate-limits.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from evals.all import DEFAULT_OUT_DIR, EVAL_NAMES

logger = logging.getLogger("evals.all")


# --------------------------------------------------------------------------- #
# Config + outcome
# --------------------------------------------------------------------------- #

@dataclass
class EvalConfig:
    """Everything the per-eval jobs need. ``votes`` is an explicit override applied to ALL evals; when
    ``None`` each eval falls back to its own default (FC/rubric 3, GBF 5, each still env-overridable)."""

    wof_path: str
    votes: Optional[int] = None
    use_model: bool = True
    rubric_path: Optional[str] = None
    gold_path: Optional[str] = None
    ranks_path: Optional[str] = None
    gbf_max_workers: Optional[int] = None


@dataclass
class EvalOutcome:
    """One eval's result. Exactly one of ``result`` / ``error`` is set: ``result`` on success (with the
    JSON ``out_path`` when written), ``error`` when the eval could not produce a result at all."""

    name: str
    result: Optional[object] = None
    out_path: Optional[str] = None
    error: Optional[str] = None


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def _resolve_votes(override: Optional[int], env_var: str, default: int) -> int:
    """An explicit ``--votes`` override wins for every eval; otherwise read the eval's own env var,
    else its default. Mirrors each ``__main__._default_votes`` (bad env value -> default)."""
    if override is not None:
        return override
    raw = os.environ.get(env_var)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _build_client(prefix: str, default_model: Optional[str], use_model: bool):
    """Build an eval's model client the same way its ``__main__`` does: absent creds / a construction
    error -> ``(None, False)`` so the eval takes its own skipped path instead of crashing the suite."""
    if not use_model:
        return None, False
    try:
        from evals.common.model_client import build_model_client
        client = build_model_client(prefix=prefix, default_model=default_model)
    except Exception as exc:                               # noqa: BLE001 -- degrade, never abort
        logger.warning("[REVIEW] %s model client unavailable (%s); its checks will be skipped.",
                       prefix, exc)
        client = None
    return client, (client is not None)


# --------------------------------------------------------------------------- #
# Per-eval jobs -- each a verbatim mirror of that eval's __main__ setup
# --------------------------------------------------------------------------- #

def _job_fc(cfg: EvalConfig):
    from evals.common import DEFAULT_VOTES
    from evals.fc import ENV_VOTES
    from evals.fc.runner import grade_file
    votes = _resolve_votes(cfg.votes, ENV_VOTES, DEFAULT_VOTES)
    client, use_model = _build_client("FC", None, cfg.use_model)
    return grade_file(cfg.wof_path, votes=votes, use_model=use_model, model_client=client)


def _job_rubric(cfg: EvalConfig):
    from evals.common import DEFAULT_VOTES
    from evals.rubric import DEFAULT_RUBRIC_PATH, ENV_VOTES, MODEL_PREFIX
    from evals.rubric.loader import load_rubric
    from evals.rubric.runner import grade_file
    rubric = load_rubric(cfg.rubric_path or DEFAULT_RUBRIC_PATH)   # missing/invalid -> raises -> outcome.error
    if not any([rubric.sections, rubric.locations, rubric.characters, rubric.organizations,
                rubric.people_and_cultures, rubric.events]):
        raise ValueError("rubric defines no criteria (empty checklist); nothing to grade")
    votes = _resolve_votes(cfg.votes, ENV_VOTES, DEFAULT_VOTES)
    client, use_model = _build_client(MODEL_PREFIX, None, cfg.use_model)
    return grade_file(cfg.wof_path, rubric, votes=votes, use_model=use_model, model_client=client)


def _job_gbf(cfg: EvalConfig):
    from evals.gbf import (
        DEFAULT_GBF_MODEL,
        DEFAULT_GBF_VOTES,
        DEFAULT_GOLD_PATH,
        DEFAULT_MAX_WORKERS,
        DEFAULT_RANKS_PATH,
        ENV_MAX_WORKERS,
        ENV_VOTES,
        MODEL_PREFIX,
    )
    from evals.gbf.reference import load_gold, load_ranks
    from evals.gbf.runner import grade_file
    gold = load_gold(cfg.gold_path or DEFAULT_GOLD_PATH)           # missing/invalid -> raises -> outcome.error
    ranks = load_ranks(cfg.ranks_path or DEFAULT_RANKS_PATH)
    votes = _resolve_votes(cfg.votes, ENV_VOTES, DEFAULT_GBF_VOTES)
    max_workers = _resolve_votes(cfg.gbf_max_workers, ENV_MAX_WORKERS, DEFAULT_MAX_WORKERS)
    client, use_model = _build_client(MODEL_PREFIX, DEFAULT_GBF_MODEL, cfg.use_model)
    return grade_file(cfg.wof_path, gold, ranks, votes=votes, use_model=use_model,
                      model_client=client, max_workers=max_workers)


def _write_result(name: str, result, path) -> None:
    """Lazily import THIS eval's ``emit.write_result`` and write. Lazy + per-eval (mirroring the job
    imports) and called INSIDE ``_one``'s try, so a broken emit module degrades only its own eval's
    outcome rather than aborting the whole suite before the pool runs. The ``evals.<name>.emit`` path
    is correct-by-construction, so a writer can't be mis-mapped to another eval."""
    from importlib import import_module
    import_module(f"evals.{name}.emit").write_result(result, path)


_JOBS: Dict[str, Callable[[EvalConfig], object]] = {
    "fc": _job_fc, "rubric": _job_rubric, "gbf": _job_gbf,
}


# --------------------------------------------------------------------------- #
# The fan-out
# --------------------------------------------------------------------------- #

def run_all(wof_path: str, *, out_dir: str = DEFAULT_OUT_DIR, votes: Optional[int] = None,
            use_model: bool = True, rubric_path: Optional[str] = None, gold_path: Optional[str] = None,
            ranks_path: Optional[str] = None, gbf_max_workers: Optional[int] = None,
            selected=EVAL_NAMES, jobs: Optional[Dict[str, Callable]] = None,
            writers: Optional[Dict[str, Callable]] = None, write: bool = True) -> Dict[str, EvalOutcome]:
    """Run each selected eval on ``wof_path`` concurrently; return ``{name: EvalOutcome}``.

    ``jobs`` / ``writers`` are the offline-test injection seam (default: the real grade + write_result
    functions). ``write`` gates JSON output. A per-eval exception is caught into ``EvalOutcome.error``
    so one eval's failure never aborts the others."""
    jobs = jobs or _JOBS
    names: List[str] = [n for n in EVAL_NAMES if n in selected]    # canonical order, dedup
    cfg = EvalConfig(wof_path=wof_path, votes=votes, use_model=use_model, rubric_path=rubric_path,
                     gold_path=gold_path, ranks_path=ranks_path, gbf_max_workers=gbf_max_workers)
    stem = Path(wof_path).stem

    def _one(name: str) -> EvalOutcome:
        try:
            result = jobs[name](cfg)
            out_path = None
            if write:
                out_path = str(Path(out_dir) / f"{name}-{stem}.json")
                (writers[name] if writers is not None
                 else lambda r, p: _write_result(name, r, p))(result, out_path)
            return EvalOutcome(name=name, result=result, out_path=out_path)
        except Exception as exc:                           # noqa: BLE001 -- degrade, never abort
            logger.warning("[REVIEW] eval %r failed (%s: %s); the others still ran.",
                           name, type(exc).__name__, exc)
            return EvalOutcome(name=name, error=f"{type(exc).__name__}: {exc}")

    if not names:
        return {}
    with ThreadPoolExecutor(max_workers=max(1, len(names))) as pool:
        outcomes = list(pool.map(_one, names))             # pool.map preserves `names` order; _one never raises
    return {o.name: o for o in outcomes}


def summarize_outcome(outcome: EvalOutcome) -> str:
    """A one-line human summary for the console table. Reads each eval's own summary shape; an errored
    outcome renders its error. Defensive (``getattr``) so a fake/partial result in tests can't crash it."""
    if outcome.error is not None:
        return f"ERROR: {outcome.error}"
    s = getattr(outcome.result, "summary", None)
    if s is None:
        return "(no summary)"
    complete = getattr(s, "complete", None)
    if outcome.name == "fc":
        body = f"score {getattr(s, 'score_display', '?')}"
    elif outcome.name == "rubric":
        body = (f"presence {getattr(s.presence, 'score_display', '?')} "
                f"sourcing {getattr(s.sourcing, 'score_display', '?')}")
    elif outcome.name == "gbf":
        body = f"faithfulness {getattr(s.faithfulness, 'score_display', '?')} "
        recall = getattr(getattr(s, "claims", None), "recall", None)
        if isinstance(recall, (int, float)):
            body += f"(claim recall {recall:.0%}) "
        body += f"ordering {getattr(s.ordering, 'score_display', '?')}"
        wof_only = getattr(getattr(s, "wof_only", None), "count", None)
        if isinstance(wof_only, int):
            body += f"  wiki-only entries {wof_only}"
    else:
        body = ""
    return f"{body}  complete={complete}".strip()
