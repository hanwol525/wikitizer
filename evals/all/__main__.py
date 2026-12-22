"""Cross-eval runner CLI -- run FC + rubric + GBF concurrently over one WOF:

    python -m evals.all <wof_path> [--out-dir output] [--votes N] [--no-model]
                        [--rubric PATH] [--gold PATH] [--ranks PATH]
                        [--max-workers N] [--only fc,rubric,gbf]

Each eval writes its own ``<out-dir>/<eval>-<wof>.json`` and a combined summary table prints to stdout,
each eval's score line followed by its result's opening ``overview``.
Exit 0 when every selected eval produced a result, else 1 (a per-eval hard failure -- e.g. a missing
``output/rubric.yaml`` -- degrades that eval only; the others still run). ``parse_args`` / ``main`` take
``argv`` explicitly so the offline tests drive them without touching ``sys.argv``.
"""

import argparse
import logging
import sys
import textwrap

from evals.all import DEFAULT_OUT_DIR, EVAL_NAMES
from evals.common.cli import utf8_stdout
from evals.all.runner import run_all, summarize_outcome
from evals.gbf import DEFAULT_GOLD_PATH, DEFAULT_RANKS_PATH
from evals.rubric import DEFAULT_RUBRIC_PATH

logger = logging.getLogger("evals.all")


def _parse_only(raw: str):
    """Comma-separated eval names -> a validated tuple in canonical order. Returns None on any unknown
    name (the caller turns that into an argparse error)."""
    picked = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not picked or any(p not in EVAL_NAMES for p in picked):
        return None
    return tuple(n for n in EVAL_NAMES if n in picked)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evals.all",
        description="Run the FC, rubric, and GBF evals concurrently over one Wiki Output File.",
    )
    parser.add_argument("wof_path", metavar="WOF",
                        help="Path to the Wiki Output File (markdown) to grade.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, metavar="DIR",
                        help=f"Directory for each eval's JSON result (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--votes", type=int, default=None, metavar="N",
                        help="Override self-consistency votes for ALL evals (default: each eval's own "
                             "default -- FC/rubric 3, GBF 5).")
    parser.add_argument("--no-model", action="store_true",
                        help="Skip all model checks in every eval (emit criteria as 'skipped').")
    parser.add_argument("--rubric", default=DEFAULT_RUBRIC_PATH, metavar="PATH",
                        help=f"Rubric YAML checklist (default: {DEFAULT_RUBRIC_PATH}).")
    parser.add_argument("--gold", default=DEFAULT_GOLD_PATH, metavar="PATH",
                        help=f"Gold reference WOF for GBF (default: {DEFAULT_GOLD_PATH}).")
    parser.add_argument("--ranks", default=DEFAULT_RANKS_PATH, metavar="PATH",
                        help=f"Event-ranks YAML for GBF (default: {DEFAULT_RANKS_PATH}).")
    parser.add_argument("--max-workers", type=int, default=None, metavar="N",
                        help="GBF's inner faithfulness parallelism (default: $WIKITIZER_GBF_MAX_WORKERS "
                             "or 6; 1 = sequential). The outer pool is one worker per selected eval.")
    parser.add_argument("--only", default=None, metavar="LIST",
                        help="Comma-separated subset of evals to run (default: all). "
                             f"Choices: {','.join(EVAL_NAMES)}.")
    args = parser.parse_args(argv)

    if args.only is None:
        args.selected = EVAL_NAMES
    else:
        selected = _parse_only(args.only)
        if selected is None:
            parser.error(f"--only must be a comma-separated subset of {{{','.join(EVAL_NAMES)}}}")
        args.selected = selected
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    utf8_stdout()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Pull .env so the eval clients find LLM_OPENAI_BASE_URL / LLM_OPENAI_API_KEY (same as the siblings).
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:                                      # dotenv is optional for this offline-first tool
        pass

    if args.no_model:
        logger.info("--no-model: every eval's model checks will be skipped.")

    outcomes = run_all(
        args.wof_path, out_dir=args.out_dir, votes=args.votes, use_model=not args.no_model,
        rubric_path=args.rubric, gold_path=args.gold, ranks_path=args.ranks,
        gbf_max_workers=args.max_workers, selected=args.selected,
    )

    # Combined summary table to stdout (each eval's own JSON is on disk under --out-dir).
    print(f"\n=== eval suite: {args.wof_path} ===")
    for name in args.selected:
        o = outcomes.get(name)
        if o is None:
            print(f"  {name:<7} (did not run)")
            continue
        tail = f"  -> {o.out_path}" if o.out_path else ""
        print(f"  {name:<7} {summarize_outcome(o)}{tail}")
        overview = getattr(o.result, "overview", None)     # absent on an errored outcome
        if overview:
            print(textwrap.fill(overview, width=100, initial_indent=" " * 10,
                                subsequent_indent=" " * 10))

    failed = [n for n in args.selected if outcomes.get(n) is None or outcomes[n].error is not None]
    if failed:
        logger.warning("[REVIEW] %d/%d eval(s) failed to produce a result: %s",
                       len(failed), len(args.selected), ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
