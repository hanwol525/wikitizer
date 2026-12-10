"""The concurrent cross-eval runner for Wikitizer.

Runs the three evals (FC, rubric, GBF) over a single Wiki Output File **simultaneously** on a
``ThreadPoolExecutor`` -- they are independent, network-bound (model calls), and each already returns a
result object + writes its own JSON, so fanning them out turns wall-clock from *sum* into
*max(FC, rubric, GBF)*.

Run it::

    python -m evals.all <wof_path> [--out-dir output] [--votes N] [--no-model]
                        [--rubric PATH] [--gold PATH] [--ranks PATH]
                        [--max-workers N] [--only fc,rubric,gbf]

It is pure composition -- it does NOT change the three evals, and it does NOT combine their scores (the
final-grade synthesizer is a separate future layer). Each eval writes its own
``output/<eval>-<wof>.json`` and the CLI prints one combined summary table.
"""

# The three evals, in canonical order (drives the summary table + stable output).
EVAL_NAMES = ("fc", "rubric", "gbf")

# Where each eval's JSON result lands by default (gitignored, like the other eval outputs).
DEFAULT_OUT_DIR = "output"
