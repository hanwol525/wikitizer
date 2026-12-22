"""Small helpers shared by the eval CLIs (``python -m evals.fc`` / ``.rubric`` / ``.gbf`` / ``.all``).

Why they exist: a result can carry any character the chat did -- the gold quotes a "😉" -- while on
Windows a stdout that is redirected to a file or piped uses the ANSI code page (cp1252). Printing
such a result used to raise ``UnicodeEncodeError`` mid-print, AFTER the grading spend and BEFORE
``--out`` was written, so a whole graded result was lost. Now stdout is switched to UTF-8, and
``emit_result`` writes ``--out`` before printing -- and still prints when the write fails -- so
neither sink can cost the other.
"""

import sys


def utf8_stdout() -> None:
    """Switch stdout to UTF-8 so any result prints (JSON is UTF-8 by definition). Leaves a stream
    that is already UTF-8 alone (a modern Windows console, pytest's capture) and is a no-op when
    the stream can't be reconfigured."""
    enc = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "").replace("_", "")
    if enc == "utf8":
        return
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):
        pass


def emit_result(result, out_path, to_json, write, logger) -> bool:
    """Write the result to ``out_path`` (when given), THEN print its JSON to stdout. A print
    failure therefore happens only after the file is safe, and a failed write (an unwritable
    path, a directory, a locked file) is logged and the JSON still printed. Returns False when the
    write failed, so the CLI can exit non-zero."""
    text = to_json(result)
    ok = True
    if out_path:
        try:
            write(result, out_path)
            logger.info("Wrote result to %s", out_path)
        except OSError as exc:
            ok = False
            logger.error("[REVIEW] could not write %s (%s); the result is printed to stdout instead",
                         out_path, exc)
    print(text)
    return ok
