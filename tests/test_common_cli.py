"""The eval CLIs must never lose a graded result to a console encoding.

A live rubric run over the gold crashed with UnicodeEncodeError while printing its JSON (the gold
quotes a "😉"; a redirected Windows stdout is cp1252), and because it printed BEFORE writing --out,
the whole graded result was lost. Now every CLI switches stdout to UTF-8 and writes --out first.
Offline: --no-model, tmp files only.
"""

import io
import sys

import pytest

from evals.common.cli import utf8_stdout

_EMOJI = "Kriggius bodyguard squad formed \U0001F609"


def _cp1252_stdout(monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    return raw, stream


def test_utf8_stdout_lets_a_cp1252_stream_print_an_emoji(monkeypatch):
    raw, stream = _cp1252_stdout(monkeypatch)
    with pytest.raises(UnicodeEncodeError):
        print(_EMOJI)                                    # the crash the CLIs used to hit
        stream.flush()
    utf8_stdout()
    print(_EMOJI)
    stream.flush()
    assert raw.getvalue().decode("utf-8").rstrip("\r\n").endswith(_EMOJI)


def test_utf8_stdout_leaves_an_already_utf8_stream_alone(monkeypatch):
    class Utf8Stream:
        encoding = "UTF-8"

        def reconfigure(self, **kwargs):
            raise AssertionError("an already-UTF-8 stream must not be reconfigured")

    monkeypatch.setattr(sys, "stdout", Utf8Stream())
    utf8_stdout()


def test_utf8_stdout_is_a_no_op_on_a_stream_without_reconfigure(monkeypatch):
    class Plain:
        def write(self, s):
            return len(s)

    monkeypatch.setattr(sys, "stdout", Plain())
    utf8_stdout()                                        # must not raise


def _boom(*args, **kwargs):
    raise UnicodeEncodeError("cp1252", "x", 0, 1, "character maps to <undefined>")


def test_fc_writes_out_before_printing(tmp_path, monkeypatch):
    from evals.fc import __main__ as cli
    wof = tmp_path / "wiki.md"
    wof.write_text("## Locations\n\n### <a id=\"a\"></a>A\n\nA place.\n", encoding="utf-8")
    out = tmp_path / "fc.json"
    monkeypatch.setattr("builtins.print", _boom)
    with pytest.raises(UnicodeEncodeError):
        cli.main([str(wof), "--no-model", "--out", str(out)])
    assert out.exists() and '"eval": "fc"' in out.read_text(encoding="utf-8")


def test_rubric_writes_out_before_printing(tmp_path, monkeypatch):
    from evals.rubric import __main__ as cli
    wof = tmp_path / "wiki.md"
    wof.write_text("## Locations\n\n### <a id=\"a\"></a>A\n\nA place.\n", encoding="utf-8")
    rub = tmp_path / "rubric.yaml"
    rub.write_text("sections:\n  - Locations\nlocations:\n  - A\n", encoding="utf-8")
    out = tmp_path / "r.json"
    monkeypatch.setattr("builtins.print", _boom)
    with pytest.raises(UnicodeEncodeError):
        cli.main([str(wof), "--no-model", "--rubric", str(rub), "--out", str(out)])
    assert out.exists() and '"eval": "rubric"' in out.read_text(encoding="utf-8")


def test_gbf_writes_out_before_printing(tmp_path, monkeypatch):
    from evals.gbf import __main__ as cli
    text = ("# WOF\n\n## Locations\n\n### <a id=\"aldenburg\"></a>Aldenburg\n\nA town.\n\n"
            "## History\n\n- <a id=\"ev-a\"></a>**Event A** — first.\n"
            "- <a id=\"ev-b\"></a>**Event B** — second.\n")
    wof = tmp_path / "wof.md"; wof.write_text(text, encoding="utf-8")
    gold = tmp_path / "gold.md"; gold.write_text(text, encoding="utf-8")
    ranks = tmp_path / "ranks.yaml"; ranks.write_text("ev-a: 1\nev-b: 2\n", encoding="utf-8")
    out = tmp_path / "g.json"
    monkeypatch.setattr("builtins.print", _boom)
    with pytest.raises(UnicodeEncodeError):
        cli.main(["--no-model", "--gold", str(gold), "--ranks", str(ranks), "--out", str(out), str(wof)])
    assert out.exists() and '"eval": "gbf"' in out.read_text(encoding="utf-8")


def test_a_failed_out_write_still_prints_the_result_and_exits_1(tmp_path, monkeypatch, capsys):
    from evals.fc import __main__ as cli
    wof = tmp_path / "wiki.md"
    wof.write_text("## Locations\n\n### <a id=\"a\"></a>A\n\nA place.\n", encoding="utf-8")

    def locked(result, out_path):
        raise PermissionError(13, "file is locked", str(out_path))

    monkeypatch.setattr(cli, "write_result", locked)
    rc = cli.main([str(wof), "--no-model", "--out", str(tmp_path / "fc.json")])
    assert rc == 1
    assert '"eval": "fc"' in capsys.readouterr().out          # the graded result is not lost
