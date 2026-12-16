"""Tests for main.py (Phase 4.6 Part 4: the argparse CLI).

main.py had no tests before this brief. Everything here is offline: restricted_path is
pure, parse_args does only a cheap is_dir stat on --output, and the main() tests stub
every I/O boundary main touches
(Orchestrator, load_dotenv, both config loaders) so nothing hits the network, no API
key is needed, and no real config file is read -- config/speaker_map.json is
gitignored, so a fresh clone has none and an unstubbed main() would raise
FileNotFoundError.
"""

import logging

import pytest

import main as main_mod
from main import parse_args, restricted_path, DEFAULT_OUTPUT_PATH
from orchestrator import WikiOutput


# --- parse_args -------------------------------------------------------------

def test_parse_args_minimal_defaults():
    args = parse_args(["--files", "a.txt"])
    assert args.files == ["a.txt"]
    assert args.output == DEFAULT_OUTPUT_PATH     # "output/wiki.md"
    assert args.exclude_sources == []             # omitted -> no restricted doc


def test_parse_args_multiple_files():
    args = parse_args(["--files", "a.txt", "b.txt", "c.txt"])
    assert args.files == ["a.txt", "b.txt", "c.txt"]


def test_parse_args_output_override():
    assert parse_args(["--files", "a.txt", "--output", "/tmp/w.md"]).output == "/tmp/w.md"


def test_parse_args_exclude_sources_dashes_become_underscores():
    # argparse maps --exclude-sources -> args.exclude_sources
    args = parse_args(["--files", "a.txt", "--exclude-sources", "dm.txt", "solo.txt"])
    assert args.exclude_sources == ["dm.txt", "solo.txt"]


def test_parse_args_config_map_paths_default_to_constants():
    a = parse_args(["--files", "a.txt"])
    assert a.speaker_map == main_mod.SPEAKER_MAP_PATH
    assert a.player_map == main_mod.PLAYER_MAP_PATH


def test_parse_args_config_map_paths_override():
    a = parse_args(["--files", "a.txt",
                    "--speaker-map", "config/speaker_map.imessage.json",
                    "--player-map", "config/other_party.json"])
    assert a.speaker_map == "config/speaker_map.imessage.json"
    assert a.player_map == "config/other_party.json"


def test_parse_args_files_is_required():
    with pytest.raises(SystemExit):      # argparse errors out (exit 2)
        parse_args([])


def test_parse_args_exclude_sources_with_no_values_errors():
    # nargs="+": passing the flag with nothing is a mistake, not a silent no-op.
    with pytest.raises(SystemExit):
        parse_args(["--files", "a.txt", "--exclude-sources"])


def test_parse_args_unknown_flag_errors():
    with pytest.raises(SystemExit):
        parse_args(["--files", "a.txt", "--nope"])


def test_parse_args_output_that_is_a_directory_errors(tmp_path):
    # Fail cheap: an existing-dir --output would otherwise crash at write time, AFTER
    # the whole paid run. Rejected up front (exit 2), like other CLI mistakes.
    with pytest.raises(SystemExit):
        parse_args(["--files", "a.txt", "--output", str(tmp_path)])


# --- restricted_path --------------------------------------------------------

def test_restricted_path_matches_the_old_hardcoded_default():
    # The derivation must reproduce Part 2's RESTRICTED_OUTPUT_PATH exactly, so the
    # default behaviour is unchanged by the CLI. This is the anchor test.
    # as_posix(), not str(): str() of a Path uses the OS separator, so on Windows it
    # reads 'output\\wiki_restricted.md' even though the path is identical.
    assert restricted_path(DEFAULT_OUTPUT_PATH).as_posix() == "output/wiki_restricted.md"


def test_restricted_path_follows_output_wherever_it_points():
    assert restricted_path("/tmp/mywiki.md").as_posix() == "/tmp/mywiki_restricted.md"


def test_restricted_path_handles_a_path_with_no_extension():
    assert str(restricted_path("wiki")) == "wiki_restricted"


# --- main() -----------------------------------------------------------------

@pytest.fixture
def stub_pipeline(monkeypatch):
    """Neuter every I/O boundary main() touches, leaving only main()'s own logic
    under test. Call it with the WikiOutput you want run() to return; it gives back
    a `calls` dict recording what run() received."""
    calls = {}

    def _install(result):
        class _StubOrchestrator:
            def __init__(self, *a, **kw):
                pass

            def run(self, files, config, exclude_sources=None):
                calls["files"] = files
                calls["exclude_sources"] = exclude_sources
                calls["config"] = config
                return result

        monkeypatch.setattr(main_mod, "Orchestrator", _StubOrchestrator)
        monkeypatch.setattr(main_mod, "load_dotenv", lambda: None)
        monkeypatch.setattr(main_mod, "load_speaker_map", lambda p: {"exporter": "H"})
        monkeypatch.setattr(main_mod, "load_crosslink_words",
                            lambda p: {"require_article": [], "never_link": []})
        # A NON-EMPTY declared party by default, so the mandatory-player-map gate passes for
        # the general tests (and it's hermetic vs. any real config/player_map.json on disk).
        # The gate/opt-out tests below override this.
        monkeypatch.setattr(main_mod, "load_player_map",
                            lambda p: [{"player": "H", "main_name": "Kriggy"}])
        return calls

    return _install


def test_main_writes_full_only_without_exclusions(tmp_path, stub_pipeline):
    stub_pipeline(WikiOutput(full="FULL WIKI"))
    out = tmp_path / "wiki.md"
    main_mod.main(["--files", "logs/a.txt", "--output", str(out)])
    assert out.read_text(encoding="utf-8") == "FULL WIKI"
    assert not (tmp_path / "wiki_restricted.md").exists()   # none requested -> none written


def test_main_writes_both_docs_at_the_derived_path(tmp_path, stub_pipeline):
    calls = stub_pipeline(WikiOutput(full="FULL", restricted="RESTRICTED"))
    out = tmp_path / "wiki.md"
    main_mod.main(["--files", "logs/a.txt", "logs/dm.txt", "--output", str(out),
                   "--exclude-sources", "dm.txt"])
    assert out.read_text(encoding="utf-8") == "FULL"
    rout = tmp_path / "wiki_restricted.md"                  # derived, beside --output
    assert rout.read_text(encoding="utf-8") == "RESTRICTED"
    # and the parsed args reached run() unchanged
    assert calls["files"] == ["logs/a.txt", "logs/dm.txt"]
    assert calls["exclude_sources"] == ["dm.txt"]


def test_main_writes_an_empty_restricted_doc_with_a_warning(tmp_path, stub_pipeline, caplog):
    # "" is NOT None: exclusions WERE requested but nothing public survived. Still
    # write it (an empty wiki is a real answer) and say so loudly. This branch has
    # been untested since Part 2.
    stub_pipeline(WikiOutput(full="FULL", restricted=""))
    out = tmp_path / "wiki.md"
    with caplog.at_level(logging.WARNING):
        main_mod.main(["--files", "logs/a.txt", "--output", str(out),
                       "--exclude-sources", "a.txt"])
    rout = tmp_path / "wiki_restricted.md"
    assert rout.exists() and rout.read_text(encoding="utf-8") == ""
    assert "EMPTY" in caplog.text


def test_main_creates_a_missing_output_directory(tmp_path, stub_pipeline):
    stub_pipeline(WikiOutput(full="FULL"))
    out = tmp_path / "deep" / "nested" / "wiki.md"
    main_mod.main(["--files", "logs/a.txt", "--output", str(out)])
    assert out.read_text(encoding="utf-8") == "FULL"


def test_main_falls_back_to_the_default_output_path(tmp_path, stub_pipeline, monkeypatch):
    # chdir into tmp_path so the RELATIVE default ("output/wiki.md") lands in a temp
    # dir instead of the repo.
    stub_pipeline(WikiOutput(full="FULL"))
    monkeypatch.chdir(tmp_path)
    main_mod.main(["--files", "logs/a.txt"])
    assert (tmp_path / "output" / "wiki.md").read_text(encoding="utf-8") == "FULL"


# --- --confirm-players ------------------------------------------------------

def test_parse_args_confirm_players_flag():
    assert parse_args(["--files", "a.txt"]).confirm_players is False
    assert parse_args(["--files", "a.txt", "--confirm-players"]).confirm_players is True


def test_main_confirm_players_builds_and_saves_config(tmp_path, stub_pipeline, monkeypatch):
    # Wiring test: with the flag set, main() runs the confirm helper on the discovered
    # PCs and saves the result. The confirm logic itself lives in test_confirm_players.py,
    # so here we stub it and assert main() calls save_player_map with its output.
    stub_pipeline(WikiOutput(full="FULL", characters=["<pc objects>"]))
    saved = {}
    party = [{"player": "Sam", "main_name": "Kriggy", "last_name": None,
              "aliases": [], "pronouns": ["he", "him"]}]
    monkeypatch.setattr(main_mod, "confirm_player_map", lambda pcs, existing: party)
    monkeypatch.setattr(main_mod, "save_player_map",
                        lambda mapping, path: saved.update(mapping=mapping, path=path))
    main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md"),
                   "--confirm-players"])
    assert saved["mapping"] == party
    assert saved["path"] == main_mod.PLAYER_MAP_PATH


def test_main_confirm_players_saves_back_to_the_player_map_it_read(tmp_path, stub_pipeline,
                                                                   monkeypatch):
    # Regression: the save used the hardcoded module default, so --player-map read one
    # file and clobbered another (the standard party) with answers built from it.
    stub_pipeline(WikiOutput(full="FULL", characters=["<pc objects>"]))
    saved = {}
    other = str(tmp_path / "other_party.json")
    monkeypatch.setattr(main_mod, "confirm_player_map", lambda pcs, existing: [])
    monkeypatch.setattr(main_mod, "save_player_map",
                        lambda mapping, path: saved.update(path=path))
    main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md"),
                   "--player-map", other, "--confirm-players"])
    assert saved["path"] == other
    assert saved["path"] != main_mod.PLAYER_MAP_PATH


def test_main_does_not_confirm_without_the_flag(tmp_path, stub_pipeline, monkeypatch):
    stub_pipeline(WikiOutput(full="FULL"))
    called = {"save": False}
    monkeypatch.setattr(main_mod, "save_player_map",
                        lambda *a, **k: called.__setitem__("save", True))
    main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md")])
    assert called["save"] is False   # no --confirm-players -> config left untouched


# --- the player_map is now a HARD requirement (abort), with an explicit opt-out -- #
def test_main_aborts_when_no_player_map(tmp_path, stub_pipeline, monkeypatch):
    # An empty declared party + no opt-out -> refuse to run (before any paid call).
    stub_pipeline(WikiOutput(full="FULL"))
    monkeypatch.setattr(main_mod, "load_player_map", lambda p: [])
    with pytest.raises(SystemExit):
        main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md")])
    assert not (tmp_path / "wiki.md").exists()      # nothing ran, nothing written


def test_main_no_player_map_flag_opts_out(tmp_path, stub_pipeline, monkeypatch, caplog):
    # --no-player-map is the conscious escape hatch: it runs, but warns loudly.
    stub_pipeline(WikiOutput(full="FULL"))
    monkeypatch.setattr(main_mod, "load_player_map", lambda p: [])
    with caplog.at_level(logging.WARNING):
        main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md"),
                       "--no-player-map"])
    assert "[REVIEW]" in caplog.text and "NO declared party" in caplog.text
    assert (tmp_path / "wiki.md").read_text(encoding="utf-8") == "FULL"


def test_main_runs_without_warning_when_player_map_present(tmp_path, stub_pipeline, caplog):
    # The fixture provides a non-empty party, so neither the abort nor the opt-out warn fires.
    stub_pipeline(WikiOutput(full="FULL"))
    with caplog.at_level(logging.WARNING):
        main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md")])
    assert "NO declared party" not in caplog.text
    assert (tmp_path / "wiki.md").read_text(encoding="utf-8") == "FULL"


# --- friendly config errors (not raw tracebacks) ---------------------------- #
def test_main_missing_speaker_map_exits_cleanly(tmp_path, stub_pipeline, monkeypatch):
    stub_pipeline(WikiOutput(full="F"))
    monkeypatch.setattr(main_mod, "load_speaker_map",
                        lambda p: (_ for _ in ()).throw(FileNotFoundError(p)))
    with pytest.raises(SystemExit) as exc:
        main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "w.md")])
    assert "Speaker map not found" in str(exc.value)


def test_main_malformed_player_map_exits_cleanly(tmp_path, stub_pipeline, monkeypatch):
    stub_pipeline(WikiOutput(full="F"))
    monkeypatch.setattr(main_mod, "load_player_map",
                        lambda p: (_ for _ in ()).throw(ValueError("bad shape")))
    with pytest.raises(SystemExit) as exc:
        main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "w.md")])
    assert "malformed" in str(exc.value)


def test_main_speaker_map_override_reaches_the_loader(tmp_path, stub_pipeline, monkeypatch):
    stub_pipeline(WikiOutput(full="FULL"))
    seen = {}

    def rec(path):
        seen["path"] = path
        return {"exporter": "H"}

    monkeypatch.setattr(main_mod, "load_speaker_map", rec)   # overrides the fixture's stub
    main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md"),
                   "--speaker-map", "config/speaker_map.imessage.json"])
    assert seen["path"] == "config/speaker_map.imessage.json"


def test_main_player_map_override_reaches_the_loader(tmp_path, stub_pipeline, monkeypatch):
    stub_pipeline(WikiOutput(full="FULL"))
    seen = {}

    def rec(path):
        seen["path"] = path
        return {"Sam": ["Kriggy"]}

    monkeypatch.setattr(main_mod, "load_player_map", rec)
    main_mod.main(["--files", "logs/a.txt", "--output", str(tmp_path / "wiki.md"),
                   "--player-map", "config/other_party.json"])
    assert seen["path"] == "config/other_party.json"
