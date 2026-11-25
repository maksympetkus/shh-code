"""SHH_HOME must be a directory of its own: one that holds the home directory is refused at startup, also through
a symlink, while any other absolute directory is fine. Offline; conftest.py gives every test its own HOME."""
import os
from pathlib import Path

import pytest

from shh_code import cli, paths


def overlapping_homes() -> dict[str, str]:
    h = os.environ["HOME"]
    return {"HOME itself": h, "an ancestor of HOME": str(Path(h).parent), "the root": "/", "relative": "rel/shh"}


@pytest.mark.parametrize("what", list(overlapping_homes()))
def test_an_unusable_shh_home_is_refused_at_startup(monkeypatch, capsys, what):
    value = overlapping_homes()[what]
    monkeypatch.setenv("SHH_HOME", value)
    with pytest.raises(paths.HomeError):
        paths.shh_home()
    assert cli.main(["--version"]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert err.startswith("error: SHH_HOME") and err.count("\n") == 1


def test_a_home_holding_home_through_a_symlink_is_refused(monkeypatch, tmp_path):
    link = tmp_path / "looks-harmless"
    link.symlink_to(Path(os.environ["HOME"]).parent)
    monkeypatch.setenv("SHH_HOME", str(link))
    with pytest.raises(paths.HomeError, match="holds your home directory"):
        paths.shh_home()


@pytest.mark.parametrize("rel", ["elsewhere/shh", ".local/share/shh", ".config/shh-home"])
def test_a_home_of_its_own_is_fine(monkeypatch, rel):
    value = os.path.join(os.environ["HOME"], rel)
    monkeypatch.setenv("SHH_HOME", value)
    assert paths.shh_home() == Path(value) and paths.home_problem() is None
    assert paths.keys_dir() == Path(value) / "keys" and paths.sessions_dir() == Path(value) / "sessions"


def test_the_check_ignores_case_where_the_file_system_does(monkeypatch):
    monkeypatch.setattr(paths, "_case_insensitive", lambda: True)
    parent = str(Path(os.environ["HOME"]).parent)
    monkeypatch.setenv("SHH_HOME", parent.upper() if parent != parent.upper() else parent.lower())
    with pytest.raises(paths.HomeError, match="holds your home directory"):
        paths.shh_home()


def test_the_check_compares_existing_directories_by_identity(tmp_path):
    target = tmp_path / "real"
    (target / "inner").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(target)
    assert paths._within(str(alias / "inner" / "x"), str(target))  # spelled differently, the same directory
    assert not paths._within(str(tmp_path / "other"), str(target))
