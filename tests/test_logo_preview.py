"""scripts/logo_preview.py: some ptys report a 0x0 size; the preview then falls back to $COLUMNS/$LINES, then 80x24,
instead of not animating. A real size that is too small still stops it with exit 2."""
from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path

import pytest

from shh_code import logo

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "logo_preview.py"


@pytest.fixture
def preview():
    spec = importlib.util.spec_from_file_location("logo_preview", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tty(io.StringIO):
    def isatty(self):
        return True

    def fileno(self):
        return 99


@pytest.fixture
def pty(monkeypatch):
    """A terminal on stdout that reports the size in reported[0]."""
    reported = [(0, 0)]
    monkeypatch.setattr(os, "get_terminal_size", lambda fd: os.terminal_size(reported[0]))
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)
    return reported


def test_a_zero_size_falls_back_to_80x24(preview, pty):
    assert preview.terminal_size(Tty()) == (80, 24)
    assert preview.why_not_animated(Tty()) is None


def test_a_zero_size_falls_back_to_columns_and_lines_first(preview, pty, monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
    monkeypatch.setenv("LINES", "40")
    assert preview.terminal_size(Tty()) == (120, 40)
    monkeypatch.setenv("COLUMNS", "40")
    assert preview.why_not_animated(Tty()) == f"terminal is 40 columns wide; needs {logo.MIN_COLUMNS}"


def test_a_real_size_wins_over_the_environment(preview, pty, monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
    pty[0] = (100, 30)
    assert preview.terminal_size(Tty()) == (100, 30)


@pytest.mark.parametrize("size, reason", [((50, 30), f"terminal is 50 columns wide; needs {logo.MIN_COLUMNS}"),
                                          ((100, 5), f"terminal is 5 lines; needs {logo.MIN_LINES}")])
def test_a_real_size_that_is_too_small_still_refuses(preview, pty, size, reason):
    pty[0] = size
    assert preview.why_not_animated(Tty()) == reason


def test_the_logo_sees_the_fallback_size_and_animates(preview, pty):
    out = preview.Sized(Tty())
    assert logo.terminal_size(out) == (80, 24)
    show = logo.StartupLogo.for_terminal(out, oneshot=False, animations=True, env={"TERM": "xterm-256color"})
    assert show.mode == logo.ANIMATE
    pty[0] = (100, 30)  # read again each time: a resize is still seen
    assert logo.terminal_size(out) == (100, 30)


def test_snapshots_show_the_subtitle_falling_and_landing_without_a_terminal(preview):
    text = preview.snapshots(logo.HALO_STYLE, [0.48, 0.64, 6.0], colour=False)
    frames = text.split("--- ")[1:]
    assert [f.split("\n", 1)[0] for f in frames] == ["t=0.48s", "t=0.64s", "t=6.00s", "settled"]
    assert "\033" not in text
    grid_letters = set("".join(frames[0].split("\n")[1:1 + logo.ROWS])) - set(logo.HEX + " ")
    assert grid_letters, "no subtitle character falling through the grid early on"
    sub_row = frames[2].split("\n")[1 + logo.ROWS]
    assert logo.LOCK + " " + logo.SUBTITLE in sub_row  # all landed by then
    settled = frames[3].split("\n")
    assert logo.LOCK + " " + logo.SUBTITLE in settled[1 + logo.ROWS] and settled[2 + logo.ROWS] == "shh-code"


def test_snapshots_option_needs_no_terminal(preview, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["logo_preview.py", "--snapshots", "--at", "1.0"])
    assert preview.main() == 0
    out = capsys.readouterr().out
    assert out.startswith("halo=" + logo.HALO_STYLE) and "--- settled" in out
    monkeypatch.setattr("sys.argv", ["logo_preview.py", "--snapshots", "--at", "soon"])
    assert preview.main() == 2
