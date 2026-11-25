"""The light palette, used when COLORFGBG reports a light background: the user band's "›" accent and dim text
must reach WCAG 4.5:1, while dark terminals (and ones that report nothing) and NO_COLOR stay as they were."""
from __future__ import annotations

import io
import re

import pytest

from shh_code import activity, ui
from shh_code.status import StatusLine

LIGHT = {"COLORFGBG": "0;15"}
DARK = {"COLORFGBG": "15;0"}
WHITE = (255, 255, 255)


def xterm_rgb(n: int) -> tuple[int, int, int]:
    """The RGB of xterm-256 colour `n` (the 6x6x6 cube or the grey ramp; the 16 basic ones are not used here)."""
    if n >= 232:
        v = 8 + 10 * (n - 232)
        return v, v, v
    n -= 16
    steps = [0, 95, 135, 175, 215, 255]
    return steps[n // 36], steps[n // 6 % 6], steps[n % 6]


def luminance(rgb: tuple[int, int, int]) -> float:
    def lin(c: int) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def colour_of(sgr: str) -> int:
    return int(re.search(r"38;5;(\d+)", sgr).group(1))


def band_of(sgr: str) -> int:
    return int(re.search(r"48;5;(\d+)", sgr).group(1))


def test_the_light_accent_reads_on_the_light_band_and_the_dark_one_is_unchanged():
    band = xterm_rgb(band_of(ui.BAND_LIGHT))
    assert ui.ACCENT_LIGHT == "\033[1;38;5;25m"
    assert contrast(xterm_rgb(colour_of(ui.ACCENT_LIGHT)), band) >= 4.5
    assert contrast(xterm_rgb(colour_of(ui.ACCENT)), band) < 2  # why 75 had to go on the light band
    assert ui.ACCENT == "\033[1;38;5;75m"  # dark mode keeps its sky blue
    light = ui.user_block("hello", 40, True, light=True)
    dark = ui.user_block("hello", 40, True, light=False)
    assert ui.ACCENT_LIGHT + ui.USER_BAR in light and ui.ACCENT not in light
    assert ui.ACCENT + ui.USER_BAR in dark and ui.ACCENT_LIGHT not in dark
    assert "\033" not in ui.user_block("hello", 40, False, light=True)  # no colour: unchanged


def test_dim_is_an_explicit_grey_on_a_light_background_only():
    assert activity.DIM_LIGHT == "\033[38;5;242m"
    assert contrast(xterm_rgb(colour_of(activity.DIM_LIGHT)), WHITE) >= 4.5
    assert activity.dim(LIGHT) == activity.DIM_LIGHT
    assert activity.dim({"COLORFGBG": "0;7"}) == activity.DIM_LIGHT
    assert activity.dim(DARK) == activity.DIM == "\033[2m"
    assert activity.dim({}) == "\033[2m"  # nothing reported: as before


class Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.mark.parametrize(("env", "want"), [(LIGHT, "\033[38;5;242m"), (DARK, "\033[2m"), ({}, "\033[2m")])
def test_ui_dim_text_banner_rows_and_notes_follow_the_background(monkeypatch, env, want):
    monkeypatch.delenv("COLORFGBG", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out, err = Tty(), Tty()
    u = ui.UI(out=out, err=err, color=True, status=StatusLine(err, enabled=False), markdown=False)
    assert u.style("label", "dim") == want + "label" + ui.RESET
    u.rows([[("  ", None), ("sandbox", "dim"), ("  on", None)]])  # a banner settings row: its label
    assert want + "sandbox" in out.getvalue()
    u.note("a note")
    assert err.getvalue().startswith(want + "a note")
    other = "\033[2m" if want != "\033[2m" else "\033[38;5;242m"
    assert other not in out.getvalue() + err.getvalue()


def test_no_color_stays_plain_on_a_light_background(monkeypatch):
    monkeypatch.setenv("COLORFGBG", "0;15")
    out, err = Tty(), Tty()
    u = ui.UI(out=out, err=err, color=False, status=StatusLine(err, enabled=False), markdown=False)
    assert u.style("label", "dim") == "label"
    u.rows([[("sandbox", "dim")]])
    assert "\033" not in out.getvalue()


@pytest.mark.parametrize(("env", "want", "not_want"), [(LIGHT, "\033[38;5;242m", "\033[2m"),
                                                    (DARK, "\033[2m", "\033[38;5;242m")])
def test_the_status_line_follows_the_background(monkeypatch, env, want, not_want):
    from shh_code.backends.base import ATTEST

    monkeypatch.setenv("COLORFGBG", env["COLORFGBG"])
    stream = Tty()
    st = StatusLine(stream, enabled=True, color=True, animate=False, animations=False)
    st.set(ATTEST, "checking", None)
    assert want + "\u2022 Attesting enclave" in stream.getvalue() and not_want not in stream.getvalue()


def _inline_code(env: dict) -> str:
    from shh_code.markdown import make_console, render_block

    return render_block(make_console(io.StringIO(), 60, env=env), "run `ls -l` here")


def test_inline_code_is_dark_on_light_grey_on_a_light_background():
    rendered = _inline_code(LIGHT)
    m = re.search(r"\x1b\[([0-9;]*)mls -l", rendered)
    assert m, repr(rendered)
    params = m.group(1)
    fg = int(re.search(r"38;5;(\d+)", params).group(1))
    bg = int(re.search(r"48;5;(\d+)", params).group(1))
    assert contrast(xterm_rgb(fg), xterm_rgb(bg)) >= 4.5
    assert ";36;" not in f";{params};" and ";40;" not in f";{params};"  # not rich's cyan on black


@pytest.mark.parametrize("env", [DARK, {}])
def test_inline_code_keeps_rich_style_elsewhere(env):
    assert "\x1b[1;36;40mls -l" in _inline_code(env)


def test_inline_code_stays_plain_under_no_color(monkeypatch):
    monkeypatch.setenv("COLORFGBG", "0;15")
    monkeypatch.setenv("NO_COLOR", "1")
    out = Tty()
    u = ui.UI(out=out, err=Tty(), color=False, status=StatusLine(Tty(), enabled=False))
    u.reply("run `ls -l` here\n")
    u.end_reply()
    assert "\033" not in out.getvalue() and "ls -l" in out.getvalue()
