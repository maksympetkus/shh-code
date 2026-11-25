"""The startup logo (logo.py): hex rain over the logo while the startup attestation runs, the hidden SHH
pattern lighting up cell by cell with the attestation steps, the settled and the failed frame, the
fallbacks and the cleanup after Ctrl-C.
A fake clock and a fake terminal stream throughout; no real terminal, no network."""
import io
import random
import re
import threading
import time
from types import SimpleNamespace

import pytest

from shh_code import cli, logo, settings
from shh_code.backends.base import ATTEST, MODELS, BackendError, VerificationError
from shh_code.status import StatusLine
from shh_code.ui import UI

ESC = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# the default style, "bold": the animation's lit cells in bold muted green text, and the word in the still logo
# in bold final green text, never on a background (dark background, the default)
GREEN = logo.BOLD_LIT[256, False]
WORD = logo.BOLD_WORD_STYLE[256, False]
GREY = logo.GREY[256, False]  # the rest of the still logo
UP = f"\033[{logo.ROWS + 2}A"  # the cursor-up in front of every frame after the first (grid, subtitle, step)


class FakeTTY(io.StringIO):
    def __init__(self, columns=80, lines=24, tty=True):
        super().__init__()
        self.size = (columns, lines)
        self._tty = tty

    def isatty(self):
        return self._tty


def plain(text):
    return ESC.sub("", text).replace("\r", "")


def make(mode=logo.ANIMATE, stream=None, **kw):
    stream = stream if stream is not None else FakeTTY()
    t = [0.0]
    kw.setdefault("threaded", False)
    show = logo.StartupLogo(stream, mode, clock=lambda: t[0], rng=random.Random(7), **kw)
    return show, stream, t


def has_wordmark(text):
    """Whether `text` holds the settled logo's last row: the wordmark alone on its line (no tagline any more)."""
    return "shh-code" in plain(text).split("\n")


def last_frame(out):
    return out.split(UP)[-1]


def chars(frame, skip=()):
    """{(row, column): (char, SGR escape in force)} for the non-blank characters of a frame's grid rows, by
    display column (the lock counts two), leaving out the (row, column) positions in `skip`."""
    grid = {}
    for r, line in enumerate(frame.split("\n")[:logo.ROWS]):
        col, cur, i = 0, "", 0
        while i < len(line):
            m = ESC.match(line, i)
            if m:
                if m.group().endswith("m"):
                    cur = "" if m.group() == logo.RESET else m.group()
                i = m.end()
                continue
            ch, i = line[i], i + 1
            if ch == "\r":
                continue
            if ch != " " and (r, col) not in skip:
                grid[(r, col)] = (ch, cur)
            col += logo.display_width(ch)
    return grid


def cells(frame, show=None):
    """{(row, hex cell): (one hex digit, SGR escape in force)} for the non-blank cells of a frame's grid. Every
    character must sit in a hex cell, one digit on every other column, never in the space after one. With a
    `show`, the subtitle characters falling through the grid in its last frame are left out."""
    grid = {}
    skip = show.last_fall if show is not None else ()
    for (r, col), (ch, style) in chars(frame, skip).items():
        cell, offset = divmod(col, 2)
        assert offset == 0, f"a character in the gap after a hex cell at row {r}, column {col}"
        grid[(r, cell)] = (ch, style)
    return grid


def sgr_params(text):
    """Every parameter of every SGR escape (ESC[...m) in `text`."""
    return [p for m in re.finditer(r"\x1b\[([0-9;]*)m", text) for p in (m.group(1) or "0").split(";")]


def assert_not_bold(text):
    """No bold anywhere: no SGR 1 on its own, and none hidden in a combined escape. Colour numbers such as
    38;5;71 are parsed as such, so their 1s do not count."""
    params, i = sgr_params(text), 0
    while i < len(params):
        if params[i] in ("38", "48") and i + 2 < len(params) and params[i + 1] == "5":
            i += 3
            continue
        assert params[i] != "1", f"bold in {text!r}"
        i += 1


def styled(frame, sgr, show=None):
    return {pos for pos, (_, s) in cells(frame, show).items() if s == sgr}


def hidden(show):
    """The hex cells covered by subtitle characters falling through the grid in `show`'s last frame."""
    return {(r, col // 2) for (r, c), ch in show.last_fall.items()
            for col in range(c, c + logo.display_width(ch)) if col % 2 == 0}


def land_all(show, t):
    """Move the fake clock on until every released subtitle character has landed."""
    t[0] += logo.FALL_TIME + logo.FALL_GAP * len(show.sub_order) + 1


def phrase(row, text):
    """The part of a plain subtitle row where `text` sits when centred under the word (logo.subtitle_offset):
    everything before it is single-width background, so the string index is the display column."""
    start = logo.subtitle_offset(text)
    return row[start:start + len(text)]


def assert_ascii(text):
    """Printable ASCII but for the subtitle's lock, which a UTF-8 stream (StringIO counts as one) may carry."""
    assert all(ord(ch) < 128 or ch == logo.LOCK for ch in text), "non-ASCII output"


# ------------------------------------------------------------------ the hidden word

def test_the_mask_spells_shh_on_single_hex_cells_centred_in_the_grid():
    assert logo.mask_art() == [
        "...............................",
        ".........###.#..#.#..#.........",
        "........#....#..#.#..#.........",
        ".........##..####.####.........",
        "...........#.#..#.#..#.........",
        "........###..#..#.#..#.........",
        "...............................",
    ]
    assert all(0 <= c < logo.CELLS for _, c in logo.MASK)
    assert logo.CELL_COLS == [2 * c for c in range(logo.CELLS)]  # "7 f 3 a": one digit and a space per cell
    assert logo.ROWS <= 8 and logo.WIDTH == 61 < logo.MIN_COLUMNS == 62


@pytest.mark.parametrize("ok", [True, False])
@pytest.mark.parametrize("colour", [True, False])
def test_every_row_fits_in_62_columns(ok, colour):
    show, _, _ = make(logo.STATIC if colour else logo.PLAIN, colour=colour)
    for ln in show.static_lines(ok, colour=colour):
        assert len(plain(ln)) <= logo.WIDTH < 62


def test_animation_frames_are_single_hex_cells_too():
    show, stream, t = make()
    show.start()
    for n in range(4):
        t[0] += 0.3
        show.on_status(ATTEST, f"step {n}")
        grid = cells(last_frame(stream.getvalue()), show)  # asserts the hex-cell layout
        assert grid and all(len(d) == 1 and d in logo.HEX for d, _ in grid.values())
    show.stop(True)


def letter_of(cell):
    """0, 1 or 2: which letter of SHH a pattern cell belongs to."""
    return (cell[1] - 8) // 5


def test_progress_lights_more_cells_monotonically_in_random_order():
    show, stream, t = make()
    show.start()
    before, counts = set(), []
    for n in range(1, logo.ATTEST_STEPS + 1):
        t[0] += 0.1
        show.on_status(ATTEST, f"step {n}")
        now = show.lit_cells()
        assert before <= now and now <= logo.MASK
        # lit cells green, and nothing else (but where a falling subtitle character covers one)
        assert styled(last_frame(stream.getvalue()), GREEN, show) == now - hidden(show)
        counts.append(len(now))
        before = now
    assert counts == sorted(counts) and counts[0] > 0 and counts[-1] == len(logo.MASK)
    assert len({letter_of(c) for c in show.order[:6]}) == 3  # spread over the letters, not one by one
    assert show.order != sorted(logo.MASK, key=lambda rc: (letter_of(rc), rc))
    other = logo.StartupLogo(FakeTTY(), logo.ANIMATE, rng=random.Random(8), threaded=False)
    assert other.order != show.order
    show.stop(True)


def test_pattern_cells_are_ordinary_changing_hex_never_letters():
    show, stream, t = make(steps=1)
    show.start()
    show.on_status(ATTEST, "all lit")
    assert show.lit_cells() == logo.MASK
    land_all(show, t)  # the subtitle down on its row: nothing falls over the word any more
    seen = {c: set() for c in logo.MASK}
    for _ in range(8):
        t[0] += 0.1
        show._draw_frame()
        frame = last_frame(stream.getvalue())
        grid = cells(frame, show)
        for c in logo.MASK:
            digit, _ = grid[c]  # a lit cell always shows something
            assert len(digit) == 1 and digit in logo.HEX
            seen[c].add(digit)
        assert all(set(b) <= set(logo.HEX) for b, _ in grid.values())  # the whole grid is hex: no S, no H
    assert sum(len(v) > 1 for v in seen.values()) > len(logo.MASK) * 3 // 4  # they keep changing
    show.stop(True)
    final = cells(last_frame(stream.getvalue()))
    assert all(set(b) <= set(logo.HEX) for b, _ in final.values())  # the default has no ring: hex throughout


def test_lit_cells_are_a_muted_green_while_animating():
    assert logo.LIT == {256: "\033[38;5;65m", 16: "\033[32m"}  # 65: a shade below the final 71
    for depth in (256, 16):
        show, stream, t = make(depth=depth, halo="dots")  # the ringed styles; the default: test_bold_*
        show.start()
        for n in range(logo.ATTEST_STEPS - 1):
            t[0] += 0.1
            show.on_status(ATTEST, f"step {n}")
        frames = stream.getvalue()
        assert styled(last_frame(frames), logo.LIT[depth], show) == show.lit_cells()
        if depth == 256:  # 16 colours have no shade between them: lit and final are the same green
            assert logo.WORD_STYLE[depth, False] not in frames  # the final green comes only at the end
        show.stop(True)


@pytest.mark.parametrize("depth, light, word, grey", [
    (256, False, "\033[38;5;71m", "\033[2;38;5;239m"),  # faint grey: see test_faint_keeps_the_green_strongest
    (256, True, "\033[38;5;28m", "\033[38;5;251m"),
    (16, False, "\033[32m", "\033[2;90m"),  # faint: an undetected background may be white
    (16, True, "\033[32m", "\033[90m"),
])
@pytest.mark.parametrize("mode", [logo.ANIMATE, logo.STATIC])
def test_the_final_frame_is_medium_green_never_bold_over_sparse_grey(depth, light, word, grey, mode):
    assert logo.WORD_STYLE[depth, light] == word and logo.GREY[depth, light] == grey
    show, stream, t = make(mode, depth=depth, light=light, halo="dots")  # the ringed look
    show.start()
    for n in range(3):
        t[0] += 0.1
        show.on_status(ATTEST, f"step {n}")
    show.stop(True)
    final = last_frame(stream.getvalue())
    grid = cells(final)
    assert styled(final, word) == logo.MASK  # the whole word in the final green
    assert_not_bold(final)  # emphasis by contrast, not by weight
    assert styled(final, logo.HALO[depth, light]) == logo.HALO_CELLS  # ringed by the halo
    rest = set(grid) - logo.MASK - logo.HALO_CELLS
    assert rest and styled(final, grey) == rest  # everything else grey
    free = logo.ROWS * logo.CELLS - len(logo.MASK) - len(logo.HALO_CELLS)
    assert len(rest) < 0.5 * free  # and sparse


def test_light_background_comes_from_colorfgbg():
    env = {"TERM": "xterm-256color"}
    dark = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True, env=env)
    light = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True,
                                          env={**env, "COLORFGBG": "0;15"})
    other = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True,
                                          env={**env, "COLORFGBG": "15;0"})
    assert (dark.word_style, dark.grey) == (logo.WORD_STYLE[256, False], logo.GREY[256, False])
    assert (light.word_style, light.grey) == (logo.WORD_STYLE[256, True], logo.GREY[256, True])
    assert other.word_style == logo.WORD_STYLE[256, False]  # a dark background, or no idea: the dark-safe choice


def test_repeated_and_foreign_reports_do_not_count_as_steps():
    show, _, _ = make()
    show.start()
    show.on_status(ATTEST, "fetching")
    show.on_status(ATTEST, "fetching")
    show.on_status(MODELS, "")
    show.on_status(ATTEST, "")
    assert show.steps == 1
    show.stop(True)


def test_rain_moves_with_the_clock():
    show, stream, t = make()
    show.start()
    show.on_status(ATTEST, "a")
    first = plain(last_frame(stream.getvalue()))
    t[0] += 0.5
    show.on_status(ATTEST, "b")
    second = plain(last_frame(stream.getvalue()))
    assert first != second
    show.stop(True)


def test_frames_come_from_the_thread_while_attestation_runs():
    show, stream, _ = make(threaded=True)
    ticks = iter([False, False, False])
    gate = threading.Event()

    def wait(timeout):
        v = next(ticks, None)
        if v is None:
            gate.set()
            return show._stop.wait()
        return v

    show._wait = wait
    show.start()
    assert gate.wait(5)
    assert show.frames == 3
    show.stop(True)
    assert not show._thread.is_alive()
    out = stream.getvalue()
    assert has_wordmark(out) and out.endswith(logo.SHOW_CURSOR)


# ------------------------------------------------------------------ endings

def test_success_settles_fully_lit_with_the_subtitle_and_wordmark():
    show, stream, t = make()
    show.start()
    for n in range(5):
        t[0] += 0.1
        show.on_status(ATTEST, f"step {n}")
    assert show.lit_cells() != logo.MASK
    show.stop(True)
    final = last_frame(stream.getvalue())
    lines = plain(final).split("\n")
    assert phrase(lines[logo.ROWS], logo.SUBTITLE) == logo.SUBTITLE  # make() passes utf8=False: no lock
    assert lines[logo.ROWS + 1] == "shh-code"
    assert styled(final, WORD) == logo.MASK  # everything lit at the end, on the final green
    assert GREEN not in final
    assert set(cells(final)) >= logo.MASK
    grid = cells(final)  # the default has no ring: hex everywhere, bold only on the word
    assert all(ch in logo.HEX for ch, _ in grid.values())
    assert {pos for pos, (_, s) in grid.items() if is_bold(s)} == logo.MASK
    assert final.endswith(logo.SHOW_CURSOR)
    assert_ascii(stream.getvalue())


@pytest.mark.parametrize("seed", range(5))
def test_no_color_marks_the_word_by_case_only(seed):
    show = logo.StartupLogo(FakeTTY(), logo.PLAIN, rng=random.Random(seed), threaded=False, colour=False)
    show.stop(True)
    out = show.stream.getvalue()
    assert "\033" not in out and out.endswith("\nshh-code\n")
    grid = cells(out)
    assert set(grid) >= logo.MASK
    for pos, (digit, _) in grid.items():
        if pos in logo.MASK:  # an uppercase letter, so the case shows
            assert digit in "ABCDEF"
        elif pos in logo.HALO_CELLS:  # the halo, as plain dots
            assert digit == "."
        else:
            assert digit in logo.HEX
    rest = set(grid) - logo.MASK - logo.HALO_CELLS
    free = logo.ROWS * logo.CELLS - len(logo.MASK) - len(logo.HALO_CELLS)
    assert len(rest) < 0.35 * free  # sparser still around the word


def test_a_failure_before_any_step_still_scatters_red():
    show, stream, t = make()
    show.start()
    assert show.lit == 0
    show.stop(False)
    final = last_frame(stream.getvalue())
    assert len(styled(final, logo.RED)) == len(logo.MASK) // 4 > 0
    assert not has_wordmark(final)


def test_failure_turns_the_lit_cells_red_and_scatters_them_without_the_tagline():
    show, stream, t = make()
    show.start()
    for n in range(6):
        t[0] += 0.1
        show.on_status(ATTEST, f"step {n}")
    lit = show.lit_cells()
    show.stop(False)
    final = last_frame(stream.getvalue())
    text = plain(final)
    red = styled(final, logo.RED)
    assert len(red) == len(lit) > 0
    assert not red <= logo.MASK and red != lit  # the word dissolves
    assert not styled(final, GREEN) and GREEN not in final
    assert "shh-code" not in text
    assert set(text) <= set(logo.HEX + " \n")
    assert final.endswith(logo.RESET + logo.SHOW_CURSOR)
    assert_ascii(stream.getvalue())


def test_already_done_draws_the_static_frame_only():
    show, stream, _ = make(threaded=True)
    show._wait = lambda timeout: show._stop.wait()  # no tick before the attestation is over
    show.start()
    show.stop(True)
    out = stream.getvalue()
    assert show.frames == 0
    assert logo.HIDE_CURSOR not in out and UP not in out
    lines = plain(out).splitlines()
    assert len(lines) == logo.ROWS + 2 and lines[-1] == "shh-code"
    assert phrase(lines[-2], logo.SUBTITLE) == logo.SUBTITLE
    assert styled(out, WORD) == logo.MASK


def test_stop_is_idempotent():
    show, stream, _ = make()
    show.start()
    show.stop(True)
    once = stream.getvalue()
    show.stop(False)
    assert stream.getvalue() == once


def test_interrupt_shows_the_cursor_and_resets_colours():
    show, stream, t = make()
    show.start()
    show.on_status(ATTEST, "x")
    show.stop(False, interrupted=True)
    out = stream.getvalue()
    assert out.endswith(logo.RESET + logo.SHOW_CURSOR)
    assert out.endswith("\n" + logo.RESET + logo.SHOW_CURSOR)  # the cursor is below the logo
    assert not has_wordmark(out)


# ------------------------------------------------------------------ fallbacks

@pytest.mark.parametrize("kw, mode", [
    (dict(oneshot=True), logo.OFF),
    (dict(tty=False), logo.OFF),
    (dict(no_color=True), logo.PLAIN),
    (dict(animations=False), logo.STATIC),
    (dict(lines=6), logo.STATIC),
    (dict(columns=61), logo.WORDMARK),
    (dict(columns=61, no_color=True), logo.WORDMARK),
    (dict(), logo.ANIMATE),
])
def test_choose_mode(kw, mode):
    base = dict(oneshot=False, tty=True, no_color=False, animations=True, columns=80, lines=24)
    assert logo.choose_mode(**{**base, **kw}) == mode


def test_plain_has_no_escape_codes_at_all():
    show, stream, _ = make(logo.PLAIN)
    show.start()
    show.on_status(ATTEST, "x")
    show.stop(True)
    out = stream.getvalue()
    assert "\033" not in out and show.frames == 0
    assert has_wordmark(out)
    show, stream, _ = make(logo.PLAIN)
    show.stop(False)
    assert "\033" not in stream.getvalue() and not has_wordmark(stream.getvalue())


def test_static_is_coloured_but_never_animates():
    show, stream, _ = make(logo.STATIC, threaded=True)
    show.start()
    show.on_status(ATTEST, "x")
    show.stop(True)
    assert show.frames == 0 and show._thread is None
    assert styled(stream.getvalue(), WORD) == logo.MASK


def test_narrow_terminal_gets_a_one_line_wordmark():
    show, stream, _ = make(logo.WORDMARK, stream=FakeTTY(columns=40), columns=40)
    show.start()
    show.stop(True)
    assert plain(stream.getvalue()) == "shh-code\n" + logo.SUBTITLE + "\n"  # the subtitle on a line of its own
    show, stream, _ = make(logo.WORDMARK, stream=FakeTTY(columns=60), columns=60, colour=False, utf8=True)
    show.stop(True)
    assert stream.getvalue() == "shh-code\n" + logo.LOCK + " " + logo.SUBTITLE + "\n"


def test_for_terminal_reads_the_stream_and_environment():
    env = {"TERM": "xterm-256color"}
    assert logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True, env=env).mode == logo.ANIMATE
    assert logo.StartupLogo.for_terminal(FakeTTY(tty=False), oneshot=False, animations=True, env=env).mode == logo.OFF
    nc = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True, env={**env, "NO_COLOR": "1"})
    assert nc.mode == logo.PLAIN and not nc.colour
    assert logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=False, env=env).mode == logo.STATIC
    narrow = logo.StartupLogo.for_terminal(FakeTTY(columns=50), oneshot=False, animations=True, env=env)
    assert narrow.mode == logo.WORDMARK
    assert logo.StartupLogo.for_terminal(FakeTTY(), oneshot=True, animations=None, env=env).mode == logo.OFF
    sixteen = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True, env={"TERM": "xterm"})
    assert sixteen.lit_style == logo.BOLD_LIT[16, False]
    assert sixteen.pattern_style == logo.BOLD_WORD_STYLE[16, False] == "\033[1;32m"
    assert sixteen.word_style == logo.WORD_STYLE[16, False]  # the one-line wordmark keeps the plain green


def test_step_labels_are_forced_to_ascii():
    show, stream, _ = make()
    show.start()
    show.on_status(ATTEST, "fetching attestation from höst…")
    show.stop(True)
    assert_ascii(stream.getvalue())


# ------------------------------------------------------------------ the CLI around it

class FakeBackend:
    name = "tinfoil"

    def __init__(self, steps=13, result="ok"):
        self.on_status = None
        self.steps, self.result = steps, result

    def attest(self, model):
        for n in range(self.steps):
            self.on_status(ATTEST, f"check {n}", None)
        if self.result == "verify":
            raise VerificationError("quote signature does not verify")
        if self.result == "backend":
            raise BackendError("no enclave could be reached")
        if self.result == "interrupt":
            raise KeyboardInterrupt
        return SimpleNamespace(ok=self.result == "ok")


def cli_ui():
    out, err = FakeTTY(), FakeTTY()
    status = StatusLine(err, enabled=True, animate=False, animations=True)
    return UI(out=out, err=err, color=True, status=status, markdown=False), out, err


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr(settings, "animations_enabled", lambda: True)


ARGS = dict(prompt=None, list_models=False, no_animations=False)


def test_cli_success_animates_then_settles(terminal):
    ui, out, err = cli_ui()
    backend = FakeBackend()
    ui_listener = ui.set_status
    backend.on_status = ui_listener
    report = cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False)
    assert report.ok
    assert backend.on_status is ui_listener  # the logo's listener is taken off again
    assert ui.status._paused == 0 and ui.status.phase == "idle"
    text = out.getvalue()
    assert text.count(UP) == 13 and has_wordmark(text)
    assert ("attest", "check 12") in list(ui.status.history)  # the status line still heard every step
    assert_ascii(text)



def test_cli_terminal_gone_while_settling_is_not_a_traceback(terminal, monkeypatch):
    """The final frame cannot be written (the terminal went away): the logo is skipped, the attestation's
    result stands and the run carries on with its normal output."""
    def gone(self, ok):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(logo.StartupLogo, "_final", gone)
    ui, out, err = cli_ui()
    backend = FakeBackend()
    backend.on_status = ui.set_status
    report = cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False)
    assert report.ok
    assert backend.on_status == ui.set_status and ui.status._paused == 0

@pytest.mark.parametrize("result, code", [("verify", cli.EXIT_VERIFY), ("backend", cli.EXIT_INCOMPLETE)])
def test_cli_failure_scrambles_then_prints_the_usual_error(terminal, result, code):
    ui, out, err = cli_ui()
    backend = FakeBackend(steps=6, result=result)
    backend.on_status = ui.set_status
    assert cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False) == code
    final = last_frame(out.getvalue())
    assert logo.RED in final and not has_wordmark(final)
    assert ("ATTESTATION FAILED" if result == "verify" else "attestation request failed") in err.getvalue()


def test_cli_ctrl_c_cleans_up_and_propagates(terminal):
    ui, out, err = cli_ui()
    backend = FakeBackend(steps=5, result="interrupt")
    backend.on_status = ui.set_status
    with pytest.raises(KeyboardInterrupt):
        cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False)
    assert out.getvalue().endswith("\n" + logo.RESET + logo.SHOW_CURSOR)
    assert ui.status._paused == 0
    assert backend.on_status == ui.set_status


@pytest.mark.parametrize("args", [dict(prompt="hi"), dict(list_models=True)])
def test_cli_no_logo_with_p_or_list_models(terminal, args):
    ui, out, err = cli_ui()
    backend = FakeBackend()
    backend.on_status = ui.set_status
    assert cli.attest_with_logo(SimpleNamespace(**{**ARGS, **args}), backend, ui, "m", threaded=False).ok
    assert out.getvalue() == ""


def test_cli_no_animations_flag_gives_the_static_logo(terminal):
    ui, out, err = cli_ui()
    backend = FakeBackend()
    backend.on_status = ui.set_status
    cli.attest_with_logo(SimpleNamespace(**{**ARGS, "no_animations": True}), backend, ui, "m", threaded=False)
    text = out.getvalue()
    assert UP not in text and logo.HIDE_CURSOR not in text and styled(text, WORD) == logo.MASK


def test_cli_not_a_terminal_gets_no_logo(terminal):
    out, err = FakeTTY(tty=False), FakeTTY(tty=False)
    ui = UI(out=out, err=err, status=StatusLine(err, enabled=False), markdown=False)
    backend = FakeBackend()
    backend.on_status = ui.set_status
    cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False)
    assert out.getvalue() == ""


def test_cli_no_color_gets_the_plain_logo(terminal, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    ui, out, err = cli_ui()
    backend = FakeBackend()
    backend.on_status = ui.set_status
    cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False)
    assert "\033" not in out.getvalue() and has_wordmark(out.getvalue())
    grid = cells(out.getvalue())
    assert all(grid[c][0] in "ABCDEF" for c in logo.MASK)


# ------------------------------------------------------------------ Ctrl-C inside stop(), resizing

def paused_make(**kw):
    events = []

    class Pause:
        def __enter__(self):
            events.append("pause")

        def __exit__(self, *exc):
            events.append("resume")

    show, stream, t = make(pause=Pause, idle=lambda: events.append("idle"), **kw)
    return show, stream, t, events


def test_ctrl_c_while_joining_the_frame_thread_still_cleans_up():
    show, stream, t, events = paused_make()
    show.start()
    show.on_status(ATTEST, "x")

    def join():
        raise KeyboardInterrupt
    show._thread = SimpleNamespace(join=join)
    with pytest.raises(KeyboardInterrupt):
        show.stop(True)
    assert stream.getvalue().endswith(logo.RESET + logo.SHOW_CURSOR)
    assert events == ["pause", "idle", "resume"] and not show._running
    show.stop(True)  # idempotent afterwards too
    assert events == ["pause", "idle", "resume"]


def test_ctrl_c_while_writing_the_final_frame_still_cleans_up():
    show, stream, t, events = paused_make()
    show.start()
    show.on_status(ATTEST, "x")
    real = show._write

    def write(text):
        if has_wordmark(text):  # the final frame
            raise KeyboardInterrupt
        real(text)
    show._write = write
    with pytest.raises(KeyboardInterrupt):
        show.stop(True)
    assert stream.getvalue().endswith(logo.RESET + logo.SHOW_CURSOR)
    assert events == ["pause", "idle", "resume"]


def test_cli_ctrl_c_after_a_passing_attestation_releases_the_status_line(terminal, monkeypatch):
    ui, out, err = cli_ui()
    backend = FakeBackend()
    backend.on_status = ui.set_status

    def final(self, ok):
        raise KeyboardInterrupt
    monkeypatch.setattr(logo.StartupLogo, "_final", final)
    with pytest.raises(KeyboardInterrupt):
        cli.attest_with_logo(SimpleNamespace(**ARGS), backend, ui, "m", threaded=False)
    assert out.getvalue().endswith(logo.RESET + logo.SHOW_CURSOR)
    assert ui.status._paused == 0 and ui.status.phase == "idle"
    assert backend.on_status == ui.set_status


def test_terminal_narrowed_mid_animation_falls_back_to_the_wordmark():
    show, stream, t = make()
    show.start()
    show.on_status(ATTEST, "one")
    show.on_status(ATTEST, "two")
    assert show.frames == 2
    stream.size = (40, 24)  # too narrow for the logo
    show.on_status(ATTEST, "three")
    assert show.frames == 2 and show.mode == logo.WORDMARK
    erased = stream.getvalue()
    assert erased.endswith(f"\033[{logo.ROWS + 2}A\r\033[J")  # the block (grid, subtitle, step) is gone
    show.on_status(ATTEST, "four")
    assert stream.getvalue() == erased  # no more frames
    show.stop(True)
    tail = stream.getvalue()[len(erased):]
    assert plain(tail).strip() == "shh-code\n" + logo.SUBTITLE
    assert tail.endswith("\n" + logo.RESET + logo.SHOW_CURSOR) and "you're the user" not in tail


# ------------------------------------------------------------------ the halo around the word

def test_halo_cells_are_exactly_the_8_neighbourhood_of_the_word():
    expected = {(r, c) for r in range(logo.ROWS) for c in range(logo.CELLS) if (r, c) not in logo.MASK
                and any(abs(r - mr) <= 1 and abs(c - mc) <= 1 for mr, mc in logo.MASK)}
    assert logo.HALO_CELLS == expected and not logo.HALO_CELLS & logo.MASK
    assert not logo.PAD_CELLS & (logo.MASK | logo.HALO_CELLS)
    assert all(any(abs(r - hr) <= 1 and abs(c - hc) <= 1 for hr, hc in logo.HALO_CELLS)
               for r, c in logo.PAD_CELLS)
    assert logo.HALO_STYLE == "bold"  # the default: the word in bold green, no ring


def halo_frame(halo, *, utf8, colour=True, ok=True):
    show, _, _ = make(logo.STATIC if colour else logo.PLAIN, colour=colour, utf8=utf8, halo=halo)
    return "\n".join(show.static_lines(ok, colour=colour)) + "\n"


@pytest.mark.parametrize("colour", [True, False])
@pytest.mark.parametrize("halo, utf8, char", [
    ("dots", False, "."), ("dots", True, "."),
    ("ring", False, ":"), ("ring", True, ":"),
    ("unicode", False, "."), ("unicode", True, "·"),
])
def test_final_frame_rings_the_word_with_the_halo(halo, utf8, char, colour):
    frame = halo_frame(halo, utf8=utf8, colour=colour)
    grid = cells(frame)
    assert {pos for pos, (ch, _) in grid.items() if ch == char} == logo.HALO_CELLS
    assert all(grid[pos][0] in (logo.HEX if colour else "ABCDEF") for pos in logo.MASK)
    rest = set(grid) - logo.MASK - logo.HALO_CELLS
    assert all(grid[pos][0] in logo.HEX for pos in rest)  # random hex beyond the halo, as before
    if halo == "ring":
        assert not rest & logo.PAD_CELLS  # a blank clearing outside the ring
    if colour:
        assert styled(frame, logo.HALO[256, False]) == logo.HALO_CELLS
        assert_not_bold(frame)
    else:
        assert "\033" not in frame
    if not utf8:
        assert_ascii(frame)


def test_no_halo_on_failure_or_while_animating_or_when_off():
    failed = cells(halo_frame("dots", utf8=True, ok=False))
    assert all(ch in logo.HEX for ch, _ in failed.values())
    off = cells(halo_frame("none", utf8=True))
    assert all(ch in logo.HEX for ch, _ in off.values())
    show, stream, t = make(steps=1)
    show.start()
    show.on_status(ATTEST, "all lit")
    t[0] += 0.1
    show._draw_frame()
    assert all(ch in logo.HEX for ch, _ in cells(stream.getvalue()).values())
    show.stop(True)


def test_unicode_halo_follows_the_streams_encoding():
    class Latin1(FakeTTY):
        encoding = "latin-1"

    class Utf8(FakeTTY):
        encoding = "utf-8"

    env = {"TERM": "xterm-256color", "LANG": "en_US.UTF-8"}
    assert not logo.StartupLogo.for_terminal(Latin1(), oneshot=False, animations=False, env=env).utf8
    assert logo.StartupLogo.for_terminal(Utf8(), oneshot=False, animations=False, env=env).utf8


def _contrast(n, background):
    """WCAG contrast of xterm-256 colour n against an sRGB background (r, g, b)."""
    def rgb(n):
        if n >= 232:
            return (8 + 10 * (n - 232),) * 3
        n -= 16
        levels = (0, 95, 135, 175, 215, 255)
        return levels[n // 36], levels[n // 6 % 6], levels[n % 6]

    def lum(c):
        lin = [x / 255 / 12.92 if x <= 10 else ((x / 255 + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    a, b = sorted((lum(rgb(n)), lum(background)))
    return (b + 0.05) / (a + 0.05)


def _faint(n, background):
    """xterm-256 colour n drawn faint the usual way, blended half way towards the background."""
    def rgb(n):
        if n >= 232:
            return (8 + 10 * (n - 232),) * 3
        n -= 16
        levels = (0, 95, 135, 175, 215, 255)
        return levels[n // 36], levels[n // 6 % 6], levels[n % 6]

    return tuple(round((x + y) / 2) for x, y in zip(rgb(n), background, strict=True))


def _contrast_rgb(c, background):
    def lum(c):
        lin = [x / 255 / 12.92 if x <= 10 else ((x / 255 + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    a, b = sorted((lum(c), lum(background)))
    return (b + 0.05) / (a + 0.05)


def test_halo_colours_sit_between_word_and_rest_where_they_can():
    black, dark, white = (0, 0, 0), (30, 30, 30), (255, 255, 255)
    # the plain colours (a terminal that ignores faint): on dark backgrounds green > halo > grey
    for bg in (black, dark):
        assert _contrast(71, bg) > _contrast(245, bg) > _contrast(239, bg)
    # a detected light background: green 28 > halo 248 > grey 251 on white, none of them faint
    assert _contrast(28, white) > _contrast(248, white) > _contrast(251, white)
    assert logo.HALO[256, False] == "\033[2;38;5;245m" and logo.HALO[256, True] == "\033[38;5;248m"
    assert logo.GREY[256, True] == "\033[38;5;251m" and logo.WORD_STYLE[256, False] == "\033[38;5;71m"


def test_faint_keeps_the_green_strongest_on_an_undetected_white_background():
    """macOS Terminal sets no COLORFGBG, so a white background gets the dark palette. Plain grey 239 would
    outshine green 71 there (8.3 against 2.7); drawn faint, rest and halo fade towards the white."""
    black, dark, white = (0, 0, 0), (30, 30, 30), (255, 255, 255)
    assert _contrast(239, white) > 8 > 3 > _contrast(71, white)  # the problem
    for bg in (black, dark):  # dark: still green > halo > rest, all three apart
        green, halo, rest = _contrast(71, bg), _contrast_rgb(_faint(245, bg), bg), _contrast_rgb(_faint(239, bg), bg)
        assert green > 2 * halo and halo > 1.4 * rest and rest > 1.3
    green, halo, rest = _contrast(71, white), _contrast_rgb(_faint(245, white), white), \
        _contrast_rgb(_faint(239, white), white)
    assert green > rest > halo  # white: the word strongest, the halo a lighter clearing around it
    # faint (SGR 2) on the rest and the halo only, never on the word (which is never bold either)
    assert logo.GREY[256, False].startswith("\033[2;") and logo.HALO[256, False].startswith("\033[2;")
    assert sgr_params(logo.WORD_STYLE[256, False])[0] != "2"
    # 16 colours, same reasoning: on an undetected (maybe white) background the rest and the halo are faint
    assert logo.GREY[16, False] == "\033[2;90m" and logo.HALO[16, False] == logo.DIM
    assert "2" not in sgr_params(logo.WORD_STYLE[16, False])


def test_unknown_halo_style_means_the_default():
    show, _, _ = make(logo.STATIC, halo="sparkles")
    assert show.halo == logo.HALO_STYLE == "bold" and show.halo_char() == ""
    off, _, _ = make(logo.STATIC, halo="none")
    assert off.halo_char() == ""


# ------------------------------------------------------------------ the "bold" and "random" halo styles

def is_bold(style):
    """Whether an SGR escape turns bold on (colour numbers such as 38;5;71 parsed as such)."""
    params, i = sgr_params(style), 0
    while i < len(params):
        if params[i] in ("38", "48") and i + 2 < len(params) and params[i + 1] == "5":
            i += 3
            continue
        if params[i] == "1":
            return True
        i += 1
    return False


def animate_all_lit(halo, frames=1, **kw):
    """An animated logo with every pattern cell lit, `frames` more frames drawn: (logo, stream, {frame number:
    its grid}). Unthreaded, the step report draws a frame of its own first."""
    show, stream, t = make(steps=1, halo=halo, **kw)
    show.start()
    show.on_status(ATTEST, "all lit")
    land_all(show, t)  # the subtitle down on its row, out of the ring's way
    grids = {}
    for _ in range(frames):
        t[0] += logo.TICK
        number = show.frames
        show._draw_frame()
        grids[number] = cells(last_frame(stream.getvalue()), show)
    return show, stream, grids


@pytest.mark.parametrize("depth, light", [(256, False), (256, True), (16, False)])
def test_bold_style_draws_the_pattern_bold_and_nothing_else(depth, light):
    show, _, _ = make(logo.STATIC, halo="bold", depth=depth, light=light)
    frame = "\n".join(show.static_lines(True)) + "\n"
    grid = cells(frame)
    assert {pos for pos, (_, s) in grid.items() if is_bold(s)} == logo.MASK  # bold pattern cells, nothing else
    assert styled(frame, logo.BOLD_WORD_STYLE[depth, light]) == logo.MASK
    assert all(grid[pos][0] in logo.HEX for pos in grid)  # no halo: hex everywhere, the ring is ordinary rest
    assert not is_bold(frame.split("\n")[logo.ROWS])  # the wordmark is not bold either
    # the same greens, only bold
    word = sgr_params(logo.WORD_STYLE[depth, light])
    assert sgr_params(logo.BOLD_WORD_STYLE[depth, light]) == ["1", *word]


def test_bold_style_lights_the_pattern_cells_bold_while_animating():
    show, _, grids = animate_all_lit("bold")
    (grid,) = grids.values()
    assert all(grid[pos][1] == logo.BOLD_LIT[256, False] and is_bold(grid[pos][1]) for pos in logo.MASK)
    assert sgr_params(logo.BOLD_LIT[256, False]) == ["1", *sgr_params(logo.LIT[256])]
    show.stop(True)
    final = cells(last_frame(show.stream.getvalue()))
    assert {pos for pos, (_, s) in final.items() if is_bold(s)} == logo.MASK


def test_bold_style_on_a_light_background_keeps_a_readable_green():
    """256 colours are not brightened by bold, so the light background keeps green 28 (4.7 on white), only
    heavier. Bold 16-colour green often turns bright green (about 1.4 on white), so there it stays plain."""
    white = (255, 255, 255)
    assert logo.BOLD_WORD_STYLE[256, True] == "\033[1;38;5;28m" and _contrast(28, white) > 4.5
    assert not is_bold(logo.BOLD_WORD_STYLE[16, True]) and not is_bold(logo.BOLD_LIT[16, True])
    show, _, _ = make(logo.STATIC, halo="bold", depth=16, light=True)
    assert_not_bold("\n".join(show.static_lines(True)))


def test_other_styles_stay_never_bold():
    for halo in ("dots", "ring", "unicode", "none", "random"):
        show, _, _ = make(logo.STATIC, halo=halo)
        assert_not_bold("\n".join(show.static_lines(True)))
        assert show.lit_style == logo.LIT[256]


def test_random_ring_set_is_printable_ascii_and_never_hex():
    assert logo.RANDOM_HALO and all(" " < ch <= "~" for ch in logo.RANDOM_HALO)
    assert not set(logo.RANDOM_HALO) & set(logo.HEX + logo.HEX.upper())
    assert not set(logo.RANDOM_HALO) & set("oOQDilIzZsSGTBgq.")  # nor what reads as one, nor the dots
    assert len(set(logo.RANDOM_HALO)) == len(logo.RANDOM_HALO) >= 12


@pytest.mark.parametrize("colour", [True, False])
def test_random_ring_sits_where_the_dots_do(colour):
    dots = cells(halo_frame("dots", utf8=False, colour=colour))
    frame = halo_frame("random", utf8=False, colour=colour)
    grid = cells(frame)
    ring = {pos for pos, (ch, _) in grid.items() if ch in logo.RANDOM_HALO}
    assert ring == logo.HALO_CELLS == {pos for pos, (ch, _) in dots.items() if ch == "."}
    assert len({grid[pos][0] for pos in ring}) > 5  # random, not one repeated glyph
    assert all(grid[pos][0] in (logo.HEX if colour else "ABCDEF") for pos in logo.MASK)
    assert all(grid[pos][0] in logo.HEX for pos in set(grid) - logo.MASK - logo.HALO_CELLS)
    assert_ascii(frame)
    if colour:
        assert styled(frame, logo.HALO[256, False]) == logo.HALO_CELLS
        assert_not_bold(frame)


def test_random_ring_grows_with_the_lit_cells_while_animating():
    show, stream, t = make(halo="random")  # 13 steps
    show.start()
    show.on_status(ATTEST, "step 1")
    t[0] += logo.TICK
    show._draw_frame()
    grid = cells(last_frame(stream.getvalue()))
    lit = frozenset(show.lit_cells())
    assert lit and len(lit) < len(logo.MASK)
    glyphs = {pos for pos, (ch, _) in grid.items() if ch in logo.RANDOM_HALO}
    assert glyphs == logo.HALO_CELLS & logo._around(lit)  # only around what is lit so far
    assert all(grid[pos][1] == logo.HALO[256, False] for pos in glyphs)
    show.stop(True)


def test_random_ring_changes_every_few_frames_and_freezes_in_the_final_frame():
    n = 3 * logo.RANDOM_EVERY
    show, stream, grids = animate_all_lit("random", frames=n)
    rings = {k: tuple(g[pos][0] for pos in sorted(logo.HALO_CELLS)) for k, g in grids.items()}
    for k in list(rings)[1:]:  # the same glyphs within a run of RANDOM_EVERY frames, new ones at the next run
        assert (rings[k] == rings[k - 1]) == bool(k % logo.RANDOM_EVERY)
    show.stop(True)
    final = cells(last_frame(stream.getvalue()))
    assert tuple(final[pos][0] for pos in sorted(logo.HALO_CELLS)) == rings[max(rings)]  # frozen, not replaced
    again = cells("\n".join(show.static_lines(True)))
    assert {pos: again[pos][0] for pos in logo.HALO_CELLS} == {pos: final[pos][0] for pos in logo.HALO_CELLS}
    drawn = stream.getvalue()
    show.stop(True)  # stopped: nothing more is drawn
    assert stream.getvalue() == drawn


def test_static_random_ring_is_stable_without_any_animation():
    show, _, _ = make(logo.STATIC, halo="random")
    first, second = (cells("\n".join(show.static_lines(True))) for _ in range(2))
    assert {pos: first[pos][0] for pos in logo.HALO_CELLS} == {pos: second[pos][0] for pos in logo.HALO_CELLS}


@pytest.mark.parametrize("env", [{"TERM": "xterm-256color", "NO_COLOR": "1"}, {"TERM": "dumb"}])
def test_no_color_is_unaffected_by_the_new_styles(env):
    def plain_logo(halo):
        show = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=True, env=env, halo=halo,
                                             rng=random.Random(3))
        assert show.mode == logo.PLAIN
        show.start()
        show.stop(True)
        return show.stream.getvalue()

    dots = plain_logo("dots")
    assert plain_logo("bold") == dots  # no bold: the ringed plain logo
    rand = plain_logo("random")
    for out in (dots, rand):
        assert "\033" not in out
        assert_ascii(out)
    grid = cells(rand)
    assert {pos for pos, (ch, _) in grid.items() if ch in logo.RANDOM_HALO} == logo.HALO_CELLS
    assert all(grid[pos][0] in "ABCDEF" for pos in logo.MASK)  # the case hint as before


# ------------------------------------------------------------------ the default "bold" style: no background

def has_background(style):
    """Whether an SGR escape sets a background colour (40-47, 100-107, or 48;5;N / 48;2;R;G;B; colour numbers
    parsed as such)."""
    params, i = sgr_params(style), 0
    while i < len(params):
        if params[i] in ("38", "48") and i + 1 < len(params) and params[i + 1] in ("5", "2"):
            if params[i] == "48":
                return True
            i += 3 if params[i + 1] == "5" else 5
            continue
        if params[i] in {str(n) for n in (*range(40, 48), *range(100, 108))}:
            return True
        i += 1
    return False


def test_has_background_parses_colour_numbers():
    assert has_background("\033[30;42m") and has_background("\033[1;38;5;16;48;5;71m")
    assert has_background("\033[48;2;0;135;0m") and has_background("\033[102m")
    assert not has_background("\033[38;5;42m")  # 42 as a colour number, not a background
    assert not has_background("\033[38;2;1;42;3m")
    assert not has_background(logo.RED) and not has_background("")


def no_background_anywhere(text):
    return not any(has_background(s) for s in re.findall(r"\x1b\[[0-9;]*m", text))


def test_no_style_sets_a_background():
    styles = [logo.RED, logo.BOLD, logo.DIM, *logo.LIT.values(), *logo.WORD_STYLE.values(),
              *logo.GREY.values(), *logo.HALO.values(), *logo.BOLD_LIT.values(), *logo.BOLD_WORD_STYLE.values()]
    assert not any(has_background(s) for s in styles)
    assert not hasattr(logo, "BG_WORD_STYLE") and not hasattr(logo, "FILL_GAPS")
    assert "bold-plain" not in logo.HALO_STYLES


@pytest.mark.parametrize("depth, light", [(256, False), (256, True), (16, False), (16, True)])
def test_default_bold_style_draws_the_word_in_bold_final_green_without_a_background(depth, light):
    show, _, _ = make(logo.STATIC, depth=depth, light=light)  # the default style
    frame = "\n".join(show.static_lines(True)) + "\n"
    word = logo.BOLD_WORD_STYLE[depth, light]
    assert show.pattern_style == word and styled(frame, word) == logo.MASK
    expected = {(256, False): "\033[1;38;5;71m", (256, True): "\033[1;38;5;28m",
                (16, False): "\033[1;32m", (16, True): "\033[32m"}[depth, light]
    assert word == expected  # 71, 28 on a detected light background; 16 colours bold green, plain on light
    grid = cells(frame)
    assert all(ch in logo.HEX for ch, _ in grid.values())  # no ring
    assert {pos for pos, (_, s) in grid.items() if is_bold(s)} == (set() if (depth, light) == (16, True)
                                                                    else logo.MASK)
    assert no_background_anywhere(frame)


def test_default_bold_style_never_draws_a_background_while_animating_or_after():
    show, stream, t = make()  # 13 steps
    show.start()
    for n in range(5):
        t[0] += logo.TICK
        show.on_status(ATTEST, f"step {n}")
    frame = last_frame(stream.getvalue())
    lit = show.lit_cells()
    assert lit and lit != logo.MASK
    assert styled(frame, GREEN, show) == lit and is_bold(GREEN)  # the lit cells: bold muted green text
    assert WORD not in stream.getvalue()  # the final green only at the end
    show.stop(True)
    final = last_frame(stream.getvalue())
    assert styled(final, WORD) == logo.MASK and GREEN not in final
    assert no_background_anywhere(stream.getvalue())


def test_failure_in_the_bold_style_is_plain_red_without_any_background():
    show, stream, t = make(steps=1)
    show.start()
    show.on_status(ATTEST, "all lit")
    t[0] += logo.TICK
    show._draw_frame()
    show.stop(False)
    final = last_frame(stream.getvalue())
    styles = {s for _, s in cells(final).values()}
    assert logo.RED in styles and styles <= {logo.RED, GREY}  # scattered red over the grey rest
    assert no_background_anywhere(stream.getvalue())


# ------------------------------------------------------------------ the subtitle under the word

def test_the_lock_counts_two_columns_and_the_subtitle_is_centred_under_the_word():
    full = logo.LOCK + " " + logo.SUBTITLE
    assert logo.display_width(logo.LOCK) == 2 and logo.display_width(full) == len(logo.SUBTITLE) + 3
    lo, hi = logo.WORD_COLS
    assert (lo, hi) == (16, 42)  # the first column of the S and the last of the second H
    for text in (full, logo.SUBTITLE):
        left = logo.subtitle_offset(text)
        right = left + logo.display_width(text) - 1
        assert abs((left - lo) - (hi - right)) <= 1, text  # the same margin on both sides, give or take one


@pytest.mark.parametrize(("columns", "emoji", "want"), [
    (80, True, logo.LOCK + " " + logo.SUBTITLE),
    (80, False, logo.SUBTITLE),  # no UTF-8 or no glyph: the words alone
    (29, True, logo.LOCK + " " + logo.SUBTITLE),  # 28 columns and one to spare
    (28, True, logo.SUBTITLE),  # the lock no longer fits: dropped first
    (26, True, logo.SUBTITLE),
    (25, True, ""),  # neither fits: no subtitle
    (25, False, ""),
])
def test_subtitle_fits_the_terminal_or_is_dropped(columns, emoji, want):
    assert logo.subtitle(columns, emoji) == want


def test_still_logo_draws_the_subtitle_centred_in_the_word_green_never_bold():
    for light, green in ((False, "\033[38;5;71m"), (True, "\033[38;5;28m")):
        show, _, _ = make(logo.STATIC, utf8=True, light=light)
        row = show.static_lines(True)[logo.ROWS]
        assert green + logo.LOCK + " " + logo.SUBTITLE in row  # whole, in one green run
        assert phrase(plain(row), show.sub) == show.sub
        assert_not_bold(row)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("utf8", [True, False])
def test_the_subtitle_row_settles_with_the_same_sparse_background_as_the_rows_above(seed, utf8):
    show = logo.StartupLogo(FakeTTY(), logo.STATIC, rng=random.Random(seed), threaded=False, utf8=utf8)
    first = logo.subtitle_offset(show.sub)
    last = first + logo.display_width(show.sub) - 1
    row = show.static_lines(True)[logo.ROWS]
    shown, width = styled_columns(row)
    assert width <= logo.WIDTH
    background = [(c, ch, style) for c, ch, style in shown if not first <= c <= last]
    for c, ch, style in background:  # grey hex in hex cells, kept clear of the phrase
        assert ch in logo.HEX and style == GREY and c in logo.CELL_COLS
        assert c < first - logo.SUB_GAP or c > last + logo.SUB_GAP
    assert [(ch, style) for c, ch, style in shown if first <= c <= last] == \
        [(ch, logo.WORD_STYLE[256, False]) for ch in show.sub if ch != " "]


def test_the_subtitle_row_has_a_background_like_the_other_rows_across_seeds():
    """Across many starts the background shows up on both sides, about as dense as in the grid's rows."""
    left = right = total = 0
    for seed in range(40):
        show = logo.StartupLogo(FakeTTY(), logo.STATIC, rng=random.Random(seed), threaded=False, utf8=True)
        first = logo.subtitle_offset(show.sub)
        shown, _ = styled_columns(show.static_lines(True)[logo.ROWS])
        bg = [c for c, _, style in shown if style == GREY]
        left += any(c < first for c in bg)
        right += any(c > first for c in bg)
        total += len(bg)
    free = sum(1 for col in logo.CELL_COLS if not first - logo.SUB_GAP <= col
               <= first + logo.display_width(show.sub) - 1 + logo.SUB_GAP)
    assert left > 30 and right > 30
    assert 0.2 < total / (40 * free) < 0.5  # FILL is 0.35


def test_no_color_subtitle_row_is_the_phrase_over_lowercase_background():
    for seed in range(10):
        show = logo.StartupLogo(FakeTTY(), logo.PLAIN, rng=random.Random(seed), threaded=False, colour=False,
                                utf8=True)
        row = show.static_lines(True, colour=False)[logo.ROWS]
        assert "\033" not in row and phrase(row, show.sub) == show.sub
        first = logo.subtitle_offset(show.sub)
        rest = row[:first] + row[first + len(show.sub):]
        assert set(rest) <= set(logo.HEX + " ")


@pytest.mark.parametrize(("env", "lock"), [
    ({"TERM": "xterm-256color", "NO_COLOR": "1"}, True),
    ({"TERM": "linux"}, False),  # the Linux console has no glyph for it
])
def test_for_terminal_picks_the_lock_and_no_color_gets_a_plain_line(env, lock):
    show = logo.StartupLogo.for_terminal(FakeTTY(), oneshot=False, animations=False, env=env, rng=random.Random(1))
    show.start()
    show.stop(True)
    out = show.stream.getvalue()
    lines = plain(out).split("\n")
    assert phrase(lines[logo.ROWS], show.sub) == show.sub == (logo.LOCK + " " if lock else "") + logo.SUBTITLE
    if "NO_COLOR" in env:
        assert show.mode == logo.PLAIN and "\033" not in out


def test_non_utf8_output_gets_the_ascii_subtitle():
    class Latin1TTY(FakeTTY):
        encoding = "latin-1"

    stream = Latin1TTY()
    show = logo.StartupLogo.for_terminal(stream, oneshot=False, animations=False, env={"TERM": "xterm"})
    show.start()
    show.stop(True)
    assert logo.SUBTITLE in stream.getvalue()
    assert_ascii(stream.getvalue())
    assert logo.LOCK not in stream.getvalue()


def subtitle_row(frame, lit):
    """The subtitle row of an animation frame: (landed characters, in the `lit` style, every character shown)."""
    row = frame.split("\n")[logo.ROWS]
    settled, shown, cur, i = [], [], "", 0
    while i < len(row):
        m = ESC.match(row, i)
        if m:
            cur = m.group() if m.group() != logo.RESET else ""
            i = m.end()
            continue
        if row[i] not in " \r":
            shown.append(row[i])
            if cur == lit:
                settled.append(row[i])
        i += 1
    return "".join(settled), "".join(shown)


def test_subtitle_characters_fall_from_the_top_and_land_one_by_one():
    show, stream, t = make(utf8=True, emoji=True)
    assert show.sub.startswith(logo.LOCK)
    show.start()
    path = {i: [] for i in show.sub_order}  # the rows each character was seen on, frame by frame
    landed_counts = []
    lock_seen_falling = False
    for n in range(logo.ATTEST_STEPS * 4 + 40):
        t[0] += 0.05
        if n % 4 == 0 and n // 4 < logo.ATTEST_STEPS:
            show.on_status(ATTEST, f"step {n}")
        else:
            show._draw_frame()
        frame = last_frame(stream.getvalue())
        for line in frame.split("\n")[:logo.ROWS + 1]:  # the lock falling through a row never shifts it
            assert styled_columns(line.split(logo.ERASE_END)[0])[1] == logo.WIDTH
        if logo.LOCK in "".join(show.last_fall.values()):
            lock_seen_falling = True
        drawn = chars(frame)
        for (r, col), ch in show.last_fall.items():
            assert drawn[r, col] == (ch, show.lit_style)  # drawn over everything, like the word's lit cells
        for i in show.sub_order:
            r = show.fall_row(i, t[0])
            if r is not None:
                path[i].append(r)
                if r < logo.ROWS:
                    assert show.last_fall[r, show.sub_cols[i]] == show.sub[i]  # in its own column
        settled, _ = subtitle_row(frame, show.lit_style)
        landed_counts.append(len(settled))
    for i, rows in path.items():
        assert rows[0] < 3, show.sub[i]  # starts near the top
        assert rows == sorted(rows) and rows[-1] == logo.ROWS  # only ever downwards, and lands
        assert len(set(rows)) >= 3  # seen on the way, not only at the top and the bottom
    assert landed_counts[-1] == len(show.sub_order) and lock_seen_falling
    steps = [b - a for a, b in zip(landed_counts, landed_counts[1:], strict=False)]
    assert all(0 <= d <= 1 for d in steps)  # one by one
    assert landed_counts[len(landed_counts) // 3] not in (0, len(show.sub_order))  # progressive
    frames = show.frames
    show.stop(True)
    assert show.frames == frames  # unthreaded, stop() draws only the final frame
    final = plain(last_frame(stream.getvalue())).split("\n")
    assert phrase(final[logo.ROWS], show.sub) == logo.LOCK + " " + logo.SUBTITLE


def test_a_passing_stop_lets_the_last_characters_land_within_the_budget():
    show, stream, t = make(threaded=True, utf8=True, emoji=True)
    ticks = [0]

    def wait(timeout):  # each tick moves the fake clock by one frame
        if show._stop.is_set():
            return True
        t[0] += timeout
        ticks[0] += 1
        return False

    show._wait = wait
    show.start()
    for n in range(logo.ATTEST_STEPS // 2):  # fewer steps than expected: half the phrase is never released
        show.on_status(ATTEST, f"step {n}")
    while show.frames < 3:
        pass
    began = time.monotonic()
    show.stop(True)
    assert time.monotonic() - began < logo.SETTLE_BUDGET + 0.3
    before_final = stream.getvalue().split(UP)[-2]  # the last animation frame
    settled, _ = subtitle_row(before_final, show.lit_style)
    assert len(settled) == len(show.sub_order)  # every character landed before the still logo
    assert not show._thread.is_alive()
    assert phrase(plain(last_frame(stream.getvalue())).split("\n")[logo.ROWS], show.sub) == show.sub


def test_a_stuck_frame_thread_delays_a_pass_by_the_budget_at_most():
    show, stream, _ = make(threaded=True)
    drawn = threading.Event()

    def wait(timeout):
        if show.frames:
            drawn.set()
            return show._stop.wait()  # never draws again
        return False

    show._wait = wait
    show.start()
    assert drawn.wait(5)
    began = time.monotonic()
    show.stop(True)
    assert time.monotonic() - began < logo.SETTLE_BUDGET + 0.3
    assert has_wordmark(stream.getvalue())


def test_failure_and_interrupt_do_not_wait_for_the_fall():
    for ok, interrupted in ((False, False), (False, True)):
        show, stream, _ = make(threaded=True)
        drawn = threading.Event()

        def wait(timeout, show=show, drawn=drawn):
            if show.frames:
                drawn.set()
                return show._stop.wait()
            return False

        show._wait = wait
        show.start()
        assert drawn.wait(5)
        began = time.monotonic()
        show.stop(ok, interrupted=interrupted)
        assert time.monotonic() - began < 0.2
        assert not show._finishing


def test_a_failed_attestation_draws_no_subtitle_and_clears_its_row():
    show, stream, t = make()
    show.start()
    show.on_status(ATTEST, "one")
    show.on_status(ATTEST, "two")
    show.stop(False)
    final = last_frame(stream.getvalue())
    assert logo.SUBTITLE not in plain(final)
    assert final.endswith("\r" + logo.ERASE_END + "\n\r" + logo.ERASE_END + logo.RESET + logo.SHOW_CURSOR)
    static, _, _ = make(logo.STATIC)
    assert logo.SUBTITLE not in plain("\n".join(static.static_lines(False)))


def test_the_tagline_is_gone_everywhere():
    """The subtitle replaced the old tagline: no mode draws it, and the wordmark row holds the name alone."""
    assert not hasattr(logo, "TAGLINE")
    for mode, kw in ((logo.ANIMATE, {}), (logo.STATIC, {}), (logo.PLAIN, {"colour": False}),
                     (logo.WORDMARK, {"stream": FakeTTY(columns=40), "columns": 40})):
        show, stream, _ = make(mode, **kw)
        show.start()
        show.on_status(ATTEST, "one")
        show.stop(True)
        out = plain(stream.getvalue())
        assert "you're the user" not in out and "see the word" not in out
        assert "shh-code" in out.split("\n")


def styled_columns(row):
    """[(display column, char, SGR in force)] for the visible characters of one frame row (the lock counts 2)."""
    out, cur, col, i = [], "", 0, 0
    while i < len(row):
        m = ESC.match(row, i)
        if m:
            cur = m.group() if m.group() != logo.RESET else ""
            i = m.end()
            continue
        if row[i] != "\r":
            if row[i] != " ":
                out.append((col, row[i], cur))
            col += logo.display_width(row[i])
        i += 1
    return out, col


def test_the_rain_falls_through_the_subtitle_row_and_the_characters_land_in_place():
    show, stream, t = make(utf8=True, emoji=True)
    assert show.sub.startswith(logo.LOCK)
    show.start()
    rain_seen, widths = False, set()
    final_cols = {}
    col = logo.subtitle_offset(show.sub)
    for ch in show.sub:
        final_cols.setdefault(ch, set()).add(col)
        col += logo.display_width(ch)
    for n in range(logo.ATTEST_STEPS * 3):
        t[0] += 0.05
        if n % 3 == 0:
            show.on_status(ATTEST, f"step {n}")
        else:
            show._draw_frame()
        frame = last_frame(stream.getvalue())
        rows = frame.split("\n")
        assert sum("\r" in r for r in rows) == show.block  # the block keeps its height
        row = rows[logo.ROWS].split(logo.ERASE_END)[0]
        shown, width = styled_columns(row)
        widths.add(width)
        for c, ch, style in shown:
            if style == show.lit_style:
                assert c in final_cols[ch]  # a landed character sits where the still logo puts it
            else:
                # everything else on the row is rain: a hex digit in a hex cell, never a scrambled letter
                assert ch in logo.HEX and style in (logo.BOLD, logo.DIM) and c in logo.CELL_COLS
                rain_seen = True
    assert rain_seen
    assert widths == {logo.WIDTH}  # a stable redraw width, the lock counted as two columns
    show.stop(True)
    final = plain(last_frame(stream.getvalue())).split("\n")
    assert phrase(final[logo.ROWS], show.sub) == logo.LOCK + " " + logo.SUBTITLE


def test_the_subtitle_rain_adds_no_row_and_the_minimum_height_holds():
    show, _, _ = make()
    assert show.block == logo.ROWS + 2  # grid, subtitle (rain row), step line
    assert logo.MIN_LINES == logo.ROWS + 4
    assert logo.choose_mode(oneshot=False, tty=True, no_color=False, animations=None, columns=80,
                            lines=logo.MIN_LINES - 1) == logo.STATIC


def test_without_a_subtitle_the_rain_stays_in_the_grid():
    show, stream, t = make()
    show.sub, show.sub_order = "", []
    show.start()
    t[0] += 1.0
    show.on_status(ATTEST, "one")
    rows = last_frame(stream.getvalue()).split("\n")
    assert show.block == logo.ROWS + 1 and "one" in plain(rows[logo.ROWS])


def test_no_color_and_no_tty_never_animate_the_subtitle():
    for mode in (logo.PLAIN, logo.OFF):
        show, stream, t = make(mode, colour=mode != logo.PLAIN)
        show.start()
        show.on_status(ATTEST, "one")
        show.stop(True)
        out = stream.getvalue()
        assert "\033" not in out and show.frames == 0
        if mode == logo.OFF:
            assert out == ""
