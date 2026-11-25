"""PTY smoke run of the animated startup logo, offline. Not part of the test suite.

Run it with the repo's venv python, which has pexpect and pyte (the dev extras); plain python3 usually lacks
them:  .venv/bin/python scripts/logo_smoke.py [--fail | --interrupt] [--step SECONDS] [--halo STYLE]

It plays the animation in a hidden pseudo-terminal and prints only a description and the final screen, so it
never animates in your own terminal: to watch the variants, run scripts/logo_preview.py.

Starts a child Python under a pseudo-terminal (80x24, xterm-256color) that runs the CLI's real attest_with_logo()
and status line against a fake backend: its attest() reports the 14 progress steps of a Tinfoil attestation,
sleeping --step seconds (default 0.25) per step to stand in for the network, and then passes (default), raises a
verification failure (--fail), or is interrupted with Ctrl-C from the parent (--interrupt). Nothing touches the
network or the API keys. The parent rebuilds the screen with pyte and prints a short description of what it saw: how
many distinct logo frames, how many hex cells of the hidden SHH pattern were lit (muted green, 256-colour 65) at a
few sample points, the final screen (and the colour of each cell, drawn as G final green, B bold final green, g
muted green, R red, . grey, h halo, r rain, ? anything else, including any other bold), whether the cursor is
visible again, and how long the logo took to settle after the fake attestation returned. It exits 1 if a check
fails: the child exits as expected (0, 1 after a failure, 130 after Ctrl-C) within 30 seconds and draws more than
one animation frame; the final frame has every row within 62 columns and made of single hex cells (a digit on every
other column), and nothing bold (but with --halo bold, the default, every pattern cell is bold); no background
colour anywhere, in any frame, whatever the style; on success the whole pattern in the final green (71; B on the map
when bold), every halo cell (logo.HALO_CELLS, the cells touching the word) a halo character in the halo grey (245)
(a RANDOM_HALO glyph with --halo random; with "none" and "bold" the halo cells count as the rest), and every other
cell grey (239) and sparse; on failure none of the final green and some red.

The subtitle ("\U0001f512 Sovereign Human Headspace", logo.SUBTITLE) is checked too: during the animation some
frame shows one of its characters falling through the grid (a character in the muted green that is not a hex
digit or sits between hex cells), some frame shows it partly landed (some but not all of its characters in the
muted green on its row) and a later one fully landed, and the rain falls through its row as it does through the
grid (a rain digit seen on that row in some frame); on success the final row under the grid holds the subtitle
with the lock (the child runs with LANG=C.UTF-8), centred under the word (logo.subtitle_offset), in the final
green and not bold, and the rest of that row is background like the rows above: grey hex in hex cells only,
logo.SUB_GAP columns clear of the phrase; on failure there is no subtitle. The logo must settle within
SETTLE_LIMIT_MS of the fake attestation returning: a pass may wait up to logo.SETTLE_BUDGET for the last
characters to land, a failure not at all.

--halo picks the halo style (logo.HALO_STYLES; default logo.HALO_STYLE), so every style can be smoked.
"""
from __future__ import annotations

import argparse
import os
import sys
import textwrap
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from shh_code.logo import (
    CELL_COLS,
    CELLS,
    HALO_CELLS,
    HALO_CHARS,
    HALO_STYLE,
    HALO_STYLES,
    LOCK,
    MASK,
    RANDOM_HALO,
    ROWS,
    SETTLE_BUDGET,
    SUB_GAP,
    SUBTITLE,
    WIDTH,
    subtitle_offset,
)

CHILD = textwrap.dedent("""
    import sys, time
    from types import SimpleNamespace
    from shh_code import cli
    from shh_code.backends.base import ATTEST, VerificationError
    from shh_code.ui import UI

    MODE, STEP, MARKS, HALO = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]

    def mark(tag):  # to a side file: anything printed here would move the cursor under the animation
        with open(MARKS, "a") as f:
            f.write(f"{tag} {time.monotonic():.6f}\\n")

    class SlowBackend:
        name = "tinfoil"
        on_status = None
        def attest(self, model):
            for n in range(14):
                self.on_status(ATTEST, f"fake attestation step {n + 1} of 14", None)
                if MODE == "interrupt" and n == 6:
                    mark("READY")
                time.sleep(STEP)
            mark("DONE")
            if MODE == "fail":
                raise VerificationError("fake: the quote does not verify")
            return SimpleNamespace(ok=True)

    args = SimpleNamespace(prompt=None, list_models=False, no_animations=False, verbose=False)
    ui = UI(status=cli.make_status(args), markdown=False)
    backend = SlowBackend()
    backend.on_status = ui.set_status
    try:
        result = cli.attest_with_logo(args, backend, ui, "fake-model", halo=HALO)
    except KeyboardInterrupt:
        ui.status.close()
        ui.warn("Interrupted.")
        sys.exit(130)
    mark("SETTLED")
    ui.line("AFTER-LOGO banner would follow here")
    sys.exit(0 if not isinstance(result, int) else result)
""")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fail", action="store_true")
    ap.add_argument("--interrupt", action="store_true")
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--halo", choices=HALO_STYLES, default=HALO_STYLE)
    opts = ap.parse_args()
    import pexpect
    import pyte

    mode = "fail" if opts.fail else "interrupt" if opts.interrupt else "ok"
    repo = Path(__file__).resolve().parent.parent
    screen = pyte.Screen(80, 24)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "PYTHONPATH": str(repo / "src"), "LANG": "C.UTF-8",
           "HOME": os.environ.get("TMPDIR", "/tmp")}
    env.pop("NO_COLOR", None)
    env.pop("COLORFGBG", None)  # the dark-background palette, whatever the calling terminal says
    import tempfile

    marks_file = Path(tempfile.mkdtemp(prefix="logo-smoke-")) / "marks"
    marks_file.touch()
    child = pexpect.spawn(sys.executable, ["-c", CHILD, mode, str(opts.step), str(marks_file), opts.halo],
                          dimensions=(24, 80), env=env)
    frames, samples, marks = set(), [], {}
    sub_rain = False  # a rain digit seen on the subtitle's row during the animation
    sub_fall = False  # a subtitle character seen falling through the grid
    seen_bg = None  # the first (row, column) seen with a background colour, in any frame
    start = time.monotonic()
    interrupted = timed_out = False
    while True:
        try:
            chunk = child.read_nonblocking(65536, timeout=0.05)
        except pexpect.TIMEOUT:
            chunk = b""
        except pexpect.EOF:
            break
        marks = dict(line.split() for line in marks_file.read_text().splitlines() if line.strip())
        stream.feed(chunk)
        if seen_bg is None:
            seen_bg = next(((r, col) for r in range(ROWS) for col in range(WIDTH + 2)
                            if screen.buffer[r][col].bg != "default"), None)
        logo_rows = tuple(screen.display[:ROWS])
        if any(ch.strip() for row in logo_rows for ch in row):
            frames.add(logo_rows)
            samples.append((round(time.monotonic() - start, 2), _locked(screen), _settled(screen)))
            sub_rain = sub_rain or _rain_on_subtitle_row(screen)
            sub_fall = sub_fall or _falling(screen)
        if mode == "interrupt" and "READY" in marks and not interrupted:
            child.sendintr()
            interrupted = True
        if time.monotonic() - start > 30:
            print("timed out")
            timed_out = True
            break
    child.close()
    print(f"mode: {mode}; halo: {opts.halo}; exit status {child.exitstatus}")
    print(f"distinct logo frames seen on screen: {len(frames)}")
    picks = samples[:: max(len(samples) // 8, 1)] + samples[-1:]
    print(f"pattern cells lit (of {len(MASK)}) at sample times: " + ", ".join(f"{t}s:{n}" for t, n, _ in picks))
    total = len(SUBTITLE.replace(" ", "")) + 1  # its letters and the lock
    print(f"subtitle characters settled (of {total}) at sample times: "
          + ", ".join(f"{t}s:{n}" for t, _, n in picks))
    if "DONE" in marks and "SETTLED" in marks:
        gap = (float(marks["SETTLED"]) - float(marks["DONE"])) * 1000
        print(f"logo settled {gap:.1f} ms after the fake attestation returned")
    else:
        gap = None
    print(f"cursor visible at the end: {not screen.cursor.hidden}")
    print("final screen:")
    for row in screen.display:
        if row.strip():
            print("  | " + row.rstrip())
    print("colours of the final grid (G final green, B bold final green, g muted green, "
          "R red, . grey, h halo, r rain):")
    for r in range(ROWS):
        print("  | " + "".join(_colour(screen.buffer[r][c]) for c in range(WIDTH + 2)).rstrip())
    problems = _check(screen, mode, opts.halo) if not timed_out else []  # a timed-out run has no final frame to check
    expected = {"ok": 0, "fail": 1, "interrupt": 130}[mode]
    if timed_out:
        problems.append("the child did not finish within 30 seconds")
    elif child.exitstatus != expected:
        problems.append(f"the child exited with {child.exitstatus} (signal {child.signalstatus}), "
                        f"expected {expected}")
    if seen_bg is not None:
        problems.append(f"a background colour on screen, at {seen_bg}")
    if len(frames) < 2:
        problems.append(f"no animation: {len(frames)} distinct logo frame(s) on screen")
    if mode != "interrupt" and not timed_out:
        settled = [n for _, _, n in samples]
        if not any(0 < n < total for n in settled):
            problems.append("the subtitle never showed partly settled: it did not assemble progressively")
        if mode == "ok" and total not in settled:
            problems.append("the subtitle never showed fully settled during the animation")
        if not sub_rain:
            problems.append("no rain fell through the subtitle's row")
        if not sub_fall:
            problems.append("no subtitle character was seen falling through the grid")
        limit = SETTLE_LIMIT_MS if mode == "ok" else FAIL_LIMIT_MS
        if gap is not None and gap > limit:
            problems.append(f"the logo took {gap:.1f} ms to settle (limit {limit} ms)")
    for p in problems:
        print("FAIL: " + p)
    print("checks: " + ("all passed" if not problems else f"{len(problems)} failed"))
    return 1 if problems else 0


# a pass lets the last subtitle characters land, SETTLE_BUDGET at most, then draws the final frame in one write
SETTLE_LIMIT_MS = SETTLE_BUDGET * 1000 + 50
FAIL_LIMIT_MS = 50  # a failure does not wait: measured 0.5-0.8 ms on 2026-11-20

LIT = "5f875f"  # 256-colour 65 as pyte reports it: the animation's lit cells
WORD = "5faf5f"  # 71: the word in the still logo, bold only in the "bold" style
GREY = "4e4e4e"  # 239: the rest of the still logo
HALO = "8a8a8a"  # 245: the halo of dots around the word in the still logo


def _colour(ch) -> str:
    if ch.data == " ":
        return "#" if ch.bg != "default" else " "
    if ch.bg != "default":
        return "?"
    if ch.bold:
        return "B" if ch.fg == WORD else "?"
    if ch.fg == "default":
        return "r"  # rain, still on screen after an interrupt
    return {WORD: "G", LIT: "g", "red": "R", GREY: ".", HALO: "h"}.get(ch.fg, "?")


def _locked(screen) -> int:
    """How many hex cells of the hidden pattern are on screen in the animation's muted green."""
    return sum(screen.buffer[r][CELL_COLS[c]].fg == LIT for r, c in MASK)


def _settled(screen) -> int:
    """How many of the subtitle's characters are on screen in the animation's muted green."""
    return sum(1 for col in range(WIDTH + 2) if screen.buffer[ROWS][col].fg == LIT
               and screen.buffer[ROWS][col].data.strip())


def _falling(screen) -> bool:
    """Whether a subtitle character is falling through the grid: in the muted green, but not a hex digit on a
    hex cell's column (which a lit cell of the word would be)."""
    return any(screen.buffer[r][col].fg == LIT and screen.buffer[r][col].data.strip()
               and (col not in CELL_COLS or screen.buffer[r][col].data not in "0123456789abcdef")
               for r in range(ROWS) for col in range(WIDTH + 2))


def _rain_on_subtitle_row(screen) -> bool:
    """Whether the subtitle's row shows rain: a hex digit in the terminal's default colour (rain is bold or dim,
    never coloured), on a hex cell's column."""
    return any(screen.buffer[ROWS][col].fg == "default" and screen.buffer[ROWS][col].data in "0123456789abcdef"
               and screen.buffer[ROWS][col].data.strip() for col in CELL_COLS)


def _check_subtitle(screen, mode: str) -> list[str]:
    """The subtitle row of the final frame: the subtitle centred under the word in the final green, never bold,
    on success; nothing of it after a failure."""
    row = screen.display[ROWS]
    if mode != "ok":
        return ["the subtitle after a failure"] if SUBTITLE in row else []
    want = LOCK + " " + SUBTITLE
    first = subtitle_offset(want)
    last = first + len(SUBTITLE) + 2  # the lock takes two columns
    # pyte keeps the lock in its first column and an empty cell after it
    text = "".join(screen.buffer[ROWS][col].data for col in range(first, last + 1))
    if text != want:
        return [f"the subtitle's columns under the grid hold {text!r}, not the subtitle {want!r} (centred)"]
    problems = []
    shown = [screen.buffer[ROWS][col] for col in range(first, last + 1) if screen.buffer[ROWS][col].data.strip()]
    if any(c.fg != WORD or c.bold for c in shown):
        problems.append("the subtitle is not all in the final green, not bold")
    background = [(col, screen.buffer[ROWS][col]) for col in range(WIDTH + 2)
                  if not first <= col <= last and screen.buffer[ROWS][col].data.strip()]
    for col, ch in background:
        if (ch.data not in "0123456789abcdef" or ch.fg != GREY or ch.bold or col not in CELL_COLS
                or first - SUB_GAP <= col <= last + SUB_GAP):
            problems.append(f"the subtitle row's background at column {col} is not grey hex in a hex cell "
                            f"clear of the phrase ({ch.data!r})")
    return problems


def _check(screen, mode: str, halo: str = HALO_STYLE) -> list[str]:
    """What is wrong with the final logo on screen (nothing to check after an interrupt)."""
    if mode == "interrupt":
        return []
    problems = _check_subtitle(screen, mode)
    grid = {}
    for r in range(ROWS):
        row = screen.display[r]
        if len(row.rstrip()) > 62:
            problems.append(f"row {r} is wider than 62 columns")
        for col, ch in enumerate(row.rstrip()):
            if ch == " ":
                continue
            cell, offset = divmod(col, 2)
            if offset or cell >= CELLS:
                problems.append(f"row {r}: a character outside the hex cells at column {col}")
            else:
                grid[(r, cell)] = screen.buffer[r][col]
    bold_word = mode == "ok" and halo == "bold"  # the style whose pattern cells are bold
    if any(c.bold for pos, c in grid.items() if not (bold_word and pos in MASK)):
        problems.append("a bold cell in the final frame" + (" outside the pattern" if bold_word else ""))
    painted = {(r, col) for r in range(ROWS) for col in range(WIDTH + 2) if screen.buffer[r][col].bg != "default"}
    if painted:
        problems.append(f"a background colour in the final frame, e.g. {sorted(painted)[0]}")
    if mode == "ok":
        off = sorted(pos for pos in MASK if pos not in grid or grid[pos].fg != WORD)
        if off:
            problems.append(f"{len(off)} of {len(MASK)} pattern cells are not in the final green, e.g. {off[0]}")
        if bold_word and not all(grid[pos].bold for pos in MASK if pos in grid):
            problems.append("a pattern cell is not bold with a bold halo style")
        ringed = halo not in ("none", "bold")
        glyphs = RANDOM_HALO if halo == "random" else "".join(HALO_CHARS.values())
        off = sorted(pos for pos in HALO_CELLS
                     if pos not in grid or grid[pos].data not in glyphs or grid[pos].fg != HALO) if ringed else []
        if off:
            problems.append(f"{len(off)} of {len(HALO_CELLS)} halo cells are not a halo character in the halo "
                            f"grey, e.g. {off[0]}")
        ring = HALO_CELLS if ringed else frozenset()
        rest = [pos for pos in grid if pos not in MASK and pos not in ring]
        if any(grid[pos].fg != GREY for pos in rest):
            problems.append("a cell outside the word and its halo is not grey")
        if len(rest) >= 0.5 * (ROWS * CELLS - len(MASK) - len(ring)):
            problems.append(f"the rest is not sparse: {len(rest)} cells")
    else:
        if any(c.fg == WORD for c in grid.values()):
            problems.append("the final green after a failure")
        if not any(c.fg == "red" for c in grid.values()):
            problems.append("no red cells after a failure")
    return problems


if __name__ == "__main__":
    sys.exit(main())
