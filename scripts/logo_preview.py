"""Watch every variant of the startup logo animation in this terminal, to pick the best one. A dev script.

Run from the repo root:  .venv/bin/python scripts/logo_preview.py [options]
(plain `python3 scripts/logo_preview.py` works too; without the venv's packages it drives the logo class
directly instead of the CLI's attest_with_logo and says so in one line)

Each variant plays the real startup animation against an offline fake attestation: 14 progress steps, --step
seconds apart (default 0.4), then a pass or a verification failure. Nothing touches the network, the API keys
or the settings file. The variants are every halo style (logo.HALO_STYLES: the default, bold, first, then
dots, ring, unicode, none, random) with a passing attestation, then one failing ending. The
animation is forced on whatever the settings, NO_COLOR or TERM=dumb say; it still needs a real terminal of at
least 62 columns and 10 lines, and says so when it has not got one. A pty that reports 0 columns or lines
(some do) is taken to be $COLUMNS x $LINES, or 80x24 when those are unset.

Under the word, the subtitle's characters drop in one by one: each falls from the top row down its own column,
through the rain and the word, and lands on the subtitle row; on a pass the logo waits up to
logo.SETTLE_BUDGET for the last ones to land before it settles.

--snapshots prints a few frames as text instead of playing anything, so the drop can be checked without a
terminal (or pasted into a bug report): the real animation against a fake clock, one frame at each of the
--at times (seconds after the start), then the settled frame. Colours are kept when stdout is a terminal.

Options:
  --snapshots   print frames as text, no animation, no terminal needed
  --at T,T,...  the times --snapshots captures (default 0.5,1.2,2.4,4.0,5.8)
  --seed N      the random seed for --snapshots (default 7)
  --only HALO   play only this halo style (repeatable; "fail" picks the failure ending)
  --fail-only   play only the failure ending
  --step S      seconds per fake attestation step (default 0.4)
  --hold S      seconds to hold the final frame (default 2)
  --pause       wait for Enter after each variant instead of holding
  --loop        start again after the last variant, until Ctrl-C
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import TextIO, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from shh_code import logo  # stdlib only, so plain python3 can import it
from shh_code.backends.base import ATTEST, VerificationError

# every halo style, the default first
HALOS = [logo.HALO_STYLE] + [h for h in logo.HALO_STYLES if h != logo.HALO_STYLE]
VENV_CMD = ".venv/bin/python scripts/logo_preview.py"


class FakeBackend:
    """Stands in for Tinfoil: reports the 14 steps of an attestation, sleeping between them, then passes or
    raises a verification failure. on_status is wired up by the caller, as the CLI does."""

    name = "tinfoil"

    def __init__(self, step: float, ok: bool) -> None:
        self.step, self.ok = step, ok
        self.on_status: Callable[[str, str, int | None], None] | None = None

    def attest(self, model):
        for n in range(logo.ATTEST_STEPS):
            self.on_status(ATTEST, f"fake attestation step {n + 1} of {logo.ATTEST_STEPS}", None)
            time.sleep(self.step)
        if not self.ok:
            raise VerificationError("fake: the quote does not verify (preview)")
        return SimpleNamespace(ok=True)


def forced_env() -> dict[str, str]:
    """The environment the logo is told about: colour on, whatever NO_COLOR or TERM=dumb say."""
    env = dict(os.environ)
    env.pop("NO_COLOR", None)
    if env.get("TERM", "dumb") in ("", "dumb"):
        env["TERM"] = "xterm-256color"
    return env


def _env_size(name: str, default: int) -> int:
    try:
        n = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return n if n > 0 else default


def terminal_size(stream: TextIO | None = None) -> tuple[int, int]:
    """(columns, lines) of the terminal on stream (stdout by default); OSError when it has none. Some ptys
    report 0 columns or lines: a 0 is replaced by $COLUMNS or $LINES, or by 80x24 when those are unset."""
    s = os.get_terminal_size((sys.stdout if stream is None else stream).fileno())
    return s.columns or _env_size("COLUMNS", 80), s.lines or _env_size("LINES", 24)


class Sized:
    """stdout with the size terminal_size reads, re-read on every use, as the `size` logo.terminal_size takes
    from a stream: the logo then animates on a pty that reports 0x0, and still sees the window resized."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream

    @property
    def size(self) -> tuple[int, int]:
        try:
            return terminal_size(self._stream)
        except (OSError, ValueError):
            return _env_size("COLUMNS", 80), _env_size("LINES", 24)

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def why_not_animated(stream: TextIO | None = None) -> str | None:
    """Why this terminal cannot show the animation (choose_mode's conditions), or None if it can."""
    stream = sys.stdout if stream is None else stream
    if not stream.isatty():
        return "stdout is not a terminal; run this directly in a terminal, not through a pipe"
    try:
        columns, lines = terminal_size(stream)
    except OSError:
        return "cannot read the terminal size"
    if columns < logo.MIN_COLUMNS:
        return f"terminal is {columns} columns wide; needs {logo.MIN_COLUMNS}"
    if lines < logo.MIN_LINES:
        return f"terminal is {lines} lines; needs {logo.MIN_LINES}"
    return None


def load_cli():
    """(the CLI module with the animation forced on in-process, ""), or (None, a note) when this Python lacks
    its dependencies."""
    try:
        from shh_code import cli
    except ImportError as e:
        return None, f"(no {e.name or 'CLI deps'} here: logo class driven directly; CLI path: {VENV_CMD})"
    cli.animations_setting = lambda args: True  # never the settings file: always animate
    return cli, ""


def play_cli(cli, backend: FakeBackend, halo: str) -> None:
    """The real startup path: cli.attest_with_logo with the CLI's status line and UI."""
    from shh_code.ui import UI

    args = SimpleNamespace(prompt=None, list_models=False, no_animations=False, verbose=False)
    ui = UI(status=cli.make_status(args), markdown=False)
    backend.on_status = ui.set_status
    try:
        cli.attest_with_logo(args, backend, ui, "fake-model", env=forced_env(), halo=halo)
    finally:
        ui.status.close()


def play_direct(backend: FakeBackend, halo: str) -> None:
    """The same as attest_with_logo without the CLI: StartupLogo.for_terminal, forced animated."""
    show = logo.StartupLogo.for_terminal(sys.stdout, oneshot=False, animations=True, env=forced_env(),
                                         halo=halo)
    backend.on_status = show.on_status
    show.start()
    try:
        report = backend.attest("fake-model")
        show.stop(report.ok)
    except VerificationError as e:
        show.stop(False)
        print(f"ATTESTATION FAILED: {e}")
    except BaseException:
        show.stop(False, interrupted=True)
        raise


class _SnapshotStream:
    """A stand-in terminal for --snapshots: 80x24, a TTY as far as the logo can tell, writes kept."""
    size = (80, 24)
    encoding = "utf-8"

    def __init__(self) -> None:
        self.parts: list[str] = []

    def write(self, text: str) -> int:
        self.parts.append(text)
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return True


def snapshots(halo: str, times: list[float], *, seed: int = 7, step: float = 0.4,
              colour: bool | None = None) -> str:
    """Frames of the animation at `times` (seconds) and the settled frame, as text: the real StartupLogo,
    unthreaded, driven by a fake clock that ticks every logo.TICK and reports a step every `step` seconds."""
    import random
    import re

    colour = sys.stdout.isatty() if colour is None else colour
    t = [0.0]
    stream = _SnapshotStream()
    rng = random.Random(seed)  # noqa: S311 - only the look of the frames
    show = logo.StartupLogo(cast(TextIO, stream), logo.ANIMATE, clock=lambda: t[0], rng=rng, threaded=False,
                            utf8=True, emoji=True, halo=halo)
    show.start()
    up = f"\033[{show.block}A"
    out, steps, todo = [], 0, sorted(times)
    while todo:
        t[0] = round(t[0] + logo.TICK, 6)
        if steps < logo.ATTEST_STEPS and t[0] >= steps * step:
            steps += 1
            show.on_status(ATTEST, f"fake attestation step {steps} of {logo.ATTEST_STEPS}")
        else:
            show._draw_frame()
        if t[0] + 1e-9 >= todo[0]:
            todo.pop(0)
            out.append((f"t={t[0]:.2f}s", "".join(stream.parts).split(up)[-1]))
    show.stop(True)
    out.append(("settled", "".join(stream.parts).split(up)[-1]))
    strip = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
    text = []
    for label, frame in out:
        frame = frame.replace("\r", "")
        frame = frame if colour else strip.sub("", frame)
        text.append(f"--- {label}\n" + "\n".join(ln.rstrip() for ln in frame.rstrip("\n").split("\n")))
    return "\n".join(text) + (logo.RESET if colour else "") + "\n"


def variants(opts) -> list[tuple[str, bool]]:
    if opts.fail_only:
        return [(logo.HALO_STYLE, False)]
    picked = opts.only or HALOS + ["fail"]
    out = [(h, True) for h in HALOS if h in picked]
    if "fail" in picked:
        out.append((logo.HALO_STYLE, False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshots", action="store_true", help="print frames as text; no terminal needed")
    ap.add_argument("--at", default="0.5,1.2,2.4,4.0,5.8", help="times for --snapshots, in seconds")
    ap.add_argument("--seed", type=int, default=7, help="random seed for --snapshots (7)")
    ap.add_argument("--only", action="append", choices=HALOS + ["fail"], metavar="HALO",
                    help="only this halo style (" + ", ".join(HALOS) + ") or 'fail'; repeatable")
    ap.add_argument("--fail-only", action="store_true", help="only the failure ending")
    ap.add_argument("--step", type=float, default=0.4, help="seconds per fake attestation step (0.4)")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame (2)")
    ap.add_argument("--pause", action="store_true", help="wait for Enter after each variant")
    ap.add_argument("--loop", action="store_true", help="repeat until Ctrl-C")
    opts = ap.parse_args()

    if opts.snapshots:
        try:
            times = [float(x) for x in opts.at.split(",") if x.strip()]
        except ValueError:
            print(f"logo_preview: --at takes seconds separated by commas, not {opts.at!r}", file=sys.stderr)
            return 2
        for halo in opts.only or [logo.HALO_STYLE]:
            if halo != "fail":
                sys.stdout.write(f"halo={halo}\n" + snapshots(halo, times, seed=opts.seed, step=opts.step))
        return 0
    reason = why_not_animated()
    if reason:
        print(f"logo_preview: cannot animate: {reason}", file=sys.stderr)
        return 2
    real_stdout = sys.stdout
    sys.stdout = cast(TextIO, Sized(real_stdout))  # the logo and the CLI's UI read the size from here
    cli, note = load_cli()
    todo = variants(opts)
    try:
        while True:
            for i, (halo, ok) in enumerate(todo, 1):
                reason = why_not_animated()  # the window may have been resized meanwhile
                if reason:
                    print(f"logo_preview: cannot animate: {reason}", file=sys.stderr)
                    return 2
                sys.stdout.write("\033[H\033[2J")  # a clean screen, so every variant starts in the same place
                label = f"halo={halo}  ending=success" if ok else "ending=failure"
                print(f"{i}/{len(todo)}  {label}   (step {opts.step}s x {logo.ATTEST_STEPS})", flush=True)
                print(note, flush=True)  # an empty line with the venv
                backend = FakeBackend(opts.step, ok)
                if cli is not None:
                    play_cli(cli, backend, halo)
                else:
                    play_direct(backend, halo)
                sys.stdout.flush()
                if opts.pause:
                    input("\n[Enter] next variant ")
                else:
                    time.sleep(opts.hold)
            if not opts.loop:
                return 0
    except (KeyboardInterrupt, EOFError):
        return 130
    finally:
        # whatever was interrupted: colours reset, cursor shown, and a fresh line for the shell prompt
        sys.stdout.write(logo.RESET + logo.SHOW_CURSOR + "\n")
        sys.stdout.flush()
        sys.stdout = real_stdout


if __name__ == "__main__":
    sys.exit(main())
