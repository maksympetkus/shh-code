"""Shell commands the user runs from the code-mode prompt: `! <command>`.

The command is the user's own action, so it runs the way their own terminal would run it: in their shell ($SHELL,
else /bin/sh) with `-c`, in the project directory, with their permissions and environment, outside shh-code's
sandbox and without a permission question. At a terminal it gets a pseudo-terminal of its own, so logins,
password and sudo prompts, editors and anything else that needs a TTY work; keys go to it and Ctrl-C stops it as
it would in a shell. Without a terminal (piped input) it runs with its output on a pipe and no input. There is no
time limit: the user is watching and can stop it, and an editor or a login can rightly take a long time.

What the model sees: the command line, how it ended and its output (escape sequences dropped, cut like a Bash
result) go into the conversation as one <user_shell> block. Nothing is sent until the user's next message, which
the block goes in front of. Before that, the block is scrubbed: every key shh-code has loaded, the contents of
the key files it knows about (SHH_HOME/keys and the *_API_KEY lookup places) and the values of secret-looking
environment variables are replaced, and a command that names shh-code's home directory or an API key file gets
its whole output withheld. The user's own terminal shows the raw output: they ran it and could have run it in
another window anyway, and a pseudo-terminal cannot be filtered without breaking the programs that draw on it.

shh-code's own secrets are taken out of the command's environment (the loaded API keys and SHH_CODE_*, the
session passphrase among them); the user's other variables stay, so a command that needs their credentials works.
"""
from __future__ import annotations

import base64
import codecs
import os
import re
import select
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from . import keyfile
from .tools import _API_KEY_WORD, MAX_RESULT_CHARS, _names_private_dir, escape_shh_tags, plain_text, truncate

USAGE = ("usage: ! <command>  runs <command> in your own shell in the project directory (not sandboxed, no "
         "question asked); its output goes into the conversation with your next message")
CHAT_REFUSAL = ("! runs shell commands in code mode only (/mode code switches); nothing was run or sent.")
TAG = "user_shell"
REDACTED = "<redacted secret>"
WITHHELD = ("[output withheld by shh-code: the command names shh-code's home directory or an API key file, "
            "so none of its output is shown to the model]")
CAPTURE_BYTES = 1 << 20  # of the output, at most this much from the start and as much from the end is kept
MIN_SECRET = 8  # shorter values are not scrubbed: they would match ordinary text
_KEY_FILE_MAX = 64 * 1024
_POLL = 0.1
_DRAIN_GRACE = 2.0  # after the command has ended, how long its leftovers (a background child) may hold the output
_OWN_ENV = re.compile(r"^SHH_CODE_", re.IGNORECASE)


@dataclass
class Run:
    command: str
    exit_code: int
    output: str  # as captured, escape sequences dropped, not cut and not scrubbed
    interrupted: bool = False  # stopped with Ctrl-C (or a SIGINT)
    signal: int | None = None  # the signal that ended it, if one did
    error: str = ""  # it could not be started


@dataclass
class Scrubbed:
    command: str
    output: str
    withheld: list[str] = field(default_factory=list)  # what was kept from the model, in words for the user


def parse(text: str) -> str | None:
    """The command of a "! <command>" line ("" for a bare "!"), or None when the line is not one."""
    if not text.startswith("!"):
        return None
    return text[1:].strip()


def user_shell() -> str:
    shell = os.environ.get("SHELL", "")
    if shell and os.path.isabs(shell) and os.access(shell, os.X_OK):
        return shell
    return "/bin/sh"


def command_env() -> dict[str, str]:
    """The user's environment without shh-code's own secrets: its API keys and SHH_CODE_* (the session
    passphrase, the secret-handover pipe)."""
    own = set(keyfile.LOADED_KEY_NAMES)
    return {k: v for k, v in os.environ.items() if k not in own and not _OWN_ENV.match(k)}


# ---------------------------------------------------------------- running

class _Capture:
    """The output as it streams by: the first CAPTURE_BYTES and the last CAPTURE_BYTES (memory stays bounded
    however much a command prints); the text in between is counted, not kept."""

    def __init__(self, limit: int = CAPTURE_BYTES) -> None:
        self.limit = limit
        self.head = bytearray()
        self.tail = bytearray()
        self.dropped = 0

    def add(self, data: bytes) -> None:
        room = self.limit - len(self.head)
        if room > 0:
            self.head += data[:room]
            data = data[room:]
        if not data:
            return
        self.tail += data
        if len(self.tail) > self.limit:
            cut = len(self.tail) - self.limit
            self.dropped += cut
            del self.tail[:cut]

    def text(self) -> str:
        head = self.head.decode("utf-8", "replace")
        tail = self.tail.decode("utf-8", "replace")
        if self.dropped:
            return f"{head}\n... [{self.dropped} bytes not kept] ...\n{tail}"
        return head + tail


class _Echo:
    """Writes the output to the user's terminal as it comes, decoding UTF-8 across chunk boundaries."""

    def __init__(self, out: TextIO) -> None:
        self.out = out
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.last = "\n"

    def write(self, data: bytes, final: bool = False) -> None:
        text = self.decoder.decode(data, final)
        if text:
            self.out.write(text)
            self.out.flush()
            self.last = text[-1]


def _ended(status: int) -> tuple[int, int | None]:
    """(exit code as a shell reports it, the signal that ended the command or None)."""
    code = os.waitstatus_to_exitcode(status)
    if code < 0:
        return 128 - code, -code
    return code, None


def run(command: str, cwd: Path, out: TextIO, *, terminal: int | None = None) -> Run:
    """Run `command` in the user's shell in `cwd`, echoing its output to `out` as it comes. `terminal`: the file
    descriptor of the user's terminal, for a command that may want it (a pseudo-terminal is set up and keys are
    passed on); None runs it with its output on a pipe and no input."""
    argv = [user_shell(), "-c", command]
    env = command_env()
    capture, echo = _Capture(), _Echo(out)
    try:
        if terminal is not None:
            code, sig = _run_pty(argv, cwd, env, terminal, capture, echo)
        else:
            code, sig = _run_pipe(argv, cwd, env, capture, echo)
    except OSError as e:
        return Run(command, 127, "", error=f"could not start {argv[0]}: {e.strerror or e}")
    echo.write(b"", final=True)
    if echo.last != "\n":
        out.write("\n")
        out.flush()
    return Run(command, code, plain_text(capture.text()), interrupted=sig == signal.SIGINT, signal=sig)


def _pump(fd: int, capture: _Capture, echo: _Echo, ended: Callable[[], bool],
          extra: Callable[[list[int]], None] | None = None, extra_fds: tuple[int, ...] = ()) -> None:
    """Copy `fd` to the capture and the terminal until it closes, or until the command has ended and nothing
    more has come for _DRAIN_GRACE seconds (a background child of the command may keep it open forever)."""
    import time

    quiet_since: float | None = None
    watch = [fd, *extra_fds]
    while True:
        try:
            ready, _, _ = select.select(watch, [], [], _POLL)
        except InterruptedError:
            continue
        if fd in ready:
            try:
                data = os.read(fd, 65536)
            except OSError:  # EIO: the pseudo-terminal's other side is closed
                data = b""
            if not data:
                return
            capture.add(data)
            echo.write(data)
            quiet_since = None
        if extra is not None and ready:
            extra(ready)
        if fd not in ready and ended():
            now = time.monotonic()
            if quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= _DRAIN_GRACE:
                return


def _run_pipe(argv, cwd: Path, env, capture: _Capture, echo: _Echo) -> tuple[int, int | None]:
    proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    if proc.stdout is None:  # cannot happen with stdout=PIPE
        raise OSError("no output pipe")
    fd = proc.stdout.fileno()
    interrupted = False
    try:
        while True:
            try:
                _pump(fd, capture, echo, lambda: proc.poll() is not None)
                break
            except KeyboardInterrupt:
                # Ctrl-C reached shh-code (the command has a session of its own): pass it on, then make sure
                if interrupted:
                    _signal_group(proc.pid, signal.SIGKILL)
                    break
                interrupted = True
                _signal_group(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=_DRAIN_GRACE)
                except subprocess.TimeoutExpired:
                    _signal_group(proc.pid, signal.SIGKILL)
    finally:
        if proc.poll() is None:
            _signal_group(proc.pid, signal.SIGKILL)
        proc.wait()
        proc.stdout.close()
    code, sig = _ended_code(proc.returncode)
    if interrupted and sig is None and code != 0:
        sig = signal.SIGINT  # the shell caught the SIGINT and exited on its own
    return code, sig


def _ended_code(returncode: int) -> tuple[int, int | None]:
    if returncode < 0:
        return 128 - returncode, -returncode
    return returncode, None


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _run_pty(argv, cwd: Path, env, terminal: int, capture: _Capture, echo: _Echo) -> tuple[int, int | None]:
    """The command on a pseudo-terminal of its own, the user's terminal in raw mode meanwhile so every key
    (Ctrl-C included) goes to the command, as with `script`."""
    import fcntl
    import pty
    import termios
    import tty

    pid, fd = pty.fork()
    if pid == 0:  # the child: nothing but exec (the parent may have threads)
        try:
            os.chdir(cwd)
            os.execvpe(argv[0], argv, env)  # noqa: S606 - the user's own command, in their own shell
        except BaseException:  # noqa: BLE001
            pass
        os._exit(127)

    def copy_size(*_args) -> None:
        try:
            size = fcntl.ioctl(terminal, termios.TIOCGWINSZ, b"\0" * 8)
            fcntl.ioctl(fd, termios.TIOCSWINSZ, size)
        except OSError:
            pass

    status: list[int] = []

    def ended() -> bool:
        if not status:
            done, st = os.waitpid(pid, os.WNOHANG)
            if done:
                status.append(st)
        return bool(status)

    def keys(ready: list[int]) -> None:
        if terminal in ready:
            try:
                data = os.read(terminal, 1024)
            except OSError:
                data = b""
            if data:
                os.write(fd, data)

    copy_size()
    saved = None
    try:
        saved = termios.tcgetattr(terminal)
        tty.setraw(terminal)
    except termios.error:
        saved = None
    old_winch = None
    try:
        old_winch = signal.signal(signal.SIGWINCH, copy_size)
    except ValueError:  # not the main thread
        old_winch = None
    try:
        _pump(fd, capture, echo, ended, keys, (terminal,))
    except KeyboardInterrupt:  # a SIGINT from outside the terminal: the command goes with it
        _signal_group(pid, signal.SIGKILL)
    finally:
        if saved is not None:
            termios.tcsetattr(terminal, termios.TCSADRAIN, saved)
        if old_winch is not None:
            signal.signal(signal.SIGWINCH, old_winch)
        if not status:
            _, st = os.waitpid(pid, 0)
            status.append(st)
        os.close(fd)
    return _ended(status[0])


# ---------------------------------------------------------------- what the model sees

def _forms(raw: bytes) -> set[str]:
    """The ways a secret read from a file could show up in output: its text (whole and line by line) and, for
    any content, its hex and base64 spellings."""
    out: set[str] = set()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = ""
    if text:
        out.add(text.strip())
        out.update(line.strip() for line in text.splitlines())
    if raw.strip():
        out.add(raw.hex())
        out.add(raw.hex().upper())
        for enc in (base64.b64encode, base64.urlsafe_b64encode):
            b = enc(raw).decode("ascii")
            out.update((b, b.rstrip("=")))
    return {s for s in out if len(s) >= MIN_SECRET}


def _key_file_secrets() -> set[str]:
    """The contents of every key file shh-code knows of: the files in its keys directories (SHH_HOME/keys and
    ~/.shh/keys: API keys, the cache secret, the session key and salt) and the *_API_KEY lookup places."""
    paths: list[Path] = []
    for d in keyfile._keys_dirs():
        try:
            paths += [Path(e.path) for e in os.scandir(d) if e.is_file()]
        except OSError:
            pass
    paths += keyfile._all_candidates()
    out: set[str] = set()
    for p in dict.fromkeys(paths):
        try:
            with open(p, "rb") as f:
                raw = f.read(_KEY_FILE_MAX)
        except OSError:
            continue
        out |= _forms(raw)
    return out


def secrets() -> set[str]:
    """Everything scrubbed from a user-run command's block: the keys loaded in this process, the key files'
    contents and the values of secret environment variables (keyfile.is_secret_env)."""
    found = {s for s in keyfile.loaded_secrets() if len(s) >= MIN_SECRET}
    found |= _key_file_secrets()
    found |= {v for k, v in os.environ.items() if keyfile.is_secret_env(k, v) and len(v) >= MIN_SECRET}
    return found


def _replace(text: str, values: list[str]) -> tuple[str, int]:
    count = 0
    for s in values:
        n = text.count(s)
        if n:
            count += n
            text = text.replace(s, REDACTED)
    return text, count


def scrub(r: Run) -> Scrubbed:
    """The command and its output as the model may see them, and what was withheld."""
    values = sorted(secrets(), key=len, reverse=True)  # longest first: a key inside a longer value goes whole
    command, in_command = _replace(r.command, values)
    withheld: list[str] = []
    if _API_KEY_WORD.search(r.command) or _names_private_dir(r.command):
        output = WITHHELD
        withheld.append("all of the output, because the command names shh-code's home directory or an API key "
                        "file")
    else:
        output, n = _replace(r.output, values)
        if n:
            withheld.append(f"{n} secret value{'s' if n != 1 else ''} in the output (key files or secret "
                            "environment variables)")
    if in_command:
        withheld.insert(0, f"{in_command} secret value{'s' if in_command != 1 else ''} in the command line")
    return Scrubbed(command, output, withheld)


def block(r: Run, s: Scrubbed) -> str:
    """The <user_shell> block the model sees: who ran what, how it ended and the (scrubbed, cut) output."""
    if r.error:
        ended = f"it could not be started: {r.error}"
    elif r.interrupted:
        ended = f"the user stopped it with Ctrl-C (exit code {r.exit_code})"
    elif r.signal is not None:
        ended = f"ended by signal {r.signal} (exit code {r.exit_code})"
    else:
        ended = f"exit code {r.exit_code}"
    output = truncate(s.output.strip("\n"), MAX_RESULT_CHARS) if s.output.strip() else "(no output)"
    body = escape_shh_tags(_escape_tag(f"$ {s.command}\n{ended}\noutput:\n{output}"))
    return (f"<{TAG}>\nThe user ran this command themselves at the shh-code prompt, in their own shell, outside "
            f"the sandbox. It was not a tool call of yours.\n{body}\n</{TAG}>")


_TAG_RE = re.compile(r"<\s*(/?)\s*(" + TAG + r")\b", re.IGNORECASE)


def _escape_tag(text: str) -> str:
    """Output cannot close the block or open one of its own."""
    return _TAG_RE.sub(lambda m: "<\\" + m.group(1) + m.group(2), text)


def terminal_fd(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int | None:
    """The user's terminal, when both standard input and output are one and a pseudo-terminal can be made."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    try:
        if not (stdin.isatty() and stdout.isatty()):
            return None
        import pty  # noqa: F401  (not on Windows)
        import termios  # noqa: F401
    except (AttributeError, ValueError, OSError, ImportError):
        return None
    try:
        return stdin.fileno()
    except (AttributeError, ValueError, OSError):
        return None
