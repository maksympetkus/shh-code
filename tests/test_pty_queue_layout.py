"""PTY check: the message queue's layout while a turn runs. Runs the real repl(), Agent, EscWatcher and
StatusLine under a pseudo-terminal with a scripted offline backend that waits in "Waiting for response" until the
test lets it go; the screen is rebuilt with pyte.

- busy with nothing typed: the bottom row is an empty "›" input row, the status line above it;
- typed lines become dim "  queued › …" rows above the input row, in order, and the draft shows on the input row;
- at the next pause they go to the model as one message: the rows leave the live area and the messages appear
  once in the scrollback, as typed;
- the draft left unsent starts the next prompt;
- the cursor is visible after the draft on the input row after every key, spinner tick and stretch of streamed
  text (raw mode: it follows the text while the live area is off), and after Ctrl-C, exit and a crash.

Set SHH_PTY_SCREEN to a file path to keep the busy screen (with two queued rows and a draft) for a look, and the
screen after delivery in the same path plus ".after"."""
import os
import sys
import textwrap
import time

import pytest

SCRIPT = textwrap.dedent("""
    import os, sys, time
    from shh_code import cli
    from shh_code.agent import Agent
    from shh_code.backends.base import (WAIT, AttestationReport, Backend, Check, ModelInfo,
                                           ResponseVerification, StreamEvent)
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    ADDR = "0xabcdef0123456789abcdef0123456789abcdef01"

    class Held(Backend):
        name = "fake"
        def __init__(self):
            super().__init__()
            self._last = None
        def list_models(self):
            return [ModelInfo("fake-model", "TEST")]
        def attest(self, model):
            return AttestationReport("fake", model, "TEST", ADDR, [Check("quote", True, "ok")], [])
        def chat_stream(self, messages, *, max_tokens=None, temperature=None):
            self._last = None
            last = messages[-1]["content"]
            if "[Sent while you were working" in last:
                reply = "GOT-QUEUED " + str(last.count("[1] first queued") + last.count("[2] second one"))
            elif "<tool_result" in last:
                reply = "NO-QUEUE"
            else:
                self._status(WAIT)
                end = time.time() + 30
                while not os.path.exists("release") and time.time() < end:
                    time.sleep(0.05)
                reply = '<tool_call>{"name": "DateTime", "arguments": {}}</tool_call>'
            yield StreamEvent("content", reply)
            self._last = ResponseVerification(True, True, [Check("sig", True)])
        def last_verification(self):
            return self._last

    status = StatusLine(sys.stderr, animations=False)
    ui = UI(color=True, status=status, markdown=False)
    agent = Agent(Held(), Permissions(interactive=True), ui, cwd=".", signing_address=ADDR)
    sys.exit(cli.repl(agent, ui, interactive=True))
""")

COLS, LINES = 80, 24


def test_queued_rows_sit_above_an_input_row_and_leave_on_delivery(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    screen = pyte.Screen(COLS, LINES)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8", "SHH_HOME": str(tmp_path / "shh")}
    env.pop("NO_COLOR", None)
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(LINES, COLS), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None

    def rows():
        return [r.rstrip() for r in screen.display]

    def shown():
        r = rows()
        while r and not r[-1]:
            r.pop()
        return r

    def pump(until, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                stream.feed(p.read_nonblocking(65536, timeout=0.02))
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                break
            if until([""] * 4 + shown()):  # padded, so s[-4] is there on a short screen
                return
        raise AssertionError("timed out; screen:\n" + "\n".join(rows()))

    def typed(keys):
        p.send(keys)
        time.sleep(0.15)  # each line its own read: several lines in one read are a paste

    try:
        pump(lambda s: any("/help commands" in r for r in s) and s[-1] == "›")
        p.send("go\r")
        # busy, nothing typed: the status line, then an empty input row at the bottom
        pump(lambda s: "Waiting for response" in s[-2] and s[-1] == "›")
        typed("first queued\r")
        typed("second one\r")
        typed("partial dra")
        pump(lambda s: s[-3:] == ["  queued › first queued", "  queued › second one", "› partial dra"]
             and "Waiting for response" in s[-4])
        busy = rows()
        if os.environ.get("SHH_PTY_SCREEN"):
            with open(os.environ["SHH_PTY_SCREEN"], "w", encoding="utf-8") as f:
                f.write("\n".join(busy).rstrip() + "\n")
        # the input row's marker is bold, as the idle prompt's is (pyte keeps no record of the queued rows' dim)
        assert screen.buffer[len(shown()) - 1][0].bold
        assert all(len(r) <= COLS - 1 for r in busy)

        (tmp_path / "release").write_text("")  # the tool round, then the queued messages at the pause
        pump(lambda s: any("GOT-QUEUED 2" in r for r in s) and s[-1].startswith("›"))
        final = shown()
        assert not any(r.startswith("  queued ›") for r in final), final  # gone from the live area
        assert sum(r.strip() == "› first queued" for r in final) == 1  # echoed once, as typed
        assert sum(r.strip() == "› second one" for r in final) == 1
        assert not any("[Sent while" in r or "[1]" in r for r in final)
        echo = next(i for i, r in enumerate(final) if r.strip() == "› first queued")
        assert echo < next(i for i, r in enumerate(final) if "GOT-QUEUED" in r)
        pump(lambda s: s[-1] == "› partial dra")  # the unsent draft starts the next prompt
        if os.environ.get("SHH_PTY_SCREEN"):
            with open(os.environ["SHH_PTY_SCREEN"] + ".after", "w", encoding="utf-8") as f:
                f.write("\n".join(rows()).rstrip() + "\n")
    finally:
        p.close(force=True)


# ---------------------------------------------------------------- the cursor while a turn runs

CURSOR_SCRIPT = textwrap.dedent("""
    import os, sys, time
    from shh_code import cli
    from shh_code.agent import Agent
    from shh_code.backends.base import (WAIT, AttestationReport, Backend, Check, ModelInfo,
                                           ResponseVerification, StreamEvent)
    from shh_code.permissions import Permissions
    from shh_code.status import StatusLine
    from shh_code.ui import UI

    ADDR = "0xabcdef0123456789abcdef0123456789abcdef01"
    MD = os.environ.get("MD") == "1"

    def hold(name):
        end = time.time() + 30
        while not os.path.exists(name) and time.time() < end:
            time.sleep(0.05)

    class Stepped(Backend):
        name = "fake"
        def __init__(self):
            super().__init__()
            self._last = None
        def list_models(self):
            return [ModelInfo("fake-model", "TEST")]
        def attest(self, model):
            return AttestationReport("fake", model, "TEST", ADDR, [Check("quote", True, "ok")], [])
        def chat_stream(self, messages, *, max_tokens=None, temperature=None):
            self._last = None
            if "[Sent while you were working" in messages[-1]["content"]:
                yield StreamEvent("content", "GOT-QUEUED")
            else:
                self._status(WAIT)
                hold("stream")
                # Markdown prints the paragraph as a block once the blank line ends it; raw prints as it comes
                yield StreamEvent("content", "STREAMED-A part one." + ("\\n\\n" if MD else ""))
                hold("resume")
                self._status(WAIT)  # back to waiting: the live area returns under the streamed text
                hold("release")
                yield StreamEvent("content", "END-REPLY")
            self._last = ResponseVerification(True, True, [Check("sig", True)])
        def last_verification(self):
            return self._last

    status = StatusLine(sys.stderr, animations=None)  # the plain spinner: a new frame every tick
    ui = UI(color=True, status=status, markdown=MD)
    agent = Agent(Stepped(), Permissions(interactive=True), ui, cwd=".", signing_address=ADDR)
    sys.exit(cli.repl(agent, ui, interactive=True))
""")


@pytest.mark.parametrize("cols,utf8,markdown", [(80, True, False), (40, True, True), (60, False, False)],
                         ids=["raw-utf8", "narrow-markdown", "raw-ascii"])
def test_the_cursor_shows_at_the_end_of_the_draft_while_busy(tmp_path, cols, utf8, markdown):
    """While a turn runs the cursor is visible after the draft on the input row: after each key (typing, Ctrl-U,
    Up, Ctrl-X), after spinner ticks and after streamed text; in raw mode, while text streams, it follows the
    text; after Ctrl-C and at exit it is visible."""
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    script = tmp_path / "repl.py"
    script.write_text(CURSOR_SCRIPT)
    screen = pyte.Screen(cols, LINES)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
           "SHH_HOME": str(tmp_path / "shh"), "MD": "1" if markdown else "0"}
    env.pop("NO_COLOR", None)
    for var in ("LC_ALL", "LC_CTYPE", "PYTHONIOENCODING"):
        env.pop(var, None)
    env.update({"PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"} if utf8 else {"LANG": "C"})
    mark = "›" if utf8 else ">"  # the input row's marker while busy; the idle prompt (prompt_toolkit) keeps "›"
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(LINES, cols), env=env, cwd=str(tmp_path))
    p.delaybeforesend = None
    raw = bytearray()

    def shown():
        r = [row.rstrip() for row in screen.display]
        while r and not r[-1]:
            r.pop()
        return r

    def pump(until, timeout=15.0):
        end = time.time() + timeout
        while time.time() < end:
            try:
                chunk = p.read_nonblocking(65536, timeout=0.02)
                raw.extend(chunk)
                stream.feed(chunk)
            except pexpect.TIMEOUT:
                pass
            except pexpect.EOF:
                if until([""] * 4 + shown()):
                    return
                break
            if until([""] * 4 + shown()):
                return
        raise AssertionError("timed out; screen:\n" + "\n".join(shown()))

    def at_draft(draft):
        """The input row is the last row, holds `draft` (its end, when cut) and the cursor is visible right after
        it, where the next key goes."""
        s = shown()
        want = f"{mark} {draft}" if draft else mark
        if not s or not (s[-1] == want or (draft and s[-1].endswith(draft[-8:]) and "…" in s[-1] + "..."
                                           and s[-1].startswith(mark))):
            return False
        x = len(s[-1]) if draft else len(mark) + 1
        return not screen.cursor.hidden and (screen.cursor.y, screen.cursor.x) == (len(s) - 1, x)

    def cursor_where():
        return f"cursor hidden={screen.cursor.hidden} at {(screen.cursor.y, screen.cursor.x)}"

    def typed(keys):
        p.send(keys)
        time.sleep(0.15)  # each line its own read: several lines in one read are a paste

    try:
        pump(lambda s: any("/help commands" in r for r in s) and s[-1] == "›")
        p.send("go\r")
        pump(lambda s: "Waiting for response" in s[-2] and at_draft(""))  # busy, nothing typed yet
        typed("first queued\r")
        typed("second one\r")
        draft = "partial dra" if cols >= 60 else "a draft much longer than this narrow terminal is wide"
        typed(draft)
        pump(lambda s: at_draft(draft) and s[-3].endswith("first queued") and s[-2].endswith("second one"))
        assert all(len(r) <= cols - 1 for r in shown()[-4:])  # the live rows are cut, never wrapped
        # the spinner keeps ticking: the cursor is put back after every frame
        ticks = raw.count(b"\x1b[?25h")
        pump(lambda s: raw.count(b"\x1b[?25h") >= ticks + 3 and at_draft(draft))
        assert raw.rfind(b"\x1b[?25h") > raw.rfind(b"\x1b[?25l")  # the last word on the cursor: shown
        typed("\x15")  # Ctrl-U: the draft goes
        pump(lambda s: at_draft("") and s[-2].endswith("second one"))
        typed("\x1b[A")  # Up on an empty draft: the last queued entry comes back to edit
        pump(lambda s: at_draft("second one") and s[-2].endswith("first queued"))
        typed("\x18")  # Ctrl-X: the queue goes, the draft stays
        pump(lambda s: at_draft("second one") and "Waiting for response" in s[-2])

        (tmp_path / "stream").write_text("")
        pump(lambda s: any("STREAMED-A part one." in r for r in s))
        if not markdown:  # raw: the live area is off while text streams; the cursor follows the text
            pump(lambda s: s[-1].endswith("STREAMED-A part one.") and not screen.cursor.hidden)
            row = shown()[-1]
            assert (screen.cursor.y, screen.cursor.x) == (len(shown()) - 1, len(row)), cursor_where()
            assert not any(r.startswith(f"{mark} second one") for r in shown())
        else:  # Markdown: the paragraph went up as a block and the live area is back under it
            pump(lambda s: at_draft("second one") and "Writing" in s[-2])
        (tmp_path / "resume").write_text("")
        pump(lambda s: at_draft("second one") and "Waiting for response" in s[-2])
        rows = shown()
        streamed = next(i for i, r in enumerate(rows) if "STREAMED-A part one." in r)
        assert streamed < len(rows) - 2 and rows[streamed].count("STREAMED-A") == 1  # above the live area, whole
        typed("x")  # still typing at the right place after the stream
        pump(lambda s: at_draft("second onex"))

        p.send("\x03")  # Ctrl-C: the turn stops, the draft starts the next prompt, the cursor is visible
        pump(lambda s: s[-1] == "› second onex" and not screen.cursor.hidden
             and (screen.cursor.y, screen.cursor.x) == (len(shown()) - 1, len(shown()[-1])))
        p.send("\x03")
        pump(lambda s: s[-1] == "›")
        p.send("\x04")  # Ctrl-D: exit
        pump(lambda s: not p.isalive())
        p.expect(pexpect.EOF, timeout=15)
        assert not screen.cursor.hidden, "the cursor is hidden after exit"
        assert b"Traceback" not in raw
    finally:
        p.close(force=True)


def test_a_crash_while_the_line_shows_leaves_the_cursor_visible(tmp_path):
    """The status line hides the cursor while it shows without an input row; an uncaught exception still puts it
    back (StatusLine registers close() with atexit)."""
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    script = tmp_path / "crash.py"
    script.write_text(textwrap.dedent("""
        import sys, time
        from shh_code.backends.base import WAIT
        from shh_code.status import StatusLine
        st = StatusLine(sys.stderr, animations=False)
        st.set(WAIT)
        time.sleep(0.3)
        raise RuntimeError("boom")
    """))
    screen = pyte.Screen(COLS, LINES)
    stream = pyte.ByteStream(screen)
    env = {**os.environ, "TERM": "xterm-256color", "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
    p = pexpect.spawn(sys.executable, [str(script)], dimensions=(LINES, COLS), env=env, cwd=str(tmp_path))
    try:
        out = p.read()  # to EOF
        stream.feed(out)
        assert b"\x1b[?25l" in out and b"RuntimeError: boom" in out
        assert not screen.cursor.hidden
    finally:
        p.close(force=True)
