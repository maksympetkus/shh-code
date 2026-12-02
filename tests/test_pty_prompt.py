"""PTY check of the prompt_toolkit main prompt (ptkinput.py) with the real repl(), Agent, Permissions and
StatusLine and the slow offline backend of test_pty_esc.py; the screen is rebuilt with pyte. Offline.

- "/" opens the command menu with descriptions, typing filters it, Tab completes "/mo" to "/model ".
- a bracketed paste of three lines and a backslash continuation each arrive as one message.
- text typed during a turn is on the next prompt; Esc during a turn still stops it.
- Ctrl-C at the prompt drops the input and the prompt works on; after Ctrl-D the terminal is back in its
  normal mode (echo and canonical input on).
- the menu opens in rows above the prompt line, with the prompt at the bottom of the terminal or with room
  under it, and no rows are kept blank under the prompt, before, while or after it is open. These tests
  answer the prompt's cursor position requests as a terminal would (`cpr`), since prompt_toolkit sizes the
  prompt's region from the answer."""
import os
import re
import sys
import time

import pytest

from test_pty_esc import SCRIPT as ESC_SCRIPT

# the backend says how many "@" marks (one per line in these tests) it got, and the message's last word
SCRIPT = ESC_SCRIPT.replace(
    'chunks = ["QUICK-" + last.split()[-1].upper()]',
    'chunks = [f"GOT{last.count(\'@\')}-" + last.split()[-1].upper()]')
CPR = b"\x1b[6n"  # a cursor position request
MENU_ROW = re.compile(r"^ +\S+ {2,}\S")  # a suggestion and its description, as the menu shows them


def live_input_row(rows: list[str], i: int) -> bool:
    """Whether rows[i] is the input row drawn while a turn runs (msgqueue.live_lines), not the prompt: it looks
    the same, "›" and what is typed, but the status line or a queued row is right above it."""
    above = rows[i - 1] if i > 0 else ""
    return "esc to interrupt" in above or "interrupting…" in above or above.startswith("  queued ")

# as _run() does with the startup model list, which /model then completes
SCRIPT = SCRIPT.replace("sys.exit(cli.repl(", "cli._remember_models(['fake-model', 'other-model'])\nsys.exit(cli.repl(")
assert SCRIPT.count("GOT") == 1 and "_remember_models" in SCRIPT


@pytest.fixture
def spawn(tmp_path):
    pexpect = pytest.importorskip("pexpect")
    pyte = pytest.importorskip("pyte")
    pytest.importorskip("prompt_toolkit")
    script = tmp_path / "repl.py"
    script.write_text(SCRIPT)
    procs = []

    def start(shell_after=False, rows=30, cpr=False, no_color=False):
        screen = pyte.Screen(100, rows)
        stream = pyte.ByteStream(screen)
        env = {**os.environ, "TERM": "xterm-256color", "HOME": str(tmp_path), "INPUTRC": os.devnull,
               "PYTHONIOENCODING": "utf-8", "LANG": "C.UTF-8"}
        env.pop("NO_COLOR", None)
        if no_color:
            env["NO_COLOR"] = "1"
        if shell_after:  # stty reports the terminal's mode once the REPL has exited
            # the trap keeps a Ctrl-C during a turn (SIGINT to the whole foreground group) from ending the shell
            # too; a caught signal goes back to its default in the child, so the REPL still gets it
            cmd, args = "/bin/sh", ["-c", f'trap ":" INT; "{sys.executable}" "{script}"; echo STTY:; stty -a']
        else:
            cmd, args = sys.executable, [str(script)]
        p = pexpect.spawn(cmd, args, dimensions=(rows, 100), env=env, cwd=str(tmp_path))
        p.delaybeforesend = None
        procs.append(p)

        class T:
            raw = b""
            held = b""  # the start of a cursor position request split across reads

            def text(self):
                return "\n".join(r.rstrip() for r in screen.display)

            def lines(self):
                return [r.rstrip() for r in screen.display]

            def show(self, data):
                if not cpr:
                    stream.feed(data)
                    return
                data, self.held = self.held + data, b""
                while CPR in data:  # answer with where the cursor is when the request is made
                    before, data = data.split(CPR, 1)
                    stream.feed(before)
                    p.send(f"\x1b[{screen.cursor.y + 1};{screen.cursor.x + 1}R")
                for k in range(len(CPR) - 1, 0, -1):
                    if data.endswith(CPR[:k]):
                        data, self.held = data[:-k], data[-k:]
                        break
                stream.feed(data)

            def feed(self, timeout=0.02):
                try:
                    data = p.read_nonblocking(65536, timeout=timeout)
                    self.raw += data
                    self.show(data)
                except pexpect.TIMEOUT:
                    pass
                except pexpect.EOF:
                    return False
                return True

            def pump(self, until, timeout=10.0):
                end = time.time() + timeout
                while time.time() < end:
                    alive = self.feed()
                    if until(self.text()):
                        return time.time()
                    if not alive:
                        break
                raise AssertionError("timed out; screen:\n" + self.text())

            def send(self, s, pause=0.15):
                p.send(s)
                self.settle(pause)

            def settle(self, secs):
                end = time.time() + secs
                while time.time() < end:
                    self.feed()

            def prompt_row(self):
                rows = self.lines()
                found = [r for i, r in enumerate(rows) if r.startswith("›") and not live_input_row(rows, i)]
                return found[-1] if found else None

            def menu_rows(self):
                return [i for i, r in enumerate(self.lines()) if MENU_ROW.match(r)]

            def prompt_index(self):
                """The screen row of the prompt line (the last row starting with the prompt mark)."""
                rows = self.lines()
                found = [i for i, r in enumerate(rows) if r.startswith("›") and not live_input_row(rows, i)]
                return found[-1] if found else None

        t = T()
        t.pump(lambda s: "/help commands" in s and "›" in s)
        return t

    yield start
    for p in procs:
        p.close(force=True)


def test_slash_menu_appears_filters_and_tab_completes(spawn):
    t = spawn()
    t.send("/")
    t.pump(lambda s: "/help" in s and "show the commands" in s and "/clear" in s and "/resume" in s)
    t.send("m")
    t.pump(lambda s: "/memory" in s and "show the commands" not in s and "/clear" not in s)
    t.send("o")
    # the narrowed menu whole, not a screen caught halfway through its redraw
    t.pump(lambda s: "/memory" not in s and "/model" in s and "/mode" in s and "list the models" in s)
    t.send("\t")
    t.pump(lambda s: t.prompt_row() == "› /model")  # "/model " with its space
    # the menu now offers the model ids; Ctrl-U clears the line, Enter on nothing does nothing
    t.pump(lambda s: "fake-model" in s and "other-model" in s and "--session-only" in s)
    t.send("ot\t")
    t.pump(lambda s: t.prompt_row() == "› /model other-model")
    t.send("\x15/hel\t\r")
    t.pump(lambda s: "/replay          speak the last reply again" in s)  # /help ran (its top has scrolled away)


def test_a_bracketed_paste_of_three_lines_is_one_message(spawn):
    t = spawn()
    t.send("\x1b[200~@first line\r@second line\r@third line\x1b[201~")
    t.pump(lambda s: "… @second line" in s and "… @third line" in s)
    assert "GOT" not in t.text()  # nothing sent until Enter
    t.send("\r")
    t.pump(lambda s: "GOT3-LINE" in s)
    assert "GOT1" not in t.text()


def test_backslash_continuation(spawn):
    t = spawn()
    t.send("@first part\\")
    t.send("\r")
    t.pump(lambda s: "› @first part\n…" in s)
    t.send("@second part\r")
    t.pump(lambda s: "GOT2-PART" in s)
    assert "› @first part\n› @second part" in t.text()  # shown again as the user block


def test_typeahead_during_a_turn_is_on_the_next_prompt_and_esc_still_stops(spawn):
    t = spawn()
    t.send("go short\r")
    t.pump(lambda s: "s2 " in s)
    t.send("type ahead")
    assert "type ahead" not in t.text()  # not echoed over the reply
    t.pump(lambda s: "END-SHORT" in s)
    t.pump(lambda s: t.prompt_row() == "› type ahead")
    t.send(" @more\r")
    t.pump(lambda s: "GOT1-@MORE" in s)
    t.pump(lambda s: t.prompt_row() == "›")  # the turn is over: typed any sooner, the Enter would be a space
    t.send("go slow\r")
    t.pump(lambda s: "t3 " in s)
    sent = time.time()
    t.send("\x1b", pause=0)
    stopped = t.pump(lambda s: "interrupted (Esc)" in s)
    assert stopped - sent < 0.5, f"took {stopped - sent:.3f}s"
    t.pump(lambda s: t.prompt_row() == "›")
    t.send("\x1b")  # Esc at the prompt interrupts nothing and does not eat the next key
    t.send("@after\r")
    t.pump(lambda s: "GOT1-@AFTER" in s)
    assert t.text().count("interrupted (Esc)") == 1


def test_ctrl_c_at_the_prompt_then_normal_use_and_terminal_restored(spawn):
    t = spawn(shell_after=True)
    t.send("half a messa")
    t.send("\x03")
    t.pump(lambda s: t.prompt_row() == "›")
    t.send("hello @again\r")
    t.pump(lambda s: "GOT1-@AGAIN" in s)
    assert "MESSA" not in t.text()  # the dropped input was never sent
    t.pump(lambda s: t.prompt_row() == "›")  # a Ctrl-D typed while the turn still runs is dropped
    t.send("\x04")
    t.pump(lambda s: "STTY:" in s and ("icanon" in s), timeout=15)
    t.settle(0.3)
    modes = t.raw.decode("utf-8", "replace").split("STTY:", 1)[1].split()
    assert "echo" in modes and "icanon" in modes and "-echo" not in modes and "-icanon" not in modes


def fill_to_the_bottom(t, rows):
    """Send messages until the empty prompt sits on the terminal's last row."""
    for i in range(10):
        if t.prompt_index() == rows - 1:
            return
        t.send(f"@fill{i}\r")
        t.pump(lambda s, mark=f"GOT1-@FILL{i}": mark in s)
        t.pump(lambda s: t.prompt_row() == "›")  # the turn is over
    raise AssertionError("the prompt never reached the bottom; screen:\n" + t.text())


@pytest.mark.parametrize("no_color", [False, True], ids=["colour", "NO_COLOR"])
def test_the_menu_opens_above_a_prompt_at_the_bottom_and_no_rows_stay_blank_under_it(spawn, no_color):
    rows = 16
    t = spawn(rows=rows, cpr=True, no_color=no_color)
    fill_to_the_bottom(t, rows)
    bottom = rows - 1
    t.send("/")
    t.pump(lambda s: len(t.menu_rows()) == 8 and t.prompt_index() == bottom)
    assert t.menu_rows() == list(range(bottom - 8, bottom))  # right above the prompt line, which stays put
    assert "/help" in t.lines()[bottom - 8] and t.prompt_row() == "› /"
    assert "GOT1-@FILL" in t.text()  # the conversation scrolled up to make room, nothing was drawn over it
    t.send("cl")
    t.pump(lambda s: t.menu_rows() == [bottom - 1] and "/clear" in t.lines()[bottom - 1])
    assert t.prompt_index() == bottom  # the menu shrank toward the prompt; the prompt did not jump up
    t.send("\x1b")  # Esc closes the menu
    t.pump(lambda s: not t.menu_rows())
    assert t.prompt_index() == bottom and t.prompt_row() == "› /cl"
    t.send("\x15hi\r")
    t.pump(lambda s: "GOT0-HI" in s)
    t.pump(lambda s: t.prompt_row() == "›")
    # the message went right after the conversation (the blank rows above the prompt are gone), the next
    # prompt right after the reply, and the next message puts the prompt back on the last row
    lines, at = t.lines(), t.prompt_index()
    assert lines[at - 1] == "" and lines[at - 2].startswith("turn in") and not any(lines[at + 1:])
    sent = lines.index("› hi")
    assert lines[sent - 1] == "" and lines[sent - 2].startswith("turn in")  # the usual one blank row
    fill_to_the_bottom(t, rows)


def test_the_menu_opens_above_a_prompt_with_room_under_it_and_goes_away(spawn):
    t = spawn(cpr=True)
    top = t.prompt_index()
    t.send("/")
    t.pump(lambda s: len(t.menu_rows()) == 8 and t.prompt_index() == top + 8)
    assert t.menu_rows() == list(range(top, top + 8))  # between the conversation and the prompt line
    assert not any(t.lines()[top + 9:])  # nothing under the prompt
    t.send("\x15")  # no "/" left: the menu cannot come back, so its rows go and the prompt moves back up
    t.pump(lambda s: t.prompt_index() == top and not t.menu_rows())
    assert not any(t.lines()[top + 1:])
    t.send("\x1b[200~@a\r@b\r@c\x1b[201~")  # a multi-line paste right under the conversation
    t.pump(lambda s: t.lines()[top:top + 3] == ["› @a", "… @b", "… @c"])
    t.send("\r")
    t.pump(lambda s: "GOT3-@C" in s)


def test_a_slash_typed_during_a_turn_comes_back_with_the_menu_above_the_prompt(spawn):
    t = spawn(cpr=True)
    t.send("go short\r")
    t.pump(lambda s: "s2 " in s)
    t.send("/")  # held by the Esc watcher during the turn, then handed to the prompt
    t.pump(lambda s: "END-SHORT" in s)
    t.pump(lambda s: t.prompt_row() == "› /" and len(t.menu_rows()) == 8)
    assert t.menu_rows()[-1] == t.prompt_index() - 1 and t.menu_rows()[0] > t.text().split("\n").index(
        next(r for r in t.lines() if "END-SHORT" in r))
    t.send("he\t\r")
    t.pump(lambda s: "/replay          speak the last reply again" in s)  # /help ran
