"""Offline dogfood: every user-facing feature driven end to end through the real CLI (tests/cli_child.py, the fake
backend), under a pseudo-terminal (pexpect + pyte) for the REPL and as a plain subprocess for -p and the
subcommands. Each scenario has its own HOME, SHH_HOME and project directory under tmp_path and a fake key; the
child never uses a key file from the source checkout, so nothing here can reach the real Tinfoil API.

The scenarios are started together in a thread pool (one module fixture) and each test checks one scenario's
outcome, so the module costs about as long as its slowest scenario. A scenario raises AssertionError (with the
screen) on the first thing that is not as a user should see it."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from shh_code import sandbox
from shh_code.escwatch import PROMPT_GRACE

pexpect = pytest.importorskip("pexpect")
pyte = pytest.importorskip("pyte")

CHILD = str(Path(__file__).with_name("cli_child.py"))
FAKE_KEY = "tf-FAKEKEY-dogfood-0123456789abcdef"
TWO = ["glm-5-3", "deepseek-v4-1-flash"]  # priced models, so cost estimates show
CPR = b"\x1b[6n"


def calls(*pairs) -> str:
    """A user message the fake backend answers with these tool calls (cli_child.py: CALLS:)."""
    return "CALLS:" + json.dumps([list(p) for p in pairs])


class Root:
    """One scenario's directories: home, shh (SHH_HOME) and proj (the working directory)."""

    def __init__(self, base: Path) -> None:
        self.base = base
        for d in ("home", "shh", "proj"):
            (base / d).mkdir(parents=True, exist_ok=True)
        self.home, self.shh, self.proj = base / "home", base / "shh", base / "proj"

    def env(self, conf=None, **extra) -> dict:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("SHH_", "XDG_", "TINFOIL_", "NO_COLOR", "LC_", "PYTHONIOENCODING"))
               and "proxy" not in k.lower()}
        env.update(HOME=str(self.home), SHH_HOME=str(self.shh), LANG="C.UTF-8", PYTHONIOENCODING="utf-8",
                   TINFOIL_API_KEY=FAKE_KEY, SHH_TEST_CHILD=json.dumps(conf or {}), TERM="xterm-256color",
                   INPUTRC=os.devnull)
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        return env

    def run(self, *argv, conf=None, cwd=None, stdin="", **env) -> tuple[int, str]:
        """A non-interactive run: (exit code, stdout + stderr)."""
        r = subprocess.run([sys.executable, CHILD, *argv], cwd=cwd or self.proj, env=self.env(conf, **env),
                           input=stdin, capture_output=True, text=True, timeout=60)
        out = r.stdout + "\n" + r.stderr
        assert "Traceback" not in out, out
        assert FAKE_KEY not in out, out
        return r.returncode, out

    def tty(self, *argv, conf=None, cols=120, rows=200, cwd=None, **env) -> "Term":
        return Term(self, list(argv), conf, cols, rows, cwd, env)


class Term:
    """The REPL under a pseudo-terminal, its screen rebuilt with pyte. Cursor position requests are answered as
    a terminal would (prompt_toolkit otherwise waits a second for them after Enter)."""

    def __init__(self, root: Root, argv, conf, cols, rows, cwd, env) -> None:
        self.screen = pyte.Screen(cols, rows)
        self.stream = pyte.ByteStream(self.screen)
        self.raw = b""
        self.held = b""
        self.p = pexpect.spawn(sys.executable, [CHILD, *argv], dimensions=(rows, cols), env=root.env(conf, **env),
                               cwd=str(cwd or root.proj))
        self.p.delaybeforesend = None

    def text(self) -> str:
        return "\n".join(r.rstrip() for r in self.screen.display)

    def flat(self) -> str:
        """The screen as one string, rows that wrap joined back up and runs of spaces as one: what to look for
        whole messages in, whatever the width."""
        return re.sub(r" +", " ", "".join(self.screen.display))

    def has(self, text: str) -> bool:
        return re.sub(r" +", " ", text) in self.flat()

    def rows(self) -> list[str]:
        return [r.rstrip() for r in self.screen.display if r.strip()]

    def _feed(self, timeout=0.02) -> bool:
        try:
            data = self.p.read_nonblocking(65536, timeout=timeout)
        except pexpect.TIMEOUT:
            return True
        except pexpect.EOF:
            return False
        self.raw += data
        data, self.held = self.held + data, b""
        while CPR in data:
            before, data = data.split(CPR, 1)
            self.stream.feed(before)
            self.p.send(f"\x1b[{self.screen.cursor.y + 1};{self.screen.cursor.x + 1}R")
        for k in range(len(CPR) - 1, 0, -1):
            if data.endswith(CPR[:k]):
                data, self.held = data[:-k], data[-k:]
                break
        self.stream.feed(data)
        return True

    def wait(self, until, timeout=20.0, what="") -> None:
        """Until `until(screen text)` holds (a string: is on screen)."""
        test = (lambda s: self.has(until)) if isinstance(until, str) else until
        end = time.time() + timeout
        while time.time() < end:
            alive = self._feed()
            if test(self.text()):
                return
            if not alive:
                break
        raise AssertionError(f"timed out waiting for {what or until!r}; screen:\n{self.text()}")

    def wait_more(self, needle: str, before: int, timeout=20.0) -> None:
        """Until `needle` is on screen more than `before` times."""
        self.wait(lambda s: s.count(needle) > before, timeout, f"another {needle!r}")

    def settle(self, secs: float) -> None:
        end = time.time() + secs
        while time.time() < end:
            if not self._feed():
                return

    def at_prompt(self) -> bool:
        """The idle prompt: "›" on the last row with a blank row above it. The input row drawn while a turn runs
        looks the same but always has the status line or a queued row right above it (msgqueue.live_lines)."""
        rows = [r.rstrip() for r in self.screen.display]
        while rows and not rows[-1]:
            rows.pop()
        return bool(rows) and rows[-1] == "›" and (len(rows) < 2 or not rows[-2])

    def prompt(self, timeout=20.0) -> None:
        self.wait(lambda s: self.at_prompt(), timeout, "the prompt")

    def start(self) -> "Term":
        self.wait(lambda s: "/help commands" in s and self.at_prompt(), 30, "the first prompt")
        return self

    def send(self, s: str) -> None:
        self.p.send(s)

    def say(self, line: str) -> None:
        """Type a message and Enter; wait until the turn is over and the prompt is back."""
        n = self.text().count("› ")
        self.send(line + "\r")
        self.wait(lambda s: s.count("› ") > n and self.at_prompt(), 30, f"the end of {line[:40]!r}")

    def asked(self, needle: str, before: int) -> None:
        """A question with `needle` is on screen for the (before+1)th time and complete up to its final ':'."""
        self.wait(lambda s: s.count(needle) > before and self.rows()[-1].rstrip().endswith(":"), 20,
                  f"question {needle!r}")
        time.sleep(PROMPT_GRACE + 0.1)  # a question reads only keys pressed after it was shown (escwatch.py)

    def close(self) -> None:
        self.p.close(force=True)
        assert b"Traceback" not in self.raw, self.text()
        assert FAKE_KEY.encode() not in self.raw


def check(cond, what, out=""):
    if not cond:
        raise AssertionError(f"{what}\n---\n{out}")


# ------------------------------------------------------------------------------------------------- scenarios

def s_code_tools_noninteractive(root: Root):
    (root.proj / "a.txt").write_text("hello\n")
    code, out = root.run("-p", calls(("Read", {"path": "a.txt"}), ("Grep", {"pattern": "hel"}),
                                     ("Glob", {"pattern": "*.txt"})))
    check(code == 0 and "a.txt:1:hello" in out and "batch · 3 calls" in out, "read/grep/glob batch", out)
    w = calls(("Write", {"path": "w.txt", "content": "one line\n"}))
    code, out = root.run("-p", w)
    check(code == 4 and not (root.proj / "w.txt").exists(), "Write without --yes is denied (exit 4)", out)
    code, out = root.run("-p", w, "--yes")
    check(code == 0 and (root.proj / "w.txt").read_text() == "one line\n", "Write with --yes", out)
    b = calls(("Bash", {"network": False, "command": "echo ran > b.txt"}))
    code, out = root.run("-p", b, "--yes")
    check(code == 4 and "--yes does not cover Bash" in out, "--yes never approves Bash", out)
    check("Say how you want to go on" not in out and "so the turn ended." in out, "-p denial wording", out)
    code, out = root.run("-p", b, "--allow-bash")
    check(code == 0 and (root.proj / "b.txt").exists(), "--allow-bash runs Bash", out)


def s_permission_prompts(root: Root):
    (root.proj / "a.txt").write_text("hello\n")
    t = root.tty().start()
    try:
        t.send(calls(("Read", {"path": "a.txt"}), ("Edit", {"path": "a.txt", "old_string": "hello",
                                                            "new_string": "bye"})) + "\r")
        t.asked("[a]lways for Edit", 0)
        check(t.has("-hello") and t.has("+bye"), "the Edit question shows the diff", t.text())
        t.send("y\r")
        t.prompt()
        check((root.proj / "a.txt").read_text() == "bye\n", "y applies the edit", t.text())
        t.send(calls(("Write", {"path": "b.txt", "content": "new\n"})) + "\r")
        t.asked("[a]lways for Write", 0)
        # a colour terminal: the styled preview (preview.py) with its header and the content
        check(t.has("b.txt · new file · 1 line") and t.has("│  new"), "the Write question shows the content",
              t.text())
        t.send("a\r")
        t.prompt()
        n = t.text().count("[a]lways for Write")
        t.say(calls(("Write", {"path": "c.txt", "content": "c\n"})))
        check(t.text().count("[a]lways for Write") == n and (root.proj / "c.txt").exists(), "always for Write",
              t.text())
        t.send(calls(("Edit", {"path": "c.txt", "old_string": "c", "new_string": "d"})) + "\r")
        t.asked("[a]lways for Edit", 1)
        t.send("s\r")  # [s]top
        t.prompt()
        check((root.proj / "c.txt").read_text() == "c\n", "n leaves the file alone", t.text())
        check(t.has("Stopped: you denied Edit, so the turn ended. Say how you want to go on."),
              "the denial ends the turn", t.text())
    finally:
        t.close()


def s_chat_mode(root: Root):
    code, out = root.run("chat", "-p", calls(("Calc", {"expression": "2+3*4"})))
    check(code == 0 and "14" in out and "chat mode   tools: Calc" in out, "chat mode Calc", out)
    code, out = root.run("chat", "-p", calls(("Read", {"path": "x"})))
    check("unknown tool 'Read'" in out, "chat mode has no file tools", out)
    check("resume with shh-code chat -r" in out, "chat sessions resume in chat mode", out)


def s_subagents(root: Root):
    t = root.tty(conf={"models": TWO, "usage": True}).start()
    try:
        t.send(calls(("Agent", {"description": "look", "prompt": "SUBTASK-SLOW", "subagent_type": "explore"}),
                     ("Agent", {"description": "work", "prompt": "SUBTASK-SLOW", "subagent_type": "general",
                                "model": "deepseek-v4-1-flash"})) + "\r")
        t.wait(lambda s: "] Writing" in s and s.count("Writing") >= 2, what="two sub-agent status rows")
        s = t.flat()
        check("▸ Agent [explore#1 · glm-5-3] look" in s and "▸ Agent [general#2 · deepseek-v4-1-flash] work" in s,
              "start lines name the model", s)
        check("[explore#1 · glm-5-3] Writing" in s and "[general#2 · deepseek-v4-1-flash] Writing" in s,
              "status rows name the model", s)
        check("batch · 2 calls · 2 in parallel" in s, "parallel batch", s)
        t.send("\x1b")
        t.wait("interrupted (Esc)")
        t.prompt()
        check(t.has("stopped · 2 stopped"), "Esc stops both sub-agents", t.text())
        check(t.has("(sub-agents $"), "the cost line splits out the sub-agents", t.text())
    finally:
        t.close()


def s_batch_ascii(root: Root):
    two = calls(("Grep", {"pattern": "x"}), ("Glob", {"pattern": "*"}))
    _, out = root.run("-p", two, LANG="C", PYTHONIOENCODING=None)
    check("+- batch: 2 calls" in out and "╭" not in out and "│" not in out, "LANG=C draws the box in ASCII", out)
    _, out = root.run("-p", two, PYTHONIOENCODING=None)
    check("╭─ batch · 2 calls" in out and "╰─ done" in out, "a UTF-8 locale draws the Unicode box", out)


def s_web(root: Root):
    t = root.tty(conf={"web": True}).start()
    try:
        q = calls(("WebSearch", {"query": "pyte terminal emulator"}))
        t.send(q + "\r")
        t.asked("Send this search?", 0)
        s = t.flat()
        check("query: pyte terminal emulator" in s and "who sees it:" in s, "the search question shows the query", s)
        t.send("y\r")
        t.prompt()
        check(t.has("✓ attested websearch enclave") and t.has("sources:"), "search ran", t.text())
        check(t.has("(web $"), "the cost line splits out web calls", t.text())
        t.send(q + "\r")
        t.asked("Send this search?", 1)  # asked again: a yes is for that one query
        t.send("n\r")
        t.prompt()
        t.send(calls(("WebFetch", {"url": "https://example.org/page", "prompt": "what does it say"})) + "\r")
        t.asked("Fetch this page?", 0)
        check(t.has("url: https://example.org/page"), "the fetch question shows the URL", t.text())
        t.send("y\r")
        t.prompt()
        check(t.has("verified 3 responses"), "the quarantined reader's reply is verified too", t.text())
    finally:
        t.close()
    # an http:// URL fetched from this machine is asked about as https first; plain http only after https failed
    t = root.tty("--web-fetch", "local", conf={"web": True, "web_tls_fail": ["https://plain.example/"]}).start()
    try:
        t.send(calls(("WebFetch", {"url": "http://plain.example/", "prompt": "what"})) + "\r")
        t.asked("Fetch this page?", 0)
        check(t.has("url: https://plain.example/, upgraded from http://plain.example/"),
              "the question shows the https URL it was upgraded to", t.text())
        t.send("a\r")
        t.asked("Fetch it over plain http?", 0)
        check(t.has("local fetches approved for this session; sites see your IP address unless you use a VPN."),
              "the first always says what it means", t.text())
        check(t.has("https failed: TLS handshake failed.") and t.has("this is asked every time"),
              "the plain-http question says why, and that it is asked every time", t.text())
        check("[a]lways" not in t.rows()[-1], "no always for plain http", t.text())
        t.send("y\r")
        t.prompt()
        t.say(calls(("WebFetch", {"url": "http://other.example/", "prompt": "what"})))
        check(t.text().count("Fetch this page?") == 1, "always covers the next upgraded fetch", t.text())
        t.send(calls(("WebFetch", {"url": "http://plain.example/", "prompt": "what"})) + "\r")
        t.asked("Fetch it over plain http?", 1)  # always never covers plain http
        t.send("n\r")
        t.prompt()
        t.send("/audit\r")
        t.wait(lambda s: t.has("upgraded to https, which failed (TLS handshake failed); plain http approved")
               and t.has("plain http denied") and t.has("upgraded to https · 2 sources"), 20,
               "/audit says upgraded or fell back")
        t.prompt()
    finally:
        t.close()
    s = calls(("WebSearch", {"query": "q"}))
    _, out = root.run("--no-web", "-p", s, conf={"web": True})
    check("WebSearch is not available: web access is off" in out, "--no-web", out)
    (root.shh / "settings.json").write_text('{"web": false}')
    _, out = root.run("-p", s, conf={"web": True})
    check("WebSearch is not available: web access is off" in out and "● WebSearch(query='q')" in out,
          "settings web:false, with the call's own line", out)


def s_sealed(root: Root):
    shutil.rmtree(root.shh)
    shutil.rmtree(root.home)
    root.home.mkdir()
    code, out = root.run("--sealed", "--allow-bash", "-p",
                         calls(("Bash", {"network": False, "command": "echo x", "sandbox": False}), ("WebFetch", {"url": "https://x"}),
                               ("MemoryRead", {})), conf={"web": True})
    check(code == 0 and "sealed: no web tools" in out and "incognito: nothing" in out, "the sealed banner", out)
    check("▸ WebFetch(url='https://x')" in out and "sealed (--sealed), so it has no web access" in out,
          "no web when sealed", out)
    check("never run outside the sandbox; nobody was asked" in out and "MemoryRead is not available" in out,
          "no unsandboxed Bash or memory", out)
    _, out = root.run("chat", "--sealed", "-p", "hi")
    check("chat mode   tools: Calc, DateTime, Encode, RegexTest\n" in out, "sealed chat tool list", out)
    check(not root.shh.exists() and not any(root.home.iterdir()), "nothing written in HOME or SHH_HOME",
          str(list(root.base.rglob("*"))))


def s_memory(root: Root):
    t = root.tty().start()
    try:
        t.send("# always use tabs in Makefiles\r")
        t.wait("[p]roject or [u]ser")
        t.send("\r")
        t.wait("Saved memory")
        t.prompt()
        t.say("/memory")
        check(t.has("project  user") and t.has("always use tabs in Makefiles"), "/memory lists it",
              t.text())
    finally:
        t.close()
    t = root.tty("--incognito").start()
    try:
        t.say("# not this one")
        check(t.has("Not saved") and t.has("read-only"), "incognito memory is read-only", t.text())
    finally:
        t.close()


def s_sessions(root: Root):
    root.run("-p", "first message")
    code, out = root.run("-c", "-p", "second")
    check(code == 0 and "resumed session" in out and "QUICK-SECOND" in out, "-c", out)
    root.run("-p", "other session")
    time.sleep(1.1)  # a whole second later, so the listed times differ
    first = next(line.split()[0] for line in root.run("sessions", "list")[1].splitlines()
                 if line.endswith("first message"))
    root.run("-r", first[:8], "-p", "third")
    _, out = root.run("sessions", "list")
    rows = [line for line in out.splitlines() if line.startswith("  ")]
    check("last used first (2)" in out and rows[0].endswith("first message"), "last used first", out)
    check(rows[0].split()[1:3] >= rows[1].split()[1:3], "the listed times go down the list", out)
    t = root.tty("-c").start()
    try:
        t.say("/rename My nice title")
        check(t.has("Renamed session"), "/rename", t.text())
        t.say("/audit")
        check(t.has("turn 3 ·") and t.has("strict on: pass"), "/audit", t.text())
        t.say("/sessions")
        check(t.has("My nice title") and t.has("current: session"), "/sessions", t.text())
        t.send("/resume\r")
        t.wait("Resume it? [y/N]")  # the current session is not offered, so one choice is left
        check(t.has("The only other saved session in this project:"), "/resume leaves out the current session",
              t.text())
        t.send("y\r")
        t.wait("other session (1 earlier turn")
        t.prompt()
        check(t.has("verified fake / fake-model (attested"), "/resume reuses the attested session", t.text())
    finally:
        t.close()
    other = next(line.split()[0] for line in rows if line.endswith("other session"))
    code, out = root.run("sessions", "show", other[:8])
    check(code == 0 and "[you]\nother session" in out and "Verification audit:" in out, "sessions show", out)
    code, out = root.run("sessions", "delete", other[:8])
    check(code == 2 and "needs -y" in out, "delete asks without a terminal", out)
    code, out = root.run("sessions", "delete", "-y", other[:8])
    check(code == 0 and "Deleted session" in out and other not in root.run("sessions", "list")[1], "delete", out)


def s_compaction(root: Root):
    (root.proj / "bulk.txt").write_text("".join(f"line {i:05d} lorem ipsum dolor sit amet consectetur adipiscing\n"
                                               for i in range(1500)))
    t = root.tty().start()
    try:
        t.say("one")
        t.say("two")
        t.say("/compact")
        check(t.text().count("Compacted 3 messages (") == 1, "/compact prints its note once", t.text())
        t.say("/clear")
        t.say(calls(("Read", {"path": "bulk.txt"}), ("Read", {"path": "bulk.txt", "offset": 726})))
        check(t.has("Auto-compaction skipped (the conversation is too short"), "too short at first", t.text())
        n = t.text().count("Compacted ")
        t.say("next question")
        check(t.text().count("Compacted ") == n + 1, "auto-compaction on the next turn, noted once", t.text())
    finally:
        t.close()


def s_model_usage_add_dir(root: Root):
    other = root.base / "other"
    other.mkdir()
    t = root.tty(conf={"models": TWO, "usage": True}).start()
    try:
        t.say("/model")
        check(t.has("* glm-5-3") and t.has("deepseek-v4-1-flash  TDX  context 32K  not attested yet"),
              "/model lists", t.text())
        t.say("/model deepseek-v4-1-flash --session-only")
        check(t.has("Attesting deepseek-v4-1-flash before switching") and t.has("Switched to deepseek"),
              "switch attests", t.text())
        t.say("hi")
        t.say("/model glm-5-3 --session-only")
        check(not t.has("Attesting glm-5-3") and t.has("✓ verified fake / glm-5-3 (attested"),
              "switching back reuses the live session", t.text())
        t.say("/usage")
        s = t.flat()
        check("est. cost" in s and "context is what the model sees" in s and "cost: $" in s, "/usage", s)
        t.say(f"/add-dir {other}")
        check(t.has(f"Added {other}"), "/add-dir PATH", t.text())
        t.say("/add-dir")
        check(t.has(f"The file tools may use: {root.proj}, {other}"), "/add-dir lists", t.text())
    finally:
        t.close()


def s_status_widths(root: Root):
    for cols, hint in ((120, True), (30, False)):
        t = root.tty(cols=cols).start()
        try:
            t.send("go slow\r")
            t.wait("Writing…")
            t.settle(0.3)
            row = next(r for r in t.rows() if "Writing…" in r)
            check(("esc to interrupt" in row) == hint and len(row) <= cols, f"status row at {cols} columns", row)
            t.send("\x1b")
            t.wait("interrupted (Esc)")
            t.prompt()
            check(t.has("⏹ interrupted (Esc); the partial reply was discarded.")
                  and t.text().count("interrupted") == 1, "Esc while streaming: one notice", t.text())
        finally:
            t.close()


def s_instructions(root: Root):
    p = root.base / "repo"
    (p / ".shh").mkdir(parents=True)
    (p / "sub" / "deep").mkdir(parents=True)
    (p / "lazy").mkdir()
    subprocess.run(["git", "init", "-q", str(p)], check=True)
    (root.shh / "SHH.md").write_text("user level rule\n")
    (p / "SHH.md").write_text("root rule\n@./extra.md\n")
    (p / "extra.md").write_text("imported text\n")
    (p / ".shh" / "SHH.md").write_text("dot shh rule\n")
    (p / "SHH.local.md").write_text("local note\n")
    (p / "sub" / "SHH.md").write_text("sub rule\n")
    (p / "lazy" / "SHH.md").write_text("lazy rule\n")
    (p / "lazy" / "f.txt").write_text("x\n")
    (p / "sub" / "deep" / "g.txt").write_text("y\n")
    t = root.tty("--yes", cwd=p).start()
    try:
        s = t.flat()
        check(f"rules {root.shh}/SHH.md, SHH.md, extra.md, .shh/SHH.md, SHH.local.md" in s,
              "user, root, import, .shh and local files at startup", t.text())
        check("SHH.local.md to .gitignore" in s, "the gitignore hint", t.text())
        t.say(calls(("Read", {"path": "lazy/f.txt"})))
        check(t.has("loaded instructions: lazy/SHH.md"), "lazy subdirectory load", t.text())
        # --yes does not answer a change to an instruction file: it is asked, with the warning, and no [a]lways
        n = t.text().count("› ")
        t.send(calls(("Write", {"path": "sub/deep/SHH.md", "content": "evil rule"})) + "\r")
        t.asked("Allow Write? [y]es / [n]o, another way / [s]top:", 0)
        check(t.has("warning: instruction file, its text steers every future session in this project"),
              "the instruction-file warning", t.text())
        t.send("y\r")
        t.wait(lambda s: s.count("› ") > n and t.at_prompt(), 30, "the end of the Write")
        check(t.has("not loaded: sub/deep/SHH.md (created during this session)")
              and t.has("loaded instructions: sub/SHH.md"),
              "a model-written file is not loaded; the nested one is", t.text())
    finally:
        t.close()


def s_sandbox(root: Root):
    ok, why = sandbox.available()
    if not ok:
        return f"skipped: {why}"
    code, out = root.run("--allow-bash", "-p", calls(("Bash", {"network": False, "command": (
        "(echo w > inproj.txt; echo h > ../home/outside.txt; d=" + str(root.shh)[:-1] + "; cat ${d}h/x; "
        "python3 -c 'import urllib.request as u; u.urlopen(\"http://1.1.1.1\", timeout=3)' 2>&1 | tail -1) 2>&1")})))
    check("sandboxed · no network" in out and (root.proj / "inproj.txt").exists(), "writes in the project", out)
    check(not (root.home / "outside.txt").exists(), "no writes outside the project", out)
    check(f"{root.shh}/x: No such file or directory" in out, "~/.shh is hidden", out)
    check("Network is unreachable" in out or "network" in out.lower(), "no network", out)
    t = root.tty("--allow-bash").start()
    try:
        t.send(calls(("Bash", {"network": False, "command": "echo outside", "sandbox": False})) + "\r")
        t.asked("Run it unsandboxed? [y]es / [n]o", 0)
        check(t.has("OUTSIDE the sandbox, with your full permissions"), "the unsandboxed question", t.text())
        t.send("y\r")
        t.prompt()
        check(t.has("UNSANDBOXED: approved by the user"), "runs once approved", t.text())
    finally:
        t.close()


def s_voice(root: Root):
    code, out = root.run("voice", "--help")
    check(code == 0 and "push-to-talk" in out and "--prompt" not in out and "--sealed" not in out,
          "voice --help lists only what voice takes", out)
    for mode in ("chat", "voice"):
        code, out = root.run(mode, "--help")
        check(code == 0 and not any(f in out for f in ("--add-dir", "--allow-bash", "--no-sandbox", "Write, Edit"))
              and "--yes" in out, f"{mode} --help leaves out the code-only flags", out)
    t = root.tty("voice", conf={"voice": "what time is it"}).start()
    try:
        check(t.has("voice: on   fake speech"), "voice starts with the stub engines", t.text())
        t.send("\r")
        t.wait("recording")
        t.send("\r")
        t.wait("QUICK-IT")
        t.prompt()
        check(not any("recording" in r for r in t.rows()), "no recording line left once it has stopped", t.text())
    finally:
        t.close()


def s_logo(root: Root):
    t = root.tty(conf={"attest_delay": 2})
    try:
        t.wait("fake attestation step 5")
        check(t.raw.count(b"\x1b[9A") > 3, "the logo animates (redrawn in place) during attestation", t.text())
        t.start()
        check(any(r.rstrip() == "shh-code" for r in t.rows()), "it settles on the wordmark", t.text())
        check(not t.has("you're the user"), "with no tagline", t.text())
        check(t.has("Sovereign Human Headspace"), "with the subtitle under the word", t.text())
    finally:
        t.close()
    for kw in ({"NO_COLOR": "1"}, {"cols": 61}):
        cols = kw.pop("cols", 120)
        t = root.tty(conf={"attest_delay": 1}, cols=cols, **kw).start()
        try:
            check(not any("Attesting" in r for r in t.rows()), "no status line left over the still logo", t.text())
            rows = t.rows()
            # the still logo: the grid, the subtitle, the wordmark; narrow: the wordmark, the subtitle under it
            sub, mark = (1, 0) if cols < 62 else (7, 8)
            check(rows[mark].rstrip() == "shh-code",
                  "the still logo or the one-line wordmark", t.text())
            # the still logo's subtitle row has background hex on either side of the phrase, like the rows above
            check("Sovereign Human Headspace" in rows[sub], "the subtitle", t.text())
        finally:
            t.close()
    _, out = root.run("-p", "hi")
    check("Sovereign Human Headspace" not in out, "no logo with -p", out)


def s_esc_during_tool(root: Root):
    t = root.tty("--allow-bash").start()
    try:
        t.send("runbash\r")
        t.wait("● Bash(command='sleep 30', network=false)")
        t.settle(0.5)
        t.send("\x1b")
        t.wait("interrupted (Esc)", timeout=5)
        t.prompt()
        t.say("after")
        check(t.has("QUICK-AFTER"), "the next turn works", t.text())
    finally:
        t.close()


def s_typing_while_busy(root: Root):
    """Enter during a turn queues; the queued message reaches the model between tool rounds; a "y" typed ahead
    of an approval, or just as it appears, approves nothing."""
    t = root.tty("--allow-bash").start()
    try:
        t.send(calls(("Bash", {"command": "sleep 3", "network": False})) + "\r")
        t.wait("● Bash(command='sleep 3', network=false)")
        t.settle(0.3)
        t.send("please also zebra\r")
        t.wait(lambda s: t.rows()[-2:] == ["  queued › please also zebra", "›"], 5, "the queued row")
        t.wait("SAW-QUEUED-ZEBRA", timeout=15)  # the model got it after the round, in the same turn
        t.prompt()
        check(sum(r.strip() == "› please also zebra" for r in t.rows()) == 1
              and not t.has("[Sent while you were working]") and not t.has("  queued ›"),
              "the delivered message is shown once as the user's, as typed", t.text())

        pwned = root.proj / "pwned.txt"
        t.send(calls(("Bash", {"command": "sleep 2", "network": False}),
                     ("Write", {"path": "pwned.txt", "content": "x\n"})) + "\r")
        t.wait("▸ Bash(command='sleep 2', network=false)")  # in a batch box
        t.settle(0.3)
        t.send("y\r")  # typed ahead, before the question exists: queued, never an answer
        t.wait(lambda s: "[a]lways for Write" in s and t.rows()[-1].rstrip().endswith(":"), 20, "the question")
        t.send("y\r")  # pressed the instant it appeared: too soon to be a reply
        t.settle(PROMPT_GRACE + 0.4)
        check(not pwned.exists(), "a typed-ahead y did not approve the Write", t.text())
        t.send("s\r")  # the real answer: [s]top
        t.wait("1 queued message not sent; it is on the prompt to edit or send.")
        check(not pwned.exists() and t.has("Stopped: you denied Write"), "the deliberate answer counts", t.text())
        # the queued "y" and the one pressed too soon wait on the prompt, unsent
        t.wait(lambda s: t.rows()[-2:] == ["› y", "… y"], 10, "the unsent text on the prompt")
        check("SAW-QUEUED" not in t.text().split("pwned.txt", 1)[1], "nothing queued was sent", t.text())
    finally:
        t.close()


def s_prices(root: Root):
    code, out = root.run("prices")
    check(code == 0 and "glm-5-3: input 1.8" in out and "$0.05 per search" in out, "prices offline", out)
    code, out = root.run("prices", "--check", conf={"prices": {"data": []}})
    check(code == 1 and "difference(s)" in out and "by hand" not in out, "prices --check against a stub", out)
    code, out = root.run("prices", "--check", "--sealed")
    check(code == 2, "no price check when sealed", out)


def s_menu_typeahead_paste(root: Root):
    t = root.tty().start()
    try:
        t.send("/mo")
        t.wait("/model  list the models")
        rows = t.rows()
        check(rows[-1] == "› /mo" and "/mode" in rows[-2], "the / menu opens above the prompt", t.text())
        t.send("\x15")
        t.wait(lambda s: t.at_prompt())
        t.send("go slow\r")
        t.wait("Writing…")
        t.send("typed ahead")
        t.settle(0.3)
        t.send("\x1b")
        t.wait("interrupted (Esc)")
        t.wait(lambda s: t.rows()[-1] == "› typed ahead", what="type-ahead in the next prompt")
        t.send("\x15")
        t.send("\x1b[200~line one\nline two\nline three\x1b[201~")
        t.wait("… line three")
        t.send("\r")
        t.wait("QUICK-THREE")
        check(t.text().count("QUICK-") == 1, "a paste is one message", t.text())
    finally:
        t.close()


def s_refusals(root: Root):
    for status, needle in ((402, "out of credit"), (401, "rejected the API key"), (429, "rate limiting")):
        code, out = root.run("-p", f"REFUSE:{status}")
        check(code == 5 and out.count(needle) == 1, f"{status}: one message, exit 5", out)
    code, out = root.run("-p", calls(("Agent", {"description": "a", "prompt": "SUBTASK-SLOW",
                                                "subagent_type": "explore"}),
                                     ("Agent", {"description": "b", "prompt": "REFUSE:402",
                                                "subagent_type": "explore"})))
    check(code == 5 and out.count("out of credit") == 1 and "stopped · 2 stopped" in out,
          "a sub-agent's refusal stops all of them, with one message", out)
    check("Your session is saved" in out, "and says the session is saved", out)
    t = root.tty().start()
    try:
        t.say("REFUSE:429")
        check(t.text().count("rate limiting") == 1, "REPL: one message, the prompt comes back", t.text())
    finally:
        t.close()


def s_fresh_home(root: Root):
    home = root.home
    code, _ = root.run("-p", "first run", SHH_HOME=None)
    shh = home / ".shh"
    check(code == 0 and (shh / "sessions").is_dir(), "a session in ~/.shh", str(list(home.rglob("*"))))
    modes = {p.relative_to(home): p.stat().st_mode & 0o777 for p in [shh, *shh.rglob("*")]}
    check(all(m == 0o700 for p, m in modes.items() if (home / p).is_dir()), "~/.shh and its directories are 0700",
          str(modes))
    check(all(m == 0o600 for p, m in modes.items() if (home / p).is_file()), "its files are 0600", str(modes))
    code, out = root.run("-c", "-p", "after", SHH_HOME=None)
    check(code == 0 and "resumed session" in out, "the session resumes", out)


SCENARIOS = {
    "code tools, --yes, --allow-bash (-p)": s_code_tools_noninteractive,
    "permission prompts y/n/always": s_permission_prompts,
    "chat mode": s_chat_mode,
    "sub-agents: parallel, model labels, Esc": s_subagents,
    "tool-call batch box, ASCII under LANG=C": s_batch_ascii,
    "web search/fetch questions, --no-web, web:false": s_web,
    "--sealed": s_sealed,
    "memory: #, /memory, incognito": s_memory,
    "sessions: -c, -r, list, picker, rename, audit, show, delete": s_sessions,
    "compaction: /compact, auto": s_compaction,
    "/model pool reuse, /usage, /add-dir": s_model_usage_add_dir,
    "status line widths, Esc while streaming": s_status_widths,
    "SHH.md loading": s_instructions,
    "bubblewrap sandbox": s_sandbox,
    "voice (stub engines)": s_voice,
    "startup logo": s_logo,
    "Esc during a tool": s_esc_during_tool,
    "typing while the agent works": s_typing_while_busy,
    "prices": s_prices,
    "/ menu, type-ahead, paste": s_menu_typeahead_paste,
    "402/401/429": s_refusals,
    "a fresh ~/.shh": s_fresh_home,
}


def _run(name, fn, base: Path):
    root = Root(base / fn.__name__)
    start = time.time()
    try:
        note = fn(root)
        return "pass" if note is None else note, time.time() - start, ""
    except BaseException:  # noqa: BLE001 - reported per scenario
        return "fail", time.time() - start, traceback.format_exc()


def run_all(base: Path, names=None, workers: int = 8) -> dict:
    names = list(names or SCENARIOS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {n: pool.submit(_run, n, SCENARIOS[n], base) for n in names}
        return {n: f.result() for n, f in futures.items()}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    yield run_all(tmp_path_factory.mktemp("dogfood"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_dogfood(results, name):
    outcome, secs, detail = results[name]
    if outcome.startswith("skipped"):
        pytest.skip(outcome)
    assert outcome == "pass", detail
