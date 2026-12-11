"""Phase 24: the papercuts the offline dogfood found (one tool-call notice per reply, one interrupt notice, the
cancelled note once, the /resume picker, instruction paths, "created during this session", the batch box at
narrow widths, the prices output, chat and voice --help, the voice recording line and "you denied")."""
import io
import os

from shh_code import cli, escwatch, instructions, session_cli
from shh_code.batchbox import start_line
from shh_code.status import StatusLine
from shh_code.ui import UI
from shh_code.usage import UsageTracker
from test_agent_loop import call, make_agent


class TTY(io.StringIO):
    def isatty(self):
        return True


# ------------------------------------------------------------------ 1. "… preparing tool call" once per reply

def test_preparing_notice_once_for_a_batch(tmp_path):
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "b.txt").write_text("b\n")
    batch = call("Read", path="a.txt") + call("Read", path="b.txt") + call("Read", path="a.txt")
    agent, _, out, _ = make_agent(tmp_path, [batch, "done"])
    assert agent.run_turn("go").status == "done"
    assert out.getvalue().count("preparing tool call") == 1


# ------------------------------------------------------------------ 2. one notice for an interrupt

def test_cancel_notice_names_esc_when_the_watcher_fired(monkeypatch):
    class W:
        fired = True

    monkeypatch.setattr(escwatch, "_current", W())
    assert escwatch.cancel_notice("the partial reply was discarded.") == \
        "⏹ interrupted (Esc); the partial reply was discarded."
    monkeypatch.setattr(escwatch, "_current", None)
    assert escwatch.cancel_notice("x.") == "Cancelled; x."


def test_repl_adds_no_second_notice_after_the_agents_own(monkeypatch):
    class Agent:
        cancel_noticed = True

        def run_turn(self, text):
            from shh_code.agent import TurnResult
            return TurnResult("cancelled")

    def fired_turn(state=None, status=None):
        import contextlib

        @contextlib.contextmanager
        def cm():
            yield state
            state.fired = True
        return cm()

    monkeypatch.setattr(escwatch, "during_turn", fired_turn)
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)
    assert cli._turn(Agent(), ui, "hi") == "cancelled"
    assert "interrupted" not in out.getvalue()
    Agent.cancel_noticed = False  # nothing said yet (a stopped batch): the REPL says it
    assert cli._turn(Agent(), ui, "hi") == "cancelled"
    assert out.getvalue().count(escwatch.NOTICE) == 1


# ------------------------------------------------------------------ 3. the cancelled note once on the usage line

def test_turn_usage_line_has_the_cancelled_note_once(tmp_path):
    agent, _, out, _ = make_agent(tmp_path, [("x" * 400, KeyboardInterrupt()), "fine"])
    agent.run_turn("one")
    agent.run_turn("two")
    usage_lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("turn in")]
    assert usage_lines and all(ln.count("from cancelled requests") <= 1 for ln in usage_lines)
    assert "from cancelled requests" in usage_lines[-1]
    u = UsageTracker()
    u.record("main", 1500, 20, cancelled=True)
    assert "cancelled" not in u.session().summary("turn", note=False)


# ------------------------------------------------------------------ 5. the /resume picker

class Info:
    def __init__(self, sid):
        self.id = sid


class Store:
    def __init__(self, *ids):
        self.ids = ids

    def list_sessions(self, project):
        return [Info(i) for i in self.ids]


def picker(monkeypatch, store, answers, exclude):
    monkeypatch.setattr(session_cli, "session_row", lambda info: f"row {info.id}")
    out = io.StringIO()
    it = iter(answers)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return next(it)

    sid = session_cli.pick(store, "proj", UI(out=out, err=out, color=False), ask, exclude=exclude)
    return sid, out.getvalue(), asked


def test_picker_leaves_out_the_current_session(monkeypatch):
    sid, out, asked = picker(monkeypatch, Store("cur", "b", "c"), ["2"], "cur")
    assert sid == "c" and "row cur" not in out and asked == ["Resume which session? (1-2, Enter to cancel) "]


def test_picker_with_one_other_session_asks_yes_or_no(monkeypatch):
    sid, out, asked = picker(monkeypatch, Store("cur", "b"), ["y"], "cur")
    assert sid == "b" and asked == ["Resume it? [y/N] "] and "The only other saved session" in out
    sid, out, _ = picker(monkeypatch, Store("cur", "b"), [""], "cur")
    assert sid is None and "No session picked." in out


def test_picker_with_only_the_current_session_says_so(monkeypatch):
    sid, out, asked = picker(monkeypatch, Store("cur"), [], "cur")
    assert sid is None and asked == [] and "No other saved sessions in this project to resume." in out


# ------------------------------------------------------------------ 6. and 7. instruction files

def test_a_project_file_above_the_cwd_is_shown_relative(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "sub").mkdir()
    real = repo.resolve()
    assert instructions._display(real / "SHH.md", real / "sub") == os.path.join("..", "SHH.md")
    assert instructions._display(real / "sub" / "SHH.md", real / "sub") == "SHH.md"
    outside = tmp_path / "elsewhere" / "SHH.md"
    assert instructions._display(outside, real / "sub") == str(outside)


def test_a_file_created_after_startup_is_called_created(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "SHH.md").write_text("old\n")
    tree = instructions.InstructionTree(tmp_path)
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "SHH.md").write_text("new\n")
    (tmp_path / "old" / "SHH.md").write_text("changed, and longer\n")
    real = tree.here
    assert tree.verdict(real / "new" / "SHH.md")[0] == "created during this session"
    assert tree.verdict(real / "old" / "SHH.md")[0] == "changed during this session"


# ------------------------------------------------------------------ 8. the batch box at narrow widths

def test_long_lines_in_a_box_wrap_behind_the_bar(monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")
    monkeypatch.setenv("LINES", "20")
    out = TTY()
    ui = UI(out=out, err=out, color=False, utf8=True)
    ui.open_box(start_line(2, utf8=True))
    ui.tool("Read(path='a/very/long/path/that/goes/on/and/on/forever.txt')")
    ui.info("  " + "word " * 20)
    ui.check(True, "verified " + "x" * 50)
    rows = out.getvalue().splitlines()[1:]
    assert len(rows) > 3 and all(r.startswith("│  ") and len(r) <= 39 for r in rows)
    assert rows[1].startswith("│    oes/on")  # under the call's text, not under its marker


def test_a_box_is_not_wrapped_off_a_terminal():
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False, utf8=True)
    ui.open_box(start_line(2, utf8=True))
    ui.info("x" * 300)
    assert out.getvalue().splitlines()[1] == "│  " + "x" * 300


# ------------------------------------------------------------------ 10. prices

def test_prices_show_dollars_for_web_calls(capsys):
    out = io.StringIO()
    assert cli.prices_main([], UI(out=out, err=out, color=False)) == 0
    text = capsys.readouterr().out
    assert "$0.05 per search, $0.05 per fetch, plus $0.0002 PII filter per search" in text


def test_prices_check_does_not_send_the_user_to_the_source(capsys):
    out = io.StringIO()
    assert cli.prices_main(["--check"], UI(out=out, err=out, color=False), fetch=lambda: {"data": []}) == 1
    text = capsys.readouterr().out
    assert "difference(s)" in text and "pricing.py" not in text and "by hand" not in text


# ------------------------------------------------------------------ 11. chat and voice --help

def test_chat_and_voice_help_leave_out_code_only_flags():
    for p in (cli.build_parser("chat"), cli.build_parser("chat", voice=True)):
        text = p.format_help()
        assert not any(f in text for f in ("--add-dir", "--allow-bash", "--no-sandbox", "--subagent-max-turns"))
        assert "--yes" in text and "Write, Edit" not in text
        args = p.parse_args(["--add-dir", "x", "--allow-bash", "--no-sandbox"])  # /mode code uses them
        assert args.add_dir == ["x"] and args.allow_bash and args.no_sandbox
    text = cli.build_parser().format_help()
    assert all(f in text for f in ("--add-dir", "--allow-bash", "--no-sandbox", "--subagent-max-turns"))


# ------------------------------------------------------------------ 12. the recording line after Enter

def test_erase_row_above_clears_the_left_over_status_row():
    stream = TTY()
    s = StatusLine(stream, enabled=True, animate=False)
    s.erase_row_above()
    assert stream.getvalue() == "\033[1A\r\033[K"
    off = TTY()
    StatusLine(off, enabled=False).erase_row_above()
    assert off.getvalue() == ""


# ------------------------------------------------------------------ 13. "you denied" on screen

def test_denial_says_you_on_screen_and_the_user_to_the_model(tmp_path):
    agent, _, out, _ = make_agent(tmp_path, [call("Write", path="w.txt", content="x")], answers=["s"])
    assert agent.run_turn("go").status == "denied"
    assert "Stopped: you denied Write, so the turn ended." in out.getvalue()
    assert "the user denied" not in out.getvalue()
    assert agent.history[-1]["content"] == "[stopped: the user denied Write; waiting for the user]"
