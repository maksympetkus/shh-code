"""Regression tests for what the offline dogfood (test_dogfood_offline.py) turned up, one small check each."""
import io

from shh_code import logo, session_cli, status
from shh_code.agent import PREVIEW_LINES
from shh_code.backends.pool import ModelSessions
from shh_code.ui import UI
from test_agent_loop import make_agent
from test_logo import make
from test_p11_compact_agent import answers
from test_p11_compact_fakes import Fake, make as make_compact


def test_the_write_question_says_1_line(tmp_path):
    agent, *_ = make_agent(tmp_path, [])
    assert agent._permission_detail("Write", {"path": "f", "content": "a\n"}).split("\n")[0] == "  (1 line to f)"


def test_a_c_locale_gets_the_ascii_box_although_python_writes_utf8(monkeypatch):
    class Stream(io.StringIO):
        encoding = "utf-8"

    for k in ("LC_ALL", "LC_CTYPE", "LANG", "PYTHONIOENCODING"):
        monkeypatch.delenv(k, raising=False)
    assert status._utf8(Stream())  # no locale at all: taken as a UTF-8 terminal
    monkeypatch.setenv("LANG", "C")
    assert not status._utf8(Stream())
    monkeypatch.setenv("PYTHONIOENCODING", "utf-8")  # chosen on purpose: believed
    assert status._utf8(Stream())
    assert status.c_locale({"LC_ALL": "POSIX", "LANG": "en_US.UTF-8"})
    assert not status.c_locale({"LC_ALL": "", "LC_CTYPE": "en_US.UTF-8", "LANG": "C"})
    assert not status.c_locale({"LANG": "C.UTF-8"})


def test_one_line_over_the_preview_is_shown_rather_than_counted(tmp_path):
    agent, _, out, _ = make_agent(tmp_path, [])
    agent._show_result(True, "\n".join(f"r{i}" for i in range(PREVIEW_LINES + 1)))
    assert f"r{PREVIEW_LINES}" in out.getvalue() and "more line" not in out.getvalue()
    agent._show_result(True, "\n".join(f"s{i}" for i in range(PREVIEW_LINES + 2)))
    assert "(2 more lines)" in out.getvalue()
    rows = [f"t{i}" for i in range(session_cli.SHOW_TOOL_LINES + 1)]
    assert session_cli._clip("\n".join(rows)) == "\n".join(rows)


def test_auto_compaction_retries_once_the_conversation_is_long_enough(tmp_path):
    agent, b, out = make_compact(tmp_path, answers())
    agent.usage.window, agent.compact_threshold = 8600, 0.5  # the system prompt alone is about 3.6K tokens
    assert agent.run_turn("first question").ok
    agent.history[1]["content"] += "x" * 20000  # one huge turn: over the threshold, but nothing to cut yet
    assert agent._auto_compact() is None
    assert "too short to compact" in out.getvalue()
    assert agent.run_turn("second question").ok  # the context has not grown 10 %, but now there is a cut
    assert out.getvalue().count("Compacted ") == 1 and agent.context_tokens() < 4300


def test_the_pool_says_when_a_model_session_is_live():
    class Live(Fake):
        live = True

        def session_model(self):
            return self.model if self.live else None

    b = Live(lambda *a: "ok")
    b.attest("m1")
    pool = ModelSessions(b, "m1", b.last_report)
    assert pool.live("m1") and not pool.live("m2")  # m2: never attested in this run
    b.live = False  # dropped (/attest) or expired: ready() would attest again
    assert not pool.live("m1")


def test_the_still_logo_clears_the_status_line_first():
    events = []
    show, stream, _ = make(logo.STATIC, idle=lambda: events.append(("idle", stream.getvalue())))
    show.start()
    show.stop(True)
    assert events == [("idle", "")]  # before anything of the logo was written
    assert "shh-code" in stream.getvalue().split("\n")


def test_ui_is_untouched_by_the_locale_check_without_an_encoding():
    assert UI(out=io.StringIO()).utf8
