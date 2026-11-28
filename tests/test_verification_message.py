"""The plain-language message shown when a reply fails verification: once, naming the failed check when
there is one, with an ASCII mark when the terminal does not take UTF-8."""
import io
import json

import pytest

import test_cli
from shh_code import cli
from shh_code.agent import VERIFICATION_NEXT, verification_failed_text
from shh_code.backends.base import ResponseVerification, VerificationError
from shh_code.ui import UI
from test_agent_loop import FakeBackend, call, make_agent
from test_cli import StubBackend

install = test_cli.install  # the fixture that puts StubBackend in for the Tinfoil backend


def test_text_names_the_failed_check():
    assert verification_failed_text("signature mismatch") == (
        "⚠ shh couldn't confirm that reply came from the verified enclave (signature mismatch), so it was "
        "discarded and nothing it asked for was run.")


def test_text_without_a_reason_has_no_empty_parenthesis():
    for reason in ("", "   ", "."):
        assert verification_failed_text(reason) == (
            "⚠ shh couldn't confirm that reply came from the verified enclave, so it was discarded and nothing "
            "it asked for was run.")


def test_text_is_ascii_when_the_terminal_is_not_utf8():
    text = verification_failed_text("bad tag", utf8=False)
    assert text.startswith("! shh couldn't confirm") and text.isascii()


def test_reason_is_kept_on_one_line_without_a_doubled_full_stop():
    assert "(frame 3 did not open: forged)" in verification_failed_text("frame 3 did not open:\n forged.")


def test_turn_prints_the_message_once_with_the_reason_and_runs_nothing(tmp_path):
    target = tmp_path / "pwned.txt"
    replies = [(call("Write", path=str(target), content="x"), VerificationError("signature mismatch"))]
    agent, _, out, err = make_agent(tmp_path, replies, auto_yes=True)
    assert agent.run_turn("do it").status == "verification_failed"
    assert not target.exists()
    text = out.getvalue() + err.getvalue()
    assert text.count("shh couldn't confirm") == 1
    assert verification_failed_text("signature mismatch") in err.getvalue()
    assert "fresh nonce" not in text and "re-attests" not in text


def test_turn_without_a_verification_result_still_says_why(tmp_path):
    class Silent(FakeBackend):
        def last_verification(self):
            return None

    agent, _, _, err = make_agent(tmp_path, [], backend=Silent(["hi"]))
    assert agent.run_turn("x").status == "verification_failed"
    assert "(the backend reported no verification result for this response)" in err.getvalue()


def test_failed_check_is_named(tmp_path):
    bad = ResponseVerification(True, True, [])
    bad.checks.append(type("C", (), {"ok": False, "name": "frame", "detail": "tag mismatch"})())
    agent, _, _, err = make_agent(tmp_path, [], backend=FakeBackend(["hi"], verification=bad))
    assert agent.run_turn("x").status == "verification_failed"
    assert "verified enclave (frame: tag mismatch), so" in err.getvalue()


def test_repl_adds_the_next_step_once_and_the_agent_does_not(tmp_path):
    agent, _, out, err = make_agent(tmp_path, [("x", VerificationError("bad sig"))])
    assert cli._turn(agent, agent.ui, "hi") == "verification_failed"
    text = out.getvalue() + err.getvalue()
    assert text.count(VERIFICATION_NEXT) == 1
    assert text.count("shh couldn't confirm") == 1  # (stdout and stderr: their order is not comparable here)


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_one_shot_run_says_it_once_and_does_not_promise_a_next_message(install, capsys, fmt):
    """The real -p path: the agent's one message, no REPL next step (-p has no next message)."""
    install(StubBackend([VerificationError("bad sig")]))
    assert cli.main(["-p", "x", "--output-format", fmt]) == cli.EXIT_VERIFY
    io_ = capsys.readouterr()
    text = io_.out + io_.err
    assert io_.err.count("shh couldn't confirm that reply came from the verified enclave (bad sig)") == 1
    assert text.count("couldn't confirm") == 1
    assert VERIFICATION_NEXT not in text and "next message" not in text
    if fmt == "json":
        assert json.loads(io_.out)["status"] == "verification_failed"


def test_ascii_ui_gets_the_ascii_mark(tmp_path):
    out, err = io.StringIO(), io.StringIO()
    agent, _, _, _ = make_agent(tmp_path, [("x", VerificationError("bad sig"))])
    agent.ui = UI(out=out, err=err, color=False, utf8=False)
    agent.run_turn("hi")
    assert err.getvalue().startswith("! shh couldn't confirm") and err.getvalue().isascii()


def test_a_dropped_connection_is_worded_as_one_and_still_runs_nothing(tmp_path):
    """A network drop mid-reply: plain words, no exception class name, no doubt about the enclave; the reply is
    still discarded, and the REPL says to send the message again (instead of VERIFICATION_NEXT). It is a transport
    failure now (status backend_error, -p exit 3), not a verification failure."""
    from shh_code.agent import DROP_NEXT
    from shh_code.backends.base import ConnectionDropped

    target = tmp_path / "notes.md"
    drop = ConnectionDropped("the response from host broke off (RemoteProtocolError)")
    agent, _, out, err = make_agent(tmp_path, [(call("Write", path=str(target), content="x"), drop)],
                                    auto_yes=True)
    assert cli._turn(agent, agent.ui, "write it") == "backend_error"
    assert not target.exists()
    text = out.getvalue() + err.getvalue()
    assert ("⚠ The connection to the enclave dropped mid-reply; the partial reply was discarded and nothing it "
            "asked for was run.") in text
    assert "RemoteProtocolError" not in text and "couldn't confirm" not in text
    assert text.count(DROP_NEXT) == 1 and VERIFICATION_NEXT not in text


def test_a_verification_error_worded_like_a_drop_is_still_a_verification_failure(tmp_path):
    """No VerificationError is a dropped connection, whatever its message says: one that starts with
    CONNECTION_DROPPED is still shown, and ended, as a verification failure (VERIFICATION_NEXT, not DROP_NEXT)."""
    from shh_code.agent import DROP_NEXT
    from shh_code.backends.base import CONNECTION_DROPPED

    text = verification_failed_text(CONNECTION_DROPPED, what="the conversation summary",
                                    outcome="it was discarded and the conversation is unchanged", utf8=False)
    assert text.startswith("! shh couldn't confirm the conversation summary came from the verified enclave")
    agent, _, out, err = make_agent(tmp_path, [("x", VerificationError(CONNECTION_DROPPED + " (forged)"))])
    assert cli._turn(agent, agent.ui, "hi") == "verification_failed"
    shown = out.getvalue() + err.getvalue()
    assert "couldn't confirm that reply came from the verified enclave" in shown
    assert VERIFICATION_NEXT in shown and DROP_NEXT not in shown
