"""/compact and auto-compaction print their "Compacted N messages" note exactly once. Offline."""
from shh_code import cli
from test_p11_compact_agent import overfill, three_turns


def test_manual_compact_prints_its_note_once(tmp_path):
    agent, b, out, infos = three_turns(tmp_path)
    cli._compact_command("", agent, agent.ui)
    assert out.getvalue().count("Compacted 3 messages (") == 1


def test_auto_compaction_prints_its_note_once(tmp_path):
    agent, b, out, infos = three_turns(tmp_path)
    overfill(agent)
    assert agent.run_turn("fourth question").ok
    assert out.getvalue().count("Compacted ") == 1


def test_failed_manual_compact_prints_the_problem_once(tmp_path):
    from shh_code.backends.base import VerificationError
    from test_p11_compact_agent import is_summary_request

    def respond(messages, kw, backend):
        return ("partial", None, VerificationError("forged tag")) if is_summary_request(messages) else "ok"

    agent, b, out, infos = three_turns(tmp_path, respond)
    before = [dict(m) for m in agent.history]
    cli._compact_command("", agent, agent.ui)
    assert out.getvalue().count("forged tag") == 1 and "the conversation summary came from" in out.getvalue()
    assert "the conversation is unchanged." in out.getvalue() and agent.history == before
    assert out.getvalue().count("Your next message will verify the enclave again from scratch") == 1
