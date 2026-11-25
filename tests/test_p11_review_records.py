"""Review fixes for audit records: a manual /compact records how its own summary was verified, and a model
switch carries the model's latest attestation, not the first one of the run."""
from types import SimpleNamespace

from shh_code.backends.base import Check, ResponseVerification
from shh_code.backends.pool import ModelSessions
from shh_code.recorder import SessionRecorder
from test_p11_compact_agent import three_turns
from test_p11_compact_fakes import Fake, is_summary_request
from test_p11_sessions_recorder import SYS, fake_agent


class Marked(Fake):
    """The summary reply's byte binding is reported as failed (everything else as ok)."""

    def chat_stream(self, messages, **kw):
        yield from super().chat_stream(messages, **kw)
        if is_summary_request(messages):
            self._last = ResponseVerification(True, False, [Check("aead", True)])


def test_manual_compact_reports_the_summarys_own_verification(tmp_path):
    agent, b, out, infos = three_turns(tmp_path, backend=Fake(lambda m, kw, b: "SUMMARY" if is_summary_request(m)
                                                              else "answer " * 50))
    assert agent.compact().ok
    assert infos[-1]["trigger"] == "manual" and infos[-1]["verified"] == {"strict": True, "byte_binding": True}


def test_manual_compact_with_an_unbound_summary_fails(tmp_path):
    agent, b, out, infos = three_turns(tmp_path, backend=Marked(lambda m, kw, b: "SUMMARY" if is_summary_request(m)
                                                                else "answer " * 50))
    before = list(agent.history)
    r = agent.compact()
    assert r.status == "verification_failed" and "not bound to the attested key" in r.note
    assert agent.history == before and all(i.get("trigger") != "manual" for i in infos)


def test_recorder_keeps_the_given_verification_and_fills_in_the_attestation():
    history = [SYS, {"role": "user", "content": "[summary]"}, {"role": "assistant", "content": "x"}]
    agent = fake_agent(history)  # its verification log says the last reply had byte binding
    rec = SessionRecorder(None, "/proj", {"model": "m-one"}, SimpleNamespace(info=print, warn=print))
    rec.record_compaction(agent, {"replaced": 1, "trigger": "manual",
                                  "verified": {"strict": True, "byte_binding": False}})
    v = rec.audits[-1]["verified"]
    assert v["byte_binding"] is False and v["strict"] is True
    assert v["enclave_host"] == "m-one.enclave" and v["attestation_ok"] is True


def test_pool_report_is_the_backends_latest_attestation():
    main = Fake(lambda *a: "x")
    first = main.attest("m1")
    pool = ModelSessions(main, "m1", first)
    assert pool.report("m1") is first
    again = main.attest("m1")  # the session was dropped and attested again with a fresh nonce
    assert again is not first and pool.report("m1") is again
    other = pool.backend_for("m2")
    other.last_report = None
    assert pool.report("m2") is not None  # falls back to the report from the first attestation


def test_model_switch_record_uses_the_latest_report(tmp_path):
    from test_p11_compact_fakes import make
    main = Fake(lambda *a: "x")
    main.attest("m1")
    pool = ModelSessions(main, "m1", main.last_report)
    agent, b, out = make(tmp_path, None, backend=main, sessions=pool)
    pool.backend_for("m2")
    newer = pool.backend_for("m2").attest("m2")
    assert agent.switch_model("m2") is newer
