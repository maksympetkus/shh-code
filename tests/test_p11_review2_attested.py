"""A sub-agent's model attested for the first time in a run is shown (one line; every check with --verbose),
recorded in the turn's audit record, and the turn's ✓ line names both models."""
from shh_code.backends.base import AttestationReport, Check
from shh_code.backends.pool import ModelSessions
from shh_code.recorder import build_audit, format_audit
from test_p11_compact_fakes import Fake, make, tc
from test_p11_sessions_recorder import recorder


class Audited(Fake):
    def attest(self, model, phase=None):
        super().attest(model, phase)
        self.last_report = AttestationReport(
            "fake", model, "TEST", f"0x{model}", [Check("cpu", True, "ok"), Check("gpu", True, "8 GPUs")], [],
            audit={"enclave_host": f"{model}.host", "release": "org/repo@v2", "platform": "TDX", "gpus": 8})
        return self.last_report

    def clone(self):
        return Audited(self.respond, native=self.native_tools, models=self.models, shared=self.shared)


def respond(messages, kw, backend):
    if "# Your role:" in messages[0]["content"]:
        return (f"report from {backend.model}", [])
    if messages[-1]["role"] == "tool":
        return ("done", [])
    return ("", [tc("Agent", "a1", description="d", prompt="job", model="m2")])


def agent_on_pool(tmp_path, **kw):
    main = Audited(respond, native=True, models=("m1", "m2"))
    main.attest("m1")
    pool = ModelSessions(main, "m1", main.last_report)
    agent, b, out = make(tmp_path, respond, backend=main, sessions=pool, **kw)
    return agent, b, out


def test_first_attestation_of_a_sub_agents_model_is_shown_and_audited(tmp_path):
    agent, b, out = agent_on_pool(tmp_path)
    assert agent.run_turn("go").ok
    text = out.getvalue()
    assert "✓ attested m2 (TDX, 8 GPUs, release org/repo@v2, host m2.host) for general#1" in text
    assert "✓ verified 3 responses (m1, m2) · " in text
    assert "gpu: 8 GPUs" not in text  # the check lines only with --verbose
    audit = build_audit(agent, None, "done")
    assert audit["models"] == ["m1", "m2"]
    [x] = audit["also_attested"]
    assert (x["model"], x["for"], x["enclave_host"], x["release"], x["attestation_ok"]) == \
        ("m2", "general#1", "m2.host", "org/repo@v2", True)
    line = format_audit(audit)
    assert "replies from m1, m2" in line and "attested m2 for general#1: m2.host, org/repo@v2" in line
    # the next turn reuses the attested session: nothing new to show or record
    assert agent.run_turn("again").ok
    assert out.getvalue().count("✓ attested m2") == 1 and "also_attested" not in build_audit(agent, None, "done")


def test_verbose_shows_every_check(tmp_path):
    agent, b, out = agent_on_pool(tmp_path, verbose=True)
    assert agent.run_turn("go").ok
    assert "gpu: 8 GPUs" in out.getvalue()


def test_the_record_survives_saving_and_loading(tmp_path):
    agent, b, out = agent_on_pool(tmp_path)
    rec = recorder()
    agent.recorder = rec
    assert agent.run_turn("go").ok
    st, sid = rec.store, rec.session_id
    rec.close()
    s = st.load(sid, "/proj")
    [a] = [a for a in s.audits if a.get("type", "audit") == "audit"]
    assert a["also_attested"][0]["model"] == "m2" and "attested m2 for general#1" in format_audit(a)
