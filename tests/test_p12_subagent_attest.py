"""A sub-agent model's attestation reports its progress to the sub-agent's own status, and every
attestation of that model during the turn (re-attestations included) is recorded."""
import test_tinfoil_backend as ttb
from shh_code.backends.base import AttestationReport, Check
from shh_code.backends.pool import ModelSessions
from shh_code.recorder import build_audit
from test_p11_compact_fakes import Fake, make as fake_make, tc as ftc

# ------------------------------------------------------------------ 3 and 4. a sub-agent model's attestations

class Attesting(Fake):
    """Reports attestation progress like a real backend, re-attests after a dropped session, and copies
    on_status into its clones as TinfoilBackend.clone does."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.callbacks = self.shared.setdefault("callbacks", [])
        self.fresh = True

    def attest(self, model, phase=None):
        cb = getattr(self._thread_state(), "on_status", None) or self.on_status
        self.callbacks.append((model, cb))
        self._status("attest", "fetching attestation")
        super().attest(model, phase)
        self.last_report = AttestationReport("fake", model, "TEST", f"0x{model}", [Check("cpu", True)], [],
                                             audit={"enclave_host": f"{model}.host", "release": "org/repo@v2"})
        self.fresh = True
        self._notify_attested(self.last_report)
        return self.last_report

    def drop_session(self):
        super().drop_session()
        self.fresh = False

    def chat_stream(self, messages, **kw):
        if not self.fresh:
            self.attest(self.model)
        return super().chat_stream(messages, **kw)

    def clone(self):
        twin = Attesting(self.respond, native=self.native_tools, models=self.models, shared=self.shared)
        twin.on_status = self.on_status
        return twin


def sub_on_m2(messages, kw, backend):
    if "# Your role:" in messages[0]["content"]:
        return (f"report from {backend.model}", [])
    if messages[-1]["role"] == "tool":
        return ("done", [])
    return ("", [ftc("Agent", "a1", description="d", prompt="job", model="m2")])


def attesting_agent(tmp_path):
    main = Attesting(sub_on_m2, native=True, models=("m1", "m2"))
    main.attest("m1")
    pool = ModelSessions(main, "m1", main.last_report)
    agent, b, out = fake_make(tmp_path, sub_on_m2, backend=main, sessions=pool)
    return agent, main, out, pool


def test_sub_agent_model_attestation_progress_goes_to_the_sub_agent_not_the_main_status(tmp_path):
    agent, main, out, pool = attesting_agent(tmp_path)
    assert agent.run_turn("go").ok
    [(model, cb)] = [x for x in main.callbacks if x[0] == "m2"]
    assert cb is not None and cb != agent.ui.set_status
    assert all(detail != "fetching attestation" for _, detail in agent.ui.status.history)


def test_re_attestation_of_a_sub_agent_model_is_recorded(tmp_path):
    agent, main, out, pool = attesting_agent(tmp_path)
    assert agent.run_turn("go").ok
    assert [x["model"] for x in build_audit(agent, None, "done")["also_attested"]] == ["m2"]  # once, not twice
    pool.backend_for("m2").drop_session()  # e.g. after a failed reply: the next request re-attests
    assert agent.run_turn("again").ok
    audit = build_audit(agent, None, "done")
    [x] = audit["also_attested"]
    assert (x["model"], x["for"], x["enclave_host"]) == ("m2", "general#2", "m2.host")


def test_tinfoil_backend_reports_every_attestation_to_the_thread_hook(monkeypatch):
    enclave = ttb.Enclave(ttb.ehbp.ServerForTests(b"\x02" * 32), [])
    b = ttb.make_backend(enclave, monkeypatch)
    seen = []
    b.bind_thread_attested(seen.append)
    b.attest("glm-5-3")
    b.attest("glm-5-3")
    b.bind_thread_attested(None)
    b.attest("glm-5-3")
    assert len(seen) == 2 and all(r.model == "glm-5-3" for r in seen)
