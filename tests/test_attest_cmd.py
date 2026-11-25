"""/attest and /attest status in the REPL, the command table, and /compact printing its note once. Offline."""
from shh_code import attest_cli, cli, commands
from shh_code.attestation.tinfoil import SESSION_TTL_SECONDS
from shh_code.backends.base import AttestationReport, Check, VerificationError
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)


class DropBackend(PoolBackend):
    """A PoolBackend that records dropped sessions and stamps its reports with an attestation time."""

    def __init__(self, *a, now=1000.0, **k):
        super().__init__(*a, **k)
        self.now = now

    def attest(self, model, phase=None):
        report = super().attest(model, phase)
        report.audit["attested_at"] = self.now
        return report

    def drop_session(self):
        self.events.append(("drop", self.attested[-1:]))

    def clone(self):
        twin = DropBackend(self.replies, models=self.models, events=self.events, fail_models=self.fail_models,
                           now=self.now)
        twin.on_status = self.on_status
        return twin


def run(env, *lines, backend):
    env.use(backend)
    return env.run(lines=[*lines, "/exit"])


def test_attest_drops_the_pool_and_attests_the_current_model_again(env, capsys):
    events = []
    run(env, "/model m-two --session-only", "/model m-one --session-only", "/attest",
        backend=DropBackend(events=events))
    out, err = capsys.readouterr()
    i = len(events) - 1 - events[::-1].index(("attest", "m-one"))
    before = events[:i]
    # both pooled sessions dropped before the current model was attested again
    assert ("drop", ["m-one"]) in before and ("drop", ["m-two"]) in before
    assert out.count("enclave: m-one.example") >= 2  # startup report, then the /attest report
    assert "✓ cpu: ok" in out and "Attested m-one again." in out
    assert "m-two will be attested again before its next request." in out
    assert "ATTESTATION FAILED" not in err


def test_attest_failure_is_reported_and_stays_dropped(env, capsys, monkeypatch):
    env.use(DropBackend())
    calls = {"n": 0}
    real = DropBackend.attest

    def flaky(self, model, phase=None):
        calls["n"] += 1
        if calls["n"] > 1:
            raise VerificationError("quote is forged")
        return real(self, model, phase)

    monkeypatch.setattr(DropBackend, "attest", flaky)
    env.run(lines=["/attest", "/exit"])
    out, err = capsys.readouterr()
    assert "ATTESTATION FAILED: quote is forged" in err and "Attested m-one again." not in out


def test_attest_status_shows_age_release_and_platform(env, capsys, monkeypatch):
    monkeypatch.setattr(attest_cli, "_now", lambda: 1000.0 + 252)
    run(env, "/model m-two --session-only", "/attest status", backend=DropBackend())
    out = capsys.readouterr().out
    assert "* m-two  attested 4m 12s ago" in out and "  m-one  attested 4m 12s ago" in out
    assert out.count("release: org/repo@v1") == 2
    assert "platform: TDX + 8 NVIDIA GPUs   host: m-two.example" in out
    # the stub backend is not Tinfoil, so no maximum age is claimed for it
    assert "has no maximum attestation age" in out


class UI:
    def __init__(self):
        self.lines = []

    def line(self, text="", *a):
        self.lines.append(text)

    info = warn = error = success = line

    def paragraph(self, text, *styles, indent="", hang="  "):
        self.lines.append(indent + text)

    def set_status(self, *a):
        pass


class Agent:
    model = "glm-5-3"

    def __init__(self, backend):
        self.backend = backend


class TinfoilLike:
    name = "tinfoil"
    session_active = True


def test_attest_status_names_the_30_minute_maximum_on_tinfoil():
    report = AttestationReport("tinfoil", "glm-5-3", "Tinfoil", "", [Check("cpu", True)],
                               audit={"release": "tinfoilsh/confidential-glm@v0.4", "platform": "SEV-SNP",
                                      "gpus": 1, "enclave_host": "h.example", "attested_at": 0.0})

    class Pool:
        def attested(self):
            return ["glm-5-3"]

        def backend(self, m):
            return TinfoilLike()

        def report(self, m):
            return report

    class S:
        pool = Pool()

    ui = UI()
    attest_cli.attest_status(Agent(TinfoilLike()), ui, S(), clock=lambda: SESSION_TTL_SECONDS + 5.0)
    text = "\n".join(ui.lines)
    assert "attested 30m 05s ago (past the maximum" in text
    assert "release: tinfoilsh/confidential-glm@v0.4" in text and "platform: SEV-SNP + 1 NVIDIA GPU " in text
    assert "at most 30 minutes" in text
    assert SESSION_TTL_SECONDS == 30 * 60


def test_attest_status_with_an_empty_pool():
    class Pool:
        def attested(self):
            return []

    class S:
        pool = Pool()

    ui = UI()
    attest_cli.attest_status(Agent(TinfoilLike()), ui, S())
    assert ui.lines == ["No model enclave has been attested in this run."]


def test_attest_bad_argument_shows_usage():
    ui = UI()
    attest_cli.attest_command("now please", Agent(TinfoilLike()), ui, None)
    assert ui.lines == [attest_cli.USAGE]


def test_help_lists_attest_and_every_command_in_the_table(env, capsys):
    run(env, "/help", backend=PoolBackend())
    out = capsys.readouterr().out
    assert "/attest" in out and "30 minutes" in out
    for name in commands.names():
        assert name in cli.HELP_TEXT, name
    assert all(isinstance(n, str) and n.startswith("/") and d for n, d in commands.COMMANDS)
