"""Child process for the subprocess and PTY failure-mode tests (test_exit_codes.py): runs the real cli.main()
with an offline fake backend, or with the real Tinfoil backend and a network that fails, configured by the
SHH_TEST_CHILD environment variable (JSON). Never imported by the test session itself.

Keys (all optional):
  backend      "fake" (default) or "tinfoil" (the real backend; pair it with "net")
  net          "refused": every host resolves to 127.0.0.1 port 1; "dns": every lookup fails
  attest_delay seconds the fake attestation takes, reported in ten steps ("fake attestation step N")
  key_error    401, 402 or 429: the fake backend's API key check is refused with that status
  models       the fake backend's model ids
  crash        the fake backend's model list raises a RuntimeError (a stand-in for a bug in shh-code)
  no_retry     the attestation fetches do not wait between their retries
  usage        each reply reports token usage (1000 prompt tokens, 50 completion tokens)
  web          the web tools' backends are tests/web_fakes.FakeWeb (no network; one hit, one page)
  web_tls_fail URLs whose local fetch fails the TLS handshake (as localfetch reports it), for the https upgrade
  voice        the speech engines are tests/voice_fakes (no devices or models; heard: what the "microphone" says)
  prices       what `prices --check` reads instead of api.tinfoil.sh
  report       "tinfoil": the attestation report looks like the Tinfoil backend's (14 checks, the limits, the
               machine and release facts); "grace": the same in the 24 h rollout grace; "fail": one check fails

The fake backend's replies depend on the last user message: "slow" streams for 20 s, "big" answers with 400 KB,
"runbash" asks to run Bash (`sleep 30`), "subagent" starts an explore sub-agent whose own reply is slow, anything
else is answered with QUICK-<last word>, and a message typed during a turn (msgqueue.py) with SAW-QUEUED-<last word>. "CALLS:" followed by a JSON list of [name, arguments] pairs anywhere in
the last user message asks for those tool calls in one reply; "REFUSE:402" (401, 429) is refused by the provider. A key file in the source checkout is never used.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

from shh_code import cli, keyfile
from shh_code.backends.base import (
    ATTEST,
    AttestationReport,
    Backend,
    Check,
    ModelInfo,
    ProviderRefusal,
    ResponseVerification,
    StreamEvent,
    classify_refusal,
)

CONF = json.loads(os.environ.get("SHH_TEST_CHILD") or "{}")
ADDR = "0xabcdef0123456789abcdef0123456789abcdef01"

_CHECKOUT = Path(keyfile.__file__).resolve().parents[2]
_key_paths = keyfile.candidate_paths
keyfile.candidate_paths = lambda: [p for p in _key_paths() if p.parent != _CHECKOUT]


def _call(name, **args):
    return f'<tool_call>{json.dumps({"name": name, "arguments": args})}</tool_call>'


class Fake(Backend):
    name = "fake"
    native_tools = False

    def __init__(self):
        super().__init__()
        self.last_report = None

    def list_models(self):
        if CONF.get("crash"):
            raise RuntimeError("simulated bug")
        return [ModelInfo(m, "TEST", 32000, platform="TDX") for m in CONF.get("models", ["fake-model"])]

    def attest(self, model, *, phase=ATTEST):
        delay = float(CONF.get("attest_delay", 0))
        for i in range(10):
            self._status(phase, f"fake attestation step {i}")
            time.sleep(delay / 10)
        self.attested_at, self.attested_model = time.time(), model
        if CONF.get("report"):
            from banner_fakes import tinfoil_report

            self.last_report = tinfoil_report(model, CONF["report"])
            self._notify_attested(self.last_report)
            return self.last_report
        self.last_report = AttestationReport("fake", model, "TEST", ADDR, [Check("quote", True, "ok")], [])
        self._notify_attested(self.last_report)
        return self.last_report

    def session_model(self):
        return getattr(self, "attested_model", None)

    def session_age(self):
        return time.time() - self.attested_at if hasattr(self, "attested_at") else None

    def check_api_key(self):
        status = CONF.get("key_error")
        if status:
            raise ProviderRefusal(classify_refusal(status) or "", status, "", ehbp_authenticated=True)

    def clone(self):
        twin = Fake()
        twin.on_status = self.on_status
        return twin

    def chat_stream(self, messages, *, max_tokens=None, temperature=None, **kw):
        self._last = None
        last = messages[-1]["content"] if isinstance(messages[-1]["content"], str) else ""
        system = messages[0]["content"] if messages and isinstance(messages[0]["content"], str) else ""
        if "REFUSE:" in last and "CALLS:" not in last:
            status = int(last.split("REFUSE:", 1)[1][:3])
            raise ProviderRefusal(classify_refusal(status) or "", status, "", ehbp_authenticated=True)
        if "[Sent while you were working" in last:  # messages typed during the turn (msgqueue.py)
            chunks = ["SAW-QUEUED-" + last.split()[-1].upper()]
        elif "<tool_result" in last:
            chunks = ["AFTER-TOOL"]
        elif "CALLS:" in last:
            calls, _ = json.JSONDecoder().raw_decode(last.split("CALLS:", 1)[1])
            chunks = [_call(name, **args) for name, args in calls]
        elif "SUBTASK-SLOW" in last or ("sub-agent" in system.lower() and "slow" in last):
            chunks = [f"u{i} " for i in range(400)]
        elif "runbash" in last:
            chunks = [_call("Bash", command="sleep 30", network=False)]
        elif "subagent" in last:
            chunks = [_call("Agent", description="probe", prompt="SUBTASK-SLOW", subagent_type="explore")]
        elif "big" in last:
            chunks = ["BIG " + "x" * 4000 + "\n" for _ in range(100)]  # 400 KB: more than a pipe holds
        elif "slow" in last:
            chunks = [f"t{i} " for i in range(400)]
        else:
            chunks = ["QUICK-" + (last.split() or ["EMPTY"])[-1].upper()]
        for c in chunks:
            time.sleep(0 if c.startswith("BIG") else 0.05)
            yield StreamEvent("content", c)
        self._last = ResponseVerification(True, True, [Check("sig", True)])
        if CONF.get("usage"):
            self.last_usage = {"prompt_tokens": 1000, "completion_tokens": 50}

    def last_verification(self):
        return self._last


def _fake_factory(args):
    keyfile.load_api_key(keyfile.TINFOIL_KEY_NAME)  # the real lookup, so a missing key fails as it would
    return Fake()


def _break_network(kind):
    real = socket.getaddrinfo

    def getaddrinfo(host, port, *a, **kw):
        if kind == "dns":
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return real("127.0.0.1", 1, *a, **kw)

    socket.getaddrinfo = getaddrinfo


if CONF.get("web"):
    from shh_code.web import webtools
    from web_fakes import FakeWeb

    _web_init = webtools.WebAccess.__init__

    def _tls_fail(url):
        from shh_code.web.types import WebError

        e = WebError(f"the TLS handshake with {url} failed (WRONG_VERSION_NUMBER), so nothing was sent",
                     kind="TLS failure")
        e.https_failed = "TLS handshake failed"
        return e

    def _fake_web(self, routing=None, backends=None, *, incognito=False, withdrawn=None):
        fake = FakeWeb(local_errors={u: _tls_fail(u) for u in CONF.get("web_tls_fail", ())})
        _web_init(self, routing, fake if backends is None else backends, incognito=incognito)

    webtools.WebAccess.__init__ = _fake_web
if CONF.get("voice"):
    from shh_code import voice_cli
    from voice_fakes import FakeAudio, FakeSTT, FakeTTS

    voice_cli.ENGINES = lambda cfg, store, ui: (FakeSTT(CONF["voice"]), FakeTTS(), FakeAudio(), "fake speech")
if "prices" in CONF:
    cli.prices_main.__defaults__ = (lambda: CONF["prices"],)
if CONF.get("no_retry"):
    from shh_code.attestation import netretry

    netretry.sleep = lambda seconds: None
if CONF.get("net"):
    _break_network(CONF["net"])
if CONF.get("backend", "fake") == "fake":
    cli.BACKENDS[cli.DEFAULT_BACKEND] = _fake_factory
sys.exit(cli.main(sys.argv[1:]))
