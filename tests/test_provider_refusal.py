"""Provider refusals (out of credit, API key rejected, rate limited): classification in the backend, no retry
for 402/401, the 429 retries (RETRY_DELAYS, jitter replaced by the plain figure here), one message per turn however many sub-agents hit it, --verbose detail, the -p
exit code and the session wording (saved, not yet saved, incognito). Offline, with fakes only."""
import io
import json
import re
import types

import pytest

from shh_code import cli, ehbp, refusal
from shh_code.agent import Agent
from shh_code.attestation import netretry
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import AUTH, QUOTA, RATE_LIMIT, ProviderRefusal, classify_refusal
from shh_code.ui import UI
from test_p11_cli_main import PoolBackend, env  # noqa: F401 - env is a fixture
from test_subagents import make, requests_of, tc
from test_tinfoil_backend import KEY, Enclave, chunk, make_backend, sse

QUOTA_BODY = '{"error":{"message":"You exceeded your current quota","type":"insufficient_quota",' \
             '"code":"insufficient_quota"}}'
QUOTA_HEAD = "Your Tinfoil account is out of credit"
AUTH_HEAD = "Tinfoil rejected the API key"
RATE_HEAD = "Tinfoil is rate limiting requests"


def quota(**kw):
    return ProviderRefusal(QUOTA, 402, QUOTA_BODY, ehbp_authenticated=True,
                           detail=f"enclave returned HTTP 402 (EHBP-authenticated): {QUOTA_BODY}", **kw)


# ---------------------------------------------------------------- classification

@pytest.mark.parametrize("status, body, kind", [
    (402, "", QUOTA),
    (402, "not json", QUOTA),
    (429, QUOTA_BODY, QUOTA),  # the code wins over the status
    (400, '{"error": {"code": "insufficient_quota"}}', QUOTA),
    (401, '{"error": "unauthorized"}', AUTH),
    (403, "", AUTH),
    (429, '{"error": {"code": "rate_limit_exceeded"}}', RATE_LIMIT),
    (500, "", None),
    (400, '{"error": {"code": "bad_request"}}', None),
    (400, '["a list"]', None),
])
def test_classification(status, body, kind):
    assert classify_refusal(status, body) == kind


def test_refusal_is_a_backend_error_carrying_the_facts():
    e = quota()
    assert isinstance(e, tb.BackendError)
    assert (e.kind, e.status, e.ehbp_authenticated, e.attempts) == (QUOTA, 402, True, 1)
    assert "insufficient_quota" in e.body


# ---------------------------------------------------------------- the Tinfoil backend

class Seq:
    """Plays one enclave answering each request with the next scripted Enclave (the last one repeats)."""

    def __init__(self, *enclaves):
        self.enclaves, self.server, self.calls = enclaves, enclaves[0].server, 0

    def __call__(self, request):
        e = self.enclaves[min(self.calls, len(self.enclaves) - 1)]
        self.calls += 1
        return e(request)


def refused(server, status, body):
    return Enclave(server, [body.encode()], status=status, content_type="application/json")


def ok(server):
    return Enclave(server, sse(chunk({"content": "hi"}), chunk(finish="stop")))


@pytest.fixture
def sleeps(monkeypatch):
    got = []
    monkeypatch.setattr(netretry, "sleep", got.append)
    monkeypatch.setattr(tb, "_jitter", lambda delay: delay)
    return got


def send(b):
    return list(b.chat_stream([{"role": "user", "content": "hi"}]))


@pytest.mark.parametrize("status, body, kind", [(402, QUOTA_BODY, QUOTA),
                                                (401, '{"error": "invalid key ' + KEY + '"}', AUTH)])
def test_quota_and_auth_are_not_retried(monkeypatch, sleeps, status, body, kind):
    server = ehbp.ServerForTests()
    seq = Seq(refused(server, status, body), ok(server))
    b = make_backend(seq, monkeypatch)
    with pytest.raises(ProviderRefusal) as e:
        send(b)
    assert (e.value.kind, e.value.status, e.value.ehbp_authenticated, e.value.attempts) == (kind, status, True, 1)
    assert seq.calls == 1 and sleeps == []
    assert KEY not in str(e.value) and KEY not in e.value.body  # the key is taken out of the detail
    assert f"HTTP {status} (EHBP-authenticated)" in str(e.value)


def test_unsealed_401_is_an_auth_refusal_and_drops_the_session(monkeypatch, sleeps):
    enclave = Enclave(ehbp.ServerForTests(), [b"x"], status=401, nonce_header=False,
                      content_type="application/json")
    enclave.tamper = lambda sealed: b'{"error": "unauthorized"}'
    b = make_backend(enclave, monkeypatch)
    with pytest.raises(ProviderRefusal) as e:
        send(b)
    assert (e.value.kind, e.value.ehbp_authenticated) == (AUTH, False)
    assert not b.session_active and sleeps == []


def test_429_is_retried_and_can_succeed(monkeypatch, sleeps):
    server = ehbp.ServerForTests()
    seq = Seq(refused(server, 429, '{"error": {"code": "rate_limit_exceeded"}}'),
              refused(server, 429, '{"error": {"code": "rate_limit_exceeded"}}'), ok(server))
    b = make_backend(seq, monkeypatch)
    assert [(ev.kind, ev.text) for ev in send(b)] == [("content", "hi")]
    assert seq.calls == 3 and sleeps == list(tb.RETRY_DELAYS[:2])
    assert b.last_verification().signature_ok


def test_429_gives_up_after_the_retries(monkeypatch, sleeps):
    server = ehbp.ServerForTests()
    seq = Seq(refused(server, 429, "{}"))
    b = make_backend(seq, monkeypatch)
    with pytest.raises(ProviderRefusal) as e:
        send(b)
    assert e.value.kind == RATE_LIMIT and e.value.attempts == seq.calls == len(tb.RETRY_DELAYS) + 1
    assert sleeps == list(tb.RETRY_DELAYS)


def test_sibling_abort_during_the_429_backoff_sends_nothing_more(monkeypatch):
    """A sub-agent waiting out a 429 when a sibling's 402 (or Ctrl-C) stops the batch: abort_requests() wakes
    the wait at once and the request is not sent again, although nothing of it was in flight."""
    import threading
    import time
    monkeypatch.setattr(netretry, "sleep", time.sleep)  # the real wait, so the wake-up is what is tested
    monkeypatch.setattr(tb, "RETRY_DELAYS", (30.0, 30.0))
    server = ehbp.ServerForTests()
    seq = Seq(refused(server, 429, '{"error": {"code": "rate_limit_exceeded"}}'), ok(server))
    b = make_backend(seq, monkeypatch)
    waiting, got = threading.Event(), {}
    b.on_status = lambda phase, detail, count: waiting.set() if (detail or "").startswith("rate limited") else None

    def worker():
        try:
            send(b)
        except Exception as e:  # noqa: BLE001 - checked below
            got["error"] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    assert waiting.wait(10)
    started = time.monotonic()
    b.abort_requests([t])
    t.join(10)
    assert not t.is_alive() and time.monotonic() - started < 5
    assert seq.calls == 1
    assert isinstance(got.get("error"), tb.BackendError) and not isinstance(got["error"], ProviderRefusal)
    assert "cancelled" in str(got["error"])


def test_a_stopped_thread_never_sends_again(monkeypatch, sleeps):
    """The stop lasts for the thread: a later request from it is refused before anything is sent."""
    import threading
    server = ehbp.ServerForTests()
    seq = Seq(ok(server))
    b = make_backend(seq, monkeypatch)
    got = {}

    def worker():
        b.abort_requests([threading.current_thread()])
        try:
            send(b)
        except tb.BackendError as e:
            got["error"] = e

    t = threading.Thread(target=worker)
    t.start()
    t.join(10)
    assert "cancelled" in str(got["error"]) and seq.calls == 0
    assert [(ev.kind, ev.text) for ev in send(b)] == [("content", "hi")]  # other threads are unaffected


def test_other_errors_stay_plain_backend_errors(monkeypatch, sleeps):
    """An authenticated 4xx that asking again cannot fix (here a 400) is not retried."""
    server = ehbp.ServerForTests()
    b = make_backend(Seq(refused(server, 400, '{"error": {"code": "bad_request"}}')), monkeypatch)
    with pytest.raises(tb.BackendError) as e:
        send(b)
    assert not isinstance(e.value, (ProviderRefusal, tb.TransportError)) and sleeps == []


# ---------------------------------------------------------------- one message per turn

def refuse(e):
    def f():
        raise e
    return f


def test_main_agent_refusal_stops_the_turn_with_one_message(tmp_path):
    agent, b, out, _ = make(tmp_path, {"go": [refuse(quota()), ("never", [])]})
    r = agent.run_turn("go")
    text = out.getvalue()
    assert r.status == "provider_refused"
    assert text.count(QUOTA_HEAD) == 1 and "Billing page of the Tinfoil dashboard" in text
    assert "Backend error" not in text and "{" not in text and "Traceback" not in text
    assert "HTTP 402" not in text  # detail only with --verbose
    assert len(requests_of(b, "go")) == 1


def test_parallel_sub_agents_refused_give_one_message_and_stop_the_parent(tmp_path):
    go = [("", [tc("Agent", f"a{i}", description=f"job {i}", prompt=f"task {i}") for i in range(3)]),
          ("never", [])]
    script = {"go": go, **{f"task {i}": [refuse(quota())] for i in range(3)}}
    agent, b, out, _ = make(tmp_path, script)
    r = agent.run_turn("go")
    text = out.getvalue()
    assert r.status == "provider_refused"
    assert text.count(QUOTA_HEAD) == 1, text
    assert "the sub-agent stopped" not in text and "Backend error" not in text and "insufficient_quota" not in text
    assert len(requests_of(b, "go")) == 1  # the parent did not send the failure back to the model
    # every tool call of the parent's reply has a result, so the next turn's history is valid
    assert [m.get("tool_call_id") for m in agent.history if m["role"] == "tool"] == ["a0", "a1", "a2"]


def test_verbose_adds_the_raw_detail(tmp_path):
    agent, b, out, _ = make(tmp_path, {"go": [refuse(quota())]}, verbose=True)
    agent.run_turn("go")
    text = out.getvalue()
    assert text.count(QUOTA_HEAD) == 1
    assert "detail: enclave returned HTTP 402 (EHBP-authenticated)" in text and "insufficient_quota" in text


def test_rate_limit_message_counts_the_tries(tmp_path):
    e = ProviderRefusal(RATE_LIMIT, 429, "{}", ehbp_authenticated=True, attempts=3)
    agent, b, out, _ = make(tmp_path, {"go": [refuse(e)]})
    agent.run_turn("go")
    assert "Tinfoil is rate limiting requests and turned this one down 3 times in a row. Wait a minute, then " \
           "try again." in out.getvalue()


def test_auth_message_names_where_the_key_came_from(tmp_path, monkeypatch):
    from shh_code import keyfile

    monkeypatch.setenv("TINFOIL_API_KEY", "tf-test-key-for-auth-message")
    keyfile.load_api_key("TINFOIL_API_KEY")
    e = ProviderRefusal(AUTH, 401, ehbp_authenticated=True)
    assert refusal.headline(e) == (
        "Tinfoil rejected the API key: it is invalid or has been revoked. The key came from the TINFOIL_API_KEY "
        "environment variable; set it to a valid key from the Tinfoil dashboard.")
    key_file = tmp_path / "TINFOIL_API_KEY"
    key_file.write_text("tf-file-key\n")
    key_file.chmod(0o600)
    monkeypatch.delenv("TINFOIL_API_KEY")
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [key_file])
    keyfile.load_api_key("TINFOIL_API_KEY")
    assert f"The key came from {key_file}; replace it with a valid key" in refusal.headline(e)


class Recorder:
    """Stands in for SessionRecorder: the session file only exists once end_turn ran."""

    def __init__(self, *, incognito=False, has_file=False):
        self.incognito, self.failed, self.project = incognito, False, "proj"
        self.writer = object() if has_file else None
        self.session_id = "0123456789abcdef" if has_file else None
        self.ended = 0

    def end_turn(self, agent, text, status):
        self.ended += 1
        if not self.incognito:
            self.writer, self.session_id = object(), "fedcba9876543210"


def test_message_comes_after_the_session_was_saved(tmp_path):
    agent, b, out, _ = make(tmp_path, {"go": [refuse(quota())]})
    agent.recorder = Recorder()  # no file before the turn: only end_turn creates it
    agent.run_turn("go")
    assert agent.recorder.ended == 1
    assert "Your session is saved, so you can carry on here, or later with shh-code -r fedcba98." in out.getvalue()


@pytest.mark.parametrize("rec, oneshot, want", [
    (Recorder(incognito=True), False, "This is an incognito session, so nothing has been saved."),
    (Recorder(incognito=True), True, "This is an incognito session, so nothing has been saved."),
    (Recorder(has_file=True), True, "Your session is saved; shh-code -r 01234567 continues it."),
    (Recorder(), True, "Nothing was saved, since no reply came back."),
    (Recorder(), False, "Nothing is saved yet, since no reply came back; the conversation stays open here until "
                        "you exit."),
    (None, False, ""),
])
def test_session_line(rec, oneshot, want):
    assert refusal.session_line(rec, oneshot=oneshot) == want


def test_session_line_says_nothing_once_saving_failed():
    rec = Recorder(has_file=True)
    rec.failed = True
    assert refusal.session_line(rec, oneshot=False) == ""


# ---------------------------------------------------------------- the CLI

def outputs(capsys):
    o = capsys.readouterr()
    return o.out + o.err


def test_oneshot_exit_code(env, capsys):
    assert cli.EXIT_REFUSED == 5 and cli.oneshot_exit("provider_refused") == 5
    env.use(PoolBackend([quota()]))
    assert env.run("-p", "hi") == cli.EXIT_REFUSED
    text = outputs(capsys)
    assert text.count(QUOTA_HEAD) == 1 and "Nothing was saved, since no reply came back." in text
    assert "insufficient_quota" not in text and "Traceback" not in text


def test_oneshot_json_status(env, capsys):
    env.use(PoolBackend([quota()]))
    assert env.run("-p", "hi", "--output-format", "json") == 5
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "provider_refused" and data["exit_code"] == 5


def test_oneshot_verbose_detail(env, capsys):
    env.use(PoolBackend([quota()]))
    assert env.run("-p", "hi", "--verbose") == 5
    assert "detail: enclave returned HTTP 402 (EHBP-authenticated)" in outputs(capsys)


def test_oneshot_incognito_wording(env, capsys):
    env.use(PoolBackend([quota()]))
    assert env.run("--incognito", "-p", "hi") == 5
    text = outputs(capsys)
    assert "This is an incognito session, so nothing has been saved." in text and "session is saved" not in text


def test_oneshot_continued_session_is_saved_before_the_message(env, capsys):
    env.use(PoolBackend(["first answer"]))
    assert env.run("-p", "hi") == 0
    sid = re.search(r"session ([0-9a-f]{16})", outputs(capsys)).group(1)
    env.use(PoolBackend([quota()]))
    assert env.run("-c", "-p", "more") == 5
    assert f"Your session is saved; shh-code -r {sid[:8]} continues it." in outputs(capsys)
    env.use(PoolBackend(["resumed"]))
    assert env.run("-c", "-p", "again") == 0  # the refused prompt was saved with the session
    sent = env.backends[-1].sent[-1]
    assert any("more" in str(m.get("content")) for m in sent)


def test_repl_stays_usable_after_a_refusal(env, capsys):
    env.use(PoolBackend([quota(), "back again"]))
    assert env.run(lines=["hello", "try again", "/exit"]) == 0
    text = outputs(capsys)
    assert text.count(QUOTA_HEAD) == 1 and "back again" in text
    assert "Nothing is saved yet, since no reply came back" in text


def test_startup_key_check_gets_the_friendly_message(env, capsys):
    env.use(PoolBackend(key_error=ProviderRefusal(AUTH, 401, ehbp_authenticated=False,
                                                  detail="API key rejected (HTTP 401) by the attested m-one enclave")))
    assert env.run("-p", "x") == cli.EXIT_REFUSED  # -p: the refusal exit code, as for one during the turn
    text = outputs(capsys)
    assert AUTH_HEAD in text and "TINFOIL_API_KEY environment variable" in text  # the firm key wording
    assert "enclave may have changed its keys" not in text
    assert "HTTP 401" not in text


def test_startup_key_check_in_json_mode_reports_the_refusal(env, capsys):
    env.use(PoolBackend(key_error=ProviderRefusal(AUTH, 401, ehbp_authenticated=False, detail="x")))
    assert env.run("-p", "x", "--output-format", "json") == cli.EXIT_REFUSED
    out = json.loads(capsys.readouterr().out)
    assert (out["status"], out["exit_code"]) == ("provider_refused", 5)


def test_startup_key_check_without_p_is_still_a_usage_error(env, capsys):
    env.use(PoolBackend(key_error=ProviderRefusal(AUTH, 403, ehbp_authenticated=True, detail="x")))
    assert env.run(lines=["/exit"]) == cli.EXIT_USAGE
    assert AUTH_HEAD in outputs(capsys)


def test_unsealed_auth_refusal_mid_session_does_not_blame_the_key_alone():
    e = ProviderRefusal(AUTH, 401, ehbp_authenticated=False, detail="unsealed")
    text = refusal.headline(e)
    assert text == ("Tinfoil rejected the request: the API key may be invalid or revoked, or the enclave may have "
                    "changed its keys. The next request attests the enclave again, so try once more; if it is "
                    "refused again, check the key.")
    assert refusal.headline(e, startup=True).startswith(AUTH_HEAD + ": it is invalid or has been revoked.")
    sealed = ProviderRefusal(AUTH, 403, ehbp_authenticated=True, detail="sealed")
    assert refusal.headline(sealed).startswith(AUTH_HEAD + ": it is invalid or has been revoked.")


def test_unsealed_auth_refusal_under_p_says_run_it_again():
    e = ProviderRefusal(AUTH, 401, ehbp_authenticated=False, detail="unsealed")
    text = refusal.message_lines(e, None, oneshot=True, verbose=False)[0]
    assert text == ("Tinfoil rejected the request: the API key may be invalid or revoked, or the enclave may have "
                    "changed its keys. Run it again, which attests the enclave afresh; if it is refused again, "
                    "check the key.")
    assert "try once more" not in text


def test_unsealed_auth_refusal_mid_session_message_in_the_repl(env, capsys):
    env.use(PoolBackend([ProviderRefusal(AUTH, 401, ehbp_authenticated=False, detail="unsealed"), "ok"]))
    assert env.run(lines=["hello", "/exit"]) == 0
    text = outputs(capsys)
    assert "enclave may have changed its keys" in text and "it is invalid or has been revoked" not in text


def test_fallback_headline_never_embeds_the_error_text():
    e = ProviderRefusal("other", 418, "body " + KEY, ehbp_authenticated=True, detail="secret detail " + KEY)
    assert refusal.headline(e) == "The provider refused the request."
    assert "secret detail" in refusal.detail_line(e)  # the detail stays in the --verbose line


def test_exit_code_documented():
    from pathlib import Path

    assert "\n  5 " in cli.__doc__ and "5 (-p) the provider refused" in cli.EXIT_CODES_HELP
    usage = (Path(__file__).parent.parent / "docs" / "usage.md").read_text()
    assert "| 5 |" in usage


def test_compact_command_refusal(tmp_path):
    out = io.StringIO()
    ui = UI(out=out, err=out, color=False)

    class Agentish:
        recorder, oneshot, verbose = None, False, False
        report_refusal = Agent.report_refusal

        def __init__(self):
            self.ui = ui

        def compact(self, instructions):
            return types.SimpleNamespace(status="provider_refused", note="the history is unchanged",
                                         error=quota(), tokens_before=1, tokens_after=None)

    cli._compact_command("", Agentish(), ui)
    assert out.getvalue().count(QUOTA_HEAD) == 1 and "Not compacted" in out.getvalue()


def test_netretry_wait_wakes_early_under_the_real_time_source(monkeypatch):
    """With the real time.sleep in place, a 3 s backoff that another thread aborts after 0.1 s returns at
    once and says it was woken."""
    import threading
    import time
    monkeypatch.setattr(netretry, "sleep", time.sleep)
    event = threading.Event()
    timer = threading.Timer(0.1, event.set)
    started = time.monotonic()
    timer.start()
    try:
        woken = netretry.wait(3.0, event)
    finally:
        timer.cancel()
    assert woken and time.monotonic() - started < 1.0


# a Retry-After shorter than the backoff ("0.5") never shortens it (tinfoil.retry_delay)
@pytest.mark.parametrize("header, waits", [("7", [7.0, 7.0]), ("120", [60.0, 60.0]),
                                           ("0.5", list(tb.RETRY_DELAYS[:2])),
                                           ("soon", list(tb.RETRY_DELAYS[:2])), (None, list(tb.RETRY_DELAYS[:2]))])
def test_429_waits_as_long_as_retry_after_asks_up_to_60s(monkeypatch, sleeps, header, waits):
    server = ehbp.ServerForTests()
    busy = Enclave(server, [b"{}"], status=429, content_type="application/json",
                   extra_headers=[("retry-after", header)] if header else [])
    seq = Seq(busy, busy, ok(server))
    b = make_backend(seq, monkeypatch)
    assert [(ev.kind, ev.text) for ev in send(b)] == [("content", "hi")]
    assert sleeps == waits


def test_retry_after_as_an_http_date():
    from email.utils import formatdate

    from shh_code.backends.base import retry_after_seconds

    now = 1_800_000_000.0
    assert retry_after_seconds(formatdate(now + 12, usegmt=True), now=now) == pytest.approx(12)
    assert retry_after_seconds(formatdate(now + 3600, usegmt=True), now=now) == 60.0
    assert retry_after_seconds(formatdate(now - 50, usegmt=True), now=now) == 0.0
    assert retry_after_seconds("-4") == 0.0 and retry_after_seconds("nan") is None and retry_after_seconds("") is None


@pytest.mark.parametrize("status, kind", [(402, QUOTA), (429, RATE_LIMIT)])
def test_unsealed_402_or_429_is_a_refusal_not_a_verification_failure(monkeypatch, sleeps, status, kind):
    """A front end answering 402 (out of credit) or 429 before the enclave, without EHBP: a provider refusal
    whose body is not read, and no reason to drop the attested session."""
    enclave = Enclave(ehbp.ServerForTests(), [b"x"], status=status, nonce_header=False,
                      content_type="application/json")
    enclave.tamper = lambda sealed: b'{"error": {"code": "insufficient_quota"}}'
    b = make_backend(enclave, monkeypatch)
    with pytest.raises(ProviderRefusal) as e:
        send(b)
    assert (e.value.kind, e.value.status, e.value.ehbp_authenticated, e.value.body) == (kind, status, False, "")
    assert "without EHBP" in str(e.value)
    assert b.session_active
    assert e.value.attempts == (1 if status == 402 else len(tb.RETRY_DELAYS) + 1)
