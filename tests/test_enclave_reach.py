"""Reaching an enclave again after a brief outage (2026-12-05).

A user's glm-5-3 hosts all timed out for a moment; /attest then tried only the two built-in hosts, both retired,
and failed again. Now /attest (and the attempt after one that reached no host) forgets which hosts failed, a
knock round that no host answers gets one patient second round in bounded time, the built-in hosts are a
fallback only (after the list a router gave earlier in the run), and the error says how many listed hosts were
tried, why, and that a timeout everywhere may be a passing outage.

Time is simulated with the fake clock and network of test_hung_hosts."""
from __future__ import annotations

import io
import threading
import time

import httpx
import pytest

from shh_code import attest_cli, cli
from shh_code.agent import UNREACHABLE_NEXT
from shh_code.attestation import netretry
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import EnclaveUnreachable
from shh_code.ui import UI
from test_agent_loop import make_agent
from test_hung_hosts import FEW, GLM, Clock, Net, attest, backend


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(netretry, "monotonic", c)
    monkeypatch.setattr(netretry, "sleep", c.advance)
    return c


class SlowNet(Net):
    """Net, plus `slow` hosts that answer the knock only when given at least `needs` seconds to read (the
    patient round), costing `takes` seconds of it."""

    def __init__(self, *a, slow=(), needs=10.0, takes=12.0, **kw):
        super().__init__(*a, **kw)
        self.slow, self.needs, self.takes = set(slow), needs, takes

    def handler(self, request):
        host, path = request.url.host, request.url.path
        if host in self.slow and path == tb.PROBE_PATH:
            read = request.extensions["timeout"]["read"]
            with self.lock:
                self.log.append((host, path))
                self.knock_wait = max(self.knock_wait, min(read, self.takes))
            if read < self.needs:
                raise httpx.ReadTimeout("timed out")
            return httpx.Response(200, text="ok")
        return super().handler(request)


def notes_of(b) -> list[str]:
    notes: list[str] = []
    b.on_note = notes.append
    return notes


class FakeUI(UI):
    def __init__(self):
        self.buf = io.StringIO()
        super().__init__(out=self.buf, err=self.buf, color=False)


def as_agent(b, model="glm-5-3"):
    return type("A", (), {"model": model, "backend": b, "recorder": None, "signing_address": None})()


# --- 1. /attest and the attempt after a total failure start from scratch -----------------------------------

def test_attest_command_tries_hosts_that_failed_earlier_first_again(clock, monkeypatch):
    net = Net(clock, FEW, hung={FEW[0]})
    b, checked = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    assert b.host_cooldown.reason(FEW[0])  # remembered as hung
    # a plain re-attest still holds it back ...
    net.log.clear()
    b.drop_session()
    attest(b, net, clock)
    assert net.attests() == [FEW[1]]
    # ... /attest does not: the host is back, and it is tried first, in the router's order
    net.hung.clear()
    net.log.clear()
    checked.clear()
    attest_cli.reattest(as_agent(b), FakeUI(), None)
    assert net.attests() == [FEW[0]] and checked == [FEW[0]]
    assert not any("earlier in this session" in why for why in b.unreachable.values())
    b.close()


def test_attest_command_failure_leaves_the_next_attempt_starting_over(clock, monkeypatch):
    net = Net(clock, GLM, hung=set(GLM))
    b, _ = backend(net, clock, monkeypatch)
    ui = FakeUI()
    attest_cli.reattest(as_agent(b), ui, None)
    text = ui.buf.getvalue()
    assert "error: could not reach glm-5-3: no enclave for glm-5-3 could be reached" in " ".join(text.split())
    assert text.count(UNREACHABLE_NEXT.split(",")[0]) == 1
    # the next message: one host is back; every host is tried as a fresh one, none as "earlier in this session"
    net.hung = set(GLM) - {GLM[4]}
    net.log.clear()
    attest(b, net, clock)
    assert net.attests() == [GLM[4]]
    assert b.unreachable and not any("earlier in this session" in why for why in b.unreachable.values())
    b.close()


def test_start_over_forgets_one_models_failures_only():
    cd = tb.HostCooldown(clock=Clock())
    cd.note("a", "no answer in time")
    cd.note("b", "no answer in time")
    cd.note_refused("a")
    cd.note_layout("a")
    assert cd.take_start_over("m", ["a"]) is False  # nothing asked
    cd.start_over("m")
    assert cd.take_start_over("m", ["a"]) is True
    assert cd.reason("a") is None and cd.reason("b") == "no answer in time"
    assert cd.split(["a"]) == (["a"], [])
    assert cd.layout("a")  # a host on a layout this version can't verify stays skipped
    assert cd.take_start_over("m", ["b"]) is False  # once only
    assert cd.reason("b") == "no answer in time"


def test_automatic_reattest_with_every_host_cooling_still_tries_them_all(clock, monkeypatch):
    # TTL expiry or a dropped session: no start-over mark, every host cooling. They are knocked anyway
    net = Net(clock, GLM)
    b, _ = backend(net, clock, monkeypatch)
    for h in GLM:
        b.host_cooldown.note(h, "no answer in time")
    attest(b, net, clock)
    assert sorted(net.knocks()) == sorted(GLM) and net.attests() == [GLM[0]]
    b.close()


# --- 2. one patient second round, in bounded time ----------------------------------------------------------

@pytest.mark.parametrize("proxy", [False, True])
def test_every_host_slow_on_the_first_knock_then_one_passes_on_the_second(clock, monkeypatch, proxy):
    net = SlowNet(clock, GLM, hung=set(GLM) - {GLM[5]}, slow={GLM[5]}, proxy=proxy)
    b, checked = backend(net, clock, monkeypatch)
    notes = notes_of(b)
    report = attest(b, net, clock)
    assert notes == [tb.PATIENT_NOTE]
    assert checked == [GLM[5]] and net.attests() == [GLM[5]]
    assert all(net.knocks().count(h) == 2 for h in GLM)  # one quick round, one patient round
    # the quick round's 6 s, then the patient round, which waits for its slowest knock (the hung hosts' 20 s)
    assert attest.took <= tb.PROBE_TIMEOUT.read + tb.PATIENT_PROBE_TIMEOUT.read
    assert report.summary[1] == f"skipped {len(GLM) - 1} unreachable hosts"
    assert GLM[5] not in b.unreachable
    b.close()


def test_one_host_answering_the_first_knock_means_no_second_round(clock, monkeypatch):
    net = Net(clock, GLM, hung=set(GLM) - {GLM[2]})
    b, _ = backend(net, clock, monkeypatch)
    notes = notes_of(b)
    attest(b, net, clock)
    assert notes == [] and all(net.knocks().count(h) == 1 for h in GLM)
    b.close()


@pytest.mark.parametrize("proxy", [False, True])
def test_total_wait_is_bounded_when_nothing_answers(clock, monkeypatch, proxy):
    # the worst order: half the hosts cooling from earlier, so the quick round runs twice (fresh, then cooling),
    # then the patient round, then the error. Nothing is attested and the clock stays within the bound
    net = Net(clock, GLM, hung=set(GLM), proxy=proxy)
    b, checked = backend(net, clock, monkeypatch)
    for h in GLM[::2]:
        b.host_cooldown.note(h, "no answer in time")
    notes = notes_of(b)
    with pytest.raises(EnclaveUnreachable):
        attest(b, net, clock)
    assert checked == [] and net.attests() == [] and notes == [tb.PATIENT_NOTE]
    assert all(net.knocks().count(h) == 2 for h in GLM)
    assert attest.took <= 2 * tb.PROBE_TIMEOUT.read + tb.PATIENT_PROBE_TIMEOUT.read
    b.close()


def test_a_knock_round_never_waits_past_its_deadline():
    # a knock that ignores its own timeouts (as a proxy spending a connect and a read timeout on the CONNECT
    # before the knock's own might) is not waited for past connect + read seconds
    release = threading.Event()

    def handler(request):
        release.wait(5)
        return httpx.Response(200)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    t0 = time.monotonic()
    verdicts = tb.knock(http, ["a.example", "b.example"], httpx.Timeout(0.2, connect=0.1))
    took = time.monotonic() - t0
    release.set()
    assert verdicts == ["no answer in time", "no answer in time"] and took < 1.5, took
    assert tb.knock_deadline(tb.PROBE_TIMEOUT) == 9.0 and tb.knock_deadline(tb.PATIENT_PROBE_TIMEOUT) == 30.0


# --- 3. the built-in hosts are a fallback only -------------------------------------------------------------

def test_built_in_hosts_are_not_added_to_the_routers_list(clock, monkeypatch):
    net = Net(clock, GLM, hung=set(GLM))
    b, _ = backend(net, clock, monkeypatch)
    with pytest.raises(EnclaveUnreachable) as e:
        attest(b, net, clock)
    extra = set(tb.KNOWN_HOSTS["glm-5-3"]) - set(GLM)  # (GLM, from Phase 30, happens to list inf22-0 too)
    contacted = set(net.knocks() + net.attests())
    assert extra and contacted == set(GLM) and not contacted & extra
    assert not any(h in str(e.value) for h in extra)
    b.close()


def test_router_down_uses_its_earlier_list_then_the_built_in_hosts(clock, monkeypatch):
    net = Net(clock, GLM)
    b, _ = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    assert b.host_source == tb.FROM_ROUTER
    # the router goes away: the list it gave earlier in this run is used, by clones too
    net.hosts = None
    twin = b.clone()
    assert twin.candidate_hosts("glm-5-3") == GLM and twin.host_source == tb.FROM_EARLIER
    # a run that never had a router list falls back to the built-in hosts
    fresh, _ = backend(net, clock, monkeypatch)
    assert fresh.candidate_hosts("glm-5-3") == tb.KNOWN_HOSTS["glm-5-3"] and fresh.host_source == tb.FROM_BUILT_IN
    for x in (b, twin, fresh):
        x.close()


def test_known_hosts_are_well_formed_and_the_retired_ones_are_gone():
    for model, hosts in tb.KNOWN_HOSTS.items():
        assert hosts and all(tb.HOST_RE.match(h) and h.startswith(f"{model}-inf") for h in hosts)
    retired = {"glm-5-3-inf17-1", "glm-5-3-inf20-0", "deepseek-v4-1-flash-inf16"}
    assert not {h.split(".")[0] for hs in tb.KNOWN_HOSTS.values() for h in hs} & retired


# --- 4. the messages ---------------------------------------------------------------------------------------

def test_message_when_every_listed_host_timed_out(clock, monkeypatch):
    net = Net(clock, GLM, hung=set(GLM))
    b, _ = backend(net, clock, monkeypatch)
    with pytest.raises(EnclaveUnreachable) as e:
        attest(b, net, clock)
    msg = str(e.value)
    assert msg.startswith(f"no enclave for glm-5-3 could be reached: none of the {len(GLM)} hosts Tinfoil's "
                          "router lists answered, even with a longer wait (")
    assert msg.count("no answer in time") == 1  # hosts are grouped under their reason
    assert all(msg.count(h) == 1 for h in GLM)
    assert tb.OUTAGE_HINT in msg and "docs/network.md" in msg and msg.endswith(tb.NETWORK_HINT)
    assert e.value.timed_out
    b.close()


def test_message_when_hosts_refuse_has_no_outage_hint():
    err = tb.unreachable_error("glm-5-3", {"a": "connection refused", "b": "connection timed out"}, tb.FROM_ROUTER)
    assert str(err) == ("no enclave for glm-5-3 could be reached: none of the 2 hosts Tinfoil's router lists "
                        f"answered (a: connection refused; b: connection timed out). {tb.NETWORK_HINT}")
    assert not err.timed_out


@pytest.mark.parametrize("source, words", [
    (tb.FROM_EARLIER, "Tinfoil's router did not answer, and none of the 2 hosts it listed earlier in this "
                      "session did"),
    (tb.FROM_BUILT_IN, "Tinfoil's router did not answer, and none of the 2 hosts built into shh-code did"),
    (None, "none of the 2 hosts tried answered"),
])
def test_message_names_where_the_list_came_from(source, words):
    err = tb.unreachable_error("glm-5-3", {"a": "no answer in time", "b": "connection timed out"}, source)
    assert str(err).startswith(f"no enclave for glm-5-3 could be reached: {words} (a: no answer in time; "
                               "b: connection timed out). " + tb.OUTAGE_HINT)
    assert err.timed_out


def test_message_with_no_hosts_at_all():
    assert str(tb.unreachable_error("glm-5-3", {}, tb.FROM_BUILT_IN)).startswith(
        "no enclave for glm-5-3 could be reached: no enclave hosts known. Check the network")


def test_repl_turn_says_the_next_message_retries(tmp_path):
    agent, _, out, err = make_agent(tmp_path, [("", EnclaveUnreachable("no enclave for x could be reached"))])
    assert cli._turn(agent, agent.ui, "hi") == "backend_error"
    text = out.getvalue() + err.getvalue()
    assert "Backend error: no enclave for x could be reached" in text and text.count(UNREACHABLE_NEXT) == 1


def test_repl_turn_other_backend_errors_do_not_promise_a_retry(tmp_path):
    from shh_code.backends.base import BackendError
    agent, _, out, err = make_agent(tmp_path, [("", BackendError("HTTP 400 bad request"))])
    assert cli._turn(agent, agent.ui, "hi") == "backend_error"
    assert UNREACHABLE_NEXT not in out.getvalue() + err.getvalue()
