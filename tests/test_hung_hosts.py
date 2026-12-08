"""A hung enclave host (Phase 30 test C): one that accepts the connection, or whose proxy accepts the CONNECT,
and then never answers. attest() leaves it after its first timeout instead of trying it three times, remembers
it for the rest of the run (HostCooldown) so re-attests and other models try it last, still attests in full
whichever host it ends on, and fails closed, in bounded time, when every host hangs.

Time is simulated: the fake transport moves a fake clock on by the timeout a real hung host would cost, so the
tests run in milliseconds. One test uses a real local socket that never answers."""
from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest

from shh_code import ehbp
from shh_code.attestation import netretry, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import BackendError, VerificationError
from shh_code.backends.pool import ModelSessions
from test_tinfoil_backend import KEY, FakePin, verified

# nine glm-5-3 hosts as the router listed them in Phase 30, the hung one (inf14-0) first; the backend knocks on
# them first (the built-in hosts are used only when no router answers)
GLM = [f"glm-5-3-inf{n}.tinfoil.containers.tinfoil.dev" for n in
       ("14-0", "18-0", "24-1", "25-0", "21-0", "21-1", "22-0", "22-1", "23-0")]
HUNG, GOOD = GLM[0], GLM[1]
# three hosts listed by the router: few enough that there is no knock round
FEW = [f"glm-5-3-inf{n}-0.tinfoil.containers.tinfoil.dev" for n in (30, 31, 32)]
assert len(FEW) == 3 <= tb.PROBE_ABOVE
ATTEST = "/.well-known/tinfoil-attestation"


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.lock = threading.Lock()

    def __call__(self):
        return self.now

    def advance(self, s):
        with self.lock:
            self.now += s


class Net:
    """A fake network: `hung` hosts never answer (the request costs its whole read timeout and ends in a
    ReadTimeout, or with proxy=True a ProxyError after the proxy's own 30 s), `down` ones refuse at once, the
    rest answer. Knocks run in parallel, so they cost the slowest knock, not the sum."""

    def __init__(self, clock, hosts, *, hung=(), down=(), proxy=False):
        """`hosts` is the router's list, or None for a router that is down."""
        self.clock, self.hosts, self.hung, self.down, self.proxy = clock, hosts, set(hung), set(down), proxy
        self.log: list[tuple[str, str]] = []
        self.knock_wait = 0.0
        self.lock = threading.Lock()

    def handler(self, request):
        host, path = request.url.host, request.url.path
        if path == "/.well-known/tinfoil-proxy":
            if self.hosts is None:
                return httpx.Response(404)
            return httpx.Response(200, json={"models": {"glm-5-3": {
                "repo": tb.MODELS["glm-5-3"].repo, "enclaves": {h: {} for h in self.hosts}}}})
        with self.lock:
            self.log.append((host, path))
        if host in self.down:
            raise httpx.ConnectError("refused")
        if host in self.hung:
            wait = request.extensions["timeout"]["read"]
            if self.proxy:
                wait = min(wait, 30.0)  # the proxy gives up on the host first
            if path == tb.PROBE_PATH:
                with self.lock:
                    self.knock_wait = max(self.knock_wait, wait)
            else:
                self.clock.advance(wait)
            if self.proxy and wait == 30.0:
                raise httpx.ProxyError("502 Bad Gateway")
            raise httpx.ReadTimeout("timed out")
        if path == tb.PROBE_PATH:
            return httpx.Response(200, text="ok")
        return httpx.Response(200, json={"format": "v3"})

    def settle_knocks(self):
        """Charge the parallel knock round to the clock (backend() does it after each round)."""
        self.clock.advance(self.knock_wait)
        self.knock_wait = 0.0

    def attests(self):
        return [h for h, p in self.log if p == ATTEST]

    def knocks(self):
        return [h for h, p in self.log if p == tb.PROBE_PATH]


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(netretry, "monotonic", c)
    monkeypatch.setattr(netretry, "sleep", c.advance)
    return c


def backend(net, clock, monkeypatch, verify=None):
    checked: list[str] = []

    def fake_verify(doc, nonce, host, spec, svc):
        checked.append(host)  # the full chain runs here for whichever host attest() ends on
        return (verify or (lambda h: verified(ehbp.ServerForTests())))(host)
    monkeypatch.setattr(tfa, "verify_document", fake_verify)
    real_knock = tb.knock

    def knock(http, hosts, timeout=tb.PROBE_TIMEOUT):  # each round costs its slowest knock, then the next starts
        try:
            return real_knock(http, hosts, timeout)
        finally:
            net.settle_knocks()
    monkeypatch.setattr(tb, "knock", knock)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(net.handler)), services=lambda h: None,
                          client_factory=lambda host, fp: (httpx.Client(), FakePin()),
                          host_cooldown=tb.HostCooldown(clock=clock))
    return b, checked


def attest(b, net, clock, model="glm-5-3"):
    t0 = clock()
    try:
        return b.attest(model)
    finally:
        net.settle_knocks()
        attest.took = clock() - t0


@pytest.mark.parametrize("proxy", [False, True])
def test_few_hosts_hung_one_fails_over_after_one_timeout(clock, monkeypatch, proxy):
    # three hosts (no knock round): the hung one is fetched once, not three times, then the next is attested
    net = Net(clock, FEW, hung={FEW[0]}, proxy=proxy)
    b, checked = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    assert net.attests() == FEW[:2] and checked == [FEW[1]]
    # before: 3 tries of 60 s (30 s behind the proxy) plus 2 s of waits; now one timeout
    assert attest.took <= (30.0 if proxy else tb.ATTEST_TIMEOUT.read)
    assert b.unreachable[FEW[0]] == ("blocked by the network or a proxy" if proxy else "no answer in time")
    b.close()


def test_many_hosts_a_stalled_knock_drops_the_hung_host(clock, monkeypatch):
    # the Phase 30 case: nine hosts, the hung one first; it is never fetched and the turn waits one knock round
    net = Net(clock, GLM, hung={HUNG}, proxy=True)
    b, checked = backend(net, clock, monkeypatch)
    report = attest(b, net, clock)
    assert net.attests() == [GOOD] and checked == [GOOD]
    assert attest.took <= tb.PROBE_TIMEOUT.read  # was 1m 43s before the first good host was fetched
    assert report.summary[1] == "skipped 1 unreachable host"
    b.close()


def test_hung_host_is_skipped_on_reattest_within_the_cooldown(clock, monkeypatch):
    net = Net(clock, FEW, hung={FEW[0]})
    b, _ = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    net.log.clear()
    clock.advance(60)
    b.drop_session()
    attest(b, net, clock)  # a re-attest after a failed reply
    assert net.attests() == [FEW[1]] and attest.took == 0  # the hung host is not touched at all
    assert b.unreachable[FEW[0]].endswith("earlier in this session")

    # /model, a sub-agent on another model: clones share the memory
    twin = b.clone()
    assert twin.host_cooldown is b.host_cooldown
    net.log.clear()
    attest(twin, net, clock)
    assert net.attests() == [FEW[1]]

    # after the cool-down the host is tried first again (and, still hung, left after one timeout)
    clock.advance(tb.COOLDOWN_SECONDS)
    net.log.clear()
    attest(b, net, clock)
    assert net.attests() == [FEW[0], FEW[1]]
    twin.close()
    b.close()


def test_many_hosts_reattest_does_not_knock_on_the_hung_host_again(clock, monkeypatch):
    net = Net(clock, GLM, hung={HUNG})
    b, _ = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    net.log.clear()
    attest(b, net, clock)
    assert HUNG not in net.knocks() and net.attests() == [GOOD] and attest.took == 0
    b.close()


def test_a_host_skipped_earlier_is_still_attested_in_full(clock, monkeypatch):
    net = Net(clock, FEW, hung={FEW[0]})
    b, checked = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    # the hung host recovers while every other host goes down: it is tried last, and attested in full
    net.hung.clear()
    net.down = set(FEW[1:3])
    net.log.clear()
    checked.clear()
    b.drop_session()
    attest(b, net, clock)
    # (a refused connection still gets its short retries: only a host that hung is left after one try)
    assert list(dict.fromkeys(net.attests())) == [FEW[1], FEW[2], FEW[0]] and checked == [FEW[0]]
    assert b.host_cooldown.reason(FEW[0]) is None  # passed: forgotten

    # and if it fails a check, that is a hard stop as always
    def bad(host):
        raise tfa.AttestationFailed("attestation check 'measurements' failed", [])
    net.hung, net.down = set(), set(FEW[:2])
    b2, checked2 = backend(net, clock, monkeypatch, verify=bad)
    b2.host_cooldown.note(FEW[2], "no answer in time (ReadTimeout)")
    with pytest.raises(VerificationError, match="measurements"):
        attest(b2, net, clock)
    assert checked2 == [FEW[2]]
    b.close()
    b2.close()


@pytest.mark.parametrize("hosts", [FEW, GLM])
def test_every_host_hangs_fails_closed_in_bounded_time(clock, monkeypatch, hosts):
    many = len(hosts) > tb.PROBE_ABOVE
    net = Net(clock, hosts, hung=set(hosts), proxy=True)
    b, checked = backend(net, clock, monkeypatch)
    with pytest.raises(BackendError, match="no enclave for glm-5-3 could be reached"):
        attest(b, net, clock)
    assert checked == [] and not b.session_active
    # each host costs one timeout at most: a quick and a patient knock round for many hosts, one fetch each
    # for few
    bound = tb.PROBE_TIMEOUT.read + tb.PATIENT_PROBE_TIMEOUT.read if many else 30.0 * len(hosts)
    assert attest.took <= bound
    assert all((net.attests() + net.knocks()).count(h) == (2 if many else 1) for h in hosts)

    # within the cool-down they are all still tried (the network may be back), as often, and it fails closed
    net.log.clear()
    with pytest.raises(BackendError):
        attest(b, net, clock)
    assert checked == [] and all((net.attests() + net.knocks()).count(h) == (2 if many else 1) for h in hosts)
    assert attest.took <= bound
    b.close()


def test_model_sessions_share_the_cooldown(clock, monkeypatch):
    net = Net(clock, FEW, hung={FEW[0]})
    b, _ = backend(net, clock, monkeypatch)
    attest(b, net, clock)
    sessions = ModelSessions(b, "glm-5-3", b.last_report)
    net.log.clear()
    b.drop_session()
    sessions.ready("glm-5-3")
    assert net.attests() == [FEW[1]]
    sessions.close()
    b.close()


def test_skip_lines_are_readable():
    assert tb.skipped_lines({}) == []
    lines = tb.skipped_lines({GLM[2]: tb.unreachable_reason(httpx.ProxyError("502")),
                              GLM[3]: tb.unreachable_reason(httpx.ConnectTimeout("x")),
                              HUNG: tb.unreachable_reason(httpx.ReadTimeout("x")),
                              GLM[4]: "HTTP 503"})
    assert lines[0] == "skipped 4 unreachable hosts" and "Error" not in lines[0] and "Timeout" not in lines[0]
    assert lines[1] == (f"skipped hosts: couldn't reach {GLM[2]}: blocked by the network or a proxy; "
                        f"couldn't reach {GLM[3]}: connection timed out; couldn't reach {HUNG}: no answer in time; "
                        "and 1 more (HTTP 503)")
    assert "Error" not in lines[1] and "Timeout" not in lines[1]


def test_skip_lines_group_hosts_with_the_same_reason():
    lines = tb.skipped_lines({"a": "connection timed out", "b": "connection timed out", "c": tb.neterr.BLOCKED})
    assert lines[1] == ("skipped hosts: couldn't reach a, b: connection timed out; "
                        "couldn't reach c: blocked by the network or a proxy")


def test_real_socket_that_never_answers(monkeypatch):
    """A local TCP server that accepts and then says nothing: the first host fails over after one read timeout
    in real time, and the second is attested."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    port = srv.getsockname()[1]
    held: list[socket.socket] = []
    stop = threading.Event()

    def accept():
        srv.settimeout(0.1)
        while not stop.is_set():
            try:
                held.append(srv.accept()[0])  # keep it open, never write
            except OSError:
                continue
    threading.Thread(target=accept, daemon=True).start()
    real = httpx.HTTPTransport()
    seen = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        seen.append(request.url.host)
        if request.url.host == tb.KNOWN_HOSTS["glm-5-3"][0]:
            hung = httpx.Request("GET", f"http://127.0.0.1:{port}/", extensions=request.extensions)
            return real.handle_request(hung)
        return httpx.Response(200, json={"format": "v3"})

    monkeypatch.setattr(tb, "ATTEST_TIMEOUT", httpx.Timeout(0.4, connect=0.4))
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, host, spec, svc: verified(ehbp.ServerForTests()))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None,
                          client_factory=lambda host, fp: (httpx.Client(), FakePin()))
    t0 = time.monotonic()
    try:
        b.attest("glm-5-3")
    finally:
        stop.set()
        srv.close()
        for c in held:
            c.close()
    took = time.monotonic() - t0
    assert seen == tb.KNOWN_HOSTS["glm-5-3"][:2] and took < 2.0, took
    assert "no answer in time" == b.unreachable[tb.KNOWN_HOSTS["glm-5-3"][0]]
    b.close()


def test_fetch_gives_up_on_a_hung_host_only_when_asked(clock):
    def send_after(seconds, err):
        calls = []

        def send():
            calls.append(1)
            clock.advance(seconds)
            raise err
        return send, calls
    # NRAS, KDS and the rest keep their three tries, timeouts included
    send, calls = send_after(8.0, httpx.ConnectTimeout("x"))
    with pytest.raises(httpx.ConnectTimeout):
        netretry.fetch(send)
    assert len(calls) == 3
    # an enclave host: a timeout, or a failure that took HUNG_AFTER seconds (a proxy waiting on it), is final
    for seconds, err in [(8.0, httpx.ConnectTimeout("x")), (30.0, httpx.ProxyError("502")),
                         (0.0, httpx.PoolTimeout("x"))]:
        send, calls = send_after(seconds, err)
        with pytest.raises(type(err)):
            netretry.fetch(send, hung_after=tb.HUNG_AFTER)
        assert len(calls) == 1
    # while a quick refusal is still tried again
    send, calls = send_after(0.01, httpx.ConnectError("refused"))
    with pytest.raises(httpx.ConnectError):
        netretry.fetch(send, hung_after=tb.HUNG_AFTER)
    assert len(calls) == 3
