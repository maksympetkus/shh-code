"""A third-party service the attestation checks need (AMD KDS, Intel PCS and its certificate host, NVIDIA NRAS)
that answers HTTP 500, or another unavailable status, once the retries ran out: the host could not be checked,
which is not a failed check. The backend moves on to the next host, which has to pass every check in full; when
no host can be checked the user is told which service is down (ChecksUnavailable), never "ATTESTATION FAILED",
and nothing is sent. A wrong answer (a 404, a malformed chain) stays a hard stop, and so does an enclave's own
500. Runs the real verify_document on the glm-5-3 SEV-SNP fixture, with the real AMD, Intel and NVIDIA fetches
over mocked transports. Offline."""
from __future__ import annotations

import httpx
import pytest

from shh_code import cli
from shh_code.attestation import dcap, netretry, nras, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import ChecksUnavailable, VerificationError
from test_agent_loop import make_agent
from test_attest_cmd import DropBackend
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)
from test_tinfoil_attestation import NOW, load, services

MODEL = "glm-5-3"  # SEV-SNP: asks AMD's KDS and NVIDIA's NRAS
HOSTS = tb.KNOWN_HOSTS[MODEL]
TDX = "deepseek-v4-1-flash"  # Intel TDX: asks Intel's PCS and certificate host (DCAP) and NRAS
TDX_HOSTS = tb.KNOWN_HOSTS[TDX][:2]
FIXTURES = {MODEL: "v3_snp_glm", TDX: "v3_tdx_deepseek"}
INTEL = ("pcs", "root-crl")
KDS_DOWN = ("couldn't verify glm-5-3: AMD's certificate service (kdsintf.amd.com) is not answering (HTTP 500), "
            "so nothing was sent")


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch):
    monkeypatch.setattr(netretry, "sleep", lambda s: None)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def answering(status, body=b""):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(status, content=body)
    http = client(handler)
    http.calls = calls  # type: ignore[attr-defined]
    return http


def broken(svc, part, status):
    """Point one of svc's third-party fetches at a service answering `status`, through the real fetch code."""
    if part == "crl":  # AMD's chain ships with shh-code (bundled_collateral.py): the CRL is what KDS is asked for
        svc.amd_crl = tfa.Services(http=answering(status), now=svc.now).amd_crl
    elif part in ("pcs", "root-crl"):
        url = dcap.QE_IDENTITY_URL if part == "pcs" else dcap.ROOT_CA_CRL_URL
        types = dcap.JSON_TYPES if part == "pcs" else dcap.ROOT_CRL_TYPES

        def dcap_verify(raw, http, now):
            dcap._get(url, answering(status), "collateral", types, dcap.MAX_CRL)
            raise AssertionError("unreachable")
        svc.dcap_verify = dcap_verify
    elif part == "nras":
        svc.nras_verify = lambda payload, nonce, http, now, jwks=None: nras.verify_gpus(
            payload, nonce, answering(status), now)
    else:
        raise AssertionError(part)


def attest(monkeypatch, plan, *, attestation_status=200, hosts=None, model=MODEL):
    """Attest `model` over its built-in hosts (or `hosts`), from its offline fixture document. plan[i] is None (host i passes every check) or (part, status): one
    third-party fetch its checks make answers `status`. Returns (backend, opened, fetched, notes) where opened
    lists the hosts a pinned client (a session) was opened for, and fetched those whose attestation was asked."""
    hosts = hosts or (TDX_HOSTS if model == TDX else HOSTS)
    doc, nonce = load(FIXTURES[model])
    current: dict[str, str] = {}
    opened: list[str] = []
    fetched: list[str] = []

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy" or request.url.host in tb.ROUTERS:
            return httpx.Response(404)
        if request.url.path == tb.PROBE_PATH:
            return httpx.Response(200)
        current["host"] = request.url.host
        fetched.append(request.url.host)
        return httpx.Response(attestation_status, json=doc)

    def make_services(http):
        svc = services(doc)
        step = plan[hosts.index(current["host"])]
        if step is not None:
            broken(svc, *step)
        return svc

    def client_factory(host, fp):
        opened.append(host)
        return client(lambda r: httpx.Response(500)), object()

    monkeypatch.setattr(tb, "KNOWN_HOSTS", {**tb.KNOWN_HOSTS, model: hosts})
    b = tb.TinfoilBackend("tf-test-key-not-real-000", http=client(handler), services=make_services,
                          client_factory=client_factory, nonce_source=lambda n: nonce, prefer_latest=False)
    notes: list[str] = []
    b.on_note = notes.append
    return b, opened, fetched, notes


# ---------------------------------------------------------------- the classification

@pytest.mark.parametrize("status, network", [(500, True), (502, True), (503, True), (504, True), (429, True),
                                             (404, False), (400, False), (403, False)])
def test_which_answers_mean_a_service_is_unavailable(status, network):
    assert netretry.unavailable(status) is network


@pytest.mark.parametrize("model, part, service, check", [
    (MODEL, "crl", tfa.KDS_SERVICE, "CPU attestation"),
    (MODEL, "nras", nras.NRAS_SERVICE, "NVIDIA GPU attestation (NRAS)"),
    (TDX, "pcs", f"Intel's attestation service ({dcap.PCS_HOST})", "CPU attestation"),
    (TDX, "root-crl", f"Intel's certificate service ({dcap.ROOT_CRL_HOST})", "CPU attestation"),
])
def test_a_500_from_a_service_marks_the_attestation_unchecked(model, part, service, check):
    doc, nonce = load(FIXTURES[model])
    svc = services(doc)
    broken(svc, part, 500)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", tb.MODELS[model], svc)
    assert e.value.network is True and (e.value.service, e.value.detail) == (service, "HTTP 500")
    assert f"attestation check '{check}' failed" in str(e.value) and "HTTP 500" in str(e.value)


@pytest.mark.parametrize("status", [404, 400])
def test_a_service_answering_no_is_still_a_failed_check(status):
    doc, nonce = load("v3_snp_glm")
    svc = services(doc)
    broken(svc, "crl", status)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "glm.example", tb.MODELS[MODEL], svc)
    assert e.value.network is False and e.value.service is None


def test_a_malformed_crl_is_still_a_failed_check():
    doc, nonce = load("v3_snp_glm")
    svc = services(doc)
    svc.amd_crl = tfa.Services(http=answering(200, b"not a crl"), now=svc.now).amd_crl
    with pytest.raises(tfa.AttestationFailed, match="AMD CRL does not parse") as e:
        tfa.verify_document(doc, nonce, "glm.example", tb.MODELS[MODEL], svc)
    assert e.value.network is False


def test_a_500_is_retried_before_it_counts():
    http = answering(500)
    with pytest.raises(Exception, match="HTTP 500"):
        tfa.Services(http=http, now=lambda: NOW).amd_crl("Turin")
    assert len(http.calls) == 3  # netretry.RETRY_STATUSES: three tries, unchanged


# ---------------------------------------------------------------- what the backend does

@pytest.mark.parametrize("part", ["crl", "pcs", "root-crl", "nras"])
def test_the_first_host_unchecked_and_the_second_used(monkeypatch, part):
    model, hosts = (TDX, TDX_HOSTS) if part in INTEL else (MODEL, HOSTS)
    b, opened, fetched, notes = attest(monkeypatch, [(part, 500), None], model=model)
    report = b.attest(model)
    assert report.ok and report.audit["enclave_host"] == hosts[1]
    assert opened == [hosts[1]] and fetched == hosts  # no session was ever opened on the first host
    assert list(b.unchecked) == [hosts[0]] and b.unchecked[hosts[0]][1] == "HTTP 500"
    assert any(n.startswith(f"skipped {hosts[0]}: couldn't check it, ") and "(HTTP 500)" in n for n in notes)


def test_no_host_checkable_names_the_service_and_sends_nothing(monkeypatch):
    b, opened, fetched, _ = attest(monkeypatch, [("crl", 500), ("crl", 500)])
    with pytest.raises(ChecksUnavailable) as e:
        b.attest(MODEL)
    assert not isinstance(e.value, VerificationError)
    assert e.value.lead == KDS_DOWN and str(e.value) == f"{KDS_DOWN}; your next message tries again."
    assert e.value.model_text == f"{KDS_DOWN}." and "ATTESTATION FAILED" not in str(e.value)
    assert opened == [] and b._session is None and fetched == HOSTS


@pytest.mark.parametrize("part, words", [
    ("pcs", f"Intel's attestation service ({dcap.PCS_HOST}) is not answering (HTTP 500)"),
    ("root-crl", f"Intel's certificate service ({dcap.ROOT_CRL_HOST}) is not answering (HTTP 503)"),
    ("nras", "NVIDIA's GPU attestation service (nras.attestation.nvidia.com) is not answering (HTTP 500)"),
])
def test_each_service_is_named_when_it_is_down_for_every_host(monkeypatch, part, words):
    status = 503 if part == "root-crl" else 500
    model = TDX if part in INTEL else MODEL
    b, opened, _, _ = attest(monkeypatch, [(part, status), (part, status)], model=model)
    with pytest.raises(ChecksUnavailable) as e:
        b.attest(model)
    assert e.value.lead == f"couldn't verify {model}: {words}, so nothing was sent" and opened == []


def test_two_services_down_are_both_named(monkeypatch):
    b, _, _, _ = attest(monkeypatch, [("crl", 500), ("nras", 502)])
    with pytest.raises(ChecksUnavailable) as e:
        b.attest(MODEL)
    assert e.value.lead == (f"couldn't verify {MODEL}: services its attestation checks need are not answering "
                            f"({tfa.KDS_SERVICE}: HTTP 500; {nras.NRAS_SERVICE}: HTTP 502), so nothing was sent")


def test_a_blocked_service_keeps_the_sandbox_allow_hint(monkeypatch):
    b, opened, _, _ = attest(monkeypatch, [("crl", 500), ("crl", 500)])

    def blocked(request):
        raise httpx.ProxyError("403 Forbidden", request=request)
    real = tfa.Services(http=client(blocked), now=lambda: NOW)
    b._services = lambda http, _make=b._services: _with(_make(http), amd_crl=real.amd_crl)
    with pytest.raises(ChecksUnavailable) as e:
        b.attest(MODEL)
    assert e.value.lead.startswith(f"couldn't verify {MODEL}: {tfa.KDS_SERVICE} is not answering (blocked by the "
                                   "network or a proxy; in an sbx sandbox, allow it on the host with `sbx policy "
                                   "allow network kdsintf.amd.com`")
    assert opened == []


def _with(svc, **parts):
    for k, v in parts.items():
        setattr(svc, k, v)
    return svc


def test_the_search_stops_after_a_few_unchecked_hosts(monkeypatch):
    hosts = [f"glm-5-3-x{i}.tinfoil.containers.tinfoil.dev" for i in range(tb.UNCHECKED_TRIES + 2)]
    monkeypatch.setattr(tb, "PROBE_ABOVE", 99)  # no knock round: every host is attested in order
    b, opened, fetched, _ = attest(monkeypatch, [("crl", 500)] * (len(hosts) - 1) + [None], hosts=hosts)
    with pytest.raises(ChecksUnavailable):
        b.attest(MODEL)
    assert fetched == hosts[:tb.UNCHECKED_TRIES] and opened == []


def test_a_kds_404_on_the_first_host_is_still_a_hard_stop(monkeypatch):
    b, opened, fetched, _ = attest(monkeypatch, [("crl", 404), None])
    with pytest.raises(VerificationError, match="AMD KDS returned HTTP 404 for the CRL"):
        b.attest(MODEL)
    assert fetched == HOSTS[:1] and opened == [] and b.unchecked == {}


def test_an_enclaves_own_500_is_unchanged(monkeypatch):
    b, opened, fetched, _ = attest(monkeypatch, [None, None], attestation_status=500)
    with pytest.raises(VerificationError, match=f"{HOSTS[0]} answered the attestation request with HTTP 500"):
        b.attest(MODEL)
    assert opened == [] and fetched == [HOSTS[0]] * 3  # retried as before, then a hard stop; no next host


def test_the_next_attestation_starts_over(monkeypatch):
    plan = [("crl", 500), ("crl", 500)]
    b, opened, _, _ = attest(monkeypatch, plan)
    with pytest.raises(ChecksUnavailable):
        b.attest(MODEL)
    plan[1] = None  # AMD answers again
    assert b.attest(MODEL).audit["enclave_host"] == HOSTS[1] and opened == [HOSTS[1]]


# ---------------------------------------------------------------- what the user sees

def test_startup_says_which_service_is_down_not_attestation_failed(env, capsys):
    env.use(PoolBackend(attest_error=ChecksUnavailable(KDS_DOWN)))
    assert env.run("-p", "go") == cli.EXIT_INCOMPLETE
    err = capsys.readouterr().err
    assert f"error: {KDS_DOWN}. Try again in a few minutes." in " ".join(err.split())
    assert "ATTESTATION FAILED" not in err


def test_attest_command_says_which_service_is_down(env, capsys, monkeypatch):
    env.use(DropBackend())
    calls = {"n": 0}
    real = DropBackend.attest

    def down_on_the_second(self, model, phase=None):
        calls["n"] += 1
        if calls["n"] > 1:
            raise ChecksUnavailable(KDS_DOWN.replace(MODEL, model))
        return real(self, model, phase)

    monkeypatch.setattr(DropBackend, "attest", down_on_the_second)
    env.run(lines=["/attest", "/exit"])
    err = " ".join(capsys.readouterr().err.split())
    assert "error: couldn't verify m-one: AMD's certificate service (kdsintf.amd.com) is not answering " \
           "(HTTP 500), so nothing was sent; your next message tries again." in err
    assert "ATTESTATION FAILED" not in err


def test_a_turn_says_which_service_is_down(tmp_path):
    agent, *_, err = make_agent(tmp_path, [("x", ChecksUnavailable(KDS_DOWN))])
    assert agent.run_turn("x").status == "backend_error"
    shown = " ".join(err.getvalue().split())
    assert f"error: {KDS_DOWN}; your next message tries again." in shown
    assert "ATTESTATION FAILED" not in shown and "Backend error" not in shown
