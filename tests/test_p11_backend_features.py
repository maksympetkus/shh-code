"""Phase 11 backend features: default model and model info, per-model attested sessions, sampling and
effort, startup retries, early API-key rejection and incognito (nothing written to disk). Offline only."""
from __future__ import annotations

import json
import os
import threading
import time

import httpx
import pytest

from shh_code import cachesalt, ehbp, tlspin
from shh_code.attestation import netretry, nras, provenance, tinfoil as tfa
from shh_code.backends import sampling, tinfoil as tb
from shh_code.backends.base import (
    AttestationReport,
    Backend,
    BackendError,
    Check,
    ResponseVerification,
    VerificationError,
)
from shh_code.backends.pool import ModelSessions
from test_tinfoil_backend import KEY, Enclave, FakePin, chunk, sse, verified


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(netretry, "sleep", slept.append)
    return slept


def tinfoil(enclaves: dict, monkeypatch, *, attest_log=None, gate=None, **kw):
    """A TinfoilBackend whose hosts are mocked; enclaves maps model -> (server, Enclave handler)."""
    def fake_verify(doc, nonce, host, spec, svc):
        if gate is not None:
            gate(spec.model)
        server = enclaves[spec.model][0]
        v = verified(server)
        v.host = host
        return v
    monkeypatch.setattr(tfa, "verify_document", fake_verify)

    def attest_handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        if attest_log is not None:
            attest_log.append(request.url.host)
        return httpx.Response(200, json={"format": "v3"})

    def factory(host, fp):
        model = next(m for m in tb.MODELS if host.startswith(m))
        return httpx.Client(transport=httpx.MockTransport(enclaves[model][1])), FakePin()
    return tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(attest_handler)),
                             services=lambda h: None, client_factory=factory, **kw)


class HostEnclave(Enclave):
    """Enclave that answers for any host (the test module's Enclave pins one glm host)."""

    def __call__(self, request):
        if request.url.path == tb.MODELS_PATH:
            return self.models(request)
        body = request.read()
        assert b'"messages"' not in body
        pt, enc, secret = self.server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], body)
        self.requests.append(json.loads(pt))
        self.seen.append(request)
        nonce = os.urandom(32)
        sealed = self.server.seal_response(enc, secret, self.reply, nonce)
        net = FakeNetStream()
        return httpx.Response(200, headers=[("content-type", "text/event-stream"),
                                            (ehbp.RESPONSE_NONCE_HEADER, nonce.hex())],
                              stream=httpx.ByteStream(sealed), extensions={"network_stream": net})

    def models(self, request):
        self.seen.append(request)
        return httpx.Response(self.models_status, json={"data": [{"id": self.model, "max_model_len": 1_048_576}]},
                              extensions={"network_stream": FakeNetStream()})


class FakeNetStream:
    """A pinned connection presenting the attested certificate (see verified())."""

    def __init__(self):
        from test_tinfoil_backend import CERT, FakeSsl
        self._ssl = FakeSsl(CERT)
        self.pinned_fingerprint = tlspin.spki_sha256(CERT)

    def get_extra_info(self, info):
        return self._ssl if info == "ssl_object" else None


def enclave_for(model, *, models_status=200):
    server = ehbp.ServerForTests()
    e = HostEnclave(server, sse(dict(chunk({"content": "ok"}), model=model), dict(chunk(finish="stop"), model=model)))
    e.model, e.models_status, e.seen = model, models_status, []
    return server, e


# --- A: default model and model info -----------------------------------------------------------


def test_default_model_first_and_model_info(monkeypatch):
    enclaves = {m: enclave_for(m) for m in tb.MODELS}
    b = tinfoil(enclaves, monkeypatch)
    infos = b.list_models()
    assert tb.DEFAULT_MODEL == "glm-5-3" and infos[0].id == "glm-5-3"
    assert {m.id for m in infos} == {"deepseek-v4-1-flash", "glm-5-3", "gemma4-31b"}
    by = {m.id: m for m in infos}
    assert by["glm-5-3"].platform.startswith("SEV-SNP") and by["deepseek-v4-1-flash"].platform.startswith("TDX")
    assert all("last seen" in m.platform and not m.attested and m.context_length is None for m in infos)
    b.attest("glm-5-3")
    assert b.attested_context_length("glm-5-3") == 1_048_576
    glm = next(m for m in b.list_models() if m.id == "glm-5-3")
    assert glm.attested and glm.platform == "SEV-SNP, 4 NVIDIA GPUs (attested)" and glm.context_length == 1_048_576
    b.close()


# --- B: per-model sessions ---------------------------------------------------------------------


class SlowBackend(Backend):
    name = "fake"
    attests: list = []

    def __init__(self, delay=0.05, fail=()):
        super().__init__()
        self.delay, self.fail, self.model, self.closed = delay, set(fail), None, False

    def list_models(self):
        return []

    def attest(self, model, *, phase="attest"):
        SlowBackend.attests.append((model, time.monotonic(), threading.get_ident()))
        time.sleep(self.delay)
        if model in self.fail:
            raise VerificationError(f"{model} failed")
        self.model = model
        return AttestationReport("fake", model, "x", "", [Check("c", True)])

    def chat_stream(self, messages, **kw):
        yield from ()

    def last_verification(self) -> ResponseVerification | None:
        return None

    def close(self):
        self.closed = True


def _threads(fns):
    out, errs = [None] * len(fns), [None] * len(fns)

    def run(i):
        try:
            out[i] = fns[i]()
        except BaseException as e:  # noqa: BLE001
            errs[i] = e
    ts = [threading.Thread(target=run, args=(i,)) for i in range(len(fns))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    return out, errs


def test_pool_attests_each_model_once_and_different_models_in_parallel():
    SlowBackend.attests = []
    main = SlowBackend()
    main.model = "a"
    pool = ModelSessions(main, "a", factory=lambda: SlowBackend(delay=0.3))
    assert pool.backend_for("a") is main and SlowBackend.attests == []
    out, errs = _threads([lambda: pool.backend_for("b")] * 4 + [lambda: pool.backend_for("c")] * 4)
    assert errs == [None] * 8
    assert len({id(x) for x in out[:4]}) == 1 and len({id(x) for x in out[4:]}) == 1 and out[0] is not out[4]
    assert sorted(m for m, _, _ in SlowBackend.attests) == ["b", "c"]  # one attestation per model
    (_, tb_, _), (_, tc, _) = SlowBackend.attests
    assert abs(tb_ - tc) < 0.25  # b and c attested side by side, not one after the other
    assert pool.attested() == ["a", "b", "c"] or pool.attested() == ["a", "c", "b"]
    pool.close()
    assert out[0].closed and out[4].closed and not main.closed


def test_pool_does_not_cache_a_failed_attestation():
    SlowBackend.attests = []
    made = []

    def factory():
        made.append(SlowBackend(delay=0, fail={"bad"} if len(made) == 0 else ()))
        return made[-1]
    pool = ModelSessions(SlowBackend(), "a", factory=factory)
    with pytest.raises(VerificationError):
        pool.backend_for("bad")
    assert made[0].closed and pool.attested() == ["a"]
    assert pool.backend_for("bad") is made[1]  # tried again from scratch


def test_tinfoil_pool_switches_models_with_attestation_first(monkeypatch):
    enclaves = {m: enclave_for(m) for m in tb.MODELS}
    log = []
    main = tinfoil(enclaves, monkeypatch, attest_log=log, cache_salt="5a17" * 16)
    report = main.attest("deepseek-v4-1-flash")
    pool = ModelSessions(main, "deepseek-v4-1-flash", report)
    assert enclaves["glm-5-3"][1].requests == []
    glm = pool.backend_for("glm-5-3")
    assert glm is not main and glm.session_active and len(log) == 2
    assert pool.report("glm-5-3").model == "glm-5-3"
    # each backend talks only to its own enclave, with the shared salt sealed in the body
    list(glm.chat_stream([{"role": "user", "content": "hi"}]))
    list(main.chat_stream([{"role": "user", "content": "hi"}]))
    assert [r["model"] for r in enclaves["glm-5-3"][1].requests] == ["glm-5-3"]
    assert [r["model"] for r in enclaves["deepseek-v4-1-flash"][1].requests] == ["deepseek-v4-1-flash"]
    assert enclaves["glm-5-3"][1].requests[0]["cache_salt"] == "5a17" * 16
    assert glm.last_verification().signature_ok and main.last_verification().signature_ok
    # dropping one model's session re-attests only that model on its next request
    glm.drop_session()
    list(glm.chat_stream([{"role": "user", "content": "again"}]))
    assert len(log) == 3 and main.session_active
    infos = {m.id: m for m in pool.list_models()}
    assert infos["glm-5-3"].attested and infos["deepseek-v4-1-flash"].attested
    pool.close()
    main.close()


def test_tinfoil_pool_refuses_a_model_off_the_allowlist(monkeypatch):
    main = tinfoil({m: enclave_for(m) for m in tb.MODELS}, monkeypatch)
    main.attest("deepseek-v4-1-flash")
    pool = ModelSessions(main, "deepseek-v4-1-flash")
    with pytest.raises(VerificationError, match="allowlist"):
        pool.backend_for("gpt-4o")
    assert pool.attested() == ["deepseek-v4-1-flash"]


# --- C: sampling parameters and effort ---------------------------------------------------------


@pytest.mark.parametrize("kw, text", [
    ({"temperature": -0.1}, "temperature"), ({"temperature": 2.5}, "temperature"),
    ({"temperature": float("nan")}, "temperature"), ({"top_p": 0}, "top_p"), ({"top_p": 1.01}, "top_p"),
    ({"max_tokens": 0}, "max_tokens"), ({"max_tokens": True}, "max_tokens"), ({"max_tokens": 1.5}, "max_tokens"),
    ({"max_tokens": 11, "max_tokens_limit": 10}, "at most 10"), ({"effort": "extreme"}, "effort"),
])
def test_check_sampling_rejects_out_of_range(kw, text):
    with pytest.raises(ValueError, match=text):
        sampling.check_sampling(**kw)


def test_check_sampling_accepts_edges():
    sampling.check_sampling(temperature=0, top_p=1, max_tokens=10, max_tokens_limit=10, effort="OFF")
    sampling.check_sampling(temperature=2, top_p=1e-9, max_tokens=1)
    sampling.check_sampling()


def test_effort_table():
    r = sampling.reasoning_params
    assert r("glm-5-3", None) == ({}, None)
    assert [r("glm-5-3", e)[0]["reasoning_effort"] for e in ("off", "low", "medium", "high")] == \
        ["low", "low", "high", "max"]
    assert "can't turn reasoning off" in r("glm-5-3", "off")[1]
    assert [r("deepseek-v4-1-flash", e) for e in ("off", "low", "medium", "high")] == \
        [({"reasoning_effort": v}, None) for v in ("none", "low", "high", "max")]
    assert r("e2ee-glm-5-3-flash", "high") == ({}, "e2ee-glm-5-3-flash ignores effort")
    # gemma4-31b: thinking is on or off (live 2026-10-07), so medium and high fall back to low with a note
    assert [r("gemma4-31b", e)[0]["reasoning_effort"] for e in ("off", "low", "medium", "high")] == \
        ["none", "low", "low", "low"]
    assert r("gemma4-31b", "off")[1] is None and r("gemma4-31b", "low")[1] is None
    assert all("using low" in r("gemma4-31b", e)[1] for e in ("medium", "high"))
    for model in sampling.EFFORT_TABLE:  # never anything a template would misread
        assert not {v for v in sampling.EFFORT_TABLE[model].values()} & {"medium"}


def test_sampling_fields_travel_only_inside_the_sealed_body(monkeypatch):
    enclaves = {m: enclave_for(m) for m in tb.MODELS}
    b = tinfoil(enclaves, monkeypatch)
    b.attest("deepseek-v4-1-flash")
    list(b.chat_stream([{"role": "user", "content": "hi"}], temperature=0.3, top_p=0.9, max_tokens=64,
                       effort="off"))
    e = enclaves["deepseek-v4-1-flash"][1]
    sent = e.requests[0]
    assert (sent["temperature"], sent["top_p"], sent["max_tokens"], sent["reasoning_effort"]) == (0.3, 0.9, 64, "none")
    assert "chat_template_kwargs" not in sent
    req = e.seen[-1]
    assert b"reasoning_effort" not in req.content and b"top_p" not in req.content
    assert "reasoning" not in str(req.url) and all("reasoning" not in v for v in req.headers.values())


def test_bad_sampling_value_sends_nothing(monkeypatch):
    enclaves = {m: enclave_for(m) for m in tb.MODELS}
    b = tinfoil(enclaves, monkeypatch)
    b.attest("glm-5-3")
    with pytest.raises(ValueError, match="top_p"):
        list(b.chat_stream([{"role": "user", "content": "hi"}], top_p=2))
    with pytest.raises(ValueError, match="at most 1048576"):
        list(b.chat_stream([{"role": "user", "content": "hi"}], max_tokens=2_000_000))
    assert enclaves["glm-5-3"][1].requests == [] and b.session_active


# --- D: startup retries ------------------------------------------------------------------------


def _counting(answers):
    calls = []

    def send():
        calls.append(1)
        a = answers[min(len(calls), len(answers)) - 1]
        if isinstance(a, Exception):
            raise a
        return httpx.Response(a)
    return send, calls


@pytest.mark.parametrize("first", [httpx.ConnectError("x"), httpx.ConnectTimeout("x"), 429, 500, 502, 503, 504])
def test_fetch_retries_transient_failures(first, no_sleep):
    send, calls = _counting([first, first, 200])
    assert netretry.fetch(send).status_code == 200 and len(calls) == 3 and no_sleep == [0.5, 1.5]


def test_fetch_gives_up_after_three_tries(no_sleep):
    send, calls = _counting([503])
    assert netretry.fetch(send).status_code == 503 and len(calls) == 3
    send, calls = _counting([httpx.ConnectError("x")])
    with pytest.raises(httpx.ConnectError):
        netretry.fetch(send)
    assert len(calls) == 3


@pytest.mark.parametrize("answer", [400, 401, 403, 404, httpx.ReadTimeout("x"), httpx.RemoteProtocolError("x")])
def test_fetch_does_not_retry_answers_or_broken_replies(answer, no_sleep):
    send, calls = _counting([answer, 200])
    if isinstance(answer, Exception):
        with pytest.raises(type(answer)):
            netretry.fetch(send)
    else:
        assert netretry.fetch(send).status_code == answer
    assert len(calls) == 1 and no_sleep == []


def test_fetch_does_not_retry_certificate_failures():
    import ssl

    def send():
        try:
            raise ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED]")
        except ssl.SSLError as inner:
            raise httpx.ConnectError("handshake") from inner
    calls = []
    with pytest.raises(httpx.ConnectError):
        netretry.fetch(lambda: (calls.append(1), send())[1])
    assert len(calls) == 1


def test_amd_kds_is_retried_but_its_answer_still_checked(no_snapshot):
    seq = [httpx.Response(429), httpx.Response(503), httpx.Response(200, content=b"not a crl")]
    http = httpx.Client(transport=httpx.MockTransport(lambda r: seq.pop(0)))
    svc = tfa.Services(http=http, now=lambda: 1791244800.0)  # 2026-10-06
    from shh_code.attestation import sevsnp
    with pytest.raises(sevsnp.SnpError, match="AMD CRL does not parse"):
        svc.amd_crl("Genoa")
    assert seq == []


def test_nras_rejection_is_not_retried():
    calls = []

    def handler(r):
        calls.append(r.url.path)
        return httpx.Response(400 if len(calls) == 1 else 200)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    payload = json.dumps({"nonce": "ab" * 32, "evidence_list": [{"x": 1}], "arch": "HOPPER"})
    with pytest.raises(nras.NrasError, match="HTTP 400"):
        nras.verify_gpus(payload, "ab" * 32, http, time.time())
    assert len(calls) == 1


def test_enclave_attestation_endpoint_is_retried_on_the_same_host(monkeypatch):
    seen = []
    host = tb.KNOWN_HOSTS["glm-5-3"][0]

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        seen.append((request.url.host, request.url.params["nonce"]))
        return httpx.Response(503) if len(seen) == 1 else httpx.Response(200, json={"format": "v3"})
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, h, spec, svc: verified(ehbp.ServerForTests()))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None,
                          client_factory=lambda h, fp: (httpx.Client(), FakePin()))
    b.attest("glm-5-3")
    assert [h for h, _ in seen] == [host, host] and not b.unreachable
    b.close()


def test_failed_attestation_is_never_retried(monkeypatch):
    seen = []

    def handler(request):
        if request.url.path != "/.well-known/tinfoil-proxy":
            seen.append(request.url.host)
        return httpx.Response(200, json={"format": "v3"})

    def fail(doc, nonce, host, spec, svc):
        raise tfa.AttestationFailed("attestation check 'x' failed: wrong nonce", [Check("x", False, "bad")])
    monkeypatch.setattr(tfa, "verify_document", fail)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), services=lambda h: None)
    with pytest.raises(VerificationError, match="wrong nonce"):
        b.attest("glm-5-3")
    assert len(seen) == 1


def test_tuf_refresh_failure_classification():
    from tuf.api import exceptions as te

    def chain(inner):
        try:
            raise inner
        except Exception as e:  # noqa: BLE001
            try:
                raise RuntimeError("Failed to refresh TUF metadata") from e
            except RuntimeError as outer:
                return outer
    assert provenance._tuf_network_failure(chain(te.DownloadError("conn reset")))
    assert provenance._tuf_network_failure(chain(te.DownloadHTTPError("busy", 503)))
    assert not provenance._tuf_network_failure(chain(te.DownloadHTTPError("gone", 404)))
    assert not provenance._tuf_network_failure(chain(te.UnsignedMetadataError("bad sig")))
    assert not provenance._tuf_network_failure(chain(te.DownloadLengthMismatchError("len")))


# --- E: a rejected API key fails early and plainly ---------------------------------------------


def test_check_api_key_reports_401_over_the_pinned_channel(monkeypatch):
    enclaves = {m: enclave_for(m, models_status=401) for m in tb.MODELS}
    b = tinfoil(enclaves, monkeypatch)
    with pytest.raises(VerificationError):
        b.check_api_key()  # never before attestation
    assert enclaves["glm-5-3"][1].seen == []
    b.attest("glm-5-3")
    with pytest.raises(BackendError, match=r"API key rejected \(HTTP 401\)") as e:
        b.check_api_key()
    assert KEY not in str(e.value)
    req = enclaves["glm-5-3"][1].seen[0]
    assert req.headers["authorization"] == f"Bearer {KEY}" and req.url.host.startswith("glm-5-3")


def test_check_api_key_passes_and_reads_the_context_length(monkeypatch):
    enclaves = {m: enclave_for(m) for m in tb.MODELS}
    b = tinfoil(enclaves, monkeypatch)
    b.attest("deepseek-v4-1-flash")
    b.check_api_key()
    assert b.attested_context_length("deepseek-v4-1-flash") == 1_048_576
    assert len(enclaves["deepseek-v4-1-flash"][1].seen) == 1  # read once, then cached


def test_api_key_only_goes_to_attested_hosts(monkeypatch):
    sent_to = []

    def attest_handler(request):
        if "authorization" in request.headers:
            sent_to.append(request.url.host)
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        return httpx.Response(200, json={"format": "v3"})
    monkeypatch.setattr(tfa, "verify_document", lambda doc, nonce, h, spec, svc: verified(ehbp.ServerForTests()))
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(attest_handler)),
                          services=lambda h: None, client_factory=lambda h, fp: (httpx.Client(), FakePin()))
    b.attest("glm-5-3")
    assert sent_to == []
    b.close()


# --- F: incognito writes nothing ---------------------------------------------------------------


@pytest.fixture
def empty_home(tmp_path, monkeypatch):
    home, tmp = tmp_path / "home", tmp_path / "tmp"
    home.mkdir()
    tmp.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for var, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"), ("XDG_CACHE_HOME", "cache")):
        monkeypatch.setenv(var, str(home / sub))
    monkeypatch.setattr("tempfile.tempdir", str(tmp))
    yield home, tmp
    provenance.cleanup_ephemeral_trust_dir()


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_incognito_cache_salt_is_random_and_in_memory(empty_home):
    home, _ = empty_home
    a, b = cachesalt.cache_salt(incognito=True), cachesalt.cache_salt(incognito=True)
    assert a != b and len(a) == 64 and _files(home) == []
    cachesalt.cache_salt()  # the normal path does create the secret (and only that)
    assert _files(home) == [".shh", ".shh/keys", ".shh/keys/cache_secret"]


def test_incognito_backend_setup_writes_nothing_under_home(empty_home, monkeypatch):
    home, tmp = empty_home
    from sigstore._internal import tuf as sigstore_tuf
    def fake_production():
        # what the real TUF client does on first use: create its data and cache dirs and write the trust root
        data, cache = sigstore_tuf._get_dirs("https://tuf-repo-cdn.sigstore.dev")
        for d in (data, cache):
            d.mkdir(parents=True, exist_ok=True)
            (d / "root.json").write_text("{}")
        return object(), object()
    monkeypatch.setattr(provenance, "_production_trust", fake_production)
    monkeypatch.setattr(provenance, "_verifiers", {})

    def fake_verify(doc, nonce, host, spec, svc):
        assert svc.dsse.keywords["tuf_dir"].startswith(str(tmp))
        provenance._production_verifier(svc.dsse.keywords["tuf_dir"])  # the trust-root refresh path
        return verified(server)
    monkeypatch.setattr(tfa, "verify_document", fake_verify)
    server = ehbp.ServerForTests()

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy":
            return httpx.Response(404)
        return httpx.Response(200, json={"format": "v3"})
    salt = cachesalt.cache_salt(incognito=True)
    b = tb.TinfoilBackend(KEY, http=httpx.Client(transport=httpx.MockTransport(handler)), incognito=True,
                          cache_salt=salt, client_factory=lambda h, fp: (httpx.Client(), FakePin()))
    b.attest("glm-5-3")
    pool = ModelSessions(b, "glm-5-3")
    pool.backend_for("deepseek-v4-1-flash")
    assert _files(home) == []
    assert any(p.endswith("root.json") for p in _files(tmp))  # the trust root went to the temporary dir
    pool.close()
    b.close()
    assert _files(tmp) == []  # and that is gone once the main backend closes
    assert sigstore_tuf._get_dirs("https://x")[0].is_relative_to(home)  # sigstore's own lookup restored


def test_production_verifier_without_incognito_uses_sigstore_defaults(monkeypatch):
    from sigstore.models import ClientTrustConfig
    calls = []

    class Config:
        trusted_root = object()
    monkeypatch.setattr(ClientTrustConfig, "production", staticmethod(lambda **k: calls.append(1) or Config()))
    monkeypatch.setattr(provenance, "_verifiers", {})
    monkeypatch.setattr("sigstore.verify.Verifier.__init__", lambda self, *, trusted_root: None)
    v = provenance._production_verifier(None)
    assert provenance._production_verifier(None) is v and calls == [1]  # refreshed once per run
    # the trusted root and the verifier come from the same refresh
    assert provenance.sigstore_trusted_root(None) is Config.trusted_root and calls == [1]


def test_production_trust_uses_sigstores_public_api_offline():
    """_production_trust builds the Verifier on ClientTrustConfig's trusted root (sigstore's public API), as
    Verifier.production does; checked against sigstore's embedded root, with no network."""
    from sigstore.models import ClientTrustConfig, TrustedRoot
    from sigstore.verify import Verifier
    cfg = ClientTrustConfig.production(offline=True)
    assert isinstance(cfg.trusted_root, TrustedRoot)
    import inspect
    src = inspect.getsource(provenance._production_trust)
    assert "ClientTrustConfig.production()" in src and "Verifier(trusted_root=root)" in src
    assert "._trusted_root" not in inspect.getsource(provenance)
    assert isinstance(Verifier(trusted_root=cfg.trusted_root), Verifier)
