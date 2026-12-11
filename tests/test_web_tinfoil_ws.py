"""The Tinfoil websearch enclave: CPU-only attestation policy, fail-closed verify(), EHBP-sealed MCP calls.

The attestation tests run the real verifier on a document captured from websearch.tinfoil.sh
(SEV-SNP, Genoa, confidential-websearch v0.5.13); Sigstore, GitHub and AMD KDS are faked as in
test_tinfoil_attestation.py. The MCP tests replace the verifier's verdict with one that names a test
HPKE key, so a fake enclave can open the sealed requests and seal its replies.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
from pathlib import Path

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from shh_code import ehbp, tlspin
from shh_code.attestation import dcap, provenance, releasefloor, tinfoil as tfa
from shh_code.backends.base import Check
from shh_code.web import mcp, tinfoil_ws as tw
from shh_code.web.types import EnclaveUnverified, WebBlocked, WebError

FIX = Path(__file__).parent / "fixtures" / "tinfoil"
NOW = dt.datetime(2026, 10, 8, 12, tzinfo=dt.UTC).timestamp()
HOST = "websearch.tinfoil.sh"
KEY = "tf-test-key-not-real-000"
DEEPSEEK_REPO = "tinfoilsh/confidential-deepseek-v4-1-flash"


def load(name="v3_snp_websearch"):
    doc = json.loads((FIX / f"{name}.json").read_text())
    return doc, bytes.fromhex((FIX / f"{name}.nonce").read_text().strip())


def cert_with_san(uri: str, repo_id: str | None = None, owner_id: str | None = None):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    b = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
         .serial_number(1).not_valid_before(dt.datetime(2026, 1, 1)).not_valid_after(dt.datetime(2027, 1, 1))
         .add_extension(x509.SubjectAlternativeName([x509.UniformResourceIdentifier(uri)]), False))
    for oid, value in ((provenance.SOURCE_REPO_ID_OID, repo_id), (provenance.SOURCE_OWNER_ID_OID, owner_id)):
        if value is not None:
            b = b.add_extension(x509.UnrecognizedExtension(x509.ObjectIdentifier(oid),
                                                           bytes([0x0C, len(value)]) + value.encode()), False)
    return b.sign(key, hashes.SHA256())


def make_cert() -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "enclave")])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(7).not_valid_before(dt.datetime(2026, 1, 1)).not_valid_after(dt.datetime(2027, 1, 1))
            .sign(key, hashes.SHA256()))
    return cert.public_bytes(serialization.Encoding.DER)


def fake_dsse(bundle, repo, tag):
    """Skips the Sigstore signature but returns the payload as signed by the repo's release workflow."""
    env = bundle["dsseEnvelope"]
    wf = tfa.PLATFORM_WORKFLOW if repo == tfa.PLATFORM_REPO else "tinfoil-release-publish.yml"
    ids = (tfa.PLATFORM_REPO_ID, tfa.TINFOIL_OWNER_ID) if repo == tfa.PLATFORM_REPO else (tfa.REPO_IDS.get(repo), tfa.TINFOIL_OWNER_ID)
    return (env["payloadType"], base64.b64decode(env["payload"]),
            cert_with_san(f"https://github.com/{repo}/.github/workflows/{wf}@refs/tags/{tag}", *ids))


def services(doc, *, latest=None):
    tags = {c["data"]["repo"]: c["data"]["tag"] for c in doc["collateral"] if c["id"] in ("code", "platform")}
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")

    def latest_release(repo, http):
        return provenance.Release((latest or {}).get(repo) or tags[repo], None, "api.github.com")

    def latest_platform(http, tag):
        return provenance.Release((latest or {}).get(tfa.PLATFORM_REPO) or plat["tag"], plat["digest"],
                                  "api.github.com")

    def no_nras(*a, **k):
        raise AssertionError("NRAS must not be asked about a CPU-only enclave")
    svc = tfa.Services(http=None, now=lambda: NOW, dsse=fake_dsse, latest_release=latest_release,
                       latest_platform=latest_platform,
                       plain_line_release=lambda repo, like, http: latest_release(repo, http),
                       line_releases=lambda repo, top, http: [provenance.Release(top, None, "api.github.com")],
                       dcap_verify=lambda raw, http, now: dcap.DcapResult("fake dcap", "UpToDate", "quote ok", 20),
                       nras_verify=no_nras)
    svc.amd_chain = lambda product: tuple(x509.load_pem_x509_certificates(
        (FIX / f"amd_{product.lower()}_chain.pem").read_bytes()))
    svc.amd_crl = lambda product: (FIX / f"amd_{product.lower()}_crl.der").read_bytes()
    return svc


def edit_statement(doc, cid, fn):
    for c in doc["collateral"]:
        if c["id"] == cid:
            env = c["data"]["sigstore_bundle"]["dsseEnvelope"]
            st = json.loads(base64.b64decode(env["payload"]))
            fn(st["predicate"])
            env["payload"] = base64.b64encode(json.dumps(st).encode()).decode()
    return doc


# --- the CPU-only policy in the verifier -----------------------------------------------------------------

def test_websearch_document_verifies_under_the_cpu_only_policy():
    doc, nonce = load()
    v = tfa.verify_document(doc, nonce, HOST, tw.SPEC, services(doc))
    assert (v.platform, v.gpus, v.repo, v.tag) == ("SEV-SNP", 0, tw.REPO, "v0.5.13")
    assert all(c.ok for c in v.checks) and v.checks[-1].name == tfa.NO_GPU_CHECK
    assert "gpus: 0" in v.checks[-1].detail
    assert v.measurement.startswith("67221ad236d779a2")
    assert v.tls_fingerprint.startswith("eeaaab3c") and len(v.hpke_key) == 64


def test_model_policy_still_requires_gpus_on_this_document():
    doc, nonce = load()
    with pytest.raises(tfa.AttestationFailed, match="no GPU evidence"):
        tfa.verify_document(doc, nonce, HOST, tfa.ModelSpec("websearch", tw.REPO, gpus=1, config_profile="websearch"), services(doc))


@pytest.mark.parametrize("kw", [dict(gpus=0), dict(gpus=-1), dict(gpus=True), dict(gpus=1, cpu_only=True),
                                dict(gpus=True, cpu_only=True), dict(gpus=0, cpu_only="yes")])
def test_spec_rules(kw):
    with pytest.raises(ValueError):
        tfa.ModelSpec("m", "o/r", **kw)


def test_cpu_only_spec_is_accepted():
    assert tfa.ModelSpec("w", "o/r", gpus=0, cpu_only=True).cpu_only


def rebind_tdx(doc, nonce, de):
    """Swap the device evidence and recompute REPORT_DATA inside the (DCAP-faked) TDX quote."""
    cm = base64.b64decode(doc["crypto_material"])
    doc["device_evidence"] = base64.b64encode(de).decode()
    rd = tfa.expected_report_data(nonce, cm, de)
    doc["challenge"]["report_data"] = rd.hex()
    import hashlib
    doc["cpu_evidence"]["endorsed"] = {"crypto_material_hash": hashlib.sha256(cm).hexdigest(),
                                       "device_evidence_hash": hashlib.sha256(de).hexdigest()}
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    raw[48 + 520:48 + 584] = rd
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()
    return doc


CPU_SPEC_FOR_GPU_DOC = tfa.ModelSpec("websearch", DEEPSEEK_REPO, gpus=0, cpu_only=True)


def test_gpu_evidence_present_is_refused_for_a_cpu_only_enclave():
    doc, nonce = load("v3_tdx_deepseek")
    with pytest.raises(tfa.AttestationFailed, match="must attest no GPU") as e:
        tfa.verify_document(doc, nonce, HOST, CPU_SPEC_FOR_GPU_DOC, services(doc))
    assert e.value.checks[-1].name == tfa.NO_GPU_CHECK


def test_release_with_gpus_is_refused_for_a_cpu_only_enclave():
    doc, nonce = load("v3_tdx_deepseek")
    rebind_tdx(doc, nonce, json.dumps({"format": tfa.DEVICE_FORMAT, "items": []}).encode())
    with pytest.raises(tfa.AttestationFailed, match="signed release expects 8 GPUs"):
        tfa.verify_document(doc, nonce, HOST, CPU_SPEC_FOR_GPU_DOC, services(doc))


def test_release_without_vm_shape_gpus_is_refused():
    doc, nonce = load()
    edit_statement(doc, "code", lambda p: p["vm_shape"].pop("gpus"))
    with pytest.raises(tfa.AttestationFailed, match="signed release expects None GPUs"):
        tfa.verify_document(doc, nonce, HOST, tw.SPEC, services(doc))


# --- WebsearchEnclave.verify(): fail closed, nothing sent to /mcp ------------------------------------------

class Wire:
    """Plays websearch.tinfoil.sh for the attestation fetch, and records every request and pinned client."""

    def __init__(self, doc, *, status=200, pinned=None):
        self.doc, self.status, self.requests, self.pinned_for = doc, status, [], []
        self.pinned = pinned

    def handle(self, request):
        self.requests.append(request)
        assert request.url.host == HOST
        if request.url.path == "/.well-known/tinfoil-attestation":
            return httpx.Response(self.status, json=self.doc)
        return httpx.Response(500)

    def factory(self, host, fp):
        assert host == HOST
        if fp is None:
            return httpx.Client(transport=httpx.MockTransport(self.handle))
        self.pinned_for.append(fp)
        if self.pinned is None:
            raise AssertionError("a pinned client was built")
        return self.pinned(host, fp)

    @property
    def mcp_requests(self):
        return [r for r in self.requests if r.url.path == tw.MCP_PATH]


def enclave(wire, nonce, svc, **kw):
    return tw.WebsearchEnclave(KEY, services=svc, http_factory=wire.factory, nonce_source=lambda n: nonce,
                               clock=lambda: NOW, **kw)


def tamper_report(doc):
    raw = bytearray(base64.b64decode(doc["cpu_evidence"]["report_base64"]))
    raw[0x2A0] ^= 1  # inside the signature
    doc["cpu_evidence"]["report_base64"] = base64.b64encode(bytes(raw)).decode()


def wrong_measurement(doc):
    edit_statement(doc, "code", lambda p: p.__setitem__("snp_measurement", "00" * 48))


def wrong_repo(doc):
    for c in doc["collateral"]:
        if c["id"] == "code":
            c["data"]["repo"] = "tinfoilsh/confidential-websearch-fork"


def wrong_tls_key_in_material(doc):
    cm = json.loads(base64.b64decode(doc["crypto_material"]))
    cm["items"][0]["data"] = "11" * 32
    doc["crypto_material"] = base64.b64encode(json.dumps(cm).encode()).decode()


@pytest.mark.parametrize("mutate,nonce_override,text", [
    (tamper_report, None, "signature"),
    (None, os.urandom(32), "nonce"),
    (wrong_measurement, None, "measurement"),
    (wrong_repo, None, "confidential-websearch-fork"),
    (wrong_tls_key_in_material, None, "REPORT_DATA"),
    (lambda d: d["challenge"].__setitem__("report_data", "00" * 64), None, "REPORT_DATA"),
])
def test_verify_fails_closed_and_nothing_reaches_mcp(mutate, nonce_override, text):
    doc, nonce = load()
    if mutate:
        mutate(doc)
    wire = Wire(doc)
    e = enclave(wire, nonce_override or nonce, services(doc))
    with pytest.raises(EnclaveUnverified, match=text):
        e.verify()
    with pytest.raises(EnclaveUnverified):
        e.search("anything")
    with pytest.raises(EnclaveUnverified):
        e.fetch("https://example.org/")
    assert wire.mcp_requests == [] and wire.pinned_for == []


def test_a_withdrawn_release_fails_closed_without_asking():
    doc, nonce = load()  # the list's newest is v0.5.14 and the enclave's release is not in it: withdrawn
    wire = Wire(doc)
    with pytest.raises(EnclaveUnverified, match="The provider has withdrawn release"):
        enclave(wire, nonce, services(doc, latest={tw.REPO: "v0.5.14"})).verify()
    assert wire.mcp_requests == [] and wire.pinned_for == []


def test_a_withdrawn_release_is_asked_through_the_backends_policy():
    """The websearch enclave asks the same withdrawn-release question as the model enclaves, through the policy
    WebAccess hands it; a no refuses, a yes goes on (and raises no floor)."""
    from shh_code.backends.tinfoil import WithdrawnPolicy
    from shh_code.web.webtools import Routing, WebAccess

    policy = WithdrawnPolicy()
    web = WebAccess(Routing(), withdrawn=policy)
    assert web.backends._enclave_options == {"withdrawn": policy.decide, "stale": policy.decide_stale}
    asked = []
    policy.asker = lambda text: asked.append(text) or False
    doc, nonce = load()
    wire = Wire(doc)
    with pytest.raises(EnclaveUnverified, match="The provider has withdrawn release v0.5.13"):
        enclave(wire, nonce, services(doc, latest={tw.REPO: "v0.5.14"}), withdrawn=policy.decide).verify()
    assert len(asked) == 1 and "websearch" in asked[0] and wire.pinned_for == []
    policy.answers.clear()
    policy.asker = lambda text: asked.append(text) or True
    doc, nonce = load()
    wire = Wire(doc, pinned=lambda host, fp: httpx.Client())
    summary = enclave(wire, nonce, services(doc, latest={tw.REPO: "v0.5.14"}), withdrawn=policy.decide).verify()
    assert len(asked) == 2 and "withdrawn by the provider" in summary.release_grace
    assert releasefloor.floor(tw.REPO) is None and wire.mcp_requests == []


def test_gpu_evidence_present_fails_closed_through_the_enclave(monkeypatch):
    doc, nonce = load("v3_tdx_deepseek")
    monkeypatch.setattr(tw, "SPEC", CPU_SPEC_FOR_GPU_DOC)
    wire = Wire(doc)
    with pytest.raises(EnclaveUnverified, match="must attest no GPU"):
        enclave(wire, nonce, services(doc)).search("q")
    assert wire.mcp_requests == [] and wire.pinned_for == []


@pytest.mark.parametrize("status,body", [(503, None), (200, "not json"), (200, ["a list"])])
def test_bad_attestation_answers_fail_closed(status, body):
    def handle(request):
        if body == "not json":
            return httpx.Response(status, text="<html>")
        return httpx.Response(status, json=body)
    e = tw.WebsearchEnclave(KEY, http_factory=lambda h, fp: httpx.Client(transport=httpx.MockTransport(handle)),
                            services=lambda http: pytest.fail("verifier reached"))
    with pytest.raises(EnclaveUnverified):
        e.verify()


def test_unexpected_exception_fails_closed():
    def boom(host, fp):
        raise RuntimeError("factory broke")
    with pytest.raises(EnclaveUnverified, match="RuntimeError"):
        tw.WebsearchEnclave(KEY, http_factory=boom).verify()


def test_verify_success_is_cached_and_pin_mismatch_sends_nothing():
    """Real verification succeeds; the TLS key the 'enclave' then presents is not the attested one."""
    doc, nonce = load()
    net_log = []

    class FakeSsl:
        def __init__(self, der):
            self.der = der

        def getpeercert(self, binary=False):
            return self.der

    class Stream:
        def __init__(self, der):
            self.der = der

        def start_tls(self, ctx, server_hostname=None, timeout=None):
            return Stream(self.der)

        def get_extra_info(self, info):
            return FakeSsl(self.der) if info == "ssl_object" else None

        def write(self, buf, timeout=None):
            net_log.append(buf)

        def read(self, n, timeout=None):
            return b""

        def close(self):
            pass

    class Net:
        def connect_tcp(self, *a, **k):
            return Stream(make_cert())

    wire = Wire(doc, pinned=lambda host, fp: tlspin.pinned_client(host, fp, timeout=httpx.Timeout(5),
                                                                  network_backend=Net())[0])
    e = enclave(wire, nonce, services(doc))
    s1 = e.verify()
    assert e.verify() is s1
    assert (s1.host, s1.repo, s1.tag, s1.platform, s1.gpus, s1.ehbp) == (HOST, tw.REPO, "v0.5.13", "SEV-SNP", 0, True)
    assert s1.measurement.startswith("67221ad2") and s1.tls_fingerprint.startswith("eeaaab3c")
    assert len([r for r in wire.requests if "attestation" in r.url.path]) == 1
    assert len(wire.requests[0].url.params["nonce"]) == 64
    with pytest.raises(EnclaveUnverified, match="TLS pin"):
        e.search("q")
    assert net_log == []  # nothing written: not even the TLS-wrapped request
    # the session was dropped: the next call attests again
    with pytest.raises(EnclaveUnverified):
        e.search("q")
    assert len([r for r in wire.requests if "attestation" in r.url.path]) == 2


# --- MCP calls through the sealed, pinned channel --------------------------------------------------------

CERT = make_cert()


class FakeSsl:
    def __init__(self, der):
        self.der = der

    def getpeercert(self, binary=False):
        return self.der


class FakeStream:
    def __init__(self, der, pinned=True):
        self.der = der
        if pinned:
            self.pinned_fingerprint = tlspin.spki_sha256(der)

    def get_extra_info(self, info):
        return FakeSsl(self.der) if info == "ssl_object" else None


class Enclave:
    """The websearch enclave behind EHBP: opens each sealed MCP request and seals a scripted reply."""

    def __init__(self, server, tools=None, *, sse=True, nonce_header=True, tamper=None, cert=CERT, pinned=True,
                 notify_nonce=True):
        self.server, self.tools = server, tools or {}
        self.sse, self.nonce_header, self.tamper, self.cert, self.pinned = sse, nonce_header, tamper, cert, pinned
        self.notify_nonce = notify_nonce
        self.requests, self.calls = [], []

    def reply(self, status, enc, secret, body: bytes, ctype, *, sealed=True):
        headers = [("content-type", ctype)] if ctype else []
        if sealed:
            nonce = os.urandom(32)
            data = self.server.seal_response(enc, secret, [body] if body else [], nonce)
            if self.tamper:
                data = self.tamper(data)
            if self.nonce_header:
                headers.append((ehbp.RESPONSE_NONCE_HEADER, nonce.hex()))
        else:
            data = body
        net = FakeStream(self.cert, self.pinned)
        return httpx.Response(status, headers=headers, stream=httpx.ByteStream(data), extensions={"network_stream": net})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == HOST and request.url.path == tw.MCP_PATH and request.url.scheme == "https"
        body = request.read()
        assert b"jsonrpc" not in body  # sealed on the wire
        pt, enc, secret = self.server.open_request(request.headers[ehbp.ENCAPSULATED_KEY_HEADER], body)
        msg = json.loads(pt)
        self.requests.append((dict(request.headers), msg))
        m = msg["method"]
        if m == "notifications/initialized":
            if self.notify_nonce:
                return self.reply(202, enc, secret, b"", None)
            return httpx.Response(202, stream=httpx.ByteStream(b""),
                                  extensions={"network_stream": FakeStream(self.cert, self.pinned)})
        if m == "initialize":
            out = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                   "serverInfo": {"name": "websearch-mcp", "version": "v0.5.13"}}
        elif m == "tools/call":
            self.calls.append(msg["params"])
            out = self.tools[msg["params"]["name"]]
        else:
            raise AssertionError(m)
        rpc = json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": out})
        if self.sse:
            return self.reply(200, enc, secret, f"event: message\ndata: {rpc}\n\n".encode(), "text/event-stream")
        return self.reply(200, enc, secret, rpc.encode(), "application/json")


def search_result(results, **kw):
    sc = {"pii_filter_requests": 1, "results": results, "pii_checked": True, "pii_masked": False,
          "redacted_query": "q", "pii_redactions": [], **kw}
    return {"content": [{"type": "text", "text": json.dumps(sc)}], "structuredContent": sc}


HITS = [{"title": "Rust", "url": "https://rust-lang.org/", "content": "A language"},
        {"title": "Bad", "url": "javascript:alert(1)", "content": "x"}]


def setup(monkeypatch, enclave_fake, *, attest_count=None):
    server = enclave_fake.server
    counter = attest_count if attest_count is not None else []

    def fake_verify(doc, nonce, host, spec, svc):
        assert spec is tw.SPEC and spec.cpu_only and host == HOST
        counter.append(nonce)
        return tfa.Verified(HOST, tw.REPO, "v0.5.13", "SEV-SNP", "detail", 0, tlspin.spki_sha256(CERT),
                            server.public_key.hex(), [Check("x", True, "ok")], measurement="ab" * 48)
    monkeypatch.setattr(tfa, "verify_document", fake_verify)
    attest = []

    def factory(host, fp):
        assert host == HOST
        if fp is None:
            def handle(request):
                assert request.url.path == "/.well-known/tinfoil-attestation"
                attest.append(request)
                return httpx.Response(200, json={"format": "v3"})
            return httpx.Client(transport=httpx.MockTransport(handle))
        assert fp == tlspin.spki_sha256(CERT)
        return httpx.Client(transport=httpx.MockTransport(enclave_fake))
    return tw.WebsearchEnclave(KEY, http_factory=factory, services=lambda http: None), counter


@pytest.mark.parametrize("sse", [True, False])
def test_search_end_to_end(monkeypatch, sse):
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(HITS)}, sse=sse)
    e, attests = setup(monkeypatch, fake)
    hits = e.search("rust language", 5, category="news")
    assert [(h.title, h.url, h.snippet) for h in hits] == [("Rust", "https://rust-lang.org/", "A language")]
    assert e.last_search == {"pii_checked": True, "pii_masked": False, "redacted_query": "q", "pii_redactions": []}
    assert [m["method"] for _, m in fake.requests] == ["initialize", "notifications/initialized", "tools/call"]
    assert fake.calls == [{"name": "search", "arguments": {"query": "rust language", "max_results": 5,
                                                          "category": "news"}}]
    for headers, _ in fake.requests:
        assert headers["authorization"] == f"Bearer {KEY}"
        assert headers["x-tinfoil-tool-pii-check"] == "true"
        assert headers["x-tinfoil-tool-injection-check"] == "true"
    e.search("again")
    assert len(attests) == 1  # verify() cached after success


def test_pii_masking_is_reported(monkeypatch):
    red = [{"type": "email", "start": 4, "end": 15}]
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result([], pii_masked=True, redacted_query="mail ",
                                                                    pii_redactions=red)})
    e, _ = setup(monkeypatch, fake)
    assert e.search("mail a@b.example") == []
    assert e.last_search["pii_masked"] and e.last_search["pii_redactions"] == red


def test_search_error_mentions_the_pii_filter(monkeypatch):
    err = {"isError": True, "content": [{"type": "text", "text": "search provider unavailable; retry after a short delay"}],
           "structuredContent": {"pii_filter_requests": None}}
    e, _ = setup(monkeypatch, Enclave(ehbp.ServerForTests(), {"search": err}))
    with pytest.raises(WebError, match="PII check") as exc:
        e.search("q")
    assert "search provider unavailable" in str(exc.value)


def test_unconfirmed_pii_check_discards_results(monkeypatch):
    e, _ = setup(monkeypatch, Enclave(ehbp.ServerForTests(), {"search": search_result(HITS, pii_checked=False)}))
    with pytest.raises(WebError, match="PII check"):
        e.search("q")


def test_search_argument_checks_happen_before_any_network(monkeypatch):
    fake = Enclave(ehbp.ServerForTests(), {})
    e, attests = setup(monkeypatch, fake)
    for call in (lambda: e.search(""), lambda: e.search("q", 0), lambda: e.search("q", 31),
                 lambda: e.search("q", True), lambda: e.search("q", evil=1), lambda: e.search("x" * 1001)):
        with pytest.raises(WebError):
            call()
    assert attests == [] and fake.requests == []


FETCH_OK = {"content": [], "structuredContent": {
    "pages": [{"url": "https://example.org/a", "content": "# Title\nbody"}],
    "results": [{"url": "https://example.org/a", "status": "completed", "content": "# Title\nbody"}]}}


def test_fetch_end_to_end(monkeypatch):
    fake = Enclave(ehbp.ServerForTests(), {"fetch": FETCH_OK})
    e, _ = setup(monkeypatch, fake)
    page = e.fetch("https://example.org/a")
    assert (page.url, page.final_url, page.content_type, page.text, page.truncated) == (
        "https://example.org/a", "https://example.org/a", "text/markdown", "# Title\nbody", False)
    assert fake.calls == [{"name": "fetch", "arguments": {"urls": ["https://example.org/a"]}}]


def test_fetch_blocked_by_injection_filter(monkeypatch):
    blocked = {"content": [], "structuredContent": {"results": [
        {"url": "https://example.org/a", "status": "failed", "error": "content blocked by safety filters"}]}}
    e, _ = setup(monkeypatch, Enclave(ehbp.ServerForTests(), {"fetch": blocked}))
    with pytest.raises(WebError, match="prompt-injection filter"):
        e.fetch("https://example.org/a")


def test_fetch_failure(monkeypatch):
    failed = {"content": [], "structuredContent": {"results": [
        {"url": "https://example.org/a", "status": "failed", "error": "upstream content fetch failed"}]}}
    e, _ = setup(monkeypatch, Enclave(ehbp.ServerForTests(), {"fetch": failed}))
    with pytest.raises(WebError, match="upstream content fetch failed"):
        e.fetch("https://example.org/a")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://x.example/", "https://u:p@x.example/", "nonsense"])
def test_fetch_refuses_odd_urls_before_any_network(monkeypatch, url):
    fake = Enclave(ehbp.ServerForTests(), {})
    e, attests = setup(monkeypatch, fake)
    with pytest.raises(WebBlocked):
        e.fetch(url)
    assert attests == [] and fake.requests == []


@pytest.mark.parametrize("kw,text", [
    (dict(nonce_header=False), "not EHBP-authenticated"),
    (dict(tamper=lambda d: d[:-1] + bytes([d[-1] ^ 1])), "EHBP"),
    (dict(pinned=False), "not pinned"),
    (dict(cert=make_cert()), "other than the attested"),
])
def test_unverified_replies_are_discarded_and_the_session_dropped(monkeypatch, kw, text):
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(HITS)}, **kw)
    e, attests = setup(monkeypatch, fake)
    with pytest.raises(tw.ResponseUnverified, match=text):
        e.search("q")
    assert e._summary is None
    with pytest.raises(tw.ResponseUnverified):
        e.search("q")
    assert len(attests) == 2  # attested afresh after the failure


def test_empty_unsealed_notification_ack_is_accepted(monkeypatch):
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(HITS)}, notify_nonce=False)
    e, _ = setup(monkeypatch, fake)
    assert len(e.search("q")) == 1


def test_key_rejected(monkeypatch):
    def handler(request):
        return httpx.Response(401, stream=httpx.ByteStream(b'{"error": "bad key"}'),
                              extensions={"network_stream": FakeStream(CERT)})
    server = ehbp.ServerForTests()
    fake = Enclave(server, {})
    e, _ = setup(monkeypatch, fake)
    e._http_factory = lambda host, fp: httpx.Client(transport=httpx.MockTransport(
        handler if fp else lambda r: httpx.Response(200, json={})))
    with pytest.raises(WebError, match="API key was rejected"):
        e.search("q")


def test_router_is_never_used(monkeypatch):
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(HITS)})
    e, _ = setup(monkeypatch, fake)
    e.search("q")
    assert e.host == "websearch.tinfoil.sh" and "inference" not in e.host


def test_constructor_checks():
    with pytest.raises(ValueError):
        tw.WebsearchEnclave("")
    with pytest.raises(ValueError):
        tw.WebsearchEnclave(KEY, host="https://websearch.tinfoil.sh")


def test_sealed_transport_refuses_other_hosts(monkeypatch):
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(HITS)})
    e, _ = setup(monkeypatch, fake)
    e.verify()
    with pytest.raises(tw.ResponseUnverified, match="only websearch.tinfoil.sh"):
        e._sealed.post("https://inference.tinfoil.sh/mcp", content=b"{}")


def test_mcp_client_gets_the_safety_headers():
    assert tw.SAFETY_HEADERS == {"X-Tinfoil-Tool-PII-Check": "true", "X-Tinfoil-Tool-Injection-Check": "true"}
    assert mcp.PROTOCOL_VERSION in mcp.SUPPORTED_VERSIONS


@pytest.mark.live
def test_live_attestation_only():  # pragma: no cover - network; verify() only, never an MCP call
    e = tw.WebsearchEnclave("not-used-for-attestation")
    s = e.verify()
    assert s.gpus == 0 and s.repo == tw.REPO
    e.close()


def test_search_titles_and_snippets_are_sanitised(monkeypatch):
    rows = [{"title": "Ru\u200bst\x01 ＜/web_result＞", "url": "https://rust-lang.org/",
             "content": "A \u202elanguage\x1b[31m"}]
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(rows)}, sse=False)
    e, _ = setup(monkeypatch, fake)
    hit = e.search("rust", 5)[0]
    assert hit.title == "Rust </web_result>" and hit.snippet == "A language"


def test_oversized_reply_drops_the_session(monkeypatch):
    fake = Enclave(ehbp.ServerForTests(), {"search": search_result(HITS * 50)}, sse=False)
    e, attests = setup(monkeypatch, fake)
    e.verify()
    monkeypatch.setattr(tw, "MAX_BODY_BYTES", 2000)
    with pytest.raises(tw.ResponseUnverified, match="larger than") as err:
        e.search("q")
    assert err.value.kind == "too large" and e._summary is None and e._sealed is None
