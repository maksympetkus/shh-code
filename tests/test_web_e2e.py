"""End to end, offline: WebSearch and WebFetch calls driven through the real WebBackends, the real tinfoil_ws, mcp
and localfetch modules, with only the wire faked (an EHBP-sealing websearch enclave, a resolver and an HTTP
transport). Attestation itself is replaced by a stub here; test_web_tinfoil_ws.py and test_tinfoil_attestation.py
check it against real documents."""
import json

import httpx
import pytest

from shh_code import ehbp, tlspin
from shh_code.attestation import tinfoil as tfa
from shh_code.backends.base import Check
from shh_code.recorder import build_audit, format_audit
from shh_code.web import tinfoil_ws as tw
from shh_code.web.webtools import SEES_LOCAL_FETCH, WEB_RESULT_OPEN, Routing, WebAccess, WebBackends
from test_web_tinfoil_ws import CERT, HOST, KEY, Enclave, search_result
from web_fakes import make, tc, tool_results

PUBLIC_IP = "93.184.215.14"
PAGE = b"<html><head><title>Example</title></head><body><p>LOCAL-PAGE-BODY example domain</p></body></html>"
HITS = [{"title": "Tinfoil", "url": "https://tinfoil.sh/", "content": "RAW-SNIPPET confidential AI"}]


class Site:
    """The local fetcher's network: a resolver and a transport factory that record every use."""

    def __init__(self, addresses=None):
        self.addresses = addresses or {"example.com": [PUBLIC_IP]}
        self.resolved, self.connected = [], []

    def resolver(self, host, port):
        self.resolved.append(host)
        return self.addresses.get(host, [])

    def transport(self, host, address, proxy):
        self.connected.append((host, address))

        def handle(request):
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=PAGE)
        return httpx.MockTransport(handle)


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.setenv("TINFOIL_API_KEY", KEY)
    server = ehbp.ServerForTests()
    enclave = Enclave(server, {
        "search": search_result(HITS, pii_masked=True, redacted_query="tinfoil [EMAIL]",
                                pii_redactions=[{"type": "email", "start": 8, "end": 20}]),
        "fetch": {"structuredContent": {"results": [{"url": "https://example.com/", "status": "completed",
                                                     "content": "ENCLAVE-PAGE-TEXT example domain"}]},
                  "content": []}})
    attests = []

    def fake_verify(doc, nonce, host, spec, svc):
        assert spec is tw.SPEC and host == HOST
        attests.append(nonce)
        return tfa.Verified(HOST, tw.REPO, "v0.5.13", "SEV-SNP", "Genoa", 0, tlspin.spki_sha256(CERT),
                            server.public_key.hex(), [Check("x", True, "ok")], measurement="ab" * 48)
    monkeypatch.setattr(tfa, "verify_document", fake_verify)

    def http_factory(host, fp):
        assert host == HOST
        if fp is None:
            return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"format": "v3"})))
        assert fp == tlspin.spki_sha256(CERT)
        return httpx.Client(transport=httpx.MockTransport(enclave))
    enclave.attests = attests
    enclave.options = {"http_factory": http_factory, "services": lambda http: None,
                       "nonce_source": lambda n: b"\x07" * n}
    return enclave


def agent_for(tmp_path, wire, script, *, routing=None, site=None, answers=None):
    site = site or Site()
    backends = WebBackends(enclave_options=wire.options,
                           fetch_options={"resolver": site.resolver, "transport_factory": site.transport})
    web = WebAccess(routing or Routing(), backends)
    agent, model, _, prompts, out = make(tmp_path, script, web=web, answers=answers,
                                         reader=lambda m: "Tinfoil runs AI in enclaves.\nSources:\nhttps://tinfoil.sh/")
    return agent, model, site, prompts, out


def search(cid, query):
    return tc("WebSearch", cid, query=query, question="what is it?")


def fetch(cid, url):
    return tc("WebFetch", cid, url=url, question="what does it say?")


def calls(wire):
    return [m["params"] for _, m in wire.requests if m["method"] == "tools/call"]


def test_tinfoil_search_is_asked_sealed_quarantined_and_audited(tmp_path, wire):
    agent, model, _, prompts, out = agent_for(tmp_path, wire, {
        "go": [("", [search("c1", "tinfoil a@b.example")]), ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 1 and "query: tinfoil a@b.example" in prompts[0]
    assert calls(wire) == [{"name": "search", "arguments": {"query": "tinfoil a@b.example", "max_results": 8}}]
    assert len(wire.attests) == 1
    # the raw snippet went to the reader only, inside the untrusted framing; the agent got the wrapped summary
    reader_input = model.reader_requests[0][0][1]["content"]
    assert "<untrusted_web_content>" in reader_input and "RAW-SNIPPET" in reader_input
    result = tool_results(agent)[0]
    assert result.startswith(WEB_RESULT_OPEN) and "Tinfoil runs AI in enclaves." in result
    assert "RAW-SNIPPET" not in json.dumps(agent.history)
    text = out.getvalue()
    assert "sources: https://tinfoil.sh/" in text and "✓ attested websearch enclave websearch.tinfoil.sh" in text
    assert "Exa got: tinfoil [EMAIL]" in text
    rec = build_audit(agent, None, "done")
    entry = rec["web"][0]
    assert entry["approved"] is True and entry["status"] == "ok" and entry["sources"] == ["https://tinfoil.sh/"]
    assert entry["pii"] == {"checked": True, "masked": True, "redactions": 1, "kinds": ["email"],
                            "redacted_query": "tinfoil [EMAIL]"}
    assert rec["web_enclave"]["repo"] == tw.REPO and rec["web_enclave"]["platform"] == "SEV-SNP"
    line = format_audit(rec)
    assert "PII masked" in line and f"{tw.REPO}@v0.5.13" in line and "EHBP on" in line
    assert KEY not in json.dumps(rec) and KEY not in text


def test_denied_search_sends_nothing(tmp_path, wire):
    agent, *_ = agent_for(tmp_path, wire, {"go": [("", [search("c1", "secret project")])]}, answers=["n"])
    assert agent.run_turn("go").status == "denied"
    assert wire.requests == [] and wire.attests == []
    assert "The user denied WebSearch" in tool_results(agent)[0]


def test_tinfoil_fetch_through_the_enclave(tmp_path, wire):
    agent, model, site, prompts, _ = agent_for(tmp_path, wire, {
        "go": [("", [fetch("c1", "https://example.com/")]), ("done", [])]})
    assert agent.run_turn("go").status == "done"
    assert calls(wire) == [{"name": "fetch", "arguments": {"urls": ["https://example.com/"]}}]
    assert site.resolved == [] and site.connected == []  # nothing left this machine for the page itself
    assert "ENCLAVE-PAGE-TEXT" in model.reader_requests[0][0][1]["content"]
    assert tool_results(agent)[0].startswith(WEB_RESULT_OPEN)


def test_local_fetch_goes_through_the_real_fetcher(tmp_path, wire):
    agent, model, site, prompts, out = agent_for(tmp_path, wire, {
        "go": [("", [fetch("c1", "https://example.com/")]), ("done", [])]}, routing=Routing(fetch="local"))
    assert agent.run_turn("go").status == "done"
    assert "WebFetch from this machine (local fetcher)" in prompts[0] and SEES_LOCAL_FETCH in prompts[0]
    assert site.connected == [("example.com", PUBLIC_IP)] and wire.requests == []
    reader_input = model.reader_requests[0][0][1]["content"]
    assert "LOCAL-PAGE-BODY example domain" in reader_input and "<p>" not in reader_input
    assert "LOCAL-PAGE-BODY" not in json.dumps(agent.history)
    assert "sources: https://example.com/" in out.getvalue()


@pytest.mark.parametrize("url,addresses", [
    ("http://169.254.169.254/latest/meta-data/", {}),
    ("https://metadata.internal/", {"metadata.internal": ["169.254.169.254"]}),
    ("https://intranet.example/", {"intranet.example": ["10.1.2.3"]})])
def test_local_fetch_refuses_internal_addresses_before_connecting(tmp_path, wire, url, addresses):
    site = Site(addresses)
    agent, model, site, prompts, _ = agent_for(tmp_path, wire, {"go": [("", [fetch("c1", url)]), ("done", [])]},
                                               routing=Routing(fetch="local"), site=site)
    assert agent.run_turn("go").status == "done"
    assert site.connected == [] and model.reader_requests == []
    assert "refused before anything was sent" in tool_results(agent)[0]
    assert agent.web_log[0]["status"] == "error"


def test_enclave_refusal_falls_back_to_the_real_local_fetcher_only_when_asked(tmp_path, wire):
    wire.tools["fetch"] = {"structuredContent": {"results": [{"url": "https://example.com/", "status": "failed",
                                                              "error": "upstream timeout"}]}, "content": []}
    agent, model, site, prompts, _ = agent_for(tmp_path, wire, {
        "go": [("", [fetch("c1", "https://example.com/")]), ("done", [])]}, answers=["y", "y"])
    assert agent.run_turn("go").status == "done"
    assert len(prompts) == 2 and "upstream timeout" in prompts[1]
    assert site.connected == [("example.com", PUBLIC_IP)]
    assert agent.web_log[0]["fallback"]["approved"] is True


def test_incognito_reaches_the_enclave(tmp_path, wire, monkeypatch):
    backends = WebBackends(incognito=True, enclave_options=wire.options)
    assert backends._enclave_obj().incognito is True
    seen = {}
    monkeypatch.setattr(tw.provenance, "ephemeral_trust_dir", lambda: seen.setdefault("dir", "/tmp/x"))
    enclave = tw.WebsearchEnclave(KEY, incognito=True)
    svc = enclave._make_services(None)
    assert seen == {"dir": "/tmp/x"} and svc.dsse.keywords == {"tuf_dir": "/tmp/x"}
    assert tw.WebsearchEnclave(KEY)._make_services(None).dsse is tfa.Services.dsse
