"""The GitHub release-lookup cache (attestation/ghcache.py) and the rate-limit handling in provenance._github_get.

On 2026-11-19 attestation ran into GitHub's limit of 60 unauthenticated requests an hour after a few attestations,
and Tinfoil's proxy answers HTTP 400 for a model repository's release list, so every deepseek and gemma
attestation then failed. Replies are now reused for ghcache.TTL_SECONDS, revalidated with their ETag after that,
and an exhausted limit is named plainly with the time it resets.
"""
from __future__ import annotations

import json
import os
import stat
import time

import httpx
import pytest

from shh_code.attestation import ghcache, netretry, provenance, releasefloor, tinfoil as tfa
from test_release_lines import REAL_SPEC, REPO, deepseek, entry, latest_check, line_svc

T0 = 1_800_000_000.0
LATEST = "/repos/o/r/releases/latest"


@pytest.fixture(autouse=True)
def _clock(monkeypatch):
    now = [T0]
    monkeypatch.setattr(ghcache, "clock", lambda: now[0])
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return now


def release(tag="v1.0.0", **extra):
    return {"tag_name": tag, "draft": False, "prerelease": False, "body": "Digest: `" + "ab" * 32 + "`",
            "html_url": "https://github.com/o/r", "author": {"login": "x"}, **extra}


class GitHub:
    """A fake api.github.com (and proxy) that records every request."""

    def __init__(self, body=None, etag='"e1"'):
        self.body, self.etag = body if body is not None else release(), etag
        self.requests: list[httpx.Request] = []
        self.answer = None  # a fixed response for api.github.com instead of the release
        self.proxy = httpx.Response(400, text="Invalid request URL")

    def handler(self, request):
        self.requests.append(request)
        if request.url.host == "github-proxy.tinfoil.sh":
            return self.proxy
        if self.answer is not None:
            return self.answer
        if self.etag and request.headers.get("if-none-match") == self.etag:
            return httpx.Response(304, headers={"etag": self.etag})
        return httpx.Response(200, json=self.body, headers={"etag": self.etag} if self.etag else {})

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def github(self):
        return [r for r in self.requests if r.url.host == "api.github.com"]


def limited(reset):
    return httpx.Response(403, json={"message": "API rate limit exceeded"},
                          headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(reset))})


# --- hit, miss, ETag, TTL ----------------------------------------------------------------------------

def test_off_by_default_every_lookup_asks():
    gh = GitHub()
    http = gh.client()
    provenance.latest_release("o/r", http)
    provenance.latest_release("o/r", http)
    assert len(gh.github()) == 2


def test_a_second_lookup_within_the_ttl_is_answered_from_the_cache(_clock):
    ghcache.enable(disk=False)
    gh = GitHub()
    http = gh.client()
    first = provenance.latest_release("o/r", http)
    _clock[0] += ghcache.TTL_SECONDS - 1
    second = provenance.latest_release("o/r", http)
    assert len(gh.github()) == 1
    assert (second.tag, second.digest, second.source) == (first.tag, first.digest, "api.github.com")
    provenance.latest_release("o/other", http)  # another path is a miss
    assert len(gh.github()) == 2


def test_after_the_ttl_the_entry_is_revalidated_and_a_304_reuses_it(_clock):
    ghcache.enable(disk=False)
    gh = GitHub()
    http = gh.client()
    provenance.latest_release("o/r", http)
    _clock[0] += ghcache.TTL_SECONDS
    r = provenance.latest_release("o/r", http)
    asked = gh.github()
    assert len(asked) == 2 and asked[1].headers["if-none-match"] == '"e1"' and r.tag == "v1.0.0"
    # the 304 counts as a fresh read: the next lookup inside the new TTL asks nothing
    _clock[0] += ghcache.TTL_SECONDS - 1
    provenance.latest_release("o/r", http)
    assert len(gh.github()) == 2


def test_after_the_ttl_a_changed_release_is_seen(_clock):
    ghcache.enable(disk=False)
    gh = GitHub()
    http = gh.client()
    assert provenance.latest_release("o/r", http).tag == "v1.0.0"
    gh.body, gh.etag = release("v1.0.1"), '"e2"'
    _clock[0] += ghcache.TTL_SECONDS - 1
    assert provenance.latest_release("o/r", http).tag == "v1.0.0"  # within the TTL: the withdrawal-detection delay
    _clock[0] += 1
    assert provenance.latest_release("o/r", http).tag == "v1.0.1"


def test_an_entry_from_the_future_is_not_reused(_clock):
    ghcache.enable(disk=False)
    gh = GitHub()
    http = gh.client()
    provenance.latest_release("o/r", http)
    _clock[0] -= 3600  # the clock went back an hour
    provenance.latest_release("o/r", http)
    assert len(gh.github()) == 2


def test_proxy_replies_are_never_cached():
    ghcache.enable(disk=False)
    gh = GitHub()
    gh.answer = httpx.Response(503)
    gh.proxy = httpx.Response(200, json=release("v0.9.0"))
    http = gh.client()
    assert provenance.latest_release("o/r", http).via_proxy
    gh.answer = None
    r = provenance.latest_release("o/r", http)
    assert (r.tag, r.via_proxy) == ("v1.0.0", False)


def test_the_cache_keeps_only_the_fields_provenance_reads():
    ghcache.enable(disk=False)
    gh = GitHub(body=[release("platform-v0.1.2", assets=[{"name": "a.json", "digest": "sha256:" + "cd" * 32,
                                                           "browser_download_url": "https://x", "size": 9}])])
    http = gh.client()
    first = provenance.latest_series_release("o/r", "platform-v", "a.json", http)
    entry_, fresh = ghcache.get("/repos/o/r/releases?per_page=100&page=1")
    assert fresh and json.loads(entry_.body) == [{
        "tag_name": "platform-v0.1.2", "draft": False, "prerelease": False, "body": "Digest: `" + "ab" * 32 + "`",
        "assets": [{"name": "a.json", "digest": "sha256:" + "cd" * 32}]}]
    again = provenance.latest_series_release("o/r", "platform-v", "a.json", http)
    assert (again.tag, again.digest) == (first.tag, first.digest) == ("platform-v0.1.2", "cd" * 32)
    assert len(gh.github()) == 1


# --- on disk, and incognito ----------------------------------------------------------------------------

def test_the_disk_copy_is_0600_and_serves_the_next_run(tmp_path):
    path = tmp_path / "state" / ghcache.FILE_NAME
    ghcache.enable(path=path)
    gh = GitHub()
    provenance.latest_release("o/r", gh.client())
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700
    ghcache.reset()  # a new process
    ghcache.enable(path=path)
    provenance.latest_release("o/r", gh.client())
    assert len(gh.github()) == 1


def test_incognito_neither_writes_nor_reads_the_disk_copy(tmp_path):
    path = tmp_path / ghcache.FILE_NAME
    ghcache.enable(disk=False, path=path)
    gh = GitHub()
    provenance.latest_release("o/r", gh.client())
    assert not path.exists()
    # an earlier ordinary run left a fresh copy; an incognito run does not read it
    ghcache.reset()
    ghcache.enable(path=path)
    provenance.latest_release("o/r", gh.client())
    assert path.exists()
    ghcache.reset()
    ghcache.enable(disk=False)
    provenance.latest_release("o/r", gh.client())
    assert len(gh.github()) == 3


def test_once_incognito_switched_the_disk_off_it_stays_off(tmp_path):
    path = tmp_path / ghcache.FILE_NAME
    ghcache.enable(disk=False)
    ghcache.enable(path=path)  # e.g. the websearch enclave set up after an incognito model backend
    provenance.latest_release("o/r", GitHub().client())
    assert not path.exists()


@pytest.mark.parametrize("content", [b"not json", b'{"version": 2}', b'{"version": 1, "entries": []}'])
def test_a_damaged_file_is_ignored_and_replaced(tmp_path, content):
    path = tmp_path / ghcache.FILE_NAME
    path.write_bytes(content)
    ghcache.enable(path=path)
    gh = GitHub()
    assert provenance.latest_release("o/r", gh.client()).tag == "v1.0.0"
    assert len(gh.github()) == 1 and json.loads(path.read_bytes())["version"] == 1


def test_a_symlinked_file_is_not_read(tmp_path):
    real = tmp_path / "elsewhere.json"
    path = tmp_path / ghcache.FILE_NAME
    ghcache.enable(path=real)
    provenance.latest_release("o/r", GitHub().client())
    ghcache.reset()
    path.symlink_to(real)
    ghcache.enable(path=path)
    gh = GitHub()
    provenance.latest_release("o/r", gh.client())
    assert len(gh.github()) == 1


# --- the rate limit ----------------------------------------------------------------------------------

def test_an_exhausted_rate_limit_is_named_with_its_reset_time():
    reset = time.time() + 1800
    gh = GitHub()
    gh.answer = limited(reset)
    with pytest.raises(provenance.ProvenanceError) as e:
        provenance.line_releases("o/r", "v1.0.0", gh.client())
    at = time.strftime("%H:%M", time.localtime(reset))
    msg = str(e.value)
    assert msg.startswith(f"GitHub's rate limit for unauthenticated requests ran out; try again after {at} ("), msg
    assert "github-proxy.tinfoil.sh: HTTP 400" in msg
    # GitHub is not asked again before the reset; the proxy still is
    before = len(gh.github())
    with pytest.raises(provenance.ProvenanceError, match="rate limit for unauthenticated requests ran out"):
        provenance.latest_release("o/r", gh.client())
    assert len(gh.github()) == before


def test_a_rate_limit_falls_back_to_the_proxy_where_it_can_answer():
    gh = GitHub()
    gh.answer = limited(time.time() + 600)
    gh.proxy = httpx.Response(200, json=release("v1.0.0"))
    assert provenance.latest_release("o/r", gh.client()).via_proxy


def test_a_list_cut_short_by_the_limit_is_read_again_from_one_source():
    full = [release(f"v0.0.{i}") for i in range(100)]
    calls = {"n": 0}

    def handler(request):
        if request.url.host == "github-proxy.tinfoil.sh":
            page = request.url.params["page"]
            return httpx.Response(200, json=full if page == "1" else [release("v0.1.0")])
        calls["n"] += 1
        return httpx.Response(200, json=full) if calls["n"] == 1 else limited(time.time() + 600)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    r = provenance.latest_line_release("o/r", "v0.0.1", http)
    assert (r.tag, r.via_proxy) == ("v0.1.0", True)


def test_a_403_that_is_not_the_rate_limit_keeps_the_old_wording():
    gh = GitHub()
    gh.answer = httpx.Response(403)
    with pytest.raises(provenance.ProvenanceError, match=r"^could not look up the latest release of o/r "
                                                         r"\(api.github.com: HTTP 403; github-proxy"):
        provenance.latest_release("o/r", gh.client())


# --- GITHUB_TOKEN ------------------------------------------------------------------------------------

def test_github_token_goes_to_api_github_com_only(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_" + "x" * 36)
    gh = GitHub()
    gh.answer = httpx.Response(503)
    gh.proxy = httpx.Response(200, json=release())
    provenance.latest_release("o/r", gh.client())
    for r in gh.requests:
        assert ("authorization" in r.headers) == (r.url.host == "api.github.com")
    assert gh.github()[0].headers["authorization"] == "Bearer ghp_" + "x" * 36


def test_with_a_token_the_message_names_it_and_never_shows_it(monkeypatch):
    token = "ghp_" + "y" * 36
    monkeypatch.setenv("GITHUB_TOKEN", token)
    gh = GitHub()
    gh.answer = limited(time.time() + 600)
    with pytest.raises(provenance.ProvenanceError) as e:
        provenance.latest_release("o/r", gh.client())
    assert "rate limit for your GITHUB_TOKEN ran out" in str(e.value) and token not in str(e.value)
    provenance.reset_rate_limit()
    gh.answer = httpx.Response(401)
    with pytest.raises(provenance.ProvenanceError, match="refused the GITHUB_TOKEN") as e:
        provenance.latest_release("o/r", gh.client())
    assert token not in str(e.value)


@pytest.mark.parametrize("value", ["", "  ", "bad token", "x\ny"])
def test_an_unusable_token_is_not_sent(monkeypatch, value):
    monkeypatch.setenv("GITHUB_TOKEN", value)
    gh = GitHub()
    provenance.latest_release("o/r", gh.client())
    assert "authorization" not in gh.github()[0].headers


# --- attestation reads again whenever the cached answer is not the enclave's release -------------------

def test_an_enclave_on_a_release_newer_than_the_cached_latest_is_checked_on_a_fresh_list(_clock):
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.10+b200")
    old = [entry("v0.0.8+b200"), entry("v0.0.7+b200")]
    new = [entry("v0.0.10+b200")] + old
    lists = {"now": old}
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json=lists["now"], headers={"etag": f'"{len(lists["now"])}"'})
    http = httpx.Client(transport=httpx.MockTransport(handler))
    assert provenance.latest_line_release(REPO, "v0.0.1+b200", http).tag == "v0.0.8+b200"  # cached
    lists["now"] = new  # the provider publishes v0.0.10+b200 and the enclave moves to it
    _clock[0] += 60
    svc = line_svc(doc, [])
    svc.latest_line_release = lambda repo, like, _http: provenance.latest_line_release(repo, like, http)
    svc.line_releases = lambda repo, latest, _http: provenance.line_releases(repo, latest, http)
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert "v0.0.10+b200 is the latest release" in latest_check(v).detail
    assert seen.count("api.github.com") == 2  # the priming read, and one fresh read; never a withdrawn verdict


def test_an_enclave_on_the_cached_latest_asks_github_nothing(_clock):
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.10+b200")
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json=[entry("v0.0.10+b200"), entry("v0.0.8+b200")])
    http = httpx.Client(transport=httpx.MockTransport(handler))
    svc = line_svc(doc, [])
    svc.latest_line_release = lambda repo, like, _http: provenance.latest_line_release(repo, like, http)
    svc.line_releases = lambda repo, latest, _http: provenance.line_releases(repo, latest, http)
    for _ in range(3):
        releasefloor.reset()
        v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
        assert "v0.0.10+b200 is the latest release" in latest_check(v).detail
    assert seen == ["api.github.com"]


def _svc_over(doc, http):
    svc = line_svc(doc, [])
    svc.latest_line_release = lambda repo, like, _http: provenance.latest_line_release(repo, like, http)
    svc.line_releases = lambda repo, latest, _http: provenance.line_releases(repo, latest, http)
    return svc


@pytest.mark.parametrize("age, withdrawn", [(ghcache.TTL_SECONDS - 1, False), (ghcache.TTL_SECONDS, True)])
def test_a_withdrawal_is_seen_once_the_cached_list_is_older_than_the_ttl(_clock, age, withdrawn):
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.8+b200")
    lists = {"now": [entry("v0.0.10+b200"), entry("v0.0.8+b200")]}
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=lists["now"])))
    provenance.latest_line_release(REPO, "v0.0.1+b200", http)
    lists["now"] = [entry("v0.0.10+b200")]  # the provider withdraws v0.0.8+b200
    _clock[0] += age
    svc = _svc_over(doc, http)
    asked = []
    svc.withdrawn = lambda w: asked.append(w) or False
    if withdrawn:
        with pytest.raises(Exception, match="withdrawn"):
            tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
        assert [w.tag for w in asked] == ["v0.0.8+b200"]
    else:  # inside the TTL the cached list still lists it: the documented withdrawal-detection delay
        v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
        assert "v0.0.8+b200 is an older release, still listed" in latest_check(v).detail and asked == []


def test_a_release_missing_from_the_cached_list_is_read_again_before_it_counts_as_withdrawn(_clock):
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.9+b200")
    lists = {"now": [entry("v0.0.10+b200"), entry("v0.0.8+b200")]}
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json=lists["now"])
    http = httpx.Client(transport=httpx.MockTransport(handler))
    provenance.latest_line_release(REPO, "v0.0.1+b200", http)
    lists["now"] = [entry("v0.0.10+b200"), entry("v0.0.9+b200"), entry("v0.0.8+b200")]  # listed a minute ago
    _clock[0] += 60
    svc = _svc_over(doc, http)
    svc.withdrawn = lambda w: pytest.fail("judged withdrawn on a cached list")
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert "v0.0.9+b200 is an older release, still listed" in latest_check(v).detail
    assert len(seen) == 2


def test_an_older_listed_release_is_judged_from_the_cache_without_asking(_clock):
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.8+b200")
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json=[entry("v0.0.10+b200"), entry("v0.0.8+b200")])
    http = httpx.Client(transport=httpx.MockTransport(handler))
    svc = _svc_over(doc, http)
    for _ in range(3):
        releasefloor.reset()
        v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
        assert "older release, still listed" in latest_check(v).detail
    assert seen == ["api.github.com"]


# --- plain lines: "latest" and the release list were separate replies, of possibly different ages ----------
# Since 2026-11-28 a plain line's latest release comes from its release list, like a suffixed line's, so the two
# can no longer disagree; /releases/latest is asked only when GitHub cannot answer the list (tests below).

class PlainLine:
    """A fake api.github.com for a repository whose enclave runs a plain (unsuffixed) release: /releases/latest
    and the release list answer from the same state, which the test moves on between reads."""

    def __init__(self, tags):
        self.tags = tags
        self.paths: list[str] = []

    def handler(self, request):
        self.paths.append(request.url.path)
        if request.url.path.endswith("/releases/latest"):
            return httpx.Response(200, json=entry(self.tags[0]))
        return httpx.Response(200, json=[entry(t) for t in self.tags])

    def svc(self, doc):
        http = httpx.Client(transport=httpx.MockTransport(self.handler))
        svc = _svc_over(doc, http)
        svc.latest_release = lambda repo, _http: provenance.latest_release(repo, http)
        return svc, http


@pytest.mark.parametrize("enclave, detail", [("v0.0.5", "v0.0.5 is the latest release"),
                                             ("v0.0.3", "v0.0.3 is an older release, still listed")])
def test_a_cached_latest_from_before_a_new_release_is_read_again_not_failed(_clock, enclave, detail):
    ghcache.enable(disk=False)
    gh = PlainLine(["v0.0.4", "v0.0.3"])
    doc, nonce = deepseek(enclave)
    svc, http = gh.svc(doc)
    assert provenance.latest_release(REPO, http).tag == "v0.0.4"  # cached
    gh.tags = ["v0.0.5", "v0.0.4", "v0.0.3"]  # the provider publishes v0.0.5
    _clock[0] += 60
    svc.withdrawn = lambda w: pytest.fail("judged withdrawn on a cached reply")
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert detail in latest_check(v).detail
    assert gh.paths.count(f"/repos/{REPO}/releases/latest") == 1  # the priming read only: attestation reads the list
    assert len([p for p in gh.paths if not p.endswith("/latest")]) == 1


def test_a_cached_list_from_before_a_new_release_is_read_again_not_failed(_clock):
    ghcache.enable(disk=False)
    gh = PlainLine(["v0.0.4", "v0.0.3"])
    doc, nonce = deepseek("v0.0.4")
    svc, http = gh.svc(doc)
    provenance.line_releases(REPO, "v0.0.4", http)  # the list is cached, /latest is not
    gh.tags = ["v0.0.5", "v0.0.4", "v0.0.3"]
    _clock[0] += 60
    svc.withdrawn = lambda w: pytest.fail("judged withdrawn on a cached reply")
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    # the cached list (younger than the TTL) answers alone, as it does for a suffixed line: v0.0.5 is noticed once
    # the reply is older than the TTL, and nothing is judged on two replies of different ages
    assert "v0.0.4 is the latest release" in latest_check(v).detail
    assert gh.paths == [f"/repos/{REPO}/releases"]


def test_a_cached_list_without_the_enclaves_new_line_is_read_again_not_failed(_clock):
    # the list is cached; Tinfoil then publishes and deploys the first release of a new +b300 line. The cached
    # list has no release of that line at all, which must send attestation to GitHub again, not fail for the TTL
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.1+b300")
    lists = {"now": [entry("v0.0.10+b200"), entry("v0.0.8+b200")]}
    seen = []

    def handler(request):
        seen.append(request.url.host)
        return httpx.Response(200, json=lists["now"])
    http = httpx.Client(transport=httpx.MockTransport(handler))
    provenance.latest_line_release(REPO, "v0.0.1+b200", http)  # cached
    lists["now"] = [entry("v0.0.1+b300")] + lists["now"]
    _clock[0] += 60
    svc = _svc_over(doc, http)
    svc.withdrawn = lambda w: pytest.fail("judged withdrawn on a cached list")
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert "v0.0.1+b300 is the latest release" in latest_check(v).detail
    assert len(seen) == 2  # the priming read, and one fresh read


def test_a_fresh_list_without_the_enclaves_line_still_fails(_clock):
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.1+b300")
    http = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json=[entry("v0.0.10+b200"), entry("v0.0.8+b200")])))
    with pytest.raises(tfa.AttestationFailed, match=r"no stable vX\.Y\.Z\+b300 release"):
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, _svc_over(doc, http))


def test_a_latest_flag_that_disagrees_with_the_list_is_not_asked_for_a_plain_line(_clock):
    # until 2026-11-28 two fresh answers that disagreed failed ("disagrees about the latest release"); the list
    # alone now names the line's latest, by version order, as it always did for a suffixed line
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.4")
    paths = []

    def handler(request):  # GitHub's "latest" names a release its own list does not have on top
        paths.append(request.url.path)
        if request.url.path.endswith("/releases/latest"):
            return httpx.Response(200, json=entry("v0.0.5"))
        return httpx.Response(200, json=[entry("v0.0.4"), entry("v0.0.3")])
    http = httpx.Client(transport=httpx.MockTransport(handler))
    svc = _svc_over(doc, http)
    svc.latest_release = lambda repo, _http: provenance.latest_release(repo, http)
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert "v0.0.4 is the latest release" in latest_check(v).detail
    assert paths == [f"/repos/{REPO}/releases"]


# --- entries dated in the future, bodies that do not match their hash, the state directory ----------------

def _prime(path, _clock, shift):
    """A disk copy holding one reply for "o/r", dated `shift` seconds from now."""
    ghcache.enable(path=path)
    _clock[0] += shift
    provenance.latest_release("o/r", GitHub().client())
    _clock[0] -= shift
    ghcache.reset()


def test_a_future_dated_entry_on_disk_never_turns_fresh_later(tmp_path, _clock):
    path = tmp_path / ghcache.FILE_NAME
    _prime(path, _clock, 3600)  # written by a process whose clock was an hour ahead
    ghcache.enable(path=path)
    assert ghcache.get(LATEST) == (None, False)  # dropped when read, not kept for later
    provenance.line_releases("o/r", "v1.0.0", GitHub(body=[release()]).client())  # a write prunes the file
    gh = GitHub(etag=None)
    _clock[0] += 3600 - 1  # the clock has caught up: the entry would now look a second old
    provenance.latest_release("o/r", gh.client())
    assert len(gh.github()) == 1


def test_a_future_dated_entry_is_pruned_when_the_file_is_written(tmp_path, _clock):
    path = tmp_path / ghcache.FILE_NAME
    _prime(path, _clock, 3600)
    ghcache.enable(path=path)
    gh = GitHub(body=[release()])
    provenance.line_releases("o/r", "v1.0.0", gh.client())  # writes another key
    keys = set(json.loads(path.read_bytes())["entries"])
    assert keys == {"/repos/o/r/releases?per_page=100&page=1"}


@pytest.mark.parametrize("edit", ["body", "drop-hash"])
def test_an_entry_whose_body_does_not_match_its_hash_is_dropped(tmp_path, edit):
    path = tmp_path / ghcache.FILE_NAME
    ghcache.enable(path=path)
    provenance.latest_release("o/r", GitHub().client())
    data = json.loads(path.read_bytes())
    e = data["entries"][LATEST]
    if edit == "body":
        e["body"] = json.dumps({**json.loads(e["body"]), "tag_name": "v0.0.1"})
    else:
        del e["sha256"]
    path.write_text(json.dumps(data))
    ghcache.reset()
    ghcache.enable(path=path)
    gh = GitHub()
    assert provenance.latest_release("o/r", gh.client()).tag == "v1.0.0"
    assert len(gh.github()) == 1 and "if-none-match" not in gh.github()[0].headers  # no ETag to revalidate


def test_the_state_directory_and_its_missing_parents_are_0700(tmp_path):
    path = tmp_path / "home" / "state" / ghcache.FILE_NAME
    ghcache.enable(path=path)
    provenance.latest_release("o/r", GitHub().client())
    for d in (path.parent, path.parent.parent):
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o700


def test_a_real_failure_on_the_reread_is_not_taken_for_a_network_failure(_clock):
    # the first lookup was answered from the cache and then broke off (a ReadError); the fresh read that follows
    # fails a real check. That must be a plain failure (a hard stop for a candidate host too), not one flagged as
    # network, which it was while the reread ran inside the first failure's except block (2026-11-20 review)
    ghcache.enable(disk=False)
    doc, nonce = deepseek("v0.0.1+b300")
    svc = line_svc(doc, [])
    calls = []

    def lookup(repo, like, _http):
        calls.append(like)
        if len(calls) == 1:
            ghcache._local.hits = ghcache.hits() + 1  # this lookup was answered from the cache
            try:
                raise httpx.ReadError("broke off")
            except httpx.ReadError as e:
                raise provenance.ProvenanceError("couldn't read GitHub's release list") from e
        raise provenance.ProvenanceError("the release list has no stable vX.Y.Z+b300 release")
    svc.latest_line_release = lookup
    with pytest.raises(tfa.AttestationFailed, match=r"no stable vX\.Y\.Z\+b300 release") as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, svc)
    assert len(calls) == 2
    assert e.value.network is False
