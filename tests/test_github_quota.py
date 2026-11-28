"""Fewer GitHub requests per attestation, with nothing acceptance depends on weakened (2026-11-28).

- The platform list (tinfoilsh/cvmimage, two pages) stops after the page that lists the enclave's platform tag.
- A plain-line model reads its line's release list instead of /releases/latest plus the list.
- Tinfoil's proxy is still asked only what it was asked before.
- The rate-limit and proxy-refusal errors say what to do and why.
- Two processes that miss the cache at once ask GitHub once (ghcache.fetching).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import httpx
import pytest

from shh_code.attestation import ghcache, netretry, provenance, tinfoil as tfa
from test_github_request_count import CountingGitHub, cvmimage

SRC = Path(__file__).resolve().parents[1] / "src"
CVM = tfa.PLATFORM_REPO
PAGE = f"/repos/{CVM}/releases?per_page=100&page="


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(netretry, "sleep", lambda s: None)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    provenance.reset_rate_limit()
    ghcache.reset()
    yield
    ghcache.reset()
    provenance.reset_rate_limit()


def platform(lists, want, **kw):
    gh = CountingGitHub(lists)
    rel = provenance.latest_series_release(CVM, tfa.PLATFORM_TAG_PREFIX, tfa.PLATFORM_ASSET,
                                           httpx.Client(transport=httpx.MockTransport(gh.handler)), want=want, **kw)
    return rel, gh.paths


# --- the platform list stops at the page that lists the enclave's tag --------------------------------

def test_the_platform_list_stops_after_page_1_when_the_tag_is_on_it():
    rel, paths = platform({CVM: cvmimage("aa" * 32)}, "platform-v0.1.1")
    assert paths == [PAGE + "1"]
    assert rel.tag == "platform-v0.1.15" and "platform-v0.1.1" in {r.tag for r in rel.series}


def test_the_platform_list_is_read_in_full_when_the_tag_is_not_on_page_1():
    rel, paths = platform({CVM: cvmimage("aa" * 32, platform_page=2)}, "platform-v0.1.1")
    assert paths == [PAGE + "1", PAGE + "2"]
    assert rel.tag == "platform-v0.1.15"


def test_a_tag_on_no_page_reads_every_page():
    rel, paths = platform({CVM: cvmimage("aa" * 32)}, "platform-v9.9.9")
    assert paths == [PAGE + "1", PAGE + "2"]


def test_a_prerelease_of_the_tag_on_page_1_does_not_stop_the_read():
    items = cvmimage("aa" * 32)
    for x in items:
        if x["tag_name"] == "platform-v0.1.1":
            x["prerelease"] = True
    rel, paths = platform({CVM: items}, "platform-v0.1.1")
    assert paths == [PAGE + "1", PAGE + "2"] and "platform-v0.1.1" in rel.prereleases


def test_without_a_tag_every_page_is_read_as_before():
    rel, paths = platform({CVM: cvmimage("aa" * 32)}, None)
    assert paths == [PAGE + "1", PAGE + "2"]


def test_acceptance_is_the_same_whether_or_not_page_2_was_read():
    # what the enclave is judged on is its own entry: listed, stable, with its asset's digest
    full, _ = platform({CVM: cvmimage("aa" * 32)}, None)
    short, _ = platform({CVM: cvmimage("aa" * 32)}, "platform-v0.1.1")
    pick = lambda rel: next(r for r in (rel, *rel.series) if r.tag == "platform-v0.1.1")  # noqa: E731
    assert (pick(full).digest, pick(full).source) == (pick(short).digest, pick(short).source) == ("aa" * 32,
                                                                                                    "api.github.com")


def test_only_the_older_release_note_can_change_when_a_higher_version_sits_on_page_2():
    # a higher platform release created before 100 newer releases of the repo: today's list never looks like this
    items = cvmimage("aa" * 32)
    high = {"tag_name": "platform-v0.2.0", "draft": False, "prerelease": False, "body": "",
            "assets": [{"name": tfa.PLATFORM_ASSET, "digest": "sha256:" + "bb" * 32}]}
    items = items[:150] + [high] + items[150:]
    full, _ = platform({CVM: items}, None)
    short, paths = platform({CVM: items}, "platform-v0.1.1")
    assert full.tag == "platform-v0.2.0" and short.tag == "platform-v0.1.15" and paths == [PAGE + "1"]


# --- a plain-line model asks one question, and the proxy is asked only what it serves ---------------

GLM = "tinfoilsh/confidential-glm5-3-nvfp4"


def entry(tag, **kw):
    return {"tag_name": tag, "draft": False, "prerelease": False, "body": "", **kw}


class Net:
    """api.github.com and Tinfoil's proxy, each answering from a function of the request; records both."""

    def __init__(self, github, proxy=None):
        self.github, self.proxy = github, proxy or (lambda r: httpx.Response(400, text="Invalid request URL"))
        self.seen: list[tuple[str, str]] = []

    def handler(self, request):
        host = request.url.host
        self.seen.append((host, request.url.raw_path.decode()))
        return (self.github if host == "api.github.com" else self.proxy)(request)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def limited():
    return httpx.Response(403, json={"message": "API rate limit exceeded"},
                          headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(int(time.time()) + 900)})


def test_a_plain_line_is_one_request():
    net = Net(lambda r: httpx.Response(200, json=[entry("v0.0.10"), entry("v0.0.7")]))
    rel = provenance.plain_line_release(GLM, "v0.0.7", net.client())
    assert rel.tag == "v0.0.10" and net.seen == [("api.github.com", f"/repos/{GLM}/releases?per_page=100&page=1")]


def test_a_suffixed_tag_is_not_a_plain_line():
    with pytest.raises(provenance.ProvenanceError, match="not on a plain release line"):
        provenance.plain_line_release(GLM, "v0.0.10+b200", Net(lambda r: pytest.fail("asked")).client())


@pytest.mark.parametrize("down", [limited, lambda: httpx.Response(503), lambda: httpx.Response(403)])
def test_a_plain_lines_list_is_never_asked_of_the_proxy(down):
    net = Net(lambda r: down())
    with pytest.raises(provenance.GitHubUnavailable):
        provenance.plain_line_release(GLM, "v0.0.7", net.client())
    assert {h for h, _ in net.seen} == {"api.github.com"}


def test_a_404_for_the_list_is_an_answer_not_unavailability():
    net = Net(lambda r: httpx.Response(404))
    with pytest.raises(provenance.ProvenanceError) as e:
        provenance.plain_line_release(GLM, "v0.0.7", net.client())
    assert not isinstance(e.value, provenance.GitHubUnavailable)


def _doc_svc(net, tag="v0.0.10"):
    from test_github_request_count import real_lookups
    from test_tinfoil_attestation import GLM as SPEC, load, services
    doc, nonce = load("v3_snp_glm")
    next(c["data"] for c in doc["collateral"] if c["id"] == "code")["tag"] = tag
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    svc = real_lookups(services(doc), net.client())
    return doc, nonce, SPEC, svc, plat


def test_a_rate_limited_plain_line_falls_back_to_the_latest_flag_from_the_proxy():
    # before 2026-11-28 the same two questions went out: /releases/latest (GitHub, then the proxy) and cvmimage's
    # pages from the proxy; now the list is tried on GitHub first, which returns the limit, and nothing else changes
    from test_tinfoil_attestation import load
    doc, _ = load("v3_snp_glm")
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    cvm = cvmimage(plat["digest"])

    def proxy(r):
        path = r.url.raw_path.decode()
        if path == f"/repos/{GLM}/releases/latest":
            return httpx.Response(200, json=entry("v0.0.10"))
        if path.startswith(PAGE):
            n = int(path.rsplit("=", 1)[1])
            return httpx.Response(200, json=cvm[(n - 1) * 100:n * 100])
        return httpx.Response(400, text="Invalid request URL")
    net = Net(lambda r: limited(), proxy)
    doc, nonce, spec, svc, _ = _doc_svc(net)
    v = tfa.verify_document(doc, nonce, "h.example", spec, svc)
    assert v.freshness_via_proxy
    assert net.seen == [("api.github.com", f"/repos/{GLM}/releases?per_page=100&page=1"),
                        ("github-proxy.tinfoil.sh", f"/repos/{GLM}/releases/latest"),
                        ("github-proxy.tinfoil.sh", PAGE + "1")]


def test_a_rate_limited_plain_line_on_an_older_release_still_fails_on_the_proxys_400():
    # unchanged: an enclave not on the latest needs the model's list, which the proxy does not serve
    def proxy(r):
        if r.url.raw_path.decode() == f"/repos/{GLM}/releases/latest":
            return httpx.Response(200, json=entry("v0.0.10"))
        return httpx.Response(400, text="Invalid request URL")
    net = Net(lambda r: limited(), proxy)
    doc, nonce, spec, svc, _ = _doc_svc(net, tag="v0.0.7")
    with pytest.raises(tfa.AttestationFailed, match="github-proxy.tinfoil.sh: HTTP 400"):
        tfa.verify_document(doc, nonce, "h.example", spec, svc)
    assert ("github-proxy.tinfoil.sh", f"/repos/{GLM}/releases?per_page=100&page=1") in net.seen


def test_the_cvmimage_pages_still_fall_back_to_the_proxy():
    cvm = cvmimage("aa" * 32)
    net = Net(lambda r: httpx.Response(503),
              lambda r: httpx.Response(200, json=cvm[(int(r.url.params["page"]) - 1) * 100:][:100]))
    rel = provenance.latest_series_release(CVM, tfa.PLATFORM_TAG_PREFIX, tfa.PLATFORM_ASSET, net.client(),
                                           want="platform-v0.1.1")
    assert rel.via_proxy and net.seen[-1] == ("github-proxy.tinfoil.sh", PAGE + "1")


def test_latest_still_falls_back_to_the_proxy():
    net = Net(lambda r: httpx.Response(503), lambda r: httpx.Response(200, json=entry("v1.0.0")))
    assert provenance.latest_release("o/r", net.client()).via_proxy


# --- the error text ------------------------------------------------------------------------------------

def test_an_unauthenticated_rate_limit_says_how_to_raise_it_and_that_it_is_shared():
    net = Net(lambda r: limited(), lambda r: httpx.Response(200, json=entry("v1.0.0")) if r.url.path.endswith(
        "/latest") else httpx.Response(400, text="Invalid request URL"))
    provenance.latest_release("o/r", net.client())  # the proxy answered; the limit is now remembered
    with pytest.raises(provenance.ProvenanceError) as e:
        provenance.line_releases("o/r", "v1.0.0", net.client())
    msg = str(e.value)
    assert msg.startswith("GitHub's rate limit for unauthenticated requests ran out; try again after ")
    assert "Set GITHUB_TOKEN" in msg and "no permissions is enough" in msg and "5,000 an hour" in msg
    assert "shared by everything on this network address, sandboxes included" in msg


def test_with_a_token_the_hint_is_left_out(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "github_pat_" + "x" * 30)
    msg = provenance.rate_limit_message(time.time() + 60)
    assert msg.startswith("GitHub's rate limit for your GITHUB_TOKEN ran out") and "GITHUB_TOKEN to raise" not in msg


def test_a_proxy_refusal_shows_its_status_headers_and_an_excerpt_safely(monkeypatch):
    secret = "tk_" + "s" * 40
    monkeypatch.setattr("shh_code.keyfile.loaded_secrets", lambda: [secret])
    body = f"Invalid request URL \x1b[31m{secret}\n" + "z" * 500
    net = Net(lambda r: httpx.Response(503), lambda r: httpx.Response(
        400, text=body, headers={"retry-after": "30", "set-cookie": "session=abc", "server": "tinfoil-proxy"}))
    with pytest.raises(provenance.ProvenanceError) as e:
        provenance.line_releases("o/r", "v1.0.0", net.client())
    msg = str(e.value)
    assert "github-proxy.tinfoil.sh: HTTP 400 (retry-after=30; server=tinfoil-proxy; Invalid request URL" in msg
    assert secret not in msg and "<redacted>" in msg and "session=abc" not in msg
    assert "\x1b" not in msg and "\\x1b" in msg  # escaped, not passed to the terminal
    detail = msg.split("github-proxy.tinfoil.sh: HTTP 400 (", 1)[1]
    assert len(detail) <= provenance.EXCERPT_LIMIT + 5


# --- two processes that start at once ask GitHub once --------------------------------------------------

CHILD = textwrap.dedent("""
    import sys, time, httpx
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from shh_code.attestation import ghcache, provenance
    count, start = Path(sys.argv[3]), float(sys.argv[4])

    def handler(request):
        with count.open("a") as f:
            f.write("x")
        time.sleep(0.5)  # a slow GitHub: the other process arrives while this fetch is under way
        return httpx.Response(200, json={"tag_name": "v1.0.0", "draft": False, "prerelease": False, "body": ""},
                              headers={"etag": '"e"'})
    ghcache.enable(path=Path(sys.argv[2]))
    while time.time() < start:
        time.sleep(0.005)
    print(provenance.latest_release("o/r", httpx.Client(transport=httpx.MockTransport(handler))).tag)
""")


def test_two_processes_missing_the_cache_at_once_ask_github_once(tmp_path):
    cache, count = tmp_path / "state" / "github_cache.json", tmp_path / "count"
    count.write_text("")
    start = time.time() + 1.0
    env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "BASH_ENV")}
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(SRC), str(cache), str(count), str(start)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) for _ in range(2)]
    outs = [p.communicate(timeout=30) for p in procs]
    assert [o.strip() for o, _ in outs] == ["v1.0.0", "v1.0.0"], outs
    assert count.read_text() == "x"


def test_a_lock_held_too_long_is_given_up_and_the_fetch_goes_ahead(tmp_path, monkeypatch):
    monkeypatch.setattr(ghcache, "LOCK_TIMEOUT", 0.2)
    ghcache.enable(path=tmp_path / "github_cache.json")
    key = "/repos/o/r/releases/latest"
    held, done = threading.Event(), threading.Event()

    def holder():
        with ghcache.fetching(key) as ok:
            assert ok
            held.set()
            done.wait(5)
    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    try:
        net = Net(lambda r: httpx.Response(200, json=entry("v1.0.0")))
        t0 = time.monotonic()
        assert provenance.latest_release("o/r", net.client()).tag == "v1.0.0"
        assert 0.15 <= time.monotonic() - t0 < 3 and len(net.seen) == 1
    finally:
        done.set()
        t.join()


def test_the_lock_file_is_private_and_a_symlink_is_not_followed(tmp_path):
    ghcache.enable(path=tmp_path / "github_cache.json")
    key = "/repos/o/r/releases/latest"
    with ghcache.fetching(key) as ok:
        assert ok
    lock = ghcache.lock_path(key)
    assert lock is not None and (lock.stat().st_mode & 0o777) == 0o600
    lock.unlink()
    target = tmp_path / "elsewhere"
    target.write_text("")
    lock.symlink_to(target)
    with ghcache.fetching(key) as ok:
        assert not ok  # refused, and the fetch goes ahead without it


def test_no_lock_without_a_disk_copy():
    ghcache.enable(disk=False)
    with ghcache.fetching("/repos/o/r/releases/latest") as ok:
        assert not ok
