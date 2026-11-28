"""How many api.github.com requests one cold attestation makes, counted on a mocked GitHub.

The model release lists are the real ones of 2026-11-13 (tests/fixtures/tinfoil/releases-2026-11-13.json); the
cvmimage list is built to the shape it had on 2026-11-28: 168 releases, two pages at per_page=100, with all 16
platform-vX.Y.Z releases on page 1. Everything but the release lookups is faked as in the other attestation tests;
the lookups are the real provenance functions over a counting transport, with ghcache on in memory (as in a run).

Before the request-saving change of 2026-11-28 (measured on 1b99d4d with this file): glm-5-3 made 3 requests
(/releases/latest, both cvmimage pages) on its line's latest release and 4 on an older one (plus the model's list);
deepseek-v4-1-flash made 3 on either (its line's list, both cvmimage pages).
"""
from __future__ import annotations

import json
import re

import httpx
import pytest

from shh_code.attestation import ghcache, tinfoil as tfa
from test_tinfoil_attestation import DEEPSEEK, FIX, GLM, load, services

REAL_LISTS = json.loads((FIX / "releases-2026-11-13.json").read_text())
FLAGGED = {GLM.repo: "v0.0.10", DEEPSEEK.repo: "v0.0.10+b200"}  # GitHub's "latest" flag on 2026-11-13


def cvmimage(platform_digest: str, *, platform_page: int = 1, count: int = 168) -> list[dict]:
    """A cvmimage-shaped list, newest first: platform-v0.1.15 .. v0.1.0 among runtime image releases."""
    plat = [{"tag_name": f"platform-v0.1.{n}", "draft": False, "prerelease": False, "body": "",
             "assets": [{"name": tfa.PLATFORM_ASSET,
                         "digest": "sha256:" + (platform_digest if n == 1 else f"{n:02x}" * 32)}]}
            for n in range(15, -1, -1)]
    other = [{"tag_name": f"v0.{n}.0", "draft": False, "prerelease": False, "body": "", "assets": []}
             for n in range(count - len(plat), 0, -1)]
    if platform_page == 1:
        return [x for pair in zip(plat, other[:len(plat)], strict=True) for x in pair] + other[len(plat):]
    return other[:100] + plat + other[100:]


class CountingGitHub:
    def __init__(self, lists: dict[str, list[dict]]):
        self.lists = lists
        self.paths: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.github.com", request.url
        self.paths.append(request.url.raw_path.decode())
        m = re.fullmatch(r"/repos/([^/]+/[^/]+)/releases(/latest|\?per_page=100&page=(\d+))",
                         request.url.raw_path.decode())
        assert m, request.url
        items = self.lists[m.group(1)]
        if m.group(2) == "/latest":
            return httpx.Response(200, json=next(x for x in items if x["tag_name"] == FLAGGED[m.group(1)]))
        page = int(m.group(3))
        return httpx.Response(200, json=items[(page - 1) * 100:page * 100])


def real_lookups(svc: tfa.Services, http: httpx.Client) -> tfa.Services:
    """svc with every release lookup set back to the real one (whatever its signature in this version)."""
    svc.http = http
    for f in tfa.Services.__dataclass_fields__.values():
        if f.name in ("latest_release", "latest_platform", "line_releases", "latest_line_release",
                      "plain_line_release"):
            setattr(svc, f.name, f.default)
    return svc


def cold_attestation(name: str, spec: tfa.ModelSpec, tag: str, *, platform_page: int = 1) -> list[str]:
    doc, nonce = load(name)
    code = next(c["data"] for c in doc["collateral"] if c["id"] == "code")
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    code["tag"] = tag
    lists = {spec.repo: REAL_LISTS[spec.repo], tfa.PLATFORM_REPO: cvmimage(plat["digest"], platform_page=platform_page)}
    gh = CountingGitHub(lists)
    ghcache.reset()
    ghcache.enable(disk=False)
    try:
        v = tfa.verify_document(doc, nonce, "h.example", spec, real_lookups(services(doc), httpx.Client(
            transport=httpx.MockTransport(gh.handler))))
    finally:
        ghcache.reset()
    assert all(c.ok for c in v.checks)
    return gh.paths


DS8 = tfa.ModelSpec(DEEPSEEK.model, DEEPSEEK.repo, gpus=8)  # the offline deepseek document attests 8 GPUs


@pytest.mark.parametrize("name, spec, tag, want", [
    ("v3_snp_glm", GLM, "v0.0.10", 2),  # the line's list and cvmimage page 1
    ("v3_snp_glm", GLM, "v0.0.7", 2),  # an older listed release: the same list answers both questions
    ("v3_tdx_deepseek", DS8, "v0.0.10+b200", 2),
    ("v3_tdx_deepseek", DS8, "v0.0.8+b200", 2),
])
def test_requests_per_cold_attestation(name, spec, tag, want):
    paths = cold_attestation(name, spec, tag)
    assert len(paths) == want, paths
    assert not any(p.endswith("/latest") for p in paths)
    assert f"/repos/{tfa.PLATFORM_REPO}/releases?per_page=100&page=2" not in paths


def test_a_platform_tag_not_on_page_1_reads_every_page():
    paths = cold_attestation("v3_snp_glm", GLM, "v0.0.10", platform_page=2)
    assert [p for p in paths if "cvmimage" in p] == [f"/repos/{tfa.PLATFORM_REPO}/releases?per_page=100&page={n}"
                                                    for n in (1, 2)]
