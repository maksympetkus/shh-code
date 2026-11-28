"""Release tags with semver build metadata (v0.0.10+b200) and the release lines they form.

tinfoilsh/confidential-deepseek-v4-1-flash tags build variants of one release with a suffix: on 2026-11-13 its
release list held plain v0.0.1 to v0.0.4, then v0.0.5/7/8/10+b200 (v0.0.6+b200 a prerelease), v0.0.5/6/10+b300,
v0.0.9/10+b300-throughput and prerelease b200-kernels-vN tags, while GitHub's "latest" flag sat on v0.0.10+b200.
Each suffix, and no suffix, is its own release line: "latest", the release list an older release must still be in,
and the floors are all decided within the enclave's line, and a tag of one line never satisfies, raises or lowers
another line's floor.

Since the security review of 7b3a023 only pinned lines are accepted per model (deepseek-v4-1-flash: +b200, on 4
GPUs), and the suffixed lines' floors live in a sibling file an older shh-code never rewrites. Since 2026-11-19 no
time limit applies: a pinned line that has fallen behind other lines, or a release published long ago, is accepted
while the provider still lists it (tests/test_release_policy.py).
"""
from __future__ import annotations

import base64
import datetime as dt
import email.utils
import json
import os
from pathlib import Path

import httpx
import pytest

from shh_code.attestation import provenance, releasefloor, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from test_tinfoil_attestation import DEEPSEEK, FIX, NOW, edit_statement, gh, load, rebind_tdx, services

H = 3600
DAY = 24 * H
REPO = DEEPSEEK.repo
REAL_SPEC = tb.MODELS["deepseek-v4-1-flash"]
# the offline deepseek document attests 8 GPUs. No spec pins release lines any more (2026-11-19): the old
# names stay for the line-logic tests below, all the same spec
B200 = B200_B300 = PLAIN = tfa.ModelSpec(DEEPSEEK.model, REPO, gpus=8)


def iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def entry(tag, *, age=30 * 24 * H, prerelease=False, draft=False):
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease, "published_at": iso(NOW - age), "body": ""}


# the shape of the real list (newest first), dated relative to NOW
REAL = [entry("v0.0.10+b300-throughput", age=4 * 24 * H), entry("v0.0.10+b300", age=15 * 24 * H),
        entry("v0.0.10+b200", age=16 * 24 * H), entry("v0.0.9+b300-throughput", age=20 * 24 * H),
        entry("v0.0.8+b200", age=25 * 24 * H), entry("v0.0.7+b200", age=26 * 24 * H),
        entry("v0.0.6+b300", age=27 * 24 * H), entry("v0.0.6+b200", age=26 * 24 * H, prerelease=True),
        entry("b200-kernels-v4", prerelease=True), entry("v0.0.5+b300"), entry("v0.0.5+b200"),
        entry("b200-kernels-v1", prerelease=True), entry("v0.0.4", age=29 * 24 * H), entry("v0.0.3", age=60 * 24 * H)]


def listing(releases):
    date = email.utils.formatdate(NOW, usegmt=True)
    return gh({"api.github.com": httpx.Response(200, json=releases, headers={"date": date})})[0]


# --- parsing --------------------------------------------------------------------------------------

@pytest.mark.parametrize("tag, ver, line", [
    ("v0.0.10+b200", (0, 0, 10), "b200"), ("v0.0.10+b300-throughput", (0, 0, 10), "b300-throughput"),
    ("v1.2.3+build.7", (1, 2, 3), "build.7"), ("v0.0.4", (0, 0, 4), ""), ("platform-v0.1.12", (0, 1, 12), "")])
def test_tags_with_build_metadata_parse_into_version_and_line(tag, ver, line):
    assert releasefloor.parse(tag) == (ver, line)
    assert releasefloor.version(tag) == ver and releasefloor.line(tag) == line


@pytest.mark.parametrize("tag", ["v0.0.10+", "v0.0.10+b200+x", "v0.0.10+b..2", "v0.0.10+.b2", "v0.0.10+b2.",
                                 "v0.0.10+b_200", "v0.0.10+b 200", "v0.0.10+" + "b" * 41, "v1.0.0-rc1",
                                 "v1.0.0-rc1+b200", "v0.0.10+b200\n", "b200-kernels-v4"])
def test_malformed_metadata_and_prereleases_are_refused(tag):
    with pytest.raises(releasefloor.RollbackError, match="unrecognised release tag format"):
        releasefloor.version(tag)
    with pytest.raises(releasefloor.RollbackError, match="unrecognised release tag format"):
        releasefloor.record(REPO, tag)


def test_same_line():
    assert releasefloor.same_line("v0.0.8+b200", "v0.0.10+b200")
    assert not releasefloor.same_line("v0.0.10+b200", "v0.0.10+b300")
    assert not releasefloor.same_line("v0.0.10+b300", "v0.0.10+b300-throughput")
    assert not releasefloor.same_line("v0.0.4", "v0.0.10+b200")
    assert not releasefloor.same_line("v0.0.4", "nonsense")


# --- floors: one per line -------------------------------------------------------------------------

def test_suffix_lines_have_independent_floors():
    releasefloor.record(REPO, "v0.0.10+b200")
    assert releasefloor.floor(REPO) is None  # the plain line has none
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200"
    assert releasefloor.floor(REPO, "b300") is None
    releasefloor.check(REPO, "v0.0.4")  # a plain tag is not held to the b200 floor
    releasefloor.check(REPO, "v0.0.5+b300")  # nor is another variant
    with pytest.raises(releasefloor.RollbackError, match="refusing the rollback"):
        releasefloor.check(REPO, "v0.0.8+b200")


def test_a_suffixless_floor_is_not_satisfied_by_a_suffixed_tag_and_vice_versa():
    releasefloor.record(REPO, "v0.0.4")
    releasefloor.record(REPO, "v0.0.10+b200")  # does not raise or replace the plain floor
    assert releasefloor.floor(REPO) == "v0.0.4"
    with pytest.raises(releasefloor.RollbackError):
        releasefloor.check(REPO, "v0.0.3")  # v0.0.10+b200 does not let the plain line go back
    releasefloor.record(REPO, "v0.0.99")  # nor does a high plain release satisfy the b200 floor
    with pytest.raises(releasefloor.RollbackError):
        releasefloor.check(REPO, "v0.0.8+b200")
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200"


def test_floors_file_keeps_the_old_layout_and_puts_suffixed_lines_in_a_sibling(tmp_path):
    path = tmp_path / "f.json"
    side = releasefloor.lines_path(path)
    assert side.name == "f.lines.json"
    assert releasefloor.lines_path(Path("release_floors.json")).name == releasefloor.LINES_FILE_NAME
    releasefloor.persist(path)
    releasefloor.record(REPO, "v0.0.4")
    assert set(json.loads(path.read_text())) == {"version", "floors", "first_seen"} and not side.exists()
    # first-seen times written by 0.4.0 or earlier are carried along, each in the file of its own line
    path.write_text(json.dumps({"version": 1, "floors": {REPO: "v0.0.4"},
                                "first_seen": {REPO: {"v0.0.4": 900.0, "v0.0.10+b200": 1000.0}}}))
    releasefloor.record(REPO, "v0.0.10+b200")
    releasefloor.record(REPO, "v0.0.9+b300-throughput")
    data = json.loads(path.read_text())
    assert set(data) == {"version", "floors", "first_seen"}  # exactly what 0.4.0 reads and writes
    assert data["floors"] == {REPO: "v0.0.4"} and data["first_seen"] == {REPO: {"v0.0.4": 900.0}}
    lines = json.loads(side.read_text())
    assert lines == {"version": 1, "floors": {REPO: {"b200": "v0.0.10+b200",
                                                     "b300-throughput": "v0.0.9+b300-throughput"}},
                     "first_seen": {REPO: {"v0.0.10+b200": 1000.0}}}
    assert side.stat().st_mode & 0o777 == 0o600
    releasefloor.reset()
    releasefloor.persist(path)
    assert releasefloor.floor(REPO) == "v0.0.4" and releasefloor.floor(REPO, "b200") == "v0.0.10+b200"


def test_an_old_format_rewrite_of_the_main_file_leaves_the_line_floors_alone(tmp_path):
    path = tmp_path / "f.json"
    releasefloor.persist(path)
    releasefloor.record(REPO, "v0.0.4")
    releasefloor.record(REPO, "v0.0.10+b200")
    # what shh-code 0.4.0's _write does: only the keys it knows, whatever else was there
    path.write_text(json.dumps({"version": 1, "floors": {REPO: "v0.0.4"}, "first_seen": {}}))
    releasefloor.reset()
    releasefloor.persist(path)
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200"
    with pytest.raises(releasefloor.RollbackError, match="refusing the rollback"):
        releasefloor.check(REPO, "v0.0.8+b200")


def test_variant_floors_in_the_main_file_move_to_the_sibling(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"version": 1, "floors": {REPO: "v0.0.4"},
                                "variant_floors": {REPO: {"b200": "v0.0.10+b200"}},
                                "first_seen": {REPO: {"v0.0.4": 5.0, "v0.0.10+b200": 7.0}}}))
    releasefloor.persist(path, write=False)  # a read-only run reads them and moves nothing
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200"
    assert "variant_floors" in json.loads(path.read_text())
    releasefloor.reset()
    releasefloor.persist(path)
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200"
    data = json.loads(path.read_text())
    assert data == {"version": 1, "floors": {REPO: "v0.0.4"}, "first_seen": {REPO: {"v0.0.4": 5.0}}}
    lines = json.loads(releasefloor.lines_path(path).read_text())
    assert lines["floors"] == {REPO: {"b200": "v0.0.10+b200"}} and lines["first_seen"] == {REPO: {"v0.0.10+b200": 7.0}}
    releasefloor.reset()
    releasefloor.persist(path)
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200" and releasefloor.floor(REPO) == "v0.0.4"


def test_variant_floors_in_both_files_keep_the_higher(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"version": 1, "floors": {}, "variant_floors": {REPO: {"b200": "v0.0.8+b200"}}}))
    releasefloor.lines_path(path).write_text(json.dumps({"version": 1, "floors": {REPO: {"b200": "v0.0.10+b200"}}}))
    releasefloor.persist(path)
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200"


@pytest.mark.parametrize("raw", [
    b"{not json", b"[]", b'{"version": 2, "floors": {}}', b'{"version": 1}', b'{"version": 1, "floors": []}',
    json.dumps({"version": 1, "floors": {REPO: {"b300": "v0.0.10+b200"}}}).encode(),
    json.dumps({"version": 1, "floors": {REPO: {"": "v0.0.4"}}}).encode(),
    json.dumps({"version": 1, "floors": {REPO: "v0.0.10+b200"}}).encode(),
])
def test_a_damaged_lines_file_fails_closed(tmp_path, raw):
    path = tmp_path / "f.json"
    releasefloor.lines_path(path).write_bytes(raw)
    releasefloor.persist(path)
    with pytest.raises(releasefloor.RollbackError, match="corrupt"):
        releasefloor.floor(REPO)
    with pytest.raises(releasefloor.RollbackError, match="corrupt"):
        releasefloor.record(REPO, "v0.0.10+b200")
    assert releasefloor.lines_path(path).read_bytes() == raw  # never overwritten


def test_a_symlinked_lines_file_is_refused(tmp_path):
    path = tmp_path / "f.json"
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps({"version": 1, "floors": {}}))
    os.symlink(target, releasefloor.lines_path(path))
    releasefloor.persist(path)
    with pytest.raises(releasefloor.RollbackError, match="cannot read the release-line floors"):
        releasefloor.floor(REPO)


def test_an_old_floors_file_still_loads(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"version": 1, "floors": {REPO: "v0.0.4"}, "first_seen": {REPO: {"v0.0.4": 5.0}}}))
    releasefloor.persist(path)
    assert releasefloor.floor(REPO) == "v0.0.4" and releasefloor.floor(REPO, "b200") is None


@pytest.mark.parametrize("data", [
    {"floors": {REPO: "v0.0.10+b200"}},  # a suffixed tag in the plain-line map
    {"floors": {}, "variant_floors": {REPO: {"b300": "v0.0.10+b200"}}},  # filed under another line
    {"floors": {}, "variant_floors": {REPO: {"": "v0.0.4"}}},
    {"floors": {}, "variant_floors": {REPO: "v0.0.10+b200"}},
    {"floors": {}, "variant_floors": []},
])
def test_misfiled_variant_floors_are_corrupt(tmp_path, data):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"version": 1, **data}))
    releasefloor.persist(path)
    with pytest.raises(releasefloor.RollbackError, match="corrupt"):
        releasefloor.floor(REPO)


def test_carried_first_seen_times_keep_the_highest_tags_of_each_line():
    seen: dict = {}
    releasefloor._merge_seen(seen, {REPO: {f"v0.0.{i}+b200": 1000.0 + i for i in range(releasefloor.SEEN_PER_REPO + 2)}})
    releasefloor._merge_seen(seen, {REPO: {"v0.0.1": 900.0}})  # one plain tag, low version: kept, its line's top
    have = seen[REPO]
    assert "v0.0.1" in have and "v0.0.0+b200" not in have and "v0.0.1+b200" not in have
    assert sum(1 for t in have if t.endswith("+b200")) == releasefloor.SEEN_PER_REPO


# --- the release list: latest and previous within a line ------------------------------------------

@pytest.mark.parametrize("like, latest", [("v0.0.8+b200", "v0.0.10+b200"), ("v0.0.5+b300", "v0.0.10+b300"),
                                          ("v0.0.9+b300-throughput", "v0.0.10+b300-throughput"),
                                          ("v0.0.3", "v0.0.4")])
def test_latest_within_a_line(like, latest):
    r = provenance.latest_line_release(REPO, like, listing(REAL))
    assert r.tag == latest and r.source == "api.github.com"


@pytest.mark.parametrize("latest, line", [
    ("v0.0.10+b200", ["v0.0.10+b200", "v0.0.8+b200", "v0.0.7+b200", "v0.0.5+b200"]),
    ("v0.0.10+b300", ["v0.0.10+b300", "v0.0.6+b300", "v0.0.5+b300"]),
    ("v0.0.10+b300-throughput", ["v0.0.10+b300-throughput", "v0.0.9+b300-throughput"]),
    ("v0.0.4", ["v0.0.4", "v0.0.3"])])
def test_a_lines_release_list_skips_other_lines_and_prereleases(latest, line):
    assert [r.tag for r in provenance.line_releases(REPO, latest, listing(REAL))] == line


def test_the_line_list_refuses_a_latest_that_is_not_its_lines_top():
    with pytest.raises(provenance.ProvenanceError, match="disagrees about the latest release"):
        provenance.line_releases(REPO, "v0.0.8+b200", listing(REAL))


def test_a_line_with_no_stable_release_is_an_error():
    with pytest.raises(provenance.ProvenanceError, match="no stable"):
        provenance.latest_line_release(REPO, "v0.0.1+b100", listing(REAL))


# --- the attestation: latest, release list and floor within the enclave's line ----------------------

def deepseek(tag):
    doc, nonce = load("v3_tdx_deepseek")
    for c in doc["collateral"]:
        if c["id"] == "code":
            c["data"]["tag"] = tag
    return doc, nonce


def line_svc(doc, releases, *, flagged=None):
    """Real line-aware lookups over a mocked release list; GitHub's "latest" flag names `flagged`."""
    svc = services(doc)
    http = listing(releases)
    asked = []

    def latest_release(repo, _http):
        asked.append(repo)
        return provenance.Release(flagged, None, "api.github.com")
    svc.latest_release = latest_release
    # a plain line's latest comes from its release list (GitHub only), through whatever latest_line_release is set
    svc.plain_line_release = lambda repo, like, _http: svc.latest_line_release(repo, like, _http)
    svc.latest_line_release = lambda repo, like, _http: provenance.latest_line_release(repo, like, http)
    svc.line_releases = lambda repo, latest, _http: provenance.line_releases(repo, latest, http)
    svc.flag_asked = asked
    return svc


def latest_check(v):
    return next(c for c in v.checks if c.name == "latest release")


def test_variant_enclave_on_its_lines_latest_passes_without_the_github_flag():
    doc, nonce = deepseek("v0.0.10+b200")
    svc = line_svc(doc, REAL, flagged="v0.0.10+b300-throughput")
    v = tfa.verify_document(doc, nonce, "h.example", B200, svc)
    assert "v0.0.10+b200 is the latest release" in latest_check(v).detail and not v.grace
    assert svc.flag_asked == []  # GitHub's one "latest" flag says nothing about a variant line
    assert releasefloor.floor(REPO, "b200") == "v0.0.10+b200" and releasefloor.floor(REPO) is None


def test_plain_enclave_is_judged_by_the_plain_line_when_the_flag_names_a_variant():
    # line logic only: a spec that accepts the plain line, with a list where that line is not left behind
    doc, nonce = deepseek("v0.0.4")
    svc = line_svc(doc, [entry("v0.0.10+b200", age=20 * DAY)] + REAL[12:], flagged="v0.0.10+b200")
    v = tfa.verify_document(doc, nonce, "h.example", PLAIN, svc)
    # since 2026-11-28 the flag is not asked for a plain line either: the plain line's list decides
    assert "v0.0.4 is the latest release" in latest_check(v).detail and svc.flag_asked == []
    assert releasefloor.floor(REPO) == "v0.0.4" and releasefloor.floor(REPO, "b200") is None


# --- pinned lines and the staleness bound (security review of 7b3a023) ------------------------------

def refusal(spec, tag, releases, **kw):
    doc, nonce = deepseek(tag)
    with pytest.raises(tfa.AttestationFailed) as e:
        tfa.verify_document(doc, nonce, "h.example", spec, line_svc(doc, releases, **kw))
    assert releasefloor.floor(REPO, releasefloor.line(tag)) is None  # a refused line records nothing
    return str(e.value)


def test_the_real_specs_pin_no_lines():
    from shh_code.web import tinfoil_ws
    for spec in [*tb.MODELS.values(), tinfoil_ws.SPEC]:
        assert not hasattr(spec, "release_lines")


def test_any_listed_line_passes_on_the_same_checks():
    # the plain line's v0.0.4 is the latest of its line: no pin refuses it any more (it has a built-in floor in
    # the tests' table, so it is not asked about either)
    doc, nonce = deepseek("v0.0.4")
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, line_svc(doc, REAL, flagged="v0.0.10+b200"))
    assert "v0.0.4 is the latest release" in latest_check(v).detail and not v.new_line


def test_a_pinned_line_the_rest_of_the_repo_left_behind_is_still_accepted():
    # no time limit: the other lines moved on 61 days ago, but the plain line's latest is still listed
    doc, nonce = deepseek("v0.0.4")
    releases = [entry("v0.0.12+b300", age=DAY), entry("v0.0.4", age=62 * DAY)]
    v = tfa.verify_document(doc, nonce, "h.example", PLAIN, line_svc(doc, releases, flagged="v0.0.12+b300"))
    assert "v0.0.4 is the latest release" in latest_check(v).detail and not latest_check(v).warn


@pytest.mark.parametrize("tag", ["v0.0.10+b300", "v0.0.10+b300-throughput"])
def test_a_formerly_unpinned_line_is_accepted(tag):
    doc, nonce = deepseek(tag)
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, line_svc(doc, REAL))
    assert f"{tag} is the latest release" in latest_check(v).detail and v.gpus == 8
    assert releasefloor.floor(REPO, releasefloor.line(tag)) == tag


def test_a_line_with_no_listed_release_is_refused():
    msg = refusal(REAL_SPEC, "v0.0.10+b201", REAL)
    assert "latest release" in msg


def test_a_line_15_days_behind_another_pinned_line_is_accepted():
    doc, nonce = deepseek("v0.0.10+b200")
    releases = [entry("v0.0.12+b300", age=DAY), entry("v0.0.11+b300", age=10 * DAY), entry("v0.0.10+b200", age=16 * DAY)]
    v = tfa.verify_document(doc, nonce, "h.example", B200_B300, line_svc(doc, releases))
    assert "v0.0.10+b200 is the latest release" in latest_check(v).detail


def test_the_same_list_passes_when_the_line_ahead_is_not_pinned():
    doc, nonce = deepseek("v0.0.10+b200")
    releases = [entry("v0.0.12+b300", age=DAY), entry("v0.0.11+b300", age=10 * DAY), entry("v0.0.10+b200", age=16 * DAY)]
    v = tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, releases))
    assert "v0.0.10+b200 is the latest release" in latest_check(v).detail


def test_a_new_unpinned_throughput_release_tomorrow_does_not_refuse_deepseek():
    # the case that prompted the old time bounds: +b200 sat 12 days behind +b300-throughput, and one more
    # throughput release would have put it past them; other lines never matter now
    doc, nonce = deepseek("v0.0.10+b200")
    tomorrow = entry("v0.0.11+b300-throughput", age=H)
    v = tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, [tomorrow] + REAL))
    assert "v0.0.10+b200 is the latest release" in latest_check(v).detail


def test_a_line_that_briefly_skips_a_version_is_accepted():
    # b200 has no v0.0.11; the b300 line moved on 5 days ago
    doc, nonce = deepseek("v0.0.10+b200")
    releases = [entry("v0.0.11+b300", age=DAY), entry("v0.0.10+b300", age=6 * DAY), entry("v0.0.10+b200", age=6 * DAY)]
    v = tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, releases))
    assert "v0.0.10+b200 is the latest release" in latest_check(v).detail


def test_a_missing_publication_time_does_not_matter():
    doc, nonce = deepseek("v0.0.10+b200")
    releases = [entry("v0.0.11+b300", age=DAY), {**entry("v0.0.10+b200"), "published_at": None}]
    v = tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, releases))
    assert latest_check(v).ok


REAL_LISTS = json.loads((FIX / "releases-2026-11-13.json").read_text())


@pytest.mark.parametrize("model, line, top", [("deepseek-v4-1-flash", "b200", "v0.0.10+b200"),
                                             ("gemma4-31b", "", "v0.0.31"), ("glm-5-3", "", "v0.0.10")])
def test_the_real_release_lists_are_accepted(model, line, top):
    spec = tb.MODELS[model]
    http = listing(REAL_LISTS[spec.repo])
    like = "v0.0.1" + (f"+{line}" if line else "")
    rel = provenance.latest_line_release(spec.repo, like, http)
    chain = provenance.line_releases(spec.repo, rel.tag, http)
    assert rel.tag == top == chain[0].tag
    assert all(releasefloor.line(r.tag) == line for r in chain)
    from conftest import REAL_BUILTIN_FLOORS
    floor = REAL_BUILTIN_FLOORS[spec.repo][line]  # the shipped floor is a listed release, at or below the top
    assert floor in [r.tag for r in chain]


# --- an unreadable "latest" tag fails closed ---------------------------------------------------------

@pytest.mark.parametrize("flagged", ["latest", "v0.0.10+b200+x", "v1.0.0-rc1"])
def test_an_unparsable_latest_tag_is_refused_not_replaced_by_the_list(flagged):
    doc, nonce = deepseek("v0.0.4")
    svc = line_svc(doc, [entry("v0.0.4", age=DAY)], flagged=flagged)
    asked = []

    def unavailable(*a):  # the flag is asked only when GitHub could not answer the line's list
        raise provenance.GitHubUnavailable("rate-limited")
    svc.plain_line_release = unavailable
    svc.latest_line_release = lambda *a: asked.append(a)  # must never be reached
    with pytest.raises(tfa.AttestationFailed, match="unrecognised release tag format"):
        tfa.verify_document(doc, nonce, "h.example", PLAIN, svc)
    assert asked == []


# --- paging the release list -----------------------------------------------------------------------

def paged(pages):
    def handler(request):
        return httpx.Response(200, json=pages.get(request.url.params["page"], []),
                              headers={"date": email.utils.formatdate(NOW, usegmt=True)})
    return gh({"api.github.com": handler})


def test_the_whole_list_is_read_and_sorted_by_version():
    # the line's top and previous release are listed late and out of order; newest-first is not relied on
    filler = [entry(f"v0.0.{i}+b300", age=i * H) for i in range(100)]
    pages = {"1": [entry("v0.0.5+b200")] + filler[:99], "2": [entry("v0.0.7+b200")] + filler[99:] + [
        entry("v0.0.9+b200", age=2 * DAY)] + [entry(f"v0.0.{i}+x", age=DAY) for i in range(97)],
        "3": [entry("v0.0.8+b200", age=3 * DAY)]}
    http, seen = paged(pages)
    assert provenance.latest_line_release(REPO, "v0.0.1+b200", http).tag == "v0.0.9+b200"
    assert [r.tag for r in provenance.line_releases(REPO, "v0.0.9+b200", http)][:2] == ["v0.0.9+b200", "v0.0.8+b200"]
    assert seen.count("api.github.com") == 6


def test_a_list_past_the_page_cap_fails_closed():
    full = [entry(f"v0.0.{i}+x") for i in range(100)]
    http, seen = paged({str(n): full for n in range(1, 20)})
    with pytest.raises(provenance.ProvenanceError, match="runs past 1000 releases"):
        provenance.latest_line_release(REPO, "v0.0.1+b200", http)
    with pytest.raises(provenance.ProvenanceError, match="runs past 1000 releases"):
        provenance.line_releases(REPO, "v0.0.1", http)
    assert len(seen) == 20


# --- the GPU count is pinned per release line ------------------------------------------------------

def b200_document(n_gpus=4, shape_gpus=4, config=None):
    """The deepseek TDX document as the real v0.0.10+b200 release: its signed deployment (vm_shape 4 GPUs,
    config gpus: 4), with the measurement registers the offline quote carries and n_gpus GPU evidence items."""
    doc, nonce = deepseek("v0.0.10+b200")
    de = json.loads(base64.b64decode(doc["device_evidence"]))
    de["items"] = de["items"][:n_gpus]
    rebind_tdx(doc, nonce, de=json.dumps(de).encode())
    real = json.loads((FIX / "deployments" / "confidential-deepseek-v4-1-flash-v0.0.10+b200.json").read_text())
    assert real["vm_shape"] == {"cpus": 32, "memory_mb": 524288, "gpus": 4, "disks": 4}

    def swap(p):
        tdx_m, snp_m = p["tdx_measurement"], p["snp_measurement"]
        p.clear()
        p.update(real, tdx_measurement=tdx_m, snp_measurement=snp_m)
        p["vm_shape"] = {**real["vm_shape"], "gpus": shape_gpus}
        if config is not None:
            config(p)
    edit_statement(doc, "code", swap)
    return doc, nonce


def gpu_svc(doc):
    return line_svc(doc, [entry("v0.0.10+b200", age=DAY)])


def test_the_real_b200_release_passes_on_four_gpus():
    doc, nonce = b200_document()
    v = tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, gpu_svc(doc))
    assert v.gpus == 4 and v.tag == "v0.0.10+b200" and all(c.ok for c in v.checks)


def test_a_b200_enclave_on_eight_gpus_is_refused_even_when_its_release_says_eight():
    doc, nonce = b200_document(n_gpus=8, shape_gpus=8)
    with pytest.raises(tfa.HostNotAccepted) as e:
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, gpu_svc(doc))
    # the measured config still says 4: the GPU counts disagree, so this host is refused (another may serve)
    assert "the enclave's config asks for '4' GPUs, but its signed vm_shape and evidence say 8" in str(e.value)


def test_evidence_that_disagrees_with_the_signed_shape_is_refused():
    doc, nonce = b200_document(n_gpus=8, shape_gpus=4)
    with pytest.raises(tfa.AttestationFailed, match="8 GPU evidence items, but the signed release expects 4 GPUs"):
        tfa.verify_document(doc, nonce, "h.example", REAL_SPEC, gpu_svc(doc))


def test_each_line_has_the_count_its_release_says_consistently():
    # the 8-GPU v0.0.3 document under a spec whose hint says 4: the hint gates nothing, consistency does
    doc, nonce = deepseek("v0.0.3")
    spec = tfa.ModelSpec(DEEPSEEK.model, REPO, gpus=4)
    v = tfa.verify_document(doc, nonce, "h.example", spec, line_svc(doc, [entry("v0.0.3", age=DAY)], flagged="v0.0.3"))
    assert v.gpus == 8


def test_an_older_listed_release_of_the_line_is_accepted_two_releases_back():
    doc, nonce = deepseek("v0.0.7+b200")
    v = tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, REAL))
    c = latest_check(v)
    assert c.ok and c.warn and c.detail.startswith("v0.0.7+b200 is an older release, still listed; the latest is "
                                                   "v0.0.10+b200")
    assert releasefloor.floor(REPO, "b200") == "v0.0.7+b200" and releasefloor.floor(REPO, "b300") is None


def test_a_withdrawn_release_of_the_line_is_refused_with_nobody_to_ask():
    # v0.0.9+b300-throughput is listed, but v0.0.9+b200 is not: another line's tag never stands in for it
    doc, nonce = deepseek("v0.0.9+b200")
    with pytest.raises(tfa.AttestationFailed, match=r"The provider has withdrawn release v0\.0\.9\+b200 .*Newer "
                                                    r"release v0\.0\.10\+b200 exists"):
        tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, REAL))


def test_a_fresh_release_of_another_line_gives_no_grace():
    # v0.0.11+b300 is a minute old, but the b200 enclave's line has nothing newer than what it runs
    doc, nonce = deepseek("v0.0.10+b200")
    v = tfa.verify_document(doc, nonce, "h.example", B200,
                            line_svc(doc, [entry("v0.0.11+b300", age=60), entry("v0.0.10+b200", age=2 * DAY)]))
    assert not latest_check(v).warn and "v0.0.10+b200 is the latest release" in latest_check(v).detail


def test_a_lookup_that_answers_with_another_line_is_refused():
    doc, nonce = deepseek("v0.0.10+b200")
    svc = services(doc)
    svc.latest_line_release = lambda repo, like, http: provenance.Release("v0.0.11+b300", None, "api.github.com")
    with pytest.raises(tfa.AttestationFailed, match="refusing to compare release lines"):
        tfa.verify_document(doc, nonce, "h.example", B200, svc)


def test_another_lines_floor_neither_blocks_nor_admits():
    releasefloor.record(REPO, "v0.0.99")
    releasefloor.record(REPO, "v0.0.99+b300")
    doc, nonce = deepseek("v0.0.10+b200")
    v = tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, REAL))
    assert latest_check(v).ok
    releasefloor.record(REPO, "v0.0.11+b200")  # but the line's own floor refuses a rollback
    with pytest.raises(tfa.AttestationFailed, match="already seen running v0.0.11\\+b200"):
        tfa.verify_document(doc, nonce, "h.example", B200, line_svc(doc, REAL))
