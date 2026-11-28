"""Which releases an enclave may run (user decision 2026-11-19; attestation/tinfoil.py, docs/PRIVACY-AUDIT.md).

No time limit: a stable release that is still in the provider's release list, in a pinned line, and not below the
built-in floor (attestation/builtin_floors.py) or the highest release seen in use here (releasefloor) is accepted,
the latest one in green and any other in yellow. A signed release missing from the list was withdrawn: it is never
accepted on its own; the user is asked once per component and release per run (backends/tinfoil.py
WithdrawnPolicy), only after every other check passed, and without a terminal (-p) it is refused with the warning.
"""
from __future__ import annotations

import io

import httpx
import pytest

from conftest import floors
from shh_code.agent import OLDER_NOTE, VERIFIED_HEAD, WITHDRAWN_HEAD, Agent
from shh_code.attestation import builtin_floors, provenance, releasefloor, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import AttestationReport, Check, ResponseVerification
from shh_code.permissions import Permissions
from shh_code.ui import UI
from test_agent_native import NativeBackend
from test_tinfoil_attestation import DEEPSEEK, GLM, _rel, expect_fail, gh, load, services

GH = "api.github.com"
PROXY = "github-proxy.tinfoil.sh"


def list_svc(doc, *, latest="v0.0.8", listed=("v0.0.8", "v0.0.7"), digest=None, src=GH, list_src=None, flagged=()):
    """The glm enclave runs v0.0.7. GitHub's latest is `latest`; the line's release list holds `listed`, and
    shows `flagged` as prereleases."""
    svc = services(doc)
    svc.latest_release = lambda repo, http: provenance.Release(latest, None, src)
    asked = []

    def line(repo, top, http):
        asked.append((repo, top))
        out = [provenance.Release(t, digest if t == "v0.0.7" else None, list_src or src) for t in listed]
        out[0].prereleases = tuple(flagged)
        return out
    svc.line_releases = line
    svc.asked = asked
    return svc


def latest_check(v):
    return next(c for c in v.checks if c.name == "latest release")


def verify(doc, nonce, svc, spec=GLM):
    return tfa.verify_document(doc, nonce, "h.example", spec, svc)


def withdrawn_text(tag, component, successor=None, **kw):
    return tfa.Withdrawn(component, tag, successor, **kw).text


GLM_COMPONENT = f"glm-5-3 ({GLM.repo})"


def _no_chain(product):
    """A CPU attestation step that fails (the glm document is SEV-SNP: AMD's chain cannot be had)."""
    raise ValueError("no AMD chain")


# --- listed releases: no time limit ---------------------------------------------------------------

def test_the_latest_release_passes_in_green_without_reading_the_list():
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, latest="v0.0.7")
    v = verify(doc, nonce, svc)
    assert not latest_check(v).warn and not v.grace and svc.asked == []
    assert "v0.0.7 is the latest release" in latest_check(v).detail


def test_an_older_listed_release_is_accepted_in_yellow_however_many_came_after():
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, latest="v0.0.10", listed=("v0.0.10", "v0.0.9", "v0.0.8", "v0.0.7"))
    v = verify(doc, nonce, svc)
    c = latest_check(v)
    assert c.ok and c.warn and c.detail.startswith("v0.0.7 is an older release, still listed; the latest is v0.0.10")
    assert v.grace and not v.withdrawn and svc.asked == [(GLM.repo, "v0.0.10")]
    assert all(x.ok for x in v.checks) and [x.name for x in v.checks if x.warn] == ["latest release"]


def test_no_publication_dates_are_needed():
    doc, nonce = load("v3_snp_glm")  # list_svc gives the listed releases no published_at at all
    v = verify(doc, nonce, list_svc(doc))
    assert latest_check(v).ok


def test_back_to_back_platform_releases_no_longer_lock_enclaves_out():
    """2026-11-13: platform-v0.1.13 (11-12 23:13Z) and v0.1.14 (11-13 01:51Z) came out back to back while the
    enclaves ran v0.1.12. The old one-release, 24 h rule refused them as soon as v0.1.14 appeared; v0.1.12 is
    still listed, so it is accepted, then and three days later alike."""
    rel = [_rel("platform-v0.1.14", "14" * 32, published_at="2026-11-13T01:51:00Z"),
           _rel("platform-v0.1.13", "13" * 32, published_at="2026-11-12T23:13:00Z"),
           _rel("platform-v0.1.12", "12" * 32, published_at="2026-11-09T10:00:00Z")]
    http, _ = gh({GH: httpx.Response(200, json=rel)})
    latest = provenance.latest_series_release(tfa.PLATFORM_REPO, tfa.PLATFORM_TAG_PREFIX, tfa.PLATFORM_ASSET, http)
    assert [r.tag for r in latest.series] == ["platform-v0.1.13", "platform-v0.1.12"]
    pending: list = []
    detail = tfa._listed("platform-v0.1.12", "12" * 32, latest, [latest, *latest.series], "the enclave platform",
                         pending, asset=tfa.PLATFORM_ASSET)
    assert detail == "platform-v0.1.12 is an older release, still listed; the latest is platform-v0.1.14"
    assert pending == []


def test_a_prerelease_or_draft_does_not_count_as_listed():
    http, _ = gh({GH: httpx.Response(200, json=[
        {"tag_name": "v0.0.9", "draft": False, "prerelease": False, "body": ""},
        {"tag_name": "v0.0.8", "draft": False, "prerelease": True, "body": ""},
        {"tag_name": "v0.0.7", "draft": True, "prerelease": False, "body": ""}])})
    assert [r.tag for r in provenance.line_releases("o/r", "v0.0.9", http)] == ["v0.0.9"]


def test_a_listed_release_with_another_digest_is_refused():
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, list_svc(doc, digest="00" * 32), "latest release",
                "release v0.0.7 names a different digest than the enclave")


def test_latest_and_list_from_different_sources_are_refused():
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, list_svc(doc, list_src=PROXY), "latest release", "came from different sources")


def test_a_list_that_disagrees_about_the_latest_is_refused():
    http, _ = gh({GH: httpx.Response(200, json=[_code("v0.0.10"), _code("v0.0.9")])})
    with pytest.raises(provenance.ProvenanceError, match="disagrees about the latest release"):
        provenance.line_releases("o/r", "v0.0.9", http)


def _code(tag, **kw):
    return {"tag_name": tag, "draft": False, "prerelease": False, "body": f"Digest: `{'ab' * 32}`", **kw}


def test_the_list_is_ordered_by_version_not_position():
    http, _ = gh({GH: httpx.Response(200, json=[_code("v0.1.0"), _code("v0.0.9"), _code("v0.0.10")])})
    assert [r.tag for r in provenance.line_releases("o/r", "v0.1.0", http)] == ["v0.1.0", "v0.0.10", "v0.0.9"]


def test_network_errors_reading_the_list_fail_closed():
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc)
    svc.http, _ = gh({GH: httpx.Response(503), PROXY: httpx.Response(502)})
    svc.line_releases = provenance.line_releases
    expect_fail(doc, nonce, GLM, svc, "latest release", "could not look up the release list")


# --- withdrawn releases ---------------------------------------------------------------------------

def test_withdrawn_with_a_newer_release_is_refused_with_nobody_to_ask():
    doc, nonce = load("v3_snp_glm")
    with pytest.raises(tfa.AttestationFailed) as e:
        verify(doc, nonce, list_svc(doc, listed=("v0.0.8", "v0.0.6")))
    assert str(e.value) == (
        f"The provider has withdrawn release v0.0.7 of {GLM_COMPONENT}, which this enclave still runs. Providers "
        "withdraw a release when it is broken or has a security problem; we can't tell which. Newer release v0.0.8 "
        "exists, but the provider hasn't switched to it yet. Your messages would still be encrypted to this enclave, "
        "but you'd be relying on software its own maker has pulled.")
    assert e.value.checks[-1].name == "withdrawn release" and not e.value.checks[-1].ok
    assert all(c.ok for c in e.value.checks[:-1]) and releasefloor.floor(GLM.repo) is None


def test_withdrawn_without_a_newer_release():
    doc, nonce = load("v3_snp_glm")  # v0.0.7 was the newest and was pulled: the list now ends at v0.0.6
    with pytest.raises(tfa.AttestationFailed) as e:
        verify(doc, nonce, list_svc(doc, latest="v0.0.6", listed=("v0.0.6",)))
    assert str(e.value) == withdrawn_text("v0.0.7", GLM_COMPONENT)
    assert "There is no newer release yet." in str(e.value)


def test_withdrawn_is_asked_only_after_every_other_check_passed():
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, listed=("v0.0.8",))
    asked = []
    svc.withdrawn = lambda w: asked.append(w) or True
    v = verify(doc, nonce, svc)
    assert asked == [tfa.Withdrawn(GLM_COMPONENT, "v0.0.7", "v0.0.8", repo=GLM.repo)]
    assert v.checks[-1].name == "withdrawn release" and v.checks[-1].warn
    assert v.checks[-1].detail == f"{GLM_COMPONENT}: v0.0.7 was withdrawn by the provider; continued at the user's answer"
    assert v.withdrawn == (f"v0.0.7 of {GLM_COMPONENT}",) and v.older == ()
    # a later check that fails means no question at all
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, listed=("v0.0.8",))
    svc.amd_chain = _no_chain
    asked.clear()
    svc.withdrawn = lambda w: asked.append(w) or True
    with pytest.raises(tfa.AttestationFailed):
        verify(doc, nonce, svc)
    assert asked == []


def test_withdrawn_declined_is_refused_and_raises_no_floor():
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, listed=("v0.0.8",))
    svc.withdrawn = lambda w: False
    with pytest.raises(tfa.AttestationFailed, match="The provider has withdrawn release v0.0.7"):
        verify(doc, nonce, svc)
    assert releasefloor.floor(GLM.repo) is None


def test_withdrawn_platform_endorsements_are_asked_about_as_the_platform():
    doc, nonce = load("v3_tdx_deepseek")
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    svc = services(doc)
    svc.latest_platform = lambda http, tag: provenance.Release("platform-v0.1.3", "ee" * 32, GH)
    asked = []
    svc.withdrawn = lambda w: asked.append(w) or True
    verify(doc, nonce, svc, DEEPSEEK)
    assert asked == [tfa.Withdrawn(f"the enclave platform ({tfa.PLATFORM_REPO})", plat["tag"], "platform-v0.1.3",
                                   repo=tfa.PLATFORM_REPO)]
    # the platform was accepted on the answer, so its floor stays put; the code's listed release still raises its own
    code = next(c["data"] for c in doc["collateral"] if c["id"] == "code")
    assert releasefloor.floor(tfa.PLATFORM_REPO) is None
    assert releasefloor.floor(DEEPSEEK.repo, releasefloor.line(code["tag"])) == code["tag"]


def test_a_release_accepted_on_the_answer_raises_no_floor_so_a_rollback_still_passes():
    """Tinfoil pulls v0.0.7 and rolls the enclave back to v0.0.6, the listed release before it. Had the yes to
    v0.0.7 raised the local floor, that rollback would be refused."""
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, latest="v0.0.6", listed=("v0.0.6",))
    svc.withdrawn = lambda w: True
    v = verify(doc, nonce, svc)
    assert v.withdrawn and releasefloor.floor(GLM.repo) is None
    releasefloor.check(GLM.repo, "v0.0.6")  # the rollback: no RollbackError
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    assert releasefloor.floor(tfa.PLATFORM_REPO) == plat["tag"]  # the platform was listed: its floor rose
    # whereas a release accepted because it is listed does raise the floor
    doc, nonce = load("v3_snp_glm")
    verify(doc, nonce, list_svc(doc, latest="v0.0.7", listed=("v0.0.7",)))
    with pytest.raises(releasefloor.RollbackError):
        releasefloor.check(GLM.repo, "v0.0.6")


def test_a_stable_tag_flagged_as_prerelease_is_not_called_withdrawn():
    doc, nonce = load("v3_snp_glm")
    with pytest.raises(tfa.AttestationFailed) as e:
        verify(doc, nonce, list_svc(doc, listed=("v0.0.8", "v0.0.6"), flagged=("v0.0.7",)))
    text = str(e.value)
    assert text == withdrawn_text("v0.0.7", GLM_COMPONENT, "v0.0.8", prerelease=True)
    assert text.startswith(f"Release v0.0.7 of {GLM_COMPONENT}, which this enclave runs, isn't in the provider's "
                           "list of stable releases: it is marked as a prerelease.")
    assert "withdrawn" not in text and "Newer release v0.0.8 exists" in text
    latest = next(c for c in e.value.checks if c.name == "latest release")
    assert latest.detail.startswith("v0.0.7 isn't in the provider's list of stable releases (marked as a prerelease)")
    # asked like a withdrawn one; a yes notes it as a prerelease
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, listed=("v0.0.8",), flagged=("v0.0.7",))
    svc.withdrawn = lambda w: w.prerelease
    v = verify(doc, nonce, svc)
    assert v.withdrawn == (f"v0.0.7 of {GLM_COMPONENT} (marked as a prerelease)",)
    assert "is marked as a prerelease; continued at the user's answer" in v.checks[-1].detail
    assert releasefloor.floor(GLM.repo) is None


def test_the_release_list_reports_prerelease_flagged_tags_of_the_line():
    http, _ = gh({GH: httpx.Response(200, json=[
        {"tag_name": "v0.0.9", "draft": False, "prerelease": False, "body": ""},
        {"tag_name": "v0.0.8", "draft": False, "prerelease": True, "body": ""},
        {"tag_name": "v0.0.8+b200", "draft": False, "prerelease": True, "body": ""},
        {"tag_name": "v0.0.7", "draft": True, "prerelease": True, "body": ""}])})
    chain = provenance.line_releases("o/r", "v0.0.9", http)
    assert [r.tag for r in chain] == ["v0.0.9"] and chain[0].prereleases == ("v0.0.8",)


def test_a_withdrawn_release_below_a_floor_is_refused_without_asking(monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({GLM.repo: {"": "v0.0.8"}}))
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, latest="v0.0.9", listed=("v0.0.9",))
    svc.withdrawn = lambda w: pytest.fail("asked about a release below the floor")
    expect_fail(doc, nonce, GLM, svc, "latest release", "older than v0.0.8")


# --- the floors -----------------------------------------------------------------------------------

def test_the_built_in_floor_refuses_older_releases(monkeypatch):
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({GLM.repo: {"": "v0.0.8"}}))
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, list_svc(doc), "latest release",
                f"this enclave runs v0.0.7, older than v0.0.8, the oldest release of {GLM.repo} this version of "
                "shh-code accepts; rejected")
    monkeypatch.setattr(builtin_floors, "FLOORS", floors({GLM.repo: {"": "v0.0.7", "b200": "v0.0.99+b200"}}))
    doc, nonce = load("v3_snp_glm")
    assert latest_check(verify(doc, nonce, list_svc(doc))).ok  # at the floor, and other lines' floors don't count


def test_the_built_in_floor_holds_for_the_platform(monkeypatch):
    doc, nonce = load("v3_tdx_deepseek")
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    major, minor, patch = releasefloor.version(plat["tag"])
    monkeypatch.setattr(builtin_floors, "FLOORS",
                        floors({tfa.PLATFORM_REPO: {"": f"platform-v{major}.{minor}.{patch + 1}"}}))
    expect_fail(doc, nonce, DEEPSEEK, services(doc), "platform endorsements (Sigstore)",
                "the oldest release of tinfoilsh/cvmimage this version of shh-code accepts")


def test_a_model_line_without_a_built_in_floor_is_asked_about_and_the_platform_is_refused(monkeypatch):
    # a model line with no built-in floor is new to this install: trusted on first use, but only at the user's
    # yes (nobody to ask: refused, and another host may serve); the platform without one is a hard stop
    monkeypatch.setattr(builtin_floors, "FLOORS", {tfa.PLATFORM_REPO: {"": "platform-v0.0.0"}})
    doc, nonce = load("v3_snp_glm")
    with pytest.raises(tfa.NewLineRefused) as e:
        tfa.verify_document(doc, nonce, "h.example", GLM, list_svc(doc, latest="v0.0.7"))
    assert e.value.checks[-1].name == "new release line" and releasefloor.floor(GLM.repo) is None
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, latest="v0.0.7")
    svc.new_line = lambda nl: True
    v = tfa.verify_document(doc, nonce, "h.example", GLM, svc)
    assert v.new_line == "vX.Y.Z" and releasefloor.floor(GLM.repo) == "v0.0.7"
    monkeypatch.setattr(builtin_floors, "FLOORS", {GLM.repo: {"": "v0.0.1"}})
    releasefloor.reset()
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, list_svc(doc, latest="v0.0.7"), "platform endorsements (Sigstore)",
                f"no built-in release floor for {tfa.PLATFORM_REPO}")
    assert releasefloor.floor(GLM.repo) is None


def test_the_shipped_table_covers_every_repo_with_lines_that_parse():
    from conftest import REAL_BUILTIN_FLOORS
    from shh_code.web import tinfoil_ws as tw

    for spec in [*tb.MODELS.values(), tw.SPEC]:
        assert REAL_BUILTIN_FLOORS[spec.repo]  # at least the line each model was live on at release time
        for line, tag in REAL_BUILTIN_FLOORS[spec.repo].items():
            assert releasefloor.line(tag) == line
    assert REAL_BUILTIN_FLOORS[tfa.PLATFORM_REPO][""].startswith(tfa.PLATFORM_TAG_PREFIX)
    assert releasefloor.version(REAL_BUILTIN_FLOORS[tfa.PLATFORM_REPO][""]) >= releasefloor.version(
        tfa.PLATFORM_MIN_TAG)


def test_the_local_floor_is_the_release_seen_in_use_not_the_newest_listed():
    doc, nonce = load("v3_snp_glm")
    verify(doc, nonce, list_svc(doc, latest="v0.0.10", listed=("v0.0.10", "v0.0.7")))
    assert releasefloor.floor(GLM.repo) == "v0.0.7"
    plat = next(c["data"] for c in doc["collateral"] if c["id"] == "platform")
    assert releasefloor.floor(tfa.PLATFORM_REPO) == plat["tag"]
    # a newer release appearing never moves it past what the enclave runs
    doc, nonce = load("v3_snp_glm")
    assert latest_check(verify(doc, nonce, list_svc(doc, latest="v0.0.11", listed=("v0.0.11", "v0.0.7")))).ok
    # but once an enclave was seen on a newer release, going back is a rollback
    releasefloor.record(GLM.repo, "v0.0.9")
    doc, nonce = load("v3_snp_glm")
    expect_fail(doc, nonce, GLM, list_svc(doc, latest="v0.0.11", listed=("v0.0.11", "v0.0.9", "v0.0.7")),
                "latest release", "an enclave was already seen running v0.0.9")


def test_a_failed_attestation_raises_no_floor():
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, latest="v0.0.7")
    svc.amd_chain = _no_chain
    with pytest.raises(tfa.AttestationFailed):
        verify(doc, nonce, svc)
    assert releasefloor.floor(GLM.repo) is None


# --- the question: once per component and release, yes/no only, never --yes -------------------------

def test_the_policy_asks_once_per_component_and_release():
    policy = tb.WithdrawnPolicy()
    asked = []
    policy.asker = lambda text: asked.append(text) or True
    w = tfa.Withdrawn("glm-5-3 (o/r)", "v0.0.7", None)
    assert policy.decide(w) and policy.decide(w) and len(asked) == 1
    assert policy.decide(tfa.Withdrawn("glm-5-3 (o/r)", "v0.0.6", None)) and len(asked) == 2
    assert policy.decide(tfa.Withdrawn("the enclave platform (x)", "v0.0.7", None)) and len(asked) == 3
    policy.asker = lambda text: asked.append(text) or False
    assert policy.decide(w)  # the answer stands for the run
    w2 = tfa.Withdrawn("glm-5-3 (o/r)", "v0.0.5", None)
    assert not policy.decide(w2) and not policy.decide(w2) and len(asked) == 4


def test_the_policy_refuses_with_nobody_to_ask_and_when_silent():
    policy = tb.WithdrawnPolicy()
    w = tfa.Withdrawn("c", "v0.0.7", None)
    assert not policy.decide(w)
    policy.asker = lambda text: True
    with policy.silent():
        assert not policy.decide(w)  # silent: nothing asked, nothing remembered
    assert policy.answers == {} and policy.decide(w)


def test_clones_share_the_answers_so_sub_agents_and_model_switches_are_not_asked_again():
    backend = tb.TinfoilBackend("k", http=httpx.Client(), incognito=True)
    try:
        assert backend.clone().withdrawn is backend.withdrawn
    finally:
        backend.close()


def test_the_question_is_yes_no_and_yes_flag_does_not_answer_it():
    from shh_code.cli import _ask_withdrawn_with

    prompts = []
    shown = io.StringIO()
    perms = Permissions(interactive=True, auto_yes=True, input_fn=lambda q: prompts.append(q) or "n", out=shown)
    backend = tb.TinfoilBackend("k", http=httpx.Client(), incognito=True)
    try:
        _ask_withdrawn_with(backend, perms)
        w = tfa.Withdrawn("glm-5-3 (o/r)", "v0.0.7", "v0.0.8")
        assert backend.withdrawn.decide(w) is False
        assert len(prompts) == 1 and "The provider has withdrawn release v0.0.7" in shown.getvalue() + prompts[0]
        assert prompts[0].rstrip().endswith("Continue anyway? [y]es / [n]o:") and "always" not in prompts[0]
        answers = iter(["always", "y"])
        perms.input_fn = lambda q: next(answers)  # "always" is not an answer here: it asks again
        assert backend.withdrawn.decide(tfa.Withdrawn("glm-5-3 (o/r)", "v0.0.6", None)) is True
        assert perms.always == set()
    finally:
        backend.close()


def test_without_a_terminal_the_withdrawn_release_is_refused_with_the_warning():
    from shh_code.cli import _ask_withdrawn_with

    backend = tb.TinfoilBackend("k", http=httpx.Client(), incognito=True)
    try:
        _ask_withdrawn_with(backend, Permissions(interactive=False, auto_yes=True))
        assert backend.withdrawn.decide(tfa.Withdrawn("c", "v0.0.7", None)) is False
    finally:
        backend.close()


def test_the_backend_wires_its_policy_into_the_attestation(monkeypatch):
    doc, nonce = load("v3_snp_glm")
    svc = list_svc(doc, listed=("v0.0.8",))
    backend = tb.TinfoilBackend("k", http=httpx.Client(), incognito=True, services=lambda http: svc)
    try:
        backend.withdrawn.asker = lambda text: True
        seen = {}

        def fake_verify(doc_, nonce_, host, spec, svc_):
            seen["withdrawn"] = svc_.withdrawn
            raise tfa.AttestationFailed("stop here", [])
        monkeypatch.setattr(tfa, "verify_document", fake_verify)
        monkeypatch.setattr(backend, "_http", httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=doc))))
        with pytest.raises(Exception, match="stop here"):
            backend._attest_host("glm-5-3", tb.MODELS["glm-5-3"], "x.tinfoil.containers.tinfoil.dev", "attest")
        assert seen["withdrawn"] == backend.withdrawn.decide
    finally:
        backend.close()


# --- what the user sees ---------------------------------------------------------------------------

class TTY(io.StringIO):
    def isatty(self):
        return True


class GraceBackend(NativeBackend):
    def chat_stream(self, messages, **kw):
        yield from super().chat_stream(messages, **kw)
        if self._last is not None:
            self._last = ResponseVerification(True, True, [Check("aead", True)],
                                              release_grace="o/r: v1.0.0 is an older release, still listed")


def test_status_line_is_green_on_an_older_listed_release_with_a_dim_note():
    out = TTY()
    agent = Agent(GraceBackend([("hi", [], None)]), Permissions(interactive=False),
                  UI(out=out, err=TTY(), color=True, markdown=False))
    agent.run_turn("go")
    line = next(ln for ln in out.getvalue().splitlines() if VERIFIED_HEAD in ln)
    assert line.startswith(f"\033[32m{VERIFIED_HEAD}\033[0m\033[2m 1 response · {OLDER_NOTE} · ")
    assert "\033[33m" not in line


class WithdrawnBackend(GraceBackend):
    def chat_stream(self, messages, **kw):
        yield from super().chat_stream(messages, **kw)
        if self._last is not None:
            self._last = ResponseVerification(True, True, [Check("aead", True)],
                                              release_grace="o/r: v1.0.1 was withdrawn",
                                              release_withdrawn="o/r v1.0.1 (withdrawn)")


def test_status_line_is_yellow_on_an_accepted_withdrawn_release():
    out = TTY()
    agent = Agent(WithdrawnBackend([("hi", [], None)]), Permissions(interactive=False),
                  UI(out=out, err=TTY(), color=True, markdown=False))
    agent.run_turn("go")
    line = next(ln for ln in out.getvalue().splitlines() if WITHDRAWN_HEAD in ln)
    assert line.startswith(f"\033[33m{WITHDRAWN_HEAD}\033[0m\033[2m 1 response")
    assert OLDER_NOTE not in line


def test_attest_output_shows_the_withdrawn_answer():
    from shh_code.cli import print_attestation
    out = TTY()
    report = AttestationReport("tinfoil", "m", "Tinfoil", "", checks=[
        Check("latest release", True, "v1.0.0 is not in the release list (withdrawn by the provider)", warn=True),
        Check("withdrawn release", True, "m (o/r): v1.0.0 was withdrawn by the provider; continued at the user's "
              "answer", warn=True)], limits=[tb.WITHDRAWN_LIMIT])
    print_attestation(UI(out=out, err=TTY(), color=True, markdown=False), report)
    text = " ".join(out.getvalue().split())  # a terminal wraps the check's long line at word boundaries
    assert "withdrawn release: m (o/r): v1.0.0 was withdrawn by the provider; continued at the user's answer" in text


def test_audit_record_keeps_the_withdrawn_answer():
    from shh_code.recorder import format_audit
    line = format_audit({"type": "audit", "turn": 1, "backend": "tinfoil", "model": "m", "release": "o/r@v1.0.0",
                         "withdrawn": "m (o/r): v1.0.0 was withdrawn by the provider; continued at the user's answer",
                         "strict": True, "strict_result": "pass", "replies_verified": 1})
    assert "withdrawn release, continued at the user's answer: m (o/r): v1.0.0" in line


def test_the_report_carries_the_withdrawn_answer_into_the_audit():
    backend = tb.TinfoilBackend("k", http=httpx.Client(), incognito=True)
    try:
        v = tfa.Verified("h", "o/r", "v1.0.0", "SEV-SNP", "d", 1, "aa" * 32, "bb" * 32,
                         grace=("o/r: v1.0.0 is not in the release list",), withdrawn=("m (o/r): v1.0.0 ...",))
        report = backend._report("glm-5-3", v)
        assert report.audit["withdrawn"] == "m (o/r): v1.0.0 ..." and tb.WITHDRAWN_LIMIT in report.limits
        assert "release_older" not in report.audit
        v = tfa.Verified("h", "o/r", "v1.0.0", "SEV-SNP", "d", 1, "aa" * 32, "bb" * 32,
                         grace=("o/r: v1.0.0 is an older release",), older=("o/r: v1.0.0 is an older release",))
        assert backend._report("glm-5-3", v).audit["release_older"] == "o/r: v1.0.0 is an older release"
    finally:
        backend.close()


def test_websearch_enclave_line_shows_an_older_release():
    from shh_code.web.webtools import enclave_line
    assert "EHBP off · x: v0.5.13 is an older release, still listed" in enclave_line(
        {"host": "websearch.tinfoil.sh", "repo": "x", "tag": "v0.5.13",
         "release_grace": "x: v0.5.13 is an older release, still listed"})


def test_no_time_based_staleness_is_left():
    for name in ("GRACE_SECONDS", "RETIRED_AFTER", "ABANDONED_AFTER", "CLOCK_SKEW_SECONDS", "_grace", "_retired"):
        assert not hasattr(tfa, name)
    assert not hasattr(provenance, "newest_release") and not hasattr(provenance, "previous_release")
    assert not hasattr(provenance, "published_time") and not hasattr(releasefloor, "first_seen")
    fields = provenance.Release.__dataclass_fields__
    assert "published_at" not in fields and "server_date" not in fields
