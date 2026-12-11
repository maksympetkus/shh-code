"""Saved attestation collateral (attestation/collateral.py, 2026-12-10): AMD's ARK and ASK ship with shh-code and
are checked on every use; AMD's CRLs and Intel's DCAP pieces are kept and reused inside the window their issuer
signed, fetched again at most once a day, and past it the user is asked (only at a terminal, never by --yes or auto
mode) whether an expired copy may be used while the issuer is down. Revocation and rollback stay hard stops.

The rules are tested on collateral.obtain() with a stand-in piece (its own tiny signed format), then end to end on
AMD's real CRLs (two generations: the fixtures from 2026-09-22, the bundled snapshot from 2026-11-24) and through
the backend's question policy. Offline."""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import os
import threading
import types

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

from shh_code.attestation import bundled_collateral, collateral, dcap, netretry, sevsnp, tinfoil as tfa
from shh_code.backends import tinfoil as tb
from shh_code.backends.base import ChecksUnavailable
from shh_code.permissions import Permissions
from test_tinfoil_attestation import FIX, load, services

DAY = 86400.0
T0 = dt.datetime(2026, 10, 6, 12, tzinfo=dt.UTC).timestamp()
KEY = "amd-crl/Turin"


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch):
    monkeypatch.setattr(netretry, "sleep", lambda s: None)


@pytest.fixture
def disk(tmp_path):
    path = tmp_path / "state" / collateral.FILE_NAME
    collateral.enable(disk=True, path=path)
    return path


# ---------------------------------------------------------------- the rules, on a stand-in piece

class Down(Exception):
    network = True
    detail = "HTTP 503"


class Wrong(Exception):
    pass


def piece(start, end, evaluation=None, sig="ok"):
    return collateral.Copy(json.dumps({"s": start, "e": end, "n": evaluation, "sig": sig}).encode())


def check(copy):
    d = json.loads(copy.body)
    if d["sig"] != "ok":
        raise Wrong("signature does not verify")
    return collateral.Checked(d["s"], d["e"], d["n"])


class Issuer:
    """The issuer's side: what it answers (a Copy, or an exception to raise) and how often it was asked."""

    def __init__(self, answer):
        self.answer, self.asked = answer, 0

    def __call__(self):
        self.asked += 1
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def get(issuer, now, *, ask=None, notes=None, key=KEY):
    def window(c):
        if not c.start <= now < c.end:
            raise Wrong("out of its window")

    def stale(end, e):
        return collateral.Stale(key, "the stand-in list", "the issuer", "something could be missed", "list", end, now)
    return collateral.obtain(key, what="stand-in list", now=now, fetch=issuer, check=check, window=window,
                             cap=4096, stale=stale, ask=ask, error=Wrong,
                             note=notes.append if notes is not None else None)


@pytest.fixture
def snapshot(monkeypatch):
    """The bundled snapshot, set per test (empty to start with)."""
    shipped: dict[str, collateral.Copy] = {}
    monkeypatch.setattr(collateral, "bundled", lambda: dict(shipped))
    return shipped


def test_inside_the_window_a_saved_copy_is_used_without_the_network_for_a_day(snapshot, disk):
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    assert get(issuer, T0).checked.end == T0 + 30 * DAY and issuer.asked == 1
    issuer.answer = Down()
    for later in (T0 + 60, T0 + 3600, T0 + DAY - 1):
        assert get(issuer, later).copy == piece(T0 - DAY, T0 + 30 * DAY)
    assert issuer.asked == 1


def test_a_saved_copy_outlives_the_process(snapshot, disk):
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    get(issuer, T0)
    collateral._mem.clear()
    collateral._attempts.clear()
    issuer.answer = Down()
    assert get(issuer, T0 + 3600).checked.start == T0 - DAY and issuer.asked == 1  # the file: no fetch
    raw = json.loads(disk.read_text())
    assert set(raw["items"]) == {KEY} and raw["attempts"] == {KEY: T0}
    assert oct(disk.stat().st_mode & 0o777) == "0o600" and oct(disk.parent.stat().st_mode & 0o777) == "0o700"


def test_the_daily_refresh_replaces_the_copy_with_a_newer_one(snapshot, disk):
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    get(issuer, T0)
    issuer.answer = piece(T0 + DAY, T0 + 31 * DAY)
    got = get(issuer, T0 + DAY + 60)
    assert issuer.asked == 2 and got.checked.start == T0 + DAY
    saved = json.loads(disk.read_text())["items"][KEY]["body"]
    assert base64.b64decode(saved) == piece(T0 + DAY, T0 + 31 * DAY).body


def test_a_failed_daily_refresh_is_ignored_with_a_note(snapshot, disk):
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    get(issuer, T0)
    issuer.answer, notes = Down(), []
    got = get(issuer, T0 + 2 * DAY, notes=notes)
    assert got.stale is None and got.checked.start == T0 - DAY and issuer.asked == 2
    assert notes == ["couldn't refresh the stand-in list (HTTP 503); the saved copy is still within its validity "
                     "window"]
    get(issuer, T0 + 2 * DAY + 3600)  # the failed attempt counts: not again within the day
    assert issuer.asked == 2


def test_a_wrong_answer_on_the_daily_refresh_is_a_hard_stop(snapshot, disk):
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    get(issuer, T0)
    issuer.answer = piece(T0, T0 + 30 * DAY, sig="forged")
    with pytest.raises(Wrong, match="signature"):
        get(issuer, T0 + 2 * DAY)


def test_past_the_window_an_answering_issuer_is_asked_and_its_copy_used(snapshot, disk):
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    get(issuer, T0)
    issuer.answer = piece(T0 + 29 * DAY, T0 + 59 * DAY)
    got = get(issuer, T0 + 30 * DAY, ask=lambda st: pytest.fail("asked although the issuer answered"))
    assert got.checked.start == T0 + 29 * DAY and got.stale is None


@pytest.mark.parametrize("answer", [piece(0, 1, sig="forged"), piece(T0, T0 + DAY), Wrong("HTTP 404")])
def test_past_the_window_a_wrong_answer_is_a_hard_stop(snapshot, disk, answer):
    get(Issuer(piece(T0 - DAY, T0 + 30 * DAY)), T0)
    with pytest.raises(Wrong):
        get(Issuer(answer), T0 + 40 * DAY, ask=lambda st: pytest.fail("asked about a wrong answer"))


def test_past_the_window_with_the_issuer_down_the_user_is_asked(snapshot, disk):
    get(Issuer(piece(T0 - DAY, T0 + 30 * DAY)), T0)
    asked = []
    got = get(Issuer(Down()), T0 + 33 * DAY, ask=lambda st: asked.append(st) or True)
    assert got.stale is asked[0] and got.checked.end == T0 + 30 * DAY
    assert asked[0].text == "the stand-in list expired 3 days ago and the issuer isn't answering; something could " \
                            "be missed."
    assert asked[0].question == "Use the old list for this session?"
    with pytest.raises(Down):
        get(Issuer(Down()), T0 + 34 * DAY, ask=lambda st: False)  # a no: the issuer-down failure, as before
    with pytest.raises(Down):
        get(Issuer(Down()), T0 + 34 * DAY, ask=None)  # no one to ask: the same


def test_with_no_copy_at_all_an_issuer_down_is_the_failure_it_always_was(snapshot, disk):
    with pytest.raises(Down):
        get(Issuer(Down()), T0, ask=lambda st: pytest.fail("asked with nothing to offer"))


def test_no_rollback_inside_the_window_the_newer_copy_is_kept(snapshot, disk):
    get(Issuer(piece(T0, T0 + 30 * DAY)), T0 + 60)
    notes = []
    got = get(Issuer(piece(T0 - 5 * DAY, T0 + 25 * DAY)), T0 + 2 * DAY, notes=notes)
    assert got.checked.start == T0 and notes == ["the issuer sent an older stand-in list than the one saved; kept "
                                                 "the saved one"]
    assert json.loads(base64.b64decode(json.loads(disk.read_text())["items"][KEY]["body"]))["s"] == T0


def test_no_rollback_past_the_window_an_older_copy_is_a_hard_stop(snapshot, disk):
    get(Issuer(piece(T0, T0 + 30 * DAY)), T0 + 60)
    with pytest.raises(Wrong, match="older stand-in list than one this install has already seen"):
        get(Issuer(piece(T0 - 5 * DAY, T0 + 60 * DAY)), T0 + 31 * DAY)


def test_no_rollback_to_a_lower_tcb_evaluation_number(snapshot, disk):
    get(Issuer(piece(T0, T0 + 30 * DAY, evaluation=20)), T0 + 60)
    with pytest.raises(Wrong, match="older"):
        get(Issuer(piece(T0 + DAY, T0 + 60 * DAY, evaluation=19)), T0 + 31 * DAY)


def test_the_bundled_snapshot_counts_as_already_seen(snapshot, disk):
    snapshot[KEY] = piece(T0, T0 + 30 * DAY)
    assert get(Issuer(Down()), T0 + DAY).checked.start == T0  # used, the refresh failing quietly
    with pytest.raises(Wrong, match="older"):
        get(Issuer(piece(T0 - DAY, T0 + 60 * DAY)), T0 + 31 * DAY)


def test_a_copy_dated_in_the_future_is_never_used(snapshot, disk):
    snapshot[KEY] = piece(T0 + DAY, T0 + 30 * DAY)
    issuer = Issuer(piece(T0 - DAY, T0 + 29 * DAY))
    assert get(issuer, T0).checked.start == T0 - DAY and issuer.asked == 1


@pytest.mark.parametrize("damage", [b"not json", b'{"version": 1, "items": {"amd-crl/Turin": {"body": "!!"}}}',
                                    b'{"version": 99}', b"\xff" * 10])
def test_a_damaged_file_is_ignored_and_replaced(snapshot, disk, damage):
    disk.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    disk.write_bytes(damage)
    os.chmod(disk, 0o600)
    notes = []
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    assert get(issuer, T0, notes=notes).checked.start == T0 - DAY and issuer.asked == 1
    assert notes and "was ignored" in notes[0]
    assert KEY in json.loads(disk.read_text())["items"]


def test_a_tampered_saved_piece_is_ignored_never_trusted(snapshot, disk):
    get(Issuer(piece(T0 - DAY, T0 + 30 * DAY)), T0)
    raw = json.loads(disk.read_text())
    raw["items"][KEY]["body"] = base64.b64encode(piece(T0, T0 + 900 * DAY, sig="edited").body).decode()
    raw["attempts"] = {}
    disk.write_text(json.dumps(raw))
    collateral._mem.clear()
    collateral._attempts.clear()
    notes = []
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    got = get(issuer, T0 + 3600, notes=notes)
    assert got.checked.end == T0 + 30 * DAY and issuer.asked == 1
    assert "the saved copy of the stand-in list did not pass its checks and was ignored" in notes


def test_a_file_that_is_a_symlink_is_not_followed(snapshot, disk, tmp_path):
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    disk.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    disk.symlink_to(target)
    get(Issuer(piece(T0 - DAY, T0 + 30 * DAY)), T0)
    assert target.read_text() == "{}"  # never written through


def test_incognito_writes_nothing_and_stays_off(snapshot, tmp_path):
    path = tmp_path / "state" / collateral.FILE_NAME
    collateral.enable(disk=False)
    collateral.enable(disk=True, path=path)  # a later backend in the same process cannot switch it back on
    issuer = Issuer(piece(T0 - DAY, T0 + 30 * DAY))
    get(issuer, T0)
    issuer.answer = Down()
    assert get(issuer, T0 + 60).checked.start == T0 - DAY  # memory only
    assert collateral.disk_path() is None and not (tmp_path / "state").exists()


def test_an_incognito_backend_switches_the_disk_off(snapshot, tmp_path, monkeypatch):
    tb.TinfoilBackend("tf-test-key-not-real-000", incognito=True)
    assert collateral.disk_path() is None


# ---------------------------------------------------------------- what ships with shh-code

NOW = dt.datetime(2026, 12, 10, tzinfo=dt.UTC)


@pytest.mark.parametrize("product", sorted(sevsnp.ARK_SPKI_SHA256))
def test_the_bundled_amd_chains_are_checked_and_match_the_pins(product):
    ask, ark = sevsnp.bundled_chain(product, NOW)
    assert sevsnp.spki_sha256(ark) == sevsnp.ARK_SPKI_SHA256[product]
    assert ask.issuer == ark.subject


def _flip(pem: str, which: int) -> str:
    """The chain with one bit of certificate `which`'s signature flipped."""
    certs = x509.load_pem_x509_certificates(pem.encode())
    der = bytearray(certs[which].public_bytes(Encoding.DER))
    der[-10] ^= 1  # inside the signature
    certs_pem = [c.public_bytes(Encoding.PEM).decode() for c in certs]
    certs_pem[which] = x509.load_der_x509_certificate(bytes(der)).public_bytes(Encoding.PEM).decode()
    return "".join(certs_pem)


@pytest.mark.parametrize("which, msg", [(0, "ASK \\(by ARK\\) signature does not verify"),
                                        (1, "ARK self signature does not verify")])
def test_a_tampered_bundled_certificate_is_refused(monkeypatch, which, msg):
    chains = dict(bundled_collateral.AMD_CHAINS)
    chains["Genoa"] = _flip(chains["Genoa"], which)
    monkeypatch.setattr(bundled_collateral, "AMD_CHAINS", chains)
    with pytest.raises(sevsnp.SnpError, match=msg):
        sevsnp.bundled_chain("Genoa", NOW)


def test_another_products_root_is_refused(monkeypatch):
    monkeypatch.setattr(bundled_collateral, "AMD_CHAINS",
                        {**bundled_collateral.AMD_CHAINS, "Genoa": bundled_collateral.AMD_CHAINS["Milan"]})
    with pytest.raises(sevsnp.SnpError, match="ARK is not AMD's pinned Genoa root key"):
        sevsnp.bundled_chain("Genoa", NOW)


def test_kds_is_never_asked_for_the_chain(no_snapshot):
    asked = []

    def kds(request):
        asked.append(request.url.path)
        return httpx.Response(200, content=(FIX / "amd_turin_crl.der").read_bytes())
    svc = tfa.Services(http=httpx.Client(transport=httpx.MockTransport(kds)), now=lambda: T0)
    svc.amd_crl("Turin")
    assert asked == ["/vcek/v1/Turin/crl"]


@pytest.mark.parametrize("key", sorted(bundled_collateral.SNAPSHOT))
def test_every_bundled_piece_passes_its_checks_on_the_day_it_was_taken(key):
    body, chain = bundled_collateral.SNAPSHOT[key]
    copy = collateral.Copy(base64.b64decode(body), chain)
    # the day it was taken, as its last second (the snapshot records the date only)
    taken = dt.datetime.fromisoformat(bundled_collateral.SNAPSHOT_TAKEN[key]).replace(tzinfo=dt.UTC) \
        + dt.timedelta(days=1, seconds=-1)
    if key.startswith("amd-crl/"):
        product = key.split("/")[1]
        checked = sevsnp.check_crl(copy.body, sevsnp.bundled_chain(product, taken)[1])
    else:
        checked = dcap.check_copy(key, copy, taken.timestamp())
    assert checked.start <= taken.timestamp() < checked.end


def test_the_snapshot_covers_every_amd_product_and_intels_pieces():
    assert set(bundled_collateral.AMD_CHAINS) == set(sevsnp.ARK_SPKI_SHA256)
    keys = set(bundled_collateral.SNAPSHOT)
    assert {f"amd-crl/{p}" for p in sevsnp.ARK_SPKI_SHA256} <= keys
    assert {dcap.QE_KEY, dcap.ROOT_CRL_KEY, dcap.pck_crl_key("platform"), dcap.pck_crl_key("processor"),
            dcap.tcb_key("90c06f000000")} <= keys
    assert all(collateral.KEY_RE.match(k) for k in keys)


# ---------------------------------------------------------------- AMD's real CRLs

FIXTURE_CRL = (FIX / "amd_turin_crl.der").read_bytes()  # 2026-09-22 .. 2026-11-09
EXPIRED = dt.datetime(2026, 11, 12, tzinfo=dt.UTC).timestamp()  # 3 days after the fixture's nextUpdate


def kds_svc(handler, now, **kw):
    return tfa.Services(http=httpx.Client(transport=httpx.MockTransport(handler)), now=lambda: now, **kw)


def down(request):
    raise httpx.ConnectError("down")


def test_amd_crl_is_saved_and_reused(snapshot, disk):
    asked = []
    kds_svc(lambda r: asked.append(1) or httpx.Response(200, content=FIXTURE_CRL), T0).amd_crl("Turin")
    assert kds_svc(down, T0 + 3600).amd_crl("Turin") == FIXTURE_CRL and asked == [1]


def test_an_expired_amd_crl_with_kds_down_is_asked_about_and_recorded(snapshot, disk):
    snapshot[KEY] = collateral.Copy(FIXTURE_CRL)
    asked = []
    svc = kds_svc(down, EXPIRED, stale=lambda st: asked.append(st) or True)
    assert svc.amd_crl("Turin") == FIXTURE_CRL
    assert asked[0].text == ("AMD's revocation list for this enclave's chips (Turin) expired 2 days ago and AMD "
                             "isn't answering; a chip revoked since then wouldn't be caught.")
    assert [s.key for s in svc.stale_used] == [KEY]
    with pytest.raises(sevsnp.SnpError, match="couldn't reach AMD KDS"):
        kds_svc(down, EXPIRED).amd_crl("Turin")  # no one to ask (svc.stale None): the failure as before


def test_an_older_amd_crl_than_the_bundled_one_is_refused(snapshot, disk):
    bundled_turin = base64.b64decode(bundled_collateral.SNAPSHOT[KEY][0])
    snapshot[KEY] = collateral.Copy(bundled_turin)  # 2026-11-24 .. 2027-01-09
    served = kds_svc(lambda r: httpx.Response(200, content=FIXTURE_CRL), dt.datetime(2027, 1, 10).timestamp())
    with pytest.raises(sevsnp.SnpError, match="older AMD CRL for Turin than one this install has already seen"):
        served.amd_crl("Turin")


def test_revocation_holds_on_an_expired_crl_the_user_allowed(monkeypatch):
    doc, nonce = load("v3_snp_glm")
    svc = services(doc)
    real = sevsnp.check_crl

    class Revokes:  # AMD's CRL, as if it listed every certificate (only AMD can sign a real one)
        def __init__(self, crl):
            self.last_update_utc, self.next_update_utc = crl.last_update_utc, crl.next_update_utc

        def get_revoked_certificate_by_serial_number(self, n):
            return object()

    monkeypatch.setattr(sevsnp, "check_crl", lambda der, ark: types.SimpleNamespace(value=Revokes(real(der, ark)
                                                                                                    .value)))
    crl = svc.amd_crl
    svc.amd_crl = lambda product: (svc.stale_used.append(collateral.Stale(f"amd-crl/{product}", "x", "AMD", "r",
                                                                          "list", 0, 0)), crl(product))[1]
    with pytest.raises(tfa.AttestationFailed, match="ASK is revoked by AMD's CRL"):
        tfa.verify_document(doc, nonce, "h.example", tb.MODELS["glm-5-3"], svc)


# ---------------------------------------------------------------- the question, through the backend

MODEL = "glm-5-3"


def glm_backend(monkeypatch, permissions, *, kds=down, now=EXPIRED, crl=None):
    """glm-5-3 over its two built-in hosts, whose AMD CRL expired and KDS is `kds`; the shipped snapshot holds the
    fixture CRL (2026-09-22 .. 2026-11-09). Returns (backend, prompts shown)."""
    from shh_code.cli import _ask_withdrawn_with

    doc, nonce = load("v3_snp_glm")
    product = {}

    def make_services(http):
        svc = services(doc)
        svc.now = lambda: now
        svc.http = httpx.Client(transport=httpx.MockTransport(kds))
        del svc.amd_crl  # the real fetch, over the down KDS

        def amd_crl(p, _real=tfa.Services.amd_crl):
            product["p"] = p
            return _real(svc, p)
        svc.amd_crl = amd_crl
        return svc

    monkeypatch.setattr(collateral, "bundled", lambda: {f"amd-crl/{p}": collateral.Copy(
        crl or (FIX / f"amd_{p.lower()}_crl.der").read_bytes()) for p in ("Genoa", "Turin")})

    def handler(request):
        if request.url.path == "/.well-known/tinfoil-proxy" or request.url.host in tb.ROUTERS:
            return httpx.Response(404)
        if request.url.path == tb.PROBE_PATH:
            return httpx.Response(200)
        return httpx.Response(200, json=doc)

    factory = lambda host, fp: (httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),  # noqa: E731
                                object())
    b = tb.TinfoilBackend("tf-test-key-not-real-000", http=httpx.Client(transport=httpx.MockTransport(handler)),
                          services=make_services, client_factory=factory, nonce_source=lambda n: nonce,
                          prefer_latest=False)
    _ask_withdrawn_with(b, permissions)
    return b


def terminal(answer, **kw):
    prompts: list[str] = []
    shown = io.StringIO()
    return Permissions(interactive=True, input_fn=lambda q: prompts.append(q) or answer, out=shown, **kw), prompts


def test_at_a_terminal_a_yes_holds_for_this_session_and_is_reported(monkeypatch):
    perms, prompts = terminal("y")
    b = glm_backend(monkeypatch, perms)
    report = b.attest(MODEL)
    assert report.ok and len(prompts) == 1 and prompts[0].rstrip().endswith("Use the old list for this session? "
                                                                             "[y]es / [n]o:")
    assert "expired 2026-11-09" in report.audit["expired_collateral"]
    assert any(c.name == "expired revocation data" and c.warn for c in report.checks)
    b.attest(MODEL)
    b.clone().attest(MODEL)  # a sub-agent's clone shares the answer
    assert len(prompts) == 1
    later = glm_backend(monkeypatch, terminal("n")[0])  # the next run asks again, and here hears no
    with pytest.raises(ChecksUnavailable):
        later.attest(MODEL)


def test_at_a_terminal_a_no_is_the_service_down_failure_and_holds(monkeypatch):
    perms, prompts = terminal("n")
    b = glm_backend(monkeypatch, perms)
    with pytest.raises(ChecksUnavailable, match="AMD's certificate service"):
        b.attest(MODEL)
    with pytest.raises(ChecksUnavailable):
        b.attest(MODEL)
    assert len(prompts) == 1 and b._session is None


@pytest.mark.parametrize("flags", [{"auto_yes": True}, {"auto": True, "allow_bash": True}])
def test_yes_and_auto_mode_never_answer_it(monkeypatch, flags):
    perms, prompts = terminal("n", **flags)
    with pytest.raises(ChecksUnavailable):
        glm_backend(monkeypatch, perms).attest(MODEL)
    assert len(prompts) == 1  # asked at the terminal all the same, and the no stands
    quiet = glm_backend(monkeypatch, Permissions(interactive=False, **flags))
    with pytest.raises(ChecksUnavailable):
        quiet.attest(MODEL)


def test_without_a_terminal_it_is_a_no(monkeypatch):
    b = glm_backend(monkeypatch, Permissions(interactive=False, input_fn=lambda q: pytest.fail("prompted")))
    with pytest.raises(ChecksUnavailable) as e:
        b.attest(MODEL)
    assert "nothing was sent" in str(e.value)


def test_kds_answering_needs_no_question(monkeypatch, no_snapshot):
    perms, prompts = terminal("n")
    b = glm_backend(monkeypatch, perms, now=T0, kds=lambda r: httpx.Response(200, content=FIXTURE_CRL))
    assert b.attest(MODEL).ok and prompts == []


def test_a_thread_with_no_route_to_the_terminal_hears_no(monkeypatch):
    perms, prompts = terminal("y")
    b = glm_backend(monkeypatch, perms)
    out = {}

    def work():
        try:
            b.attest(MODEL)
        except ChecksUnavailable as e:
            out["e"] = e
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert "e" in out and prompts == [] and b.withdrawn.stale_answers == {}  # not remembered: the main thread asks


def test_a_sub_agents_thread_asks_through_its_hop(monkeypatch):
    perms, prompts = terminal("y")
    b = glm_backend(monkeypatch, perms)
    hopped = []
    out = {}

    def work():
        b.withdrawn.bind_thread_hop(lambda q: hopped.append(q) or True)
        try:
            out["ok"] = b.clone().attest(MODEL).ok
        finally:
            b.withdrawn.bind_thread_hop(None)
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert out == {"ok": True} and len(hopped) == 1


def test_a_hop_that_gives_up_is_a_no_that_is_not_remembered():
    policy = tb.WithdrawnPolicy()
    policy.stale_asker = lambda text, q: pytest.fail("asked off the main thread")
    st = collateral.Stale(KEY, "l", "AMD", "r", "list", 0, 0)
    out = {}

    def work():
        policy.bind_thread_hop(lambda q: None)  # the batch was cancelled before the main thread got to it
        out["a"] = policy.decide_stale(st)
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert out == {"a": False} and policy.stale_answers == {}


def test_websearch_asks_through_the_same_policy_and_incognito_keeps_off_the_disk():
    from shh_code.web.tinfoil_ws import WebsearchEnclave

    policy = tb.WithdrawnPolicy()
    ws = WebsearchEnclave("tf-test-key-not-real-000", stale=policy.decide_stale, incognito=True,
                          services=lambda http: tfa.Services(http=http, now=lambda: T0))
    assert ws._make_services(httpx.Client()).stale == policy.decide_stale
    assert collateral.disk_path() is None
