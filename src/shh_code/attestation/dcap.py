"""DCAP verification of a TDX quote.

We post the quote to Phala's public verifier, which answers with its own verdict
and with the Intel-signed collateral (TCB info, QE identity, CRLs) it used. We
then verify the quote locally with dcap-qvl against that collateral; dcap-qvl
checks the collateral signatures up to its pinned Intel SGX root CA, so Phala
cannot forge a pass this way. Local verification is mandatory: missing or
malformed collateral, or any error from dcap-qvl, rejects the quote, and so does a
missing dcap-qvl module: Phala's own verdict is never taken in place of ours.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import httpx

from .. import jsondepth, neterr
from . import netretry

PHALA_VERIFY_URL = "https://cloud-api.phala.network/api/v1/attestations/verify"

# TCB statuses we accept. OutOfDate / Revoked platforms are rejected.
ACCEPTED_TCB = {"UpToDate", "SWHardeningNeeded", "ConfigurationNeeded", "ConfigurationAndSWHardeningNeeded"}


class DcapError(netretry.Unanswered, Exception):
    pass


@dataclass
class DcapResult:
    method: str  # "local dcap-qvl"
    status: str
    detail: str


def _phala(quote_hex: str, http: httpx.Client) -> dict:
    try:
        r = netretry.fetch(lambda: http.post(PHALA_VERIFY_URL, json={"hex": quote_hex}, timeout=60))
    except httpx.HTTPError as e:
        raise DcapError(neterr.unreachable("the Phala verifier (cloud-api.phala.network)", e),
                        network=netretry.no_answer(e)) from None
    if r.status_code != 200:
        raise DcapError(f"Phala verifier returned HTTP {r.status_code}", network=netretry.busy(r.status_code))
    try:
        return jsondepth.loads(r.content)
    except (ValueError, RecursionError):  # incl. jsondepth.TooDeep
        raise DcapError("Phala verifier returned non-JSON (or JSON nested too deeply)") from None


def _local(quote: bytes, collateral: dict, now: int) -> DcapResult:
    import dcap_qvl  # imported lazily; only an ImportError here may lead to Phala's verdict

    try:
        coll = dcap_qvl.QuoteCollateralV3.from_json(json.dumps(collateral))
        report = dcap_qvl.verify(quote, coll, int(now))
        js = json.loads(report.to_json())
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # noqa: BLE001 - dcap-qvl raises ValueError; a pyo3 panic is a BaseException
        # Measured 2026-10-06 against the fixtures: bad quote signature, edited or unsigned collateral,
        # expired CRLs, truncated quotes and malformed collateral JSON all raise ValueError.
        raise DcapError(f"dcap-qvl rejected the quote: {_short(e)}") from None
    status = js.get("status", "")
    if status not in ACCEPTED_TCB:
        raise DcapError(f"TCB status {status!r} is not acceptable (advisories {js.get('advisory_ids')})")
    td = (js.get("report") or {}).get("TD10") or (js.get("report") or {}).get("TD15") or {}
    if str(td.get("report_data", "")).lower() != quote[48 + 520:48 + 584].hex():
        raise DcapError("dcap-qvl report_data differs from the parsed quote")
    adv = js.get("advisory_ids") or []
    return DcapResult("local dcap-qvl", status, f"TCB {status}" + (f", advisories {adv}" if adv else ""))


def _short(e: BaseException) -> str:
    first = (str(e).strip().splitlines() or [type(e).__name__])[0]
    return first[:200]


def _dcap_qvl_available() -> bool:
    try:
        import dcap_qvl  # noqa: F401
    except ImportError:
        return False
    return True


def verify_quote(quote: bytes, http: httpx.Client, now: float) -> DcapResult:
    """Verify a TDX quote locally with dcap-qvl against the collateral Phala hands out. A missing dcap-qvl is a
    hard failure, never a reason to take a remote verdict."""
    if not _dcap_qvl_available():
        raise DcapError("dcap-qvl is not installed, and this backend never accepts a remote verdict")
    answer = _phala(quote.hex(), http)
    if not isinstance(answer, dict):
        raise DcapError("Phala verifier returned an unexpected answer")
    # missing or malformed collateral is a failure, never a reason to take Phala's word for it
    collateral = answer.get("quote_collateral")
    if not isinstance(collateral, dict) or not collateral:
        raise DcapError("Phala returned no DCAP collateral, so the quote cannot be verified locally")
    return _local(quote, collateral, int(now))
