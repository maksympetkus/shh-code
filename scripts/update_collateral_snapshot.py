"""Refresh the AMD certificates and the collateral snapshot that ship with shh-code
(src/shh_code/attestation/bundled_collateral.py).

Run at release time with the repo's virtualenv: .venv/bin/python scripts/update_collateral_snapshot.py [--dry-run]

It fetches, from the issuers' public hosts only:
- AMD's KDS (kdsintf.amd.com): the ASK and ARK of Milan, Genoa and Turin (/vcek/v1/<product>/cert_chain) and
  each product's CRL (/vcek/v1/<product>/crl);
- Intel's PCS (api.trustedservices.intel.com): TDX TCB info for each FMSPC in FMSPCS, the TD QE identity and both
  PCK CRLs, with their issuer-chain headers;
- Intel's certificate host (certificates.trustedservices.intel.com): the SGX root CA CRL.

Every download is treated as untrusted and checked with shh-code's own code before it is written: the AMD chains
against the pinned ARK keys (sevsnp.check_roots: pin, ARK self-signature, ASK signed by the ARK, validity), every
piece with the checks an attestation runs (signature, issuer chain to the pinned root, identity) and inside its
window now. A piece is only replaced by a newer one (never an older window or a lower tcbEvaluationDataNumber).
When a host does not answer, the piece already in the file is kept and the script says so (the snapshot date of
each piece is recorded); --root-crl FILE --root-crl-date YYYY-MM-DD takes the root CA CRL from a file instead
(still checked), for when its host cannot be reached. Nothing is sent
but the GET requests; no key is used. --dry-run checks and reports, and writes nothing.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import sys
import time
from pathlib import Path

import httpx
from cryptography import x509

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from shh_code.attestation import bundled_collateral, collateral, dcap, sevsnp  # noqa: E402

TARGET = ROOT / "src" / "shh_code" / "attestation" / "bundled_collateral.py"
KDS = "https://kdsintf.amd.com/vcek/v1"
# the TDX platforms Tinfoil's enclaves were seen on (tests/fixtures/intel_pcs)
FMSPCS = ("90c06f000000", "50806f000000")
PRODUCTS = ("Milan", "Genoa", "Turin")


def _text(value: str, indent: str) -> str:
    """A string as adjacent literals of at most 96 characters each, one per line."""
    parts = [value[i:i + 96] for i in range(0, len(value), 96)] or [""]
    return f"\n{indent}".join(repr(p) for p in parts)


def literal(table: dict) -> str:
    """A dict of str -> str or (str, str) as Python source with no line over 110 characters."""
    rows = []
    for key in sorted(table):
        value = table[key]
        if isinstance(value, tuple):
            inner = ",\n        ".join(_text(v, "        ") for v in value)
            rows.append(f"    {key!r}: (\n        {inner}),")
        elif len(value) <= 60:
            rows.append(f"    {key!r}: {value!r},")
        else:
            rows.append(f"    {key!r}: (\n        {_text(value, '        ')}),")
    return "{\n" + "\n".join(rows) + "\n}"


def get(http: httpx.Client, url: str) -> httpx.Response:
    r = http.get(url, headers=dcap.HEADERS, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root-crl", type=Path, help="take the SGX root CA CRL from this file (still checked)")
    ap.add_argument("--root-crl-date", help="when that file was fetched (YYYY-MM-DD), recorded as its snapshot date")
    args = ap.parse_args()
    if (args.root_crl is None) != (args.root_crl_date is None):
        ap.error("--root-crl and --root-crl-date go together")
    now = time.time()
    when = dt.datetime.fromtimestamp(now, dt.UTC)
    today = when.strftime("%Y-%m-%d")
    chains = dict(bundled_collateral.AMD_CHAINS)
    chain_dates = dict(bundled_collateral.AMD_CHAINS_FETCHED)
    items = dict(bundled_collateral.SNAPSHOT)
    dates = dict(bundled_collateral.SNAPSHOT_TAKEN)
    problems = 0
    http = httpx.Client(follow_redirects=False)

    def offer(key: str, copy: collateral.Copy, check, taken: str = today) -> None:
        nonlocal problems
        try:
            new = check(copy)
        except Exception as e:  # noqa: BLE001 - reported, never written
            print(f"  {key}: REJECTED ({e})")
            problems += 1
            return
        if not new.start <= now < new.end:
            print(f"  {key}: not inside its window now, not taken")
            problems += 1
            return
        if key in items:
            old = check(collateral.Copy(base64.b64decode(items[key][0]), items[key][1]))
            if new.older_than(old):
                print(f"  {key}: older than the bundled copy, kept the bundled one")
                return
        items[key] = (base64.b64encode(copy.body).decode("ascii"), copy.chain)
        dates[key] = taken
        end = dt.datetime.fromtimestamp(new.end, dt.UTC).strftime("%Y-%m-%d")
        print(f"  {key}: ok, valid until {end}" + (f", evaluation {new.evaluation}" if new.evaluation else ""))

    for product in PRODUCTS:
        try:
            pem = get(http, f"{KDS}/{product}/cert_chain").text
            ask, ark = x509.load_pem_x509_certificates(pem.encode("ascii"))
            sevsnp.check_roots(ask, ark, product, when)
            chains[product], chain_dates[product] = pem, today
            print(f"  {product} ASK/ARK: ok (pinned ARK)")
        except Exception as e:  # noqa: BLE001
            print(f"  {product} ASK/ARK: kept the bundled ones ({e})")
        ask, ark = x509.load_pem_x509_certificates(chains[product].encode("ascii"))
        sevsnp.check_roots(ask, ark, product, when)
        try:
            body = get(http, f"{KDS}/{product}/crl").content
        except Exception as e:  # noqa: BLE001
            print(f"  amd-crl/{product}: kept the bundled one ({e})")
            continue
        offer(f"amd-crl/{product}", collateral.Copy(body), lambda c, ark=ark: sevsnp.check_crl(c.body, ark))

    pieces = [(dcap.tcb_key(f), dcap.TCB_URL.format(fmspc=f), dcap.TCB_CHAIN) for f in FMSPCS]
    pieces += [(dcap.QE_KEY, dcap.QE_IDENTITY_URL, dcap.QE_CHAIN)]
    pieces += [(dcap.pck_crl_key(ca), dcap.PCK_CRL_URL.format(ca=ca), dcap.PCK_CHAIN)
               for ca in ("platform", "processor")]
    pieces += [(dcap.ROOT_CRL_KEY, dcap.ROOT_CA_CRL_URL, "")]
    for key, url, header in pieces:
        taken = today
        if key == dcap.ROOT_CRL_KEY and args.root_crl is not None:
            copy, taken = collateral.Copy(args.root_crl.read_bytes()), args.root_crl_date
        else:
            try:
                r = get(http, url)
                copy = collateral.Copy(r.content, r.headers.get(header, "") if header else "")
            except Exception as e:  # noqa: BLE001
                print(f"  {key}: kept the bundled one ({e})")
                continue
        offer(key, copy, lambda c, key=key: dcap.check_copy(key, c, now), taken)

    if problems:
        print(f"{problems} problem(s); nothing written")
        return 1
    text = TARGET.read_text()
    head, rest = text.split("# BEGIN SNAPSHOT", 1)
    _, tail = rest.split("# END SNAPSHOT", 1)
    block = ("# BEGIN SNAPSHOT (generated by scripts/update_collateral_snapshot.py; do not edit by hand)\n"
             f"AMD_CHAINS: dict[str, str] = {literal(chains)}\n"
             f"AMD_CHAINS_FETCHED: dict[str, str] = {literal(chain_dates)}\n"
             f"SNAPSHOT: dict[str, tuple[str, str]] = {literal(items)}\n"
             f"SNAPSHOT_TAKEN: dict[str, str] = {literal(dates)}\n")
    new = head + block + "# END SNAPSHOT" + tail
    if args.dry_run:
        print("dry run: bundled_collateral.py " + ("unchanged" if new == text else "would change"))
        return 0
    TARGET.write_text(new)
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
