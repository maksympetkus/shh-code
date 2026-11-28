"""Refresh the built-in release floors (src/shh_code/attestation/builtin_floors.py) from the live enclaves.

Run at release time with the repo's virtualenv: .venv/bin/python scripts/update_builtin_floors.py [--dry-run]

Each floor is set to the release the live enclaves actually run, not the newest one listed: Tinfoil sometimes
publishes a release well before it rolls it out, and a floor above what the enclaves run would make a fresh
install refuse every one of them. To find out what they run, the script attests the enclaves of every model
(whatever release line each runs), the websearch enclave, and (through all of those) the platform endorsements, with
shh-code's own attestation code. Only the attestation document is fetched; nothing is sent for inference, so
no API key is used and no tokens are spent.

For each release line the new floor is the lowest release seen on an enclave that passed every check, so no
enclave in service is refused. Every line an enclave passed on gets a floor, including a line the table did not
have yet: a line with a built-in floor counts as accepted, so users are never asked about a line that was live
when this version of shh-code was made. A release that is no longer in the provider's list (withdrawn, or flagged as a
prerelease) never sets a floor. The rules:

- a floor is never lowered: when the enclaves run something below the current floor, the floor is kept and the
  script says so (if the current value was wrong, lower it by hand and say why in the commit);
- when no enclave of a line could be attested, the old value is kept and the script says why;
- a line already in the table, or the platform, with no floor at all and nothing attested to set one, is an
  error (exit 1); the platform and the websearch enclave are refused without a built-in floor.

The rollback floors in ~/.shh are neither read nor written, and the built-in table in use is replaced, for the
run only, by the lowest possible floors, so the enclaves are seen as they are. --dry-run shows the diff of
builtin_floors.py and writes nothing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import functools
import json
import os
import pprint
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from shh_code.attestation import builtin_floors, netretry, provenance, releasefloor, tinfoil as tfa  # noqa: E402
from shh_code.backends import tinfoil as backend  # noqa: E402
from shh_code.web import tinfoil_ws  # noqa: E402

TARGET = ROOT / "src" / "shh_code" / "attestation" / "builtin_floors.py"
BLOCK = re.compile(r"(# BEGIN FLOORS[^\n]*\n)(.*?)(# END FLOORS)", re.S)
ATTEST_TIMEOUT = httpx.Timeout(60.0, connect=8.0)


@dataclass
class Seen:
    """What the attestations found for one (repo, line): the releases enclaves passed on, and why others failed."""
    passed: dict[str, str] = field(default_factory=dict)  # host -> tag
    unlisted: dict[str, str] = field(default_factory=dict)  # host -> tag (withdrawn or prerelease: no floor)
    failed: dict[str, str] = field(default_factory=dict)  # host -> reason


def lowest_floors() -> dict[str, dict[str, str]]:
    """A built-in table that admits every release of every line in the shipped table and the platform (a line
    not in it has no floor at all for this run, and the new-line question is answered yes in services())."""
    table: dict[str, dict[str, str]] = {}
    for repo, lines in builtin_floors.FLOORS.items():
        if repo == tfa.PLATFORM_REPO:
            continue
        for ln in lines:
            table.setdefault(repo, {})[ln] = f"v0.0.0+{ln}" if ln else "v0.0.0"
    table[tfa.PLATFORM_REPO] = {"": f"{tfa.PLATFORM_TAG_PREFIX}0.0.0"}
    return table


def services(http: httpx.Client, unlisted: list[tfa.Withdrawn]) -> tfa.Services:
    """Real attestation services, with the release lookups cached for the run (one GitHub read per question,
    however many hosts are attested) and Sigstore's trust root in a temporary directory."""
    svc = tfa.Services(http=http, now=time.time,
                       dsse=functools.partial(provenance.sigstore_verify_dsse,
                                              tuf_dir=provenance.ephemeral_trust_dir()))
    for name in ("latest_release", "plain_line_release", "line_releases", "latest_line_release", "latest_platform"):
        setattr(svc, name, _cached(getattr(svc, name)))

    def note(w: tfa.Withdrawn) -> bool:
        unlisted.append(w)
        return True  # see what else the enclave runs; an unlisted release never sets a floor below

    svc.withdrawn = note
    svc.new_line = lambda nl: True  # a line not in the table yet: attested in full, and recorded below
    return svc


_CACHE: dict = {}


def _cached(fn):
    def wrapper(*args):
        key = (getattr(fn, "__name__", repr(fn)), *[a for a in args if not isinstance(a, httpx.Client)])
        if key not in _CACHE:
            _CACHE[key] = fn(*args)
        return _CACHE[key]
    return wrapper


def attest(http: httpx.Client, host: str, spec: tfa.ModelSpec) -> tuple[tfa.Verified, list[tfa.Withdrawn]]:
    """One full attestation of `host` against `spec`, with a fresh nonce. Raises on any failure."""
    releasefloor.reset()  # in memory only, and empty: one host's release must not count as a rollback for the next
    nonce = os.urandom(32)
    r = netretry.fetch(functools.partial(http.get, f"https://{host}/.well-known/tinfoil-attestation",
                                         params={"nonce": nonce.hex()}, timeout=ATTEST_TIMEOUT))
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} for the attestation document")
    unlisted: list[tfa.Withdrawn] = []
    v = tfa.verify_document(json.loads(r.content), nonce, host, spec, services(http, unlisted))
    return v, unlisted


def lines_of(seen: dict[tuple[str, str], Seen], repo: str) -> list[str]:
    return [ln for (r, ln) in seen if r == repo]


def observe(http: httpx.Client, max_hosts: int) -> dict[tuple[str, str], Seen]:
    seen: dict[tuple[str, str], Seen] = {}
    for spec in backend.MODELS.values():  # the lines the shipped table has; others are added as enclaves show them
        for ln in builtin_floors.FLOORS.get(spec.repo, {}):
            seen.setdefault((spec.repo, ln), Seen())
    seen.setdefault((tinfoil_ws.SPEC.repo, ""), Seen())
    plat = seen.setdefault((tfa.PLATFORM_REPO, ""), Seen())

    targets: list[tuple[str, tfa.ModelSpec]] = []
    for model, spec in backend.MODELS.items():
        hosts = backend.candidate_hosts(http, model)
        verdicts = backend.knock(http, hosts)
        up = [h for h, why in zip(hosts, verdicts, strict=True) if why is None]
        print(f"{model}: {len(hosts)} candidate hosts, {len(up)} answer"
              + (f", attesting the first {max_hosts}" if len(up) > max_hosts else ""), file=sys.stderr)
        if not up:
            for ln in lines_of(seen, spec.repo):
                seen[(spec.repo, ln)].failed["(all hosts)"] = f"none of {len(hosts)} hosts answered"
        targets += [(h, spec) for h in up[:max_hosts]]
    targets.append((tinfoil_ws.DEFAULT_HOST, tinfoil_ws.SPEC))

    for host, spec in targets:
        try:
            v, unlisted = attest(http, host, spec)
        except Exception as e:  # noqa: BLE001 - reported, and the old floor is kept
            reason = str(e).splitlines()[0][:300] or type(e).__name__
            print(f"  {host}: FAILED: {reason}", file=sys.stderr)
            for ln in lines_of(seen, spec.repo):  # which line the host runs is not known after a failure
                seen[(spec.repo, ln)].failed[host] = reason
            continue
        repos_unlisted = {w.repo for w in unlisted}
        code = seen.setdefault((spec.repo, releasefloor.line(v.tag)), Seen())
        (code.unlisted if spec.repo in repos_unlisted else code.passed)[host] = v.tag
        ptag = v.platform_tag
        (plat.unlisted if tfa.PLATFORM_REPO in repos_unlisted else plat.passed)[host] = ptag
        extra = f" (not listed: {', '.join(w.short for w in unlisted)})" if unlisted else ""
        print(f"  {host}: {v.tag}, {ptag}{extra}", file=sys.stderr)
    return seen


def decide(seen: dict[tuple[str, str], Seen]) -> tuple[dict[str, dict[str, str]], list[str], bool]:
    """The new table, a note per line, and whether anything is missing for good."""
    table = {repo: dict(lines) for repo, lines in builtin_floors.FLOORS.items()}
    notes: list[str] = []
    missing = False
    for (repo, ln), s in sorted(seen.items()):
        name = f"{repo} {('+' + ln) if ln else '(plain)'}"
        old = builtin_floors.floor(repo, ln)
        if not s.passed:
            why = "; ".join(f"{h}: {r}" for h, r in list(s.failed.items())[:3]) or "no enclave attested"
            if s.unlisted:
                why = f"enclaves run only unlisted releases ({', '.join(sorted(set(s.unlisted.values())))}); " + why
            if old is None:
                notes.append(f"ERROR {name}: no floor, and none could be set ({why})")
                missing = True
            else:
                notes.append(f"kept {name} at {old}: attestation failed ({why})")
            continue
        low = min(s.passed.values(), key=releasefloor.version)
        runs = ", ".join(sorted(set(s.passed.values()), key=releasefloor.version))
        if old is not None and releasefloor.version(low) < releasefloor.version(old):
            notes.append(f"kept {name} at {old}: live enclaves run {runs}, and {low} is below it. A floor is "
                         f"never lowered, so fresh installs refuse the enclaves on {low} until they move up; if "
                         f"{old} was wrong, correct it by hand")
            continue
        if old == low:
            notes.append(f"{name}: unchanged at {old} (enclaves run {runs})")
        else:
            notes.append(f"{name}: {old or '(none)'} -> {low} (enclaves run {runs})")
        table.setdefault(repo, {})[ln] = low
    return table, notes, missing


def render(table: dict[str, dict[str, str]], text: str) -> str:
    today = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    body = (f"FLOORS: dict[str, dict[str, str]] = {pprint.pformat(table, width=110, sort_dicts=True)}\n"
            f"UPDATED = {today!r}\n")
    return BLOCK.sub(lambda m: m.group(1) + body + m.group(3), text, count=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="show the diff of builtin_floors.py; write nothing")
    ap.add_argument("--max-hosts", type=int, default=12, help="enclave hosts attested per model (default 12)")
    opts = ap.parse_args()
    shipped = {repo: dict(lines) for repo, lines in builtin_floors.FLOORS.items()}
    builtin_floors.FLOORS = lowest_floors()  # this run only: see every enclave as it is
    try:
        with httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0), follow_redirects=False) as http:
            seen = observe(http, opts.max_hosts)
    finally:
        builtin_floors.FLOORS = shipped
        releasefloor.reset()
    table, notes, missing = decide(seen)
    print("\n".join(notes))
    text = TARGET.read_text()
    changed = table != shipped
    new = render(table, text) if changed else text
    if opts.dry_run:
        diff = "".join(difflib.unified_diff(text.splitlines(True), new.splitlines(True),
                                            str(TARGET.relative_to(ROOT)), str(TARGET.relative_to(ROOT))))
        print(diff or "no change")
    elif changed:
        TARGET.write_text(new)
        print(f"wrote {TARGET.relative_to(ROOT)}")
    else:
        print("unchanged")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
