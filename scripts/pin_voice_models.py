"""Pin the voice models: download each one, check it against its publisher's checksum, record its SHA-256.

Run on a machine that can reach huggingface.co (whisper.cpp, Piper) and github.com (Kokoro):

    python scripts/pin_voice_models.py            # check everything and print the pins
    python scripts/pin_voice_models.py --write    # ... and write them into src/shh_code/voice/models.py
    python scripts/pin_voice_models.py --write --save   # ... and keep the verified files in the voice cache
    python scripts/pin_voice_models.py --only ggml-base.en.bin --only en_US-lessac-medium.onnx
    python scripts/pin_voice_models.py --kokoro   # only the Kokoro files (GitHub), e.g. while HF is blocked

The SHA-256 pins cannot simply be copied from somewhere: Hugging Face shows SHA-256 for LFS files, but
shh-code downloads from Hugging Face too, so taking its word would check the file against itself. Each
download is therefore first checked against a checksum published elsewhere, by the model's own project:

  ggml-*.bin    SHA-1 from the whisper.cpp models README (github.com/ggml-org/whisper.cpp)
  Piper voices  MD5 and size from Piper's voices.json, as bundled by github.com/rhasspy/wyoming-piper
  Kokoro        the size (and, when GitHub has one, the SHA-256 digest) that the GitHub API lists for the
                asset of the kokoro-onnx release (api.github.com), against the size in voice/models.py.
                The model-files-v1.0 assets predate GitHub's digests and the project publishes no checksums,
                so for them the SHA-256 is the one first seen over TLS from GitHub; once pinned it never
                changes, so a replaced asset is refused rather than used

(the values are in voice/models.py next to each file). Only a file that matches gets its SHA-256 printed or
written; any mismatch stops the script before it writes anything, with exit code 1.

The URLs are pinned too: the script asks the Hugging Face API for each repo's current commit and downloads
from that commit, and --write records it in REVISIONS, so later downloads fetch exactly the bytes that were
checked here (the SHA-256 pins would refuse anything else anyway). --revision main skips that lookup.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import secrets
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from shh_code.voice import models  # noqa: E402

MODULE = ROOT / "src" / "shh_code" / "voice" / "models.py"


def repo_commit(client: httpx.Client, repo: str) -> str:
    r = client.get(f"{models.HF}/api/models/{repo}")
    r.raise_for_status()
    sha = r.json().get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit(f"{repo}: the API returned no commit id")
    return sha


def release_assets(client: httpx.Client, repo: str, tag: str) -> dict[str, dict]:
    """The assets of a GitHub release by name, as the API lists them (size, and a "sha256:" digest if any)."""
    r = client.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
                   headers={"Accept": "application/vnd.github+json"})
    if r.status_code != 200:
        raise SystemExit(f"{repo} release {tag}: HTTP {r.status_code} from the GitHub API")
    return {a["name"]: a for a in r.json().get("assets", []) if isinstance(a, dict) and "name" in a}


def check(client: httpx.Client, f: models.ModelFile, revision: str | None, save_dir: Path | None,
          asset: dict | None = None) -> str:
    """Download `f`, check it against its published checksum (or, for a GitHub release asset, against `asset`
    from the release API) and return its SHA-256."""
    url = f.url if f.release is not None else f"{models.HF}/{f.repo}/resolve/{revision}/{f.path}"
    sha256, sha1, md5 = hashlib.sha256(), hashlib.sha1(usedforsecurity=False), hashlib.md5(usedforsecurity=False)
    size = 0
    tmp = None
    out = None
    if save_dir is not None:
        save_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = save_dir / f".{f.name}.{secrets.token_hex(8)}.part"
        out = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with client.stream("GET", url) as r:
            if r.status_code != 200:
                raise SystemExit(f"{f.name}: HTTP {r.status_code} from {url}")
            for block in r.iter_bytes(1 << 16):
                size += len(block)
                for h in (sha256, sha1, md5):
                    h.update(block)
                if out is not None:
                    os.write(out, block)
        problems = []
        if f.sha1 and sha1.hexdigest() != f.sha1:
            problems.append(f"SHA-1 {sha1.hexdigest()} != published {f.sha1}")
        if f.md5 and md5.hexdigest() != f.md5:
            problems.append(f"MD5 {md5.hexdigest()} != published {f.md5}")
        if f.size is not None and size != f.size:
            problems.append(f"size {size} != published {f.size}")
        if f.release is not None:
            digest = (asset or {}).get("digest")
            if asset is None:
                problems.append(f"the release {f.release} lists no asset {f.path}")
            elif asset.get("size") != size:
                problems.append(f"size {size} != {asset.get('size')} listed by the GitHub release")
            elif isinstance(digest, str) and digest.startswith("sha256:") and digest[7:] != sha256.hexdigest():
                problems.append(f"SHA-256 {sha256.hexdigest()} != {digest} listed by the GitHub release")
            if f.size is None:
                problems.append("no size in the model table to check against")
        elif not (f.sha1 or f.md5):
            problems.append("no published checksum to check against")
        if problems:
            raise SystemExit(f"REFUSED {f.name} ({url}): " + "; ".join(problems))
        if out is not None:
            if tmp is None or save_dir is None:  # out is only opened with both set
                raise RuntimeError("internal error: an open download without a target")
            os.fsync(out)
            os.close(out)
            out = None
            os.replace(tmp, save_dir / f.name)
            tmp = None
        return sha256.hexdigest()
    finally:
        if out is not None:
            os.close(out)
        if tmp is not None and tmp.exists():
            tmp.unlink()


def write_pins(pins: dict[str, str], revisions: dict[str, str]) -> None:
    text = MODULE.read_text()
    for name, digest in pins.items():
        text, n = re.subn(rf'^(    "{re.escape(name)}": )(None|"[0-9a-f]{{64}}"),$', rf'\g<1>"{digest}",', text,
                          flags=re.M)
        if n != 1:
            raise SystemExit(f"could not find the PINS line for {name} in {MODULE}")
    for repo, rev in revisions.items():
        text, n = re.subn(rf'^(    {"WHISPER_REPO" if repo == models.WHISPER_REPO else "PIPER_REPO"}: )"[^"]*",$',
                          rf'\g<1>"{rev}",', text, flags=re.M)
        if n != 1:
            raise SystemExit(f"could not find the REVISIONS line for {repo} in {MODULE}")
    MODULE.write_text(text)


def complete_revisions(checked: set[str], revisions: dict[str, str]) -> dict[str, str]:
    """The revisions it is safe to write: a repo's revision applies to every file of it in the model table, so
    it is written only when all of them were checked at that revision in this run (not with a partial --only)."""
    return {repo: rev for repo, rev in revisions.items()
            if repo in (models.WHISPER_REPO, models.PIPER_REPO)
            and all(f.name in checked for f in models.all_files() if f.repo == repo)}


def https_only(request: httpx.Request) -> None:
    if request.url.scheme != "https":
        raise SystemExit(f"REFUSED: a request (or redirect) to a non-https URL: {request.url}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help=f"write the pins and revisions into {MODULE.name}")
    ap.add_argument("--save", action="store_true", help="keep the verified files in the voice cache")
    ap.add_argument("--revision", help="use this revision for every repo instead of the current commit")
    ap.add_argument("--only", action="append", metavar="FILE", help="only this file (repeatable)")
    ap.add_argument("--kokoro", action="store_true", help="only the Kokoro files (from GitHub)")
    a = ap.parse_args()
    files = [f for f in models.all_files() if (not a.only or f.name in a.only) and (not a.kokoro or f.release)]
    if not files:
        raise SystemExit("no such file in the model table")
    save_dir = models.cache_dir() if a.save else None
    pins: dict[str, str] = {}
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0),
                      event_hooks={"request": [https_only]}) as client:
        revisions = {repo: a.revision or repo_commit(client, repo) for repo in {f.repo for f in files if not f.release}}
        for repo, rev in revisions.items():
            print(f"{repo} @ {rev}")
        releases = {(f.repo, f.release): release_assets(client, f.repo, f.release) for f in files if f.release}
        for repo, tag in releases:
            print(f"{repo} release {tag} (GitHub)")
        for f in files:
            print(f"checking {f.name} …", flush=True)
            if f.release is not None:
                asset = releases[(f.repo, f.release)].get(f.path)
                pins[f.name] = check(client, f, None, save_dir, asset)
                if not (asset or {}).get("digest"):
                    print("  note: GitHub lists only the size for this asset; the SHA-256 is pinned from this download")
            else:
                pins[f.name] = check(client, f, revisions[f.repo], save_dir)
            print(f"  ok  sha256 {pins[f.name]}")
    if a.write:
        keep = complete_revisions(set(pins), revisions)
        write_pins(pins, keep)
        print(f"wrote {len(pins)} pins and {len(keep)} revisions to {MODULE}")
        for repo in sorted(set(revisions) - set(keep)):
            print(f"  not written: the revision of {repo}, since --only left some of its files unchecked; "
                  f"its downloads still use {models.REVISIONS[repo]}, so check that the pins match there")
    else:
        print("\n# PINS for voice/models.py (use --write to update the file in place)")
        for name, digest in pins.items():
            print(f'    "{name}": "{digest}",')
    if save_dir is not None:
        print(f"verified files saved in {save_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
