"""Clean-install smoke test of the built package, offline apart from PyPI. Not part of the test suite.

Run: .venv/bin/python scripts/install_smoke.py [--python 3.11 --python 3.14] [--keep]

Builds the sdist and wheel with uv into a temporary directory (never into the checkout), then:

1. checks that no API key or local secret got into either archive, by name and by content (the key files in
   the checkout are read in this process and compared byte for byte; nothing about them is printed);
2. checks that the sdist carries the README, the tests with their fixtures, and builds a wheel with the same
   files in turn;
3. for each Python (default 3.11, and 3.14 when uv finds it), makes a fresh virtual environment, installs the
   wheel and runs the commands that need no inference (--help, --version, prices, sessions list, memory list,
   memory list) from a scratch directory outside the checkout, with HOME and SHH_HOME pointing into
   the temporary directory and every *_API_KEY variable removed, so the real ~/.shh is never touched; then
   imports every module of the package from the installed copy and loads the built-in data (price table,
   logo, deployment policy, voice pins, Sigstore's bundled TUF root);
4. installs the wheel with `uv tool install` (UV_TOOL_DIR and UV_TOOL_BIN_DIR in the temporary directory),
   runs it, and uninstalls it.

Prints one line per check (ok / FAIL / skip) and exits 1 when anything failed. Everything it made is deleted at
the end unless --keep is given.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UV = shutil.which("uv") or "/usr/local/bin/uv"
# names that must never appear in an archive
SECRET_NAMES = ("_api_key", ".env", ".key")

# runs inside the fresh environment with -I, from the scratch directory
DATA_CHECK = r"""
import importlib, importlib.resources, pkgutil, sys
import shh_code
from shh_code import __version__, package_version
assert sys.prefix in shh_code.__file__, ("not the installed copy", shh_code.__file__)
assert package_version() == __version__, (package_version(), __version__)
skipped = []
for m in pkgutil.walk_packages(shh_code.__path__, "shh_code."):
    try:
        importlib.import_module(m.name)
    except ImportError as e:  # only the optional [voice] engines may be missing
        if not m.name.startswith("shh_code.voice."):
            raise
        skipped.append(m.name)
from shh_code import logo, pricing
from shh_code.attestation import configpolicy
from shh_code.voice import models
assert pricing.PRICES and logo.CELLS
assert [n for n in dir(configpolicy) if n.isupper()], "configpolicy has no constants"
assert models.all_files()
root = importlib.resources.files("sigstore") / "_store" / "https%3A%2F%2Ftuf-repo-cdn.sigstore.dev" / "root.json"
assert root.is_file(), root
data = [p for p in importlib.resources.files("shh_code").rglob("*") if p.is_file() and p.suffix not in (".py", ".pyc")]
assert not data, data
print("modules ok" + (f" (without the voice extra: {', '.join(skipped)})" if skipped else ""))
"""


class Smoke:
    def __init__(self) -> None:
        self.failed = 0

    def report(self, ok: bool | None, what: str, detail: str = "") -> None:
        tag = "skip" if ok is None else "ok" if ok else "FAIL"
        self.failed += ok is False
        print(f"{tag:4}  {what}" + (f": {detail}" if detail else ""), flush=True)

    def run(self, what: str, argv: list[str], *, env: dict[str, str], cwd: Path, expect: str = "",
            stderr_expect: str = "") -> None:
        try:
            r = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.report(False, what, str(e))
            return
        ok = r.returncode == 0 and expect in r.stdout and stderr_expect in r.stderr and "Traceback" not in r.stderr
        detail = "" if ok else f"exit {r.returncode}; {(r.stderr or r.stdout).strip()[-300:]}"
        self.report(ok, what, detail)


def clean_env(tmp: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.upper().endswith("_API_KEY") and not k.startswith(("PYTHON", "VIRTUAL_ENV", "SHH", "XDG_", "UV_"))}
    home = tmp / "home"
    home.mkdir(exist_ok=True)
    env.update(HOME=str(home), SHH_HOME=str(home / ".shh"), NO_COLOR="1")
    return env


def key_contents() -> list[bytes]:
    out = []
    for path in sorted(ROOT.glob("*")):  # every *_API_KEY file at the root of the checkout, in any case
        if not path.name.upper().endswith("_API_KEY"):
            continue
        try:
            data = path.read_bytes().strip()
        except OSError:
            continue
        if len(data) >= 16:
            out.append(data)
    return out


def leak_check(smoke: Smoke, archives: dict[str, list[tuple[str, bytes]]]) -> None:
    keys = key_contents()
    for label, members in archives.items():
        bad_names = [n for n, _ in members if any(n.lower().endswith(s) for s in SECRET_NAMES)]
        bad_names += [n for n, _ in members if n.rsplit("/", 1)[-1] in ("cache_secret", "session_key", "session_salt")]
        hits = sum(1 for _, data in members if any(k in data for k in keys))
        smoke.report(not bad_names and not hits, f"{label}: no key or secret files",
                     f"{len(bad_names)} secret-looking names, {hits} members holding a key" if bad_names or hits else
                     f"{len(members)} members checked against {len(keys)} key file(s)")


def wheel_members(path: Path) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(path) as z:
        return [(n, z.read(n)) for n in z.namelist() if not n.endswith("/")]


def sdist_members(path: Path) -> list[tuple[str, bytes]]:
    out = []
    with tarfile.open(path) as t:
        for m in t.getmembers():
            f = t.extractfile(m) if m.isfile() else None
            if f is not None:
                out.append((m.name, f.read()))
    return out


def python_smoke(smoke: Smoke, version: str, wheel: Path, tmp: Path) -> None:
    venv = tmp / f"venv-{version}"
    env = clean_env(tmp)
    r = subprocess.run([UV, "venv", "--quiet", "--python", version, str(venv)], env=env, capture_output=True,
                       text=True, timeout=300)
    if r.returncode:
        smoke.report(None, f"py{version}: no interpreter", r.stderr.strip()[-200:])
        return
    r = subprocess.run([UV, "pip", "install", "--quiet", "--python", str(venv / "bin" / "python"), str(wheel)],
                       env=env, capture_output=True, text=True, timeout=600)
    smoke.report(r.returncode == 0, f"py{version}: install wheel", r.stderr.strip()[-300:] if r.returncode else "")
    if r.returncode:
        return
    cwd = tmp / "cwd"
    cwd.mkdir(exist_ok=True)
    b = venv / "bin"
    version_line = f"shh-code {wheel.name.split('-')[1]}"
    for what, argv, kw in (
        ("shh-code --help", [str(b / "shh-code"), "--help"], {"expect": "usage: shh-code"}),
        ("shh --help", [str(b / "shh"), "--help"], {"expect": "usage: shh-code"}),
        ("shh-code chat --help", [str(b / "shh-code"), "chat", "--help"], {"expect": "usage: shh-code chat"}),
        ("shh-code voice --help", [str(b / "shh-code"), "voice", "--help"], {"expect": "usage: shh-code voice"}),
        ("shh-code --version", [str(b / "shh-code"), "--version"], {"expect": version_line}),
        ("shh --version", [str(b / "shh"), "--version"], {"expect": version_line}),
        ("shh-code prices", [str(b / "shh-code"), "prices"], {"expect": "Tinfoil prices pinned"}),
        ("shh-code sessions list (empty home)", [str(b / "shh-code"), "sessions", "list"], {}),
        ("shh-code memory list (empty home)", [str(b / "shh-code"), "memory", "list"], {}),
        ("import shh_code + built-in data", [str(b / "python"), "-I", "-c", DATA_CHECK], {"expect": "modules ok"}),
    ):
        smoke.run(f"py{version}: {what}", argv, env=env, cwd=cwd, **kw)
    home = Path(env["HOME"])
    keys = home / ".shh" / "keys"
    smoke.report(not keys.exists() or not any(keys.iterdir()), f"py{version}: no keys created in the scratch home")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--python", action="append", help="Python version for the fresh venv (repeatable; "
                                                        "default 3.11 and 3.14)")
    ap.add_argument("--keep", action="store_true", help="keep the temporary directory and print its path")
    args = ap.parse_args()
    smoke = Smoke()
    tmp = Path(tempfile.mkdtemp(prefix="shh-install-smoke-"))
    try:
        out = tmp / "dist"
        r = subprocess.run([UV, "build", "--quiet", "--out-dir", str(out), str(ROOT)], env=clean_env(tmp),
                           capture_output=True, text=True, timeout=600)
        smoke.report(r.returncode == 0, "uv build (sdist + wheel)", r.stderr.strip()[-300:] if r.returncode else "")
        if r.returncode:
            return 1
        wheel, sdist = next(out.glob("*.whl")), next(out.glob("*.tar.gz"))
        wm, sm = wheel_members(wheel), sdist_members(sdist)
        leak_check(smoke, {"wheel": wm, "sdist": sm})
        names = {n.split("/", 1)[1] for n, _ in sm}
        for need in ("README.md", "tests/conftest.py", "tests/golden/sandbox/seatbelt_offline.sb",
                     "tests/fixtures/tinfoil/v3_snp_glm.json", "scripts/pin_voice_models.py"):
            smoke.report(need in names, f"sdist has {need}")
        smoke.report(not any("__pycache__" in n or n.endswith(".DS_Store") for n in names), "sdist has no clutter")
        meta = next(d for n, d in wm if n.endswith(".dist-info/METADATA")).decode()
        for field in ("Requires-Python: >=3.11", "Description-Content-Type: text/markdown", "Classifier: ",
                      "Provides-Extra: voice", "License-Expression: MIT OR Apache-2.0"):
            smoke.report(field in meta, f"wheel METADATA has {field.strip()}")
        for lic in ("LICENSE-MIT", "LICENSE-APACHE"):
            smoke.report(any(n.endswith(f".dist-info/licenses/{lic}") for n, _ in wm), f"wheel has {lic}")
            smoke.report(lic in names, f"sdist has {lic}")
        again = tmp / "from-sdist"
        r = subprocess.run([UV, "build", "--quiet", "--wheel", "--out-dir", str(again), str(sdist)],
                           env=clean_env(tmp), capture_output=True, text=True, timeout=600)
        same = r.returncode == 0 and sorted(n for n, _ in wheel_members(next(again.glob("*.whl")))) == sorted(
            n for n, _ in wm)
        smoke.report(same, "sdist builds the same wheel", r.stderr.strip()[-300:] if r.returncode else "")

        for version in args.python or ["3.11", "3.14"]:
            python_smoke(smoke, version, wheel, tmp)

        env = clean_env(tmp)
        env.update(UV_TOOL_DIR=str(tmp / "uv-tools"), UV_TOOL_BIN_DIR=str(tmp / "uv-bin"))
        cwd = tmp / "cwd"
        cwd.mkdir(exist_ok=True)
        py = (args.python or ["3.11"])[0]
        smoke.run("uv tool install <wheel>", [UV, "tool", "install", "--quiet", "--python", py, str(wheel)],
                  env=env, cwd=cwd)
        smoke.run("uv tool: shh-code --version", [str(tmp / "uv-bin" / "shh-code"), "--version"], env=env, cwd=cwd,
                  expect="shh-code ")
        smoke.run("uv tool: shh --version", [str(tmp / "uv-bin" / "shh"), "--version"], env=env, cwd=cwd,
                  expect="shh-code ")
        smoke.run("uv tool uninstall shh-code", [UV, "tool", "uninstall", "shh-code"], env=env, cwd=cwd)
        smoke.report(not (tmp / "uv-bin" / "shh-code").exists(), "uv tool uninstall removed the command")
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print("all checks passed" if not smoke.failed else f"{smoke.failed} check(s) failed")
    return 1 if smoke.failed else 0


if __name__ == "__main__":
    sys.exit(main())
