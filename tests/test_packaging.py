"""Packaging: the version has one source, every run-time data file is declared as package data, and the
metadata a wheel carries is complete. The full clean-install check (build, fresh venvs, uv tool install) is
scripts/install_smoke.py; this file only holds the fast, offline part of it."""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import tomllib
from importlib.metadata import PackageNotFoundError, metadata
from pathlib import Path

import pytest

import shh_code
from shh_code import cli, package_version

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "shh_code"
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
# modules allowed to look at their own location; neither reads a data file from the package
FILE_RELATIVE_OK = {
    "keyfile.py",  # finds the API key at the root of an editable checkout
    "sandbox.py",  # keeps shh-code's own installation read-only inside the Bash sandbox
}


@pytest.mark.parametrize("argv", [["--version"], ["chat", "--version"], ["voice", "--version"]])
def test_version_flag(argv, capsys):
    mode, voice = (cli.CHAT, argv[0] == "voice") if argv[0] in ("chat", "voice") else (cli.CODE, False)
    with pytest.raises(SystemExit) as e:
        cli.build_parser(mode, voice).parse_args(argv[-1:])
    assert e.value.code == 0
    assert capsys.readouterr().out == f"shh-code {package_version()}\n"


def test_the_version_has_one_source():
    project = PYPROJECT["project"]
    assert "version" not in project and "version" in project["dynamic"]
    assert PYPROJECT["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "shh_code.__version__"}
    assert re.fullmatch(r"\d+\.\d+\.\d+", shh_code.__version__)


def test_installed_metadata_matches_the_source():
    # fails after a version bump until the editable install is refreshed (pip install -e .), so --version
    # never reports a stale number
    try:
        installed = metadata("shh-code")["Version"]
    except PackageNotFoundError:
        pytest.skip("shh-code is not installed in this environment")
    assert installed == shh_code.__version__


def test_version_falls_back_without_metadata(monkeypatch):
    import importlib.metadata as md

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(md, "version", missing)
    assert package_version() == shh_code.__version__


def _data_files() -> list[str]:
    return sorted(str(p.relative_to(PKG)) for p in PKG.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".py", ".pyc")
                  and p.name != ".DS_Store")


def test_every_data_file_is_package_data():
    patterns = PYPROJECT["tool"]["setuptools"]["package-data"]["shh_code"]
    missing = [f for f in _data_files() if not any(fnmatch.fnmatch(f, pat) for pat in patterns)]
    assert not missing, f"add these to [tool.setuptools.package-data] in pyproject.toml: {missing}"


def test_no_module_loads_files_from_the_package_unnoticed():
    # a new importlib.resources or __file__ lookup means a new data file to ship: declare it as package data
    # (and check it in scripts/install_smoke.py), then add the module here
    found = set()
    for path in PKG.rglob("*.py"):
        text = path.read_text()
        if "__file__" in text or "importlib.resources" in text or "importlib_resources" in text:
            found.add(str(path.relative_to(PKG)))
    assert found <= FILE_RELATIVE_OK, sorted(found - FILE_RELATIVE_OK)


def test_wheel_metadata_is_complete():
    project = PYPROJECT["project"]
    assert project["readme"] == "README.md" and (ROOT / "README.md").is_file()
    assert project["requires-python"] == ">=3.11"
    assert project["description"] and project["dependencies"]
    classifiers = project["classifiers"]
    for v in ("3.11", "3.12", "3.13", "3.14"):
        assert f"Programming Language :: Python :: {v}" in classifiers
    assert {"Operating System :: MacOS", "Operating System :: POSIX :: Linux"} <= set(classifiers)
    assert set(project["scripts"]) == {"shh-code", "shh"}
    assert {"test", "dev", "voice"} <= set(project["optional-dependencies"])
    assert project["license"] == "MIT OR Apache-2.0"
    assert project["license-files"] == ["LICENSE-MIT", "LICENSE-APACHE"]
    assert not [c for c in classifiers if c.startswith("License ::")]  # PEP 639: the expression replaces them


def test_both_licence_files_are_the_standard_texts():
    mit = (ROOT / "LICENSE-MIT").read_text()
    assert mit.startswith("MIT License\n\nCopyright (c) 2026 The shh-code authors\n")
    assert "Permission is hereby granted, free of charge" in mit
    apache = (ROOT / "LICENSE-APACHE").read_bytes()
    # MD5 of https://www.apache.org/licenses/LICENSE-2.0.txt, byte for byte
    assert hashlib.md5(apache).hexdigest() == "3b83ef96387f14655fc854ddc3c6bd57"


def test_the_sdist_keeps_secrets_out():
    manifest = (ROOT / "MANIFEST.in").read_text()
    for pattern in ("*_API_KEY", "*.key", ".env", "cache_secret", "session_key"):
        assert re.search(rf"^global-exclude .*(?<!\S){re.escape(pattern)}(?!\S)", manifest, re.M), pattern
    for d in ("tests", "scripts", "docs"):
        assert f"graft {d}" in manifest
    assert re.search(r"^prune docs/media$", manifest, re.M)  # the README's GIF stays out of the sdist


def test_the_manifest_ships_the_amd_chains_and_nothing_secret(tmp_path):
    """MANIFEST.in, run by setuptools' own template code over a tree with keys planted where a checkout might
    have them: only AMD's two public certificate chains come back of the .pem files, and no key or secret."""
    from setuptools.command.egg_info import FileList

    fixture = "tests/fixtures/somewhere"
    plant = ["tests/test_x.py", f"{fixture}/cache_secret", f"{fixture}/session_key",
             f"{fixture}/TINFOIL_API_KEY", f"{fixture}/OPENAI_API_KEY.txt", f"{fixture}/session_salt",
             f"{fixture}/server.pem", f"{fixture}/id.key", f"{fixture}/.env", f"{fixture}/.env.local",
             "tests/TINFOIL_API_KEY", "tests/my_api_key.json", "scripts/.env.prod", "docs/cert.pem",
             "docs/media/shh-demo.gif", "tests/fixtures/tinfoil/amd_genoa_chain.pem",
             "tests/fixtures/tinfoil/amd_turin_chain.pem", "tests/fixtures/tinfoil/amd_other_chain.pem"]
    for rel in plant:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x")
    (tmp_path / "CHANGELOG.md").write_text("x")
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        fl = FileList()
        fl.findall()
        for line in (ROOT / "MANIFEST.in").read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                fl.process_template_line(line)
    finally:
        os.chdir(old)
    got = set(fl.files)
    assert got == {"CHANGELOG.md", "tests/test_x.py", "tests/fixtures/tinfoil/amd_genoa_chain.pem",
                   "tests/fixtures/tinfoil/amd_turin_chain.pem"}, sorted(got)


def test_pyproject_lines_carry_at_most_one_comment():
    """Two comments run together on one line read as one garbled sentence (review F3, P11)."""
    text = (ROOT / "pyproject.toml").read_text()
    assert not [ln for ln in text.splitlines() if ln.count("  # ") > 1]
