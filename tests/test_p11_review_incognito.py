"""Incognito writes nothing under HOME or any XDG directory: the CLI with startup, /model, /effort and
/compact against a scripted backend, the real Tinfoil backend's construction, and sigstore's TUF trust root,
which goes to the temporary directory only (checked offline against the installed sigstore)."""
import os
from pathlib import Path

import pytest

from shh_code import cli
from shh_code.attestation import provenance
from test_p11_cli_main import PoolBackend, env, files_under  # noqa: F401  (env is a fixture)

XDG = ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR")


@pytest.fixture
def empty_home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("HOME", str(root))
    for var in XDG:
        d = root / var.lower()
        d.mkdir()
        monkeypatch.setenv(var, str(d))
    return root


def test_incognito_cli_run_writes_nothing(env, empty_home, capsys):
    env.use(PoolBackend(["first answer " * 40, "second answer " * 40, "SUMMARY of it", "after"]))
    code = env.run("--incognito", lines=["hello", "more", "/model m-two", "/effort high", "/compact",
                                         "and on", "/exit"])
    out = capsys.readouterr().out
    assert code == 0 and "Switched to m-two." in out and "Effort set to high." in out and "Compacted" in out
    assert files_under(empty_home) == [] and files_under(env.project) == []


def test_incognito_tinfoil_backend_writes_nothing(empty_home, monkeypatch):
    monkeypatch.setenv("TINFOIL_API_KEY", "tf-FAKEKEY-incognito-0123456789abcdef")
    backend = cli._make_tinfoil(cli.build_parser().parse_args(["--incognito"]))
    try:
        assert backend.incognito
        backend._default_services(backend._http)  # sets up the throwaway trust-root location
    finally:
        backend.close()
    assert files_under(empty_home) == []


def test_sigstore_trust_root_goes_to_the_temporary_directory_only(empty_home, tmp_path, monkeypatch):
    sigstore_models = pytest.importorskip("sigstore.models")
    real = sigstore_models.ClientTrustConfig.production.__func__
    # offline: sigstore seeds the trust root from its embedded copy, through the same directory lookup
    monkeypatch.setattr(sigstore_models.ClientTrustConfig, "production",
                        classmethod(lambda cls, offline=False: real(cls, offline=True)))
    tuf_dir = tmp_path / "tuf"
    tuf_dir.mkdir()
    verifier = provenance._production_verifier(str(tuf_dir))
    try:
        assert verifier is not None
        assert files_under(empty_home) == []
        written = files_under(tuf_dir)
        assert any(p.name == "trusted_root.json" for p in written)
        assert all(p.is_relative_to(tuf_dir) for p in written)
    finally:
        provenance._verifiers.pop(str(tuf_dir), None)
    from sigstore._internal import tuf as sigstore_tuf
    assert Path(sigstore_tuf._get_dirs("https://x")[0]).is_relative_to(Path(os.environ["XDG_DATA_HOME"]))


@pytest.mark.parametrize("flag", ["--incognito", "--i"])
def test_incognito_run_writes_nothing_under_home(env, empty_home, capsys, flag):
    """An incognito run (flag spelled out or abbreviated) creates nothing anywhere under HOME, ~/.shh included."""
    before = sorted(empty_home.rglob("*"))
    env.use(PoolBackend(["an answer"]))
    assert env.run(flag, lines=["hello", "/exit"]) == 0
    assert sorted(empty_home.rglob("*")) == before
