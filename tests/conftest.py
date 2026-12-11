"""Every test runs with its own HOME (so its own ~/.shh) and its own XDG data, config and cache directories, so
nothing (saved sessions, the session key, the cache secret, voice models) is ever read from or written to the real home directory. SHH_HOME is unset."""
import os

import pytest

from shh_code import memory as _memory


@pytest.fixture(autouse=True)
def _isolated_xdg(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("xdg")
    monkeypatch.setenv("XDG_DATA_HOME", str(root / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
    monkeypatch.setenv("HOME", str(root / "home"))  # the ~/.config, ~/.local/share and ~/.cache defaults too
    (root / "home").mkdir()
    import os
    for name in list(os.environ):
        if name.startswith("SHH_CODE_") or name == "SHH_HOME":
            monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def _no_restart_without_secret_env(monkeypatch):
    """cli.main() called in-process with no arguments start the program over when the
    environment holds secrets (keyfile.reexec_without_secret_env); here that program would be pytest. The test
    session counts as already restarted; the tests of the restart set this back or run it in a child."""
    from shh_code import keyfile
    monkeypatch.setattr(keyfile, "_secret_env_restored", True)


@pytest.fixture(autouse=True)
def _no_retry_sleep(monkeypatch):
    """Attestation fetches retry transient failures after 0.5 s and 1.5 s; offline tests need not wait."""
    from shh_code.attestation import netretry
    monkeypatch.setattr(netretry, "sleep", lambda seconds: None)


@pytest.fixture(autouse=True)
def _fresh_release_floors():
    """The rollback floors (and the GitHub and collateral caches) live for the whole process; each test starts
    without any. The bundled collateral snapshot stays in place; collateral.bundled replaces it where needed."""
    from shh_code.attestation import collateral, ghcache, provenance, releasefloor
    releasefloor.reset()
    ghcache.reset()
    collateral.reset()
    provenance.reset_rate_limit()
    yield
    releasefloor.reset()
    ghcache.reset()
    collateral.reset()
    provenance.reset_rate_limit()


# the table this version ships with, for the tests that check it (every other test runs without it)
from shh_code.attestation import builtin_floors as _builtin_floors  # noqa: E402

REAL_BUILTIN_FLOORS = {repo: dict(lines) for repo, lines in _builtin_floors.FLOORS.items()}


class _LowestLines(dict):
    """Any release line not set here has the lowest possible floor."""

    def get(self, line, default=None):
        return dict.get(self, line) if line in self else (f"v0.0.0+{line}" if line else "v0.0.0")


class LowestFloors(dict):
    """A built-in table that admits every release except where a test sets a floor. Attestation refuses a line
    with no built-in floor at all, so tests need an entry for every repo and line they attest."""

    def __init__(self, table=None):
        super().__init__({repo: _LowestLines(lines) for repo, lines in (table or {}).items()})

    def get(self, repo, default=None):
        return dict.get(self, repo) if repo in self else _LowestLines()


def floors(table=None) -> LowestFloors:
    """The built-in table for a test: `table`'s floors, and the lowest possible floor everywhere else."""
    return LowestFloors(table)


@pytest.fixture(autouse=True)
def _no_builtin_floors(monkeypatch):
    """The offline attestation documents are older than the built-in floors this version ships with
    (attestation/builtin_floors.py), so tests start with the lowest possible floors; the floor tests set
    their own with floors()."""
    monkeypatch.setattr(_builtin_floors, "FLOORS", LowestFloors())


# the real function, for the one test that checks its wiring (after pointing keyfile at temporary files)
REAL_KEY_FILE_PATHS = _memory.key_file_paths


@pytest.fixture(autouse=True)
def _no_real_key_files(monkeypatch):
    """The memory secret guard reads the API key files; tests point it at nothing (or at their own files)."""
    from shh_code import memory
    monkeypatch.setattr(memory, "key_file_paths", lambda: [])


@pytest.fixture(autouse=True)
def _no_loaded_key_files(monkeypatch):
    """keyfile remembers which file each key was read from (and hides it from the tools and the sandbox); each
    test starts with none, so a key one test loaded does not show up in another's candidates."""
    from shh_code import keyfile
    monkeypatch.setattr(keyfile, "_source_files", {})


@pytest.fixture(autouse=True)
def _no_passwd_home(monkeypatch):
    """The refused table also covers the password database's home when HOME points elsewhere (paths.other_homes);
    tests run with a temporary HOME, so they leave the real one out unless a test points it somewhere itself."""
    from shh_code import paths

    def no_passwd_home():
        return None

    no_passwd_home.real = paths.passwd_home  # the original, for the one test that calls it (read-only)
    monkeypatch.setattr(paths, "passwd_home", no_passwd_home)


_CACHES_BEFORE: set[str] = set()


def pytest_sessionstart(session):
    import tempfile

    from shh_code import sandbox
    try:
        _CACHES_BEFORE.update(n for n in os.listdir(tempfile.gettempdir()) if n.startswith(sandbox.CACHE_PREFIX))
    except OSError:
        pass


def pytest_sessionfinish(session, exitstatus):
    """Children the PTY and failure-mode tests kill outright never run their atexit clean-up; take away the
    sandbox cache directories they left (only those of processes that are gone, and only ones that were not
    there when the run started, which may belong to a shh-code running in another pid namespace)."""
    from shh_code import sandbox
    sandbox.sweep_stale_caches(min_age=0, keep=_CACHES_BEFORE)


@pytest.fixture
def fixed_price_table(monkeypatch):
    """For tests about how costs are worked out and shown rather than about Tinfoil's current list: the price
    table as pinned on 2026-10-09, so updating pricing.py does not move their expected strings."""
    from shh_code import pricing

    monkeypatch.setattr(pricing, "PRICES", {**pricing.PRICES, "glm-5-3": pricing.Price(1.80, 5.75, 0.45),
                                            "deepseek-v4-1-flash": pricing.Price(0.65, 1.45, 0.13),
                                            "gemma4-31b": pricing.Price(0.40, 1.00)})
    monkeypatch.setattr(pricing, "WEBSEARCH_PER_CALL", 0.05)
    monkeypatch.setattr(pricing, "WEBFETCH_PER_CALL", 0.05)
    monkeypatch.setattr(pricing, "PII_FILTER_PER_CALL", 0.005)
    monkeypatch.setattr(pricing, "PRICES_CHECKED", "2026-10-09")
    monkeypatch.setattr(pricing, "stale_note", lambda today=None: "")


@pytest.fixture
def no_snapshot(monkeypatch):
    """Attest without the collateral snapshot that ships with shh-code (attestation/bundled_collateral.py), so a
    test sees only what its fake issuer serves and what it saved itself."""
    from shh_code.attestation import collateral
    monkeypatch.setattr(collateral, "bundled", lambda: {})
