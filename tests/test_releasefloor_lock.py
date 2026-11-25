"""Release floors under concurrent shh-code processes (attestation/releasefloor.py).

Two instances that attest at the same time each read the floors file, raise one repo's floor and write the
file back. Without a cross-process lock the second write drops the first one's floor. Every change now runs
under an flock on .release_floors.json.lock; when that lock cannot be had the change fails closed and the file
is left as it was.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from shh_code.attestation import releasefloor as rf

fcntl = pytest.importorskip("fcntl")

WORKERS = 4
ROUNDS = 40

# each worker waits for the go file, then raises its own repo's floor ROUNDS times
WORKER = textwrap.dedent("""
    import os, sys, time
    from pathlib import Path
    from shh_code.attestation import releasefloor as rf
    path, go, name, rounds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    rf.persist(path)
    while not go.exists():
        time.sleep(0.001)
    for i in range(1, rounds + 1):
        rf.record(f"org/{name}", f"v0.{i}.0")
""")


def _run_workers(tmp_path, names, rounds):
    path, go = tmp_path / "state" / rf.FILE_NAME, tmp_path / "go"
    path.parent.mkdir(mode=0o700)  # first-seen times an older shh-code wrote: every writer must carry them along
    path.write_text(json.dumps({"version": 1, "floors": {}, "first_seen": {"org/old": {"v0.1.0": 1000.0}}}))
    path.chmod(0o600)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SHH_")}
    env["SHH_HOME"] = str(tmp_path / "home")
    procs = [subprocess.Popen([sys.executable, "-c", WORKER, str(path), str(go), n, str(rounds)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for n in names]
    try:
        time.sleep(0.5)  # every worker imported and waiting
        go.touch()
        for p in procs:
            _, err = p.communicate(timeout=120)
            assert p.returncode == 0, err[-800:]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    return path


def test_concurrent_processes_never_lose_each_others_floors(tmp_path):
    """Several processes, each recording a different repo many times at once: the file ends with every repo's
    highest floor, and the first-seen times an older version wrote (without the flock this loses a repo almost
    every run)."""
    names = [f"r{i}" for i in range(WORKERS)]
    for attempt in range(3):
        d = tmp_path / str(attempt)
        d.mkdir()
        path = _run_workers(d, names, ROUNDS)
        data = json.loads(path.read_text())
        assert data["floors"] == {f"org/{n}": f"v0.{ROUNDS}.0" for n in names}
        assert data["first_seen"] == {"org/old": {"v0.1.0": 1000.0}}
        assert sorted(os.listdir(path.parent)) == [f".{rf.FILE_NAME}.lock", rf.FILE_NAME]  # no temp file left


def test_record_merges_what_another_process_wrote_meanwhile(tmp_path):
    """A process whose in-memory copy is stale (another one wrote since it last read) keeps the other's floors
    and never lowers a floor that is already higher on disk."""
    path = tmp_path / rf.FILE_NAME
    rf.persist(path)
    rf.record("org/a", "v0.2.0")
    other = {"version": 1, "floors": {"org/a": "v0.5.0", "org/b": "v1.0.0"}, "first_seen": {}}
    path.write_text(json.dumps(other))
    rf.record("org/a", "v0.3.0")  # higher than what this process had, lower than the file's
    rf.record("org/c", "v0.1.0")
    assert json.loads(path.read_text())["floors"] == {"org/a": "v0.5.0", "org/b": "v1.0.0", "org/c": "v0.1.0"}


def _hold_lock(path):
    fd = os.open(path.parent / f".{rf.FILE_NAME}.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def test_a_lock_that_cannot_be_had_fails_closed_and_changes_nothing(tmp_path, monkeypatch):
    path = tmp_path / rf.FILE_NAME
    rf.persist(path)
    rf.record("org/a", "v0.2.0")
    before = path.read_bytes()
    monkeypatch.setattr(rf, "LOCK_TRIES", 3)
    monkeypatch.setattr(rf, "LOCK_WAIT", 0.001)
    fd = _hold_lock(path)  # a separate open file description, so it blocks this process's flock as well
    try:
        with pytest.raises(rf.RollbackError, match="locked by another shh-code process; nothing was changed"):
            rf.record("org/a", "v0.3.0")
        assert path.read_bytes() == before
        rf.check("org/a", "v0.2.0")  # reading needs no lock
    finally:
        os.close(fd)
    rf.record("org/a", "v0.3.0")  # once the other process lets go, the change goes through
    assert json.loads(path.read_text())["floors"] == {"org/a": "v0.3.0"}


def test_a_read_only_run_takes_no_lock(tmp_path, monkeypatch):
    """--incognito and --sealed never write the file, so another process's lock never holds them up."""
    path = tmp_path / rf.FILE_NAME
    path.write_text(json.dumps({"version": 1, "floors": {"org/a": "v0.2.0"}, "first_seen": {}}))
    monkeypatch.setattr(rf, "LOCK_TRIES", 1)
    fd = _hold_lock(path)
    try:
        rf.persist(path, write=False)
        rf.record("org/a", "v0.3.0")
        assert rf.floor("org/a") == "v0.3.0"
    finally:
        os.close(fd)
    assert json.loads(path.read_text())["floors"] == {"org/a": "v0.2.0"}
