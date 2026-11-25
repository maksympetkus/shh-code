"""Memory store: encryption round trip, tamper and truncation detection, permissions, locking, crash safety and
the secret guard. Offline; the per-test XDG directories from conftest.py keep the real home untouched."""
import hashlib
import multiprocessing
import os
import stat
import struct
import threading
from pathlib import Path

import pytest

from shh_code import cachesalt, keyfile, memory
from shh_code.memory import (
    MAGIC,
    MemoryCorrupt,
    MemoryNotFound,
    MemoryRefused,
    MemoryStore,
    check_text,
    default_memory_dir,
    find_secret,
    index_text,
)
from shh_code.sessions import (
    PassphraseRequired,
    SessionError,
    SessionStore,
    WrongKey,
    default_data_dir,
)


def make_store(project, **kw):
    return MemoryStore(SessionStore(fsync=False), project, fsync=False, **kw)


@pytest.fixture
def store(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    return make_store(proj)


def test_round_trip_and_persistence(store, tmp_path):
    a = store.add("project", "Run tests with pytest -q", "python -m pytest -q from the repo root", "user")
    b = store.add("user", "Prefers British spelling", "", "model")
    again = make_store(tmp_path / "proj")
    assert again.get(a.id).body == "python -m pytest -q from the repo root"
    assert again.get(b.id).scope == "user" and again.get(b.id).source == "model"
    old, new = again.update(a.id, body="pytest -q -x", source="model")
    assert old.body.startswith("python") and new.body == "pytest -q -x" and new.rev == 2 and new.title == old.title
    assert make_store(tmp_path / "proj").get(a.id).rev == 2
    again.delete(b.id)
    with pytest.raises(MemoryNotFound):
        make_store(tmp_path / "proj").get(b.id)
    assert again.counts() == (0, 1)


def test_store_file_holds_no_plaintext(store):
    e = store.add("project", "pytest conventions", "always run pytest with -q", "user")
    for scope in ("project",):
        data = store.path(scope).read_bytes()
        assert data.startswith(MAGIC)
        assert b"pytest" not in data and b"conventions" not in data and e.id.encode() in data


def test_scopes_live_where_documented(store, tmp_path):
    store.add("user", "u", "", "user")
    store.add("project", "p", "", "user")
    base = default_data_dir().parent / "memory"
    assert default_memory_dir() == base
    assert store.path("user") == base / "user.vcm"
    from shh_code.sessions import project_hash
    assert store.path("project") == base / f"{project_hash(tmp_path / 'proj')}.vcm"
    assert base == Path(os.environ["HOME"]) / ".shh" / "memory"


def test_permissions_0700_and_0600(store):
    store.add("user", "a title", "a body", "user")
    base = store.base_dir
    for d in (base, base.parent):
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    for f in base.iterdir():
        assert stat.S_IMODE(os.stat(f).st_mode) == 0o600, f.name


def test_missing_store_creates_nothing(tmp_path):
    s = make_store(tmp_path)
    assert s.load("user") == [] and s.counts() == (0, 0) and index_text(s) is None
    root = default_data_dir().parent
    assert not root.exists()


# ------------------------------------------------------------------ tampering

def test_every_bit_flip_is_detected(store):
    store.add("project", "first", "body one", "user")
    store.add("project", "second", "body two", "model")
    path = store.path("project")
    good = path.read_bytes()
    for i in range(len(good)):
        bad = bytearray(good)
        bad[i] ^= 0x01
        path.write_bytes(bytes(bad))
        with pytest.raises(SessionError):
            store.load("project")
    path.write_bytes(good)
    assert len(store.load("project")) == 2


def test_truncated_file_is_detected(store):
    store.add("project", "first", "body", "user")
    path = store.path("project")
    good = path.read_bytes()
    for n in range(len(good)):
        path.write_bytes(good[:n])
        with pytest.raises(MemoryCorrupt):
            store.load("project")


def test_file_moved_to_another_scope_is_rejected(store):
    store.add("user", "about me", "body", "user")
    store.path("project").write_bytes(store.path("user").read_bytes())
    with pytest.raises(MemoryCorrupt):
        store.load("project")


def _reseal_trailer(store, scope, data):
    """Recompute the whole-file trailer with the real key, so only the record-level AAD can catch a change."""
    params, master = store.keys.write_key()
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from shh_code.sessions import _hkdf
    end = len(data) - 28
    plen = struct.unpack(">H", data[9:11])[0]
    count = struct.unpack(">I", data[11 + plen + 16:11 + plen + 20])[0]
    nonce = os.urandom(12)
    tag = AESGCM(_hkdf(master, b"memory/aead")).encrypt(
        nonce, b"", memory._trailer_aad(store._scope_id(scope), count, hashlib.sha256(data[:end]).digest()))
    return data[:end] + nonce + tag


def _record_offset(data):
    plen = struct.unpack(">H", data[9:11])[0]
    return 11 + plen + 16 + 4  # header, key check value, count


@pytest.mark.parametrize("what", ["id", "revision", "scope"])
def test_record_aad_binds_scope_id_and_revision(store, what):
    e = store.add("project", "title", "body", "user")
    path = store.path("project")
    data = bytearray(path.read_bytes())
    pos = _record_offset(data)
    assert data[pos] == 8 and data[pos + 1:pos + 9] == e.id.encode()
    if what == "id":
        other = ("0" if e.id[0] != "0" else "1") + e.id[1:]
        data[pos + 1:pos + 9] = other.encode()
        scope = "project"
    elif what == "revision":
        data[pos + 9:pos + 13] = struct.pack(">I", 2)
        scope = "project"
    else:  # the same bytes presented as the user scope, with a trailer that is valid for that scope
        scope = "user"
    path_to = store.path(scope)
    path_to.write_bytes(_reseal_trailer(store, scope, bytes(data)))
    with pytest.raises(MemoryCorrupt, match="record 0 failed authentication"):
        store.load(scope)


def test_wrong_install_key_is_not_reported_as_tampering(store):
    store.add("user", "t", "b", "user")
    key = store.keys.key_path
    key.write_text(os.urandom(32).hex() + "\n")
    with pytest.raises(WrongKey):
        make_store(store.project).load("user")


def test_passphrase_mode_needs_the_passphrase(tmp_path):
    keys = SessionStore(fsync=False, scrypt_params=(2 ** 4, 1, 1))
    keys.set_passphrase("correct horse battery")
    s = MemoryStore(keys, tmp_path, fsync=False)
    s.add("user", "t", "b", "user")
    data = s.path("user").read_bytes()
    assert b'"kdf":"scrypt"' in data
    locked = MemoryStore(SessionStore(fsync=False, use_env=False), tmp_path, fsync=False)
    with pytest.raises(PassphraseRequired):
        locked.load("user")


# ------------------------------------------------------------------ concurrency and crashes

def test_threads_lose_no_update(tmp_path):
    def worker(n):
        s = make_store(tmp_path)
        for i in range(8):
            s.add("project", f"t{n}-{i}", "b", "user")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    titles = {e.title for e in make_store(tmp_path).load("project")}
    assert titles == {f"t{n}-{i}" for n in range(4) for i in range(8)}


def _child(project, n):
    s = make_store(project)
    for i in range(5):
        s.add("project", f"p{n}-{i}", "b", "user")


def test_processes_lose_no_update(tmp_path):
    make_store(tmp_path).add("project", "seed", "", "user")  # key file exists before the children start
    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=_child, args=(tmp_path, n)) for n in range(3)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(30)
        assert p.exitcode == 0
    titles = {e.title for e in make_store(tmp_path).load("project")}
    assert titles == {"seed"} | {f"p{n}-{i}" for n in range(3) for i in range(5)}


def test_held_lock_makes_writers_wait_then_give_up(store, monkeypatch):
    import fcntl
    store.add("project", "first", "", "user")
    lock = store.base_dir / f".{store.path('project').name}.lock"
    fd = os.open(lock, os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    monkeypatch.setattr(memory, "LOCK_TRIES", 3)
    try:
        with pytest.raises(memory.MemoryBusy):
            store.add("project", "second", "", "user")
        assert len(store.load("project")) == 1  # readers need no lock
    finally:
        os.close(fd)
    store.add("project", "second", "", "user")


@pytest.mark.parametrize("where", ["write", "replace"])
def test_crash_mid_write_leaves_the_old_store(store, monkeypatch, where):
    store.add("project", "kept", "body", "user")
    before = store.path("project").read_bytes()
    if where == "write":
        def partial(fd, data):
            os.write(fd, data[:len(data) // 2])
            raise KeyboardInterrupt
        monkeypatch.setattr(memory, "_write_all", partial)
    else:
        def boom(src, dst):
            raise KeyboardInterrupt
        monkeypatch.setattr(memory.os, "replace", boom)
    with pytest.raises(KeyboardInterrupt):
        store.add("project", "lost", "body", "user")
    monkeypatch.undo()
    assert store.path("project").read_bytes() == before
    assert [e.title for e in store.load("project")] == ["kept"]
    assert not [p for p in store.base_dir.iterdir() if p.name.endswith(".tmp")]


def test_stale_temp_file_from_a_killed_writer_is_ignored_and_cleaned(store):
    store.add("project", "kept", "body", "user")
    stale = store.base_dir / f".{store.path('project').name}.deadbeef.tmp"
    stale.write_bytes(b"half a file")
    assert [e.title for e in store.load("project")] == ["kept"]
    store.add("project", "more", "", "user")
    assert not stale.exists()


# ------------------------------------------------------------------ the secret guard

PEM = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH PRIVATE KEY-----"


@pytest.mark.parametrize("text, what", [
    (PEM, "PEM private key"),
    ("-----BEGIN RSA PRIVATE KEY-----", "PEM private key"),
    ("use sk-proj-abcdefghijklmnopqrstuvwx for the API", "sk-"),
    ("AKIAIOSFODNN7EXAMPLE is the access key", "AWS access key"),
    ("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "AWS secret"),
    ("token ghp_abcdefghijklmnopqrstuvwxyz0123456789", "GitHub"),
    ("xoxb-123456789012-abcdefghij", "Slack"),
    ("bearer Zx9Qm2Lp7Rt4Vw8Ks3Nd6Hf1Jb5Gc0YaQe", "access token"),
])
def test_secret_patterns_are_refused_without_echo(store, text, what):
    with pytest.raises(MemoryRefused) as info:
        store.add("project", "a note", text, "model")
    msg = str(info.value)
    assert what in msg and text not in msg
    assert store.load("project") == []


@pytest.mark.parametrize("text", [
    "commit 3f9a2c1b4d5e6f708192a3b4c5d6e7f8091a2b3c fixed it",
    "/usr/local/lib/python3.11/site-packages/shh_code/memory.py",
    "Use pytest -q and keep functions_under_forty_characters_long_please",
    "sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
])
def test_ordinary_text_is_allowed(text):
    assert find_secret(text) is None


def test_key_file_contents_are_refused(store, tmp_path, monkeypatch):
    secret = "tf-ThisIsTheKeyFile-0123456789"
    f = tmp_path / "TINFOIL_API_KEY"
    f.write_text(secret + "\n")
    monkeypatch.setattr(memory, "key_file_paths", lambda: [f])
    with pytest.raises(MemoryRefused) as info:
        store.add("user", "remember this", f"the key is {secret}", "model")
    assert secret not in str(info.value)


def test_env_key_and_loaded_secret_are_refused(store, monkeypatch):
    monkeypatch.setenv("SOMETHING_API_KEY", "envsecretvalue1")
    with pytest.raises(MemoryRefused):
        store.add("user", "env", "it is envsecretvalue1", "user")
    keyfile.remember_secret("rememberedsecret42")
    with pytest.raises(MemoryRefused):
        store.add("user", "rememberedsecret42", "", "user")


def test_cache_secret_and_salt_are_refused(store):
    salt = cachesalt.cache_salt()
    secret = cachesalt.secret_path().read_text().strip()
    for text in (secret, salt):
        keyfile._loaded.discard(text)  # only the store's own guard may catch it
        with pytest.raises(MemoryRefused) as info:
            store.add("user", "cache", text, "user")
        assert text not in str(info.value)


def test_length_limits():
    with pytest.raises(MemoryRefused):
        check_text("x" * 101, "")
    with pytest.raises(MemoryRefused):
        check_text("t", "x" * 2001)
    with pytest.raises(MemoryRefused):
        check_text("   ", "body")
    assert check_text(" two\nlines ", " b ") == ("two lines", "b")


def test_index_is_newest_first_and_capped(store, monkeypatch):
    times = iter(f"2026-10-07T12:{m:02d}:00Z" for m in range(60))
    monkeypatch.setattr(memory, "_now", lambda: next(times))
    for i in range(53):
        store.add("project", f"note {i}", "", "user")
    store.add("user", "me", "", "user")
    text = index_text(store)
    lines = text.splitlines()
    assert lines[1] == "user:" and "] me" in lines[2]
    assert lines[3] == "project:" and lines[4].endswith("note 52")
    assert sum(1 for ln in lines if "] note" in ln) == 50
    assert "3 older project memories not listed" in text


# ------------------------------------------------------------------ review follow-ups

def test_update_merges_with_the_entry_under_the_lock(tmp_path):
    """A changes the title while B is between reading the entry and taking the lock: B's body change must not
    put the old title back."""
    a_store, b_store = make_store(tmp_path), make_store(tmp_path)
    e = a_store.add("project", "old title", "old body", "user")
    real_get = b_store.get

    def get_then_race(mid):
        found = real_get(mid)
        a_store.update(mid, title="new title", source="user")
        return found

    b_store.get = get_then_race
    _, new = b_store.update(e.id, body="new body", source="user")
    got = a_store.get(e.id)
    assert (got.title, got.body, got.rev) == ("new title", "new body", 3) == (new.title, new.body, new.rev)


def test_new_ids_are_chosen_under_the_lock(tmp_path, monkeypatch):
    from shh_code import memory
    s = make_store(tmp_path)
    first = s.add("user", "one", "", "user")
    ids = iter([first.id, first.id, "0badc0de"])
    real = memory.secrets.token_hex
    monkeypatch.setattr(memory.secrets, "token_hex", lambda n: next(ids) if n == 4 else real(n))
    assert s.add("project", "two", "", "user").id == "0badc0de"


@pytest.mark.parametrize("title,body", [("esc \x1b[31m red", ""), ("bidi \u202e txt", ""), ("zw\u200bsp", ""),
                                        ("ok", "bell \x07"), ("ok", "cr \r line"), ("ok", "sep  ")])
def test_control_and_format_characters_are_refused(tmp_path, title, body):
    with pytest.raises(MemoryRefused, match="U\\+"):
        make_store(tmp_path).add("user", title, body, "user")


def test_newlines_tabs_and_joiners_are_fine(tmp_path):
    e = make_store(tmp_path).add("user", "family \U0001F468\u200d\U0001F469", "a\n\tb", "user")
    assert e.body == "a\n\tb" and "\u200d" in e.title


def test_session_key_and_salt_are_guarded(tmp_path):
    keys = SessionStore(fsync=False)
    keys.guard_strings()
    assert not keys.key_path.exists() and not keys.salt_path.exists()  # guarding creates nothing
    keys.write_key()
    hexkey = keys.key_path.read_text().strip()
    with pytest.raises(MemoryRefused) as ex:
        MemoryStore(keys, tmp_path, fsync=False).add("user", "t", f"key {hexkey}", "user")
    assert hexkey not in str(ex.value)
    pp = SessionStore(config_dir=tmp_path / "ppconf", fsync=False, scrypt_params=(2 ** 4, 1, 1))
    pp.set_passphrase("correct horse battery")
    import json as _json
    salt = _json.loads(pp.salt_path.read_text())["salt"]
    with pytest.raises(MemoryRefused):
        MemoryStore(pp, tmp_path, fsync=False).add("user", "t", salt, "user")


def test_key_file_wiring_reads_keyfile_candidates(tmp_path, monkeypatch):
    """Without the conftest stub: the guard asks keyfile for its candidates (pointed at temporary files here,
    never the real ones) and refuses their contents."""
    from conftest import REAL_KEY_FILE_PATHS
    from shh_code import keyfile, memory
    fake = tmp_path / "keys"
    fake.mkdir()
    (fake / "TINFOIL_API_KEY").write_text("tk-not-a-real-key-but-long-enough\n")
    monkeypatch.setattr(keyfile, "default_paths", lambda name: [fake / name])
    monkeypatch.setattr(keyfile, "candidate_paths", lambda name=keyfile.KEY_NAME: [fake / name])
    monkeypatch.setattr(memory, "key_file_paths", REAL_KEY_FILE_PATHS)
    assert memory.key_file_paths() == [fake / n for n in keyfile.LOADED_KEY_NAMES]  # TINFOIL_, BRAVE_API_KEY
    with pytest.raises(MemoryRefused, match="secret this install holds"):
        make_store(tmp_path).add("user", "t", "it is tk-not-a-real-key-but-long-enough", "user")


def test_kcv_mismatch_mentions_tampering(store):
    store.add("user", "t", "b", "user")
    store.keys.key_path.write_text(os.urandom(32).hex() + "\n")
    with pytest.raises(WrongKey, match="or its header was tampered with"):
        make_store(store.project).load("user")
