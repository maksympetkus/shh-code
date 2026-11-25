import os
import stat
import struct

import pytest

from shh_code import keyfile, sessions
from shh_code.sessions import (
    NullWriter,
    PassphraseRequired,
    SessionCorrupt,
    SessionError,
    SessionSecretError,
    SessionStore,
    WrongKey,
    WrongPassphrase,
)

FAST = (2 ** 4, 8, 1)  # scrypt parameters that keep the tests quick
PROMPT = "please refactor the frobnicator in widget_factory.py"
API_KEY = "vk-test-0123456789abcdef-SUPERSECRET"
CACHE_SECRET = "c0ffee" * 10 + "abcd"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    monkeypatch.delenv(sessions.PASSPHRASE_ENV, raising=False)
    monkeypatch.setattr(keyfile, "_loaded", set())


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "project"
    p.mkdir()
    return p


def store(tmp_path, **kw):
    kw.setdefault("scrypt_params", FAST)
    kw.setdefault("fsync", False)
    return SessionStore(tmp_path / "data", tmp_path / "config", **kw)


META = {"title": "first", "created": "2026-10-07T10:00:00Z", "backend": "tinfoil", "model": "m1", "cwd": "/x"}


def write_full(st, proj, **kw):
    with st.new_session(dict(META), proj) as w:
        w.add_message({"role": "user", "content": PROMPT})
        w.add_message({"role": "assistant", "content": "ok", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": "{\"path\": \"a.py\"}"}}]})
        w.add_message({"role": "tool", "tool_call_id": "call_1", "content": "file text"})
        w.append({"type": "subagent_summary", "label": "explore-1", "summary": "found it", "tokens": 12})
        w.append({"type": "usage", "turn": 1, "input": 100, "output": 20, "cached": 50})
        w.append({"type": "audit", "turn": 1, "backend": "tinfoil", "model": "m1", "enclave": "e.example",
                  "repo": "org/repo@v1", "platform": "TDX", "gpus": 8, "strict": True, "ts": 1.5})
        w.append({"type": "rename", "title": "renamed"})
        w.append({"type": "todos", "todos": [{"content": "x", "status": "pending"}]})
        return w.session_id, w.path


def records(path):
    """(header bytes, [raw record blobs incl. length prefix])"""
    data = path.read_bytes()
    plen = struct.unpack(">H", data[9:11])[0]
    pos = 11 + plen + sessions.KCV_BYTES + sessions.MAC_BYTES
    head, recs = data[:pos], []
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        recs.append(data[pos:pos + 4 + n])
        pos += 4 + n
    return head, recs


def mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def test_round_trip_all_types(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    s = st.load(sid[:6], proj)
    assert s.id == sid and s.mode == "keyfile"
    assert s.meta == META and s.title == "renamed" and s.turns == 1
    assert [m["role"] for m in s.messages] == ["user", "assistant", "tool"]
    assert s.messages[0]["content"] == PROMPT
    assert s.messages[1]["tool_calls"][0]["function"]["name"] == "Read"
    assert s.messages[2]["tool_call_id"] == "call_1"
    assert s.subagent_summaries[0]["summary"] == "found it"
    assert s.usage[0]["cached"] == 50
    assert s.audits[0]["strict"] is True and s.audits[0]["gpus"] == 8
    assert s.todos == [{"content": "x", "status": "pending"}]
    assert len(s.records) == 9


def test_resume_appends_with_next_index(tmp_path, proj):
    st = store(tmp_path)
    sid, _ = write_full(st, proj)
    with st.open_append(sid, proj) as w:
        assert w.count == 9
        w.add_message({"role": "user", "content": "more"})
    s = store(tmp_path).load(sid, proj)
    assert s.messages[-1]["content"] == "more" and s.turns == 2


def test_writer_lock_refuses_second_writer(tmp_path, proj):
    st = store(tmp_path)
    with st.new_session(dict(META), proj) as w:
        with pytest.raises(sessions.SessionBusy):
            st.open_append(w.session_id, proj)


def _load_fails(st, sid, proj, index=None):
    with pytest.raises(SessionCorrupt) as e:
        st.load(sid, proj)
    if index is not None:
        assert e.value.index == index
    return e.value


def test_flip_byte_in_record(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, recs = records(path)
    b = bytearray(path.read_bytes())
    b[len(head) + len(recs[0]) + len(recs[1]) + 20] ^= 1
    path.write_bytes(bytes(b))
    _load_fails(st, sid, proj, index=2)


@pytest.mark.parametrize("offset", [0, 8, 9, 12, -1])  # magic, version, params length, params, MAC
def test_flip_byte_in_header(tmp_path, proj, offset):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, _ = records(path)
    b = bytearray(path.read_bytes())
    b[offset if offset >= 0 else len(head) + offset] ^= 0x01
    path.write_bytes(bytes(b))
    _load_fails(st, sid, proj)


def test_kcv_flip_is_corruption_not_wrong_key(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, _ = records(path)
    b = bytearray(path.read_bytes())
    b[len(head) - sessions.MAC_BYTES - 3] ^= 0x80
    path.write_bytes(bytes(b))
    assert "key check" in str(_load_fails(st, sid, proj))


def test_reorder_records(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, recs = records(path)
    recs[2], recs[3] = recs[3], recs[2]
    path.write_bytes(head + b"".join(recs))
    _load_fails(st, sid, proj, index=2)


def test_drop_middle_record(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, recs = records(path)
    del recs[4]
    path.write_bytes(head + b"".join(recs))
    _load_fails(st, sid, proj, index=4)


def test_splice_record_from_other_session(tmp_path, proj):
    st = store(tmp_path)
    sid_a, path_a = write_full(st, proj)
    sid_b, path_b = write_full(st, proj)
    head_a, recs_a = records(path_a)
    _, recs_b = records(path_b)
    recs_a[1] = recs_b[1]  # same index, same key, other session
    path_a.write_bytes(head_a + b"".join(recs_a))
    _load_fails(st, sid_a, proj, index=1)


def test_swap_header_between_sessions(tmp_path, proj):
    st = store(tmp_path)
    sid_a, path_a = write_full(st, proj)
    sid_b, path_b = write_full(st, proj)
    _, recs_a = records(path_a)
    head_b, _ = records(path_b)
    path_a.write_bytes(head_b + b"".join(recs_a))
    _load_fails(st, sid_a, proj)


def test_renamed_file_detected(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    os.rename(path, path.with_name("0123456789abcdef.vcs"))
    _load_fails(st, "0123456789abcdef", proj)


def test_truncate_mid_record(tmp_path, proj):
    """An incomplete last record is dropped with a warning (see the third review round); the records before
    it load. Cutting into the record before it leaves bytes that fail authentication, which stops the load."""
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    data = path.read_bytes()
    for cut in (7, 30):
        path.write_bytes(data[:-cut])
        s = st.load(sid, proj)
        assert len(s.records) == 8 and s.dropped_bytes and "record 8" in s.warning


@pytest.mark.parametrize("garbage", [b"\x00\x00\x00\x40" + b"x" * 64, b"\xff\xff\xff\xff",
                                     b"\x00\x00\x00\x05abcde"])
def test_trailing_garbage(tmp_path, proj, garbage):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    with open(path, "ab") as f:
        f.write(garbage)
    _load_fails(st, sid, proj, index=9)
    with pytest.raises(SessionCorrupt):
        st.open_append(sid, proj)  # a damaged session is not extended


@pytest.mark.parametrize("garbage", [b"\x00", b"\x00\x00\x00", b"\x00\x00\x00\x40" + b"x" * 10])
def test_trailing_partial_record_is_dropped_with_a_warning(tmp_path, proj, garbage):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    with open(path, "ab") as f:
        f.write(garbage)
    s = st.load(sid, proj)
    assert len(s.records) == 9 and s.dropped_bytes == len(garbage) and f"{len(garbage)} bytes" in s.warning


def test_corrupt_session_listed_with_error(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    with open(path, "ab") as f:
        f.write(b"junk")
    [info] = st.list_sessions(proj)
    assert info.id == sid and info.error and "corrupt" in info.error


def test_passphrase_round_trip(tmp_path, proj):
    st = store(tmp_path, passphrase="correct horse battery")
    sid, path = write_full(st, proj)
    assert not (tmp_path / "config" / "session_key").exists()
    assert mode(tmp_path / "config" / "session_salt") == 0o600
    s = store(tmp_path, passphrase="correct horse battery").load(sid, proj)
    assert s.mode == "passphrase" and s.messages[0]["content"] == PROMPT
    assert b"scrypt" in records(path)[0]


def test_wrong_passphrase(tmp_path, proj):
    st = store(tmp_path, passphrase="correct horse battery")
    sid, _ = write_full(st, proj)
    with pytest.raises(WrongPassphrase):
        store(tmp_path, passphrase="wrong")
    locked = store(tmp_path)
    with pytest.raises(PassphraseRequired):
        locked.load(sid, proj)
    with pytest.raises(PassphraseRequired):
        locked.new_session(dict(META), proj)
    assert not issubclass(WrongPassphrase, SessionCorrupt)


def test_wrong_passphrase_from_file_header(tmp_path, proj):
    """A header under another passphrase (salt reused) gives WrongPassphrase, not corruption."""
    sid, path = write_full(store(tmp_path, passphrase="one passphrase"), proj)
    os.unlink(tmp_path / "config" / "session_salt")
    other = store(tmp_path, passphrase="another passphrase")
    with pytest.raises(WrongPassphrase):
        other.load(sid, proj)


def test_env_passphrase(tmp_path, proj, monkeypatch):
    # the variable alone never turns passphrase mode on
    monkeypatch.setenv(sessions.PASSPHRASE_ENV, "from the environment")
    st = store(tmp_path)
    assert st.env_passphrase_ignored and not st.passphrase_enabled() and not st.unlocked()
    assert sessions.PASSPHRASE_ENV not in os.environ  # read once, then gone from the environment
    sid0, _ = write_full(st, proj)
    assert st.load(sid0, proj).mode == "keyfile"
    assert not (tmp_path / "config" / "session_salt").exists()
    # once it is set up, the variable unlocks it
    store(tmp_path, passphrase="from the environment")
    monkeypatch.setenv(sessions.PASSPHRASE_ENV, "from the environment")
    st = store(tmp_path)
    assert st.unlocked() and not st.env_passphrase_ignored
    sid, _ = write_full(st, proj)
    assert store(tmp_path, passphrase="from the environment").load(sid, proj).mode == "passphrase"
    monkeypatch.setenv(sessions.PASSPHRASE_ENV, "not it at all")
    with pytest.raises(WrongPassphrase):
        store(tmp_path)


def test_passphrase_needs_eight_characters_to_set_up(tmp_path):
    with pytest.raises(SessionError, match="at least 8"):
        store(tmp_path, passphrase="short")
    assert not (tmp_path / "config" / "session_salt").exists()
    store(tmp_path, passphrase="long enough")


def test_keyfile_sessions_readable_after_passphrase_set(tmp_path, proj):
    st = store(tmp_path)
    old, _ = write_full(st, proj)
    st.set_passphrase("now with a passphrase")
    new, _ = write_full(st, proj)
    st2 = store(tmp_path, passphrase="now with a passphrase")
    assert st2.load(old, proj).mode == "keyfile"
    assert st2.load(new, proj).mode == "passphrase"


def test_replaced_key_file_is_wrong_key(tmp_path, proj):
    st = store(tmp_path)
    sid, _ = write_full(st, proj)
    key = tmp_path / "config" / "session_key"
    os.unlink(key)
    with pytest.raises(WrongKey):
        store(tmp_path).load(sid, proj)
    fd = os.open(key, os.O_CREAT | os.O_WRONLY, 0o600)
    os.write(fd, os.urandom(32).hex().encode())
    os.close(fd)
    with pytest.raises(WrongKey) as e:
        store(tmp_path).load(sid, proj)
    assert not isinstance(e.value, SessionCorrupt)


def test_incognito_writes_nothing(tmp_path, proj):
    st = store(tmp_path)
    w = st.incognito()
    assert isinstance(w, NullWriter)
    w.append({"type": "meta", **META})
    w.add_message({"role": "user", "content": PROMPT})
    w.close()
    assert not (tmp_path / "data").exists() and not (tmp_path / "config").exists()
    assert st.list_sessions(proj) == [] and st.latest(proj) is None


def test_permissions(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    assert mode(tmp_path / "data") == 0o700
    assert mode(path.parent) == 0o700
    assert mode(path) == 0o600
    assert mode(tmp_path / "config") == 0o700
    assert mode(tmp_path / "config" / "session_key") == 0o600
    assert path.parent.name == sessions.project_hash(proj)
    assert sorted(p.name for p in (tmp_path / "config").iterdir()) == ["session_key"]


def test_loose_permissions(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    os.chmod(path, 0o644)
    os.chmod(path.parent, 0o755)
    st.load(sid, proj)
    assert mode(path) == 0o600
    write_full(st, proj)
    assert mode(path.parent) == 0o700
    os.chmod(tmp_path / "config" / "session_key", 0o644)
    with pytest.raises(sessions.SessionStorageError):
        store(tmp_path).load(sid, proj)


def test_symlinks_refused(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    real = tmp_path / "elsewhere.vcs"
    os.rename(path, real)
    os.symlink(real, path)
    with pytest.raises(sessions.SessionStorageError):
        st.load(sid, proj)
    key = tmp_path / "config" / "session_key"
    os.rename(key, tmp_path / "key-real")
    os.symlink(tmp_path / "key-real", key)
    with pytest.raises(sessions.SessionStorageError):
        store(tmp_path).new_session(dict(META), proj)
    d = tmp_path / "data2"
    (tmp_path / "target").mkdir()
    d.mkdir()
    os.symlink(tmp_path / "target", d / sessions.project_hash(proj))
    with pytest.raises(sessions.SessionStorageError):
        SessionStore(d, tmp_path / "config3", fsync=False).new_session(dict(META), proj)


def test_latest_and_list_per_project(tmp_path, proj):
    other = tmp_path / "other"
    other.mkdir()
    st = store(tmp_path)
    a, pa = write_full(st, proj)
    b, pb = write_full(st, proj)
    c, pc = write_full(st, other)
    os.utime(pa, (2_000_000_000, 2_000_000_000))
    os.utime(pb, (1_000_000_000, 1_000_000_000))
    os.utime(pc, (2_100_000_000, 2_100_000_000))
    assert st.latest(proj).id == a
    assert [i.id for i in st.list_sessions(proj)] == [a, b]
    info = st.list_sessions(proj)[0]
    assert (info.title, info.turns, info.model, info.backend, info.created) == \
        ("renamed", 1, "m1", "tinfoil", META["created"])
    assert st.latest(other).id == c
    assert st.latest(tmp_path / "empty") is None
    with pytest.raises(sessions.SessionNotFound):
        st.load(c, proj)
    assert st.load(c, any_project=True).id == c


def test_prefix_resolution_and_delete(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    assert st.load(sid[:3], proj).id == sid
    with pytest.raises(sessions.SessionNotFound):
        st.load("zz", proj)
    with pytest.raises(sessions.SessionNotFound):
        st.load("../x", proj)
    st.delete(sid[:5], proj)
    assert not path.exists()
    with pytest.raises(sessions.SessionNotFound):
        st.load(sid, proj)


def test_ambiguous_prefix(tmp_path, proj):
    st = store(tmp_path)
    ids = [write_full(st, proj)[0] for _ in range(20)]
    first = [i[0] for i in ids]
    dup = next(c for c in first if first.count(c) > 1)  # 20 ids, 16 hex digits: some first digit repeats
    with pytest.raises(sessions.AmbiguousSession):
        st.load(dup, proj)


def test_secrets_never_written(tmp_path, proj, monkeypatch):
    keyfile.remember_secret(API_KEY)
    st = store(tmp_path, secrets=[CACHE_SECRET])
    with st.new_session(dict(META), proj) as w:
        w.add_message({"role": "user", "content": f"{PROMPT} my key is {API_KEY} and {CACHE_SECRET}"})
        w.add_message({"role": "tool", "tool_call_id": "c", "content": f"env: LEFTOVER_API_KEY={API_KEY}"})
        sid, path = w.session_id, w.path
    raw = path.read_bytes()
    assert API_KEY.encode() not in raw and CACHE_SECRET.encode() not in raw
    assert PROMPT.encode() not in raw and b"frobnicator" not in raw and b"renamed" not in raw
    assert b"first" not in raw and b"tinfoil" not in raw  # title and backend are encrypted too
    key_hex = (tmp_path / "config" / "session_key").read_text().strip()
    assert key_hex.encode() not in raw and bytes.fromhex(key_hex) not in raw
    s = st.load(sid, proj)
    assert API_KEY not in s.messages[0]["content"] and sessions.REDACTED in s.messages[0]["content"]
    assert PROMPT in s.messages[0]["content"]


def test_session_key_and_passphrase_are_remembered_for_scrubbing(tmp_path, proj):
    st = store(tmp_path, passphrase="a long passphrase here")
    write_full(st, proj)
    assert "a long passphrase here" in keyfile.loaded_secrets()
    st2 = store(tmp_path / "b")
    write_full(st2, proj)
    key_hex = (tmp_path / "b" / "config" / "session_key").read_text().strip()
    assert key_hex in keyfile.loaded_secrets()


def test_cache_secret_file_guarded(tmp_path, proj):
    from shh_code import cachesalt

    salt = cachesalt.cache_salt()  # creates it under the isolated XDG_CONFIG_HOME
    secret_hex = cachesalt.secret_path().read_text().strip()
    keyfile._loaded.clear()  # the writer must find them itself, not rely on remember_secret
    st = store(tmp_path)
    with st.new_session(dict(META), proj) as w:
        w.add_message({"role": "user", "content": f"{secret_hex} / {salt}"})
        path = w.path
    raw = path.read_bytes()
    assert secret_hex.encode() not in raw and salt.encode() not in raw
    assert st.load(w.session_id, proj).messages[0]["content"] == f"{sessions.REDACTED} / {sessions.REDACTED}"


@pytest.mark.parametrize("bad", [{"type": "message", "role": "user", "content": "x", "api_key": "abc"},
                                 {"type": "audit", "nested": {"Cache_Secret": "x"}},
                                 {"type": "usage", "headers": [{"Authorization": "Bearer x"}]}])
def test_secret_fields_refused(tmp_path, proj, bad):
    st = store(tmp_path)
    with st.new_session(dict(META), proj) as w:
        with pytest.raises(SessionSecretError):
            w.append(bad)
        assert w.count == 1
        sid = w.session_id
    assert len(st.load(sid, proj).records) == 1


def test_bad_records_refused(tmp_path, proj):
    st = store(tmp_path)
    with st.new_session(dict(META), proj) as w:
        for bad in [{"type": "nope"}, {"type": "meta"}, {"type": "message", "role": "root", "content": ""},
                    {"type": "rename"}, {"type": "usage", "x": object()}]:
            with pytest.raises(sessions.SessionError):
                w.append(bad)
        assert w.count == 1


def test_default_dirs_are_in_shh_home(tmp_path, monkeypatch):
    st = SessionStore()
    home = sessions.Path.home()
    assert st.base_dir == home / ".shh" / "sessions" and st.config_dir == home / ".shh" / "keys"
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "sh"))
    st = SessionStore()
    assert st.base_dir == tmp_path / "sh" / "sessions" and st.config_dir == tmp_path / "sh" / "keys"
    assert sessions.project_hash(tmp_path) == sessions.project_hash(str(tmp_path) + "/.")


# ---------------------------------------------------------------- review fixes

def test_reader_waits_briefly_then_reports_busy_not_corrupt(tmp_path, proj, monkeypatch):
    from shh_code.sessions import SessionBusy

    monkeypatch.setattr(sessions, "_READ_LOCK_WAIT", 0.001)
    sid, path = write_full(store(tmp_path), proj)
    writer_store = store(tmp_path)
    w = writer_store.open_append(sid, proj)
    try:
        with pytest.raises(SessionBusy):
            store(tmp_path).load(sid, proj)
        [info] = store(tmp_path).list_sessions(proj)
        assert info.error and "another shh-code process" in info.error and not info.corrupt
        # the store holding the writer still reads its own session (through the locked descriptor)
        assert writer_store.load(sid, proj).id == sid
        assert writer_store.list_sessions(proj)[0].error is None
    finally:
        w.close()
    assert store(tmp_path).load(sid, proj).id == sid


def test_reader_gets_the_lock_once_the_writer_lets_go(tmp_path, proj, monkeypatch):
    import threading

    sid, _ = write_full(store(tmp_path), proj)
    w = store(tmp_path).open_append(sid, proj)
    threading.Timer(0.03, w.close).start()
    assert store(tmp_path).load(sid, proj).id == sid  # retried until the lock was free


def test_open_append_exposes_the_session_it_verified(tmp_path, proj):
    sid, _ = write_full(store(tmp_path), proj)
    with store(tmp_path).open_append(sid, proj) as w:
        assert w.loaded is not None and w.loaded.id == sid and len(w.loaded.records) == w.count


def test_lock_failure_leaves_the_descriptor_to_its_owner(tmp_path, monkeypatch):
    from shh_code.sessions import SessionBusy, _lock

    def busy(fd, op):
        raise BlockingIOError

    monkeypatch.setattr(sessions.fcntl, "flock", busy)
    p = tmp_path / "f"
    p.write_bytes(b"")
    fd = os.open(p, os.O_RDONLY)
    with pytest.raises(SessionBusy):
        _lock(fd, p)
    os.fstat(fd)  # still open: only the caller closes it
    os.close(fd)


def test_busy_open_append_and_new_session_close_their_descriptor_once(tmp_path, proj, monkeypatch):
    from shh_code.sessions import SessionBusy

    sid, _ = write_full(store(tmp_path), proj)
    bad = []
    real_close = os.close

    def close(fd):
        try:
            real_close(fd)
        except OSError as e:  # a second close of the same number (EBADF, or worse, someone else's file)
            bad.append(e)
            raise

    monkeypatch.setattr(sessions.fcntl, "flock", lambda fd, op: (_ for _ in ()).throw(BlockingIOError()))
    monkeypatch.setattr(sessions.os, "close", close)
    with pytest.raises(SessionBusy):
        store(tmp_path).open_append(sid, proj)
    with pytest.raises(SessionBusy):
        store(tmp_path).new_session(dict(META), proj)
    assert bad == []


def test_default_scrypt_parameters_round_trip(tmp_path, proj):
    """The real parameters (2**15, 8, 1), once: about 0.1-0.3 s."""
    st = store(tmp_path, passphrase="correct horse battery", scrypt_params=sessions.DEFAULT_SCRYPT)
    sid, _ = write_full(st, proj)
    s = store(tmp_path, passphrase="correct horse battery").load(sid, proj)
    assert s.mode == "passphrase" and s.messages[0]["content"] == PROMPT
    assert b'"n":32768' in records(tmp_path / "data" / sessions.project_hash(proj) / f"{sid}.vcs")[0]


def test_default_data_dir_parent_is_private(tmp_path, proj):
    st = SessionStore(fsync=False)
    write_full(st, proj)
    for d in (sessions.default_data_dir().parent, sessions.default_data_dir()):
        assert mode(d) == 0o700, d


# ---- second review round: interrupted appends and lock contention on new files

def test_ctrl_c_during_fsync_does_not_reuse_a_record_index(tmp_path, proj, monkeypatch):
    st = store(tmp_path, fsync=True)
    w = st.new_session(dict(META), proj)
    w.add_message({"role": "user", "content": "one"})
    real = os.fsync
    hit = {"n": 0}

    def interrupted(fd):
        hit["n"] += 1
        raise KeyboardInterrupt

    monkeypatch.setattr(sessions.os, "fsync", interrupted)
    with pytest.raises(KeyboardInterrupt):
        w.add_message({"role": "assistant", "content": "two"})
    monkeypatch.setattr(sessions.os, "fsync", real)
    assert hit["n"] == 1
    w.add_message({"role": "user", "content": "three"})
    w.close()
    s = st.load(w.session_id, proj)
    assert [m["content"] for m in s.messages] == ["one", "two", "three"]
    with st.open_append(w.session_id, proj) as w2:  # and the file keeps growing cleanly after a resume
        w2.add_message({"role": "assistant", "content": "four"})
    assert [m["content"] for m in st.load(w.session_id, proj).messages] == ["one", "two", "three", "four"]


def test_interrupted_write_is_cut_back_and_the_writer_carries_on(tmp_path, proj, monkeypatch):
    st = store(tmp_path)
    w = st.new_session(dict(META), proj)
    w.add_message({"role": "user", "content": "one"})
    size = w.path.stat().st_size
    real = os.write

    def half_then_interrupt(fd, data):
        real(fd, bytes(data[:len(data) // 2]))
        raise KeyboardInterrupt

    monkeypatch.setattr(sessions.os, "write", half_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        w.add_message({"role": "assistant", "content": "two " * 50})
    monkeypatch.setattr(sessions.os, "write", real)
    assert w.path.stat().st_size == size and not w.broken
    w.add_message({"role": "user", "content": "three"})
    w.close()
    assert [m["content"] for m in st.load(w.session_id, proj).messages] == ["one", "three"]


def test_interrupted_write_that_cannot_be_cut_back_stops_the_writer(tmp_path, proj, monkeypatch):
    st = store(tmp_path)
    w = st.new_session(dict(META), proj)
    w.add_message({"role": "user", "content": "one"})
    real = os.write

    def half_then_interrupt(fd, data):
        real(fd, bytes(data[:len(data) // 2]))
        raise KeyboardInterrupt

    monkeypatch.setattr(sessions.os, "write", half_then_interrupt)
    monkeypatch.setattr(sessions.os, "ftruncate", lambda fd, n: (_ for _ in ()).throw(OSError(5, "I/O error")))
    with pytest.raises(KeyboardInterrupt):
        w.add_message({"role": "assistant", "content": "two " * 50})
    monkeypatch.setattr(sessions.os, "write", real)
    size = w.path.stat().st_size
    assert w.broken
    with pytest.raises(SessionError, match="interrupted"):
        w.add_message({"role": "user", "content": "three"})
    assert w.path.stat().st_size == size  # nothing written after the partial record
    w.close()
    s = st.load(w.session_id, proj)  # the partial tail is dropped with a warning naming its index
    assert [m["content"] for m in s.messages] == ["one"] and "record 2" in s.warning


@pytest.mark.skipif(sessions.fcntl is None, reason="needs flock")
def test_new_session_waits_out_a_reader_lock_on_the_fresh_file(tmp_path, proj, monkeypatch):
    st = store(tmp_path)
    real_lock = sessions.fcntl.flock
    tries = {"n": 0}

    def contended(fd, op):  # a reader holds LOCK_SH on the brand-new file for the first two tries
        if op & sessions.fcntl.LOCK_EX:
            tries["n"] += 1
            if tries["n"] <= 2:
                raise BlockingIOError(11, "Resource temporarily unavailable")
        return real_lock(fd, op)

    monkeypatch.setattr(sessions.fcntl, "flock", contended)
    with st.new_session(dict(META), proj) as w:
        w.add_message({"role": "user", "content": "hi"})
    assert tries["n"] == 3
    assert [m["content"] for m in st.load(w.session_id, proj).messages] == ["hi"]


def test_reader_treats_a_brand_new_empty_file_as_busy_not_corrupt(tmp_path, proj):
    st = store(tmp_path)
    with st.new_session(dict(META), proj) as w:
        pass
    d = w.path.parent
    fresh = d / ("0123456789abcdef" + sessions.SUFFIX)
    fd = os.open(fresh, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.close(fd)
    with pytest.raises(sessions.SessionBusy):
        st.load("0123456789abcdef", proj)
    old = fresh.stat().st_mtime - 3600
    os.utime(fresh, (old, old))
    with pytest.raises(sessions.SessionAborted) as e:  # left behind long ago: an aborted create, not damage
        st.load("0123456789abcdef", proj)
    assert not isinstance(e.value, SessionCorrupt)


# ---- third review round: short writes, partial tails, lock retries, key-file races, delete under lock

def test_failed_write_is_rolled_back_and_the_session_stays_loadable(tmp_path, proj, monkeypatch):
    """A write that fails part way (ENOSPC, say) is cut back off the file, so nothing partial is left behind."""
    import errno

    st = store(tmp_path)
    w = st.new_session(dict(META), proj)
    w.add_message({"role": "user", "content": "one"})
    size = w.path.stat().st_size
    real = os.write

    def short_then_enospc(fd, data):
        real(fd, bytes(data[:len(data) // 2]))
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sessions.os, "write", short_then_enospc)
    with pytest.raises(OSError):
        w.add_message({"role": "assistant", "content": "two " * 50})
    monkeypatch.setattr(sessions.os, "write", real)
    assert w.path.stat().st_size == size
    w.add_message({"role": "assistant", "content": "three"})  # the index was not spent; the file grows cleanly
    w.close()
    s = st.load(w.session_id, proj)
    assert [m["content"] for m in s.messages] == ["one", "three"] and s.dropped_bytes == 0 and s.warning is None


def test_load_recovers_up_to_a_partial_last_record_and_says_so(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    full = st.load(sid, proj)
    head, recs = records(path)
    for cut in (7, 30, len(recs[-1]) - 1, len(recs[-1]) - 3):
        path.write_bytes(head + b"".join(recs)[:-cut] if cut else head + b"".join(recs))
        s = st.load(sid, proj)
        assert s.records == full.records[:-1]
        assert s.dropped_bytes == len(recs[-1]) - cut
        assert f"{len(recs[-1]) - cut} bytes" in s.warning and "record 8" in s.warning
    [info] = st.list_sessions(proj)
    assert info.error is None and info.warning and "bytes" in info.warning


def test_resume_cuts_off_a_partial_last_record_before_appending(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, recs = records(path)
    path.write_bytes(head + b"".join(recs)[:-9])
    with st.open_append(sid, proj) as w:
        assert w.loaded.dropped_bytes == len(recs[-1]) - 9 and "removed" in w.loaded.warning
        assert w.count == len(recs) - 1
        w.add_message({"role": "user", "content": "after the crash"})
    s = st.load(sid, proj)
    assert s.warning is None and s.messages[-1]["content"] == "after the crash"


def test_a_complete_record_that_fails_authentication_still_stops_loading(tmp_path, proj):
    st = store(tmp_path)
    sid, path = write_full(st, proj)
    head, recs = records(path)
    last = bytearray(recs[-1])
    last[-1] ^= 1
    path.write_bytes(head + b"".join(recs[:-1]) + bytes(last))
    _load_fails(st, sid, proj, index=8)


@pytest.mark.skipif(sessions.fcntl is None, reason="needs flock")
def test_open_append_waits_out_a_brief_shared_lock(tmp_path, proj, monkeypatch):
    sid, _ = write_full(store(tmp_path), proj)
    real_lock = sessions.fcntl.flock
    tries = {"n": 0}

    def contended(fd, op):  # someone listing sessions holds LOCK_SH for the first two tries
        if op & sessions.fcntl.LOCK_EX:
            tries["n"] += 1
            if tries["n"] <= 2:
                raise BlockingIOError(11, "Resource temporarily unavailable")
        return real_lock(fd, op)

    monkeypatch.setattr(sessions.fcntl, "flock", contended)
    with store(tmp_path).open_append(sid, proj) as w:
        assert w.loaded.id == sid
    assert tries["n"] == 3


@pytest.mark.skipif(sessions.fcntl is None, reason="needs flock")
def test_open_append_busy_message_says_the_session_is_in_use(tmp_path, proj, monkeypatch):
    from shh_code.sessions import SessionBusy

    monkeypatch.setattr(sessions, "_READ_LOCK_WAIT", 0.001)
    sid, _ = write_full(store(tmp_path), proj)
    with store(tmp_path).open_append(sid, proj):
        with pytest.raises(SessionBusy) as e:
            store(tmp_path).open_append(sid, proj)
    assert "in use by another shh-code process" in str(e.value)


def test_key_file_fallback_never_overwrites_a_concurrent_creator(tmp_path, monkeypatch):
    """Without hard links, a key file another process creates in the meantime is kept, not replaced."""
    import errno

    target = tmp_path / "cfg" / "session_key"
    theirs = b"theirs\n"
    raced = []

    def no_links(src, dst):
        raise OSError(errno.EPERM, "Operation not permitted")

    real_lexists = os.path.lexists

    def racing_lexists(p):
        result = real_lexists(p)
        if os.fspath(p) == os.fspath(target) and not result and not raced:
            target.write_bytes(theirs)  # the other first run lands right after the check
            os.chmod(target, 0o600)
            raced.append(1)
        return result

    monkeypatch.setattr(sessions.os, "link", no_links)
    monkeypatch.setattr(sessions.os.path, "lexists", racing_lexists)
    sessions._create_secret_file(target, b"ours\n")
    assert target.read_bytes() == (theirs if raced else b"ours\n")
    sessions._create_secret_file(target, b"again\n")  # an existing file is never replaced
    assert target.read_bytes() == (theirs if raced else b"ours\n")
    assert [p for p in target.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_key_file_fallback_creates_the_file_exclusively(tmp_path, monkeypatch):
    import errno

    target = tmp_path / "cfg" / "session_key"
    replaced = []
    monkeypatch.setattr(sessions.os, "link", lambda s, d: (_ for _ in ()).throw(OSError(errno.EPERM, "nope")))
    monkeypatch.setattr(sessions.os, "replace", lambda s, d: replaced.append(d))
    sessions._create_secret_file(target, b"ours\n")
    assert target.read_bytes() == b"ours\n" and mode(target) == 0o600 and replaced == []


@pytest.mark.skipif(sessions.fcntl is None, reason="needs flock")
def test_delete_refuses_a_session_in_use(tmp_path, proj, monkeypatch):
    from shh_code.sessions import SessionBusy

    monkeypatch.setattr(sessions, "_READ_LOCK_WAIT", 0.001)
    sid, path = write_full(store(tmp_path), proj)
    with store(tmp_path).open_append(sid, proj):
        with pytest.raises(SessionBusy) as e:
            store(tmp_path).delete(sid, proj)
        assert path.exists() and "in use" in str(e.value)
    store(tmp_path).delete(sid, proj)
    assert not path.exists()
