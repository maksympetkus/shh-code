"""Sessions, memories and the passphrase setup written by a pre-release build (format version 1, under other key
derivation labels) are refused with a clear message, never a crash, a wrong-key error or garbage."""
import json

import pytest

from shh_code import memory, sessions
from shh_code.memory import MemoryStore
from shh_code.sessions import SessionStore

PLAIN = "an earlier version of shh-code and can't be opened"


def as_version_1(path):
    data = bytearray(path.read_bytes())
    assert data[len(sessions.MAGIC)] == 2
    data[len(sessions.MAGIC)] = 1
    path.write_bytes(bytes(data))


def test_an_old_session_says_so(tmp_path):
    store = SessionStore(fsync=False)
    with store.new_session({"title": "t"}, project=tmp_path) as w:
        w.add_message({"role": "user", "content": "hello"})
        sid, path = w.session_id, w.path
    as_version_1(path)
    with pytest.raises(sessions.SessionTooOld) as e:
        store.load(sid, project=tmp_path)
    assert str(e.value) == f"session {sid} was written by {PLAIN}"
    assert isinstance(e.value, sessions.SessionCorrupt)  # listings and /resume treat it as unreadable


def test_an_old_memory_file_says_so(tmp_path):
    store = MemoryStore(SessionStore(fsync=False), tmp_path, fsync=False)
    store.add("user", "a title", "a body", "test")
    as_version_1(store.path("user"))
    with pytest.raises(memory.MemoryTooOld) as e:
        store.load("user")
    assert str(e.value) == f"the user memory file was written by {PLAIN}"


def test_an_old_passphrase_setup_says_so(tmp_path):
    store = SessionStore(fsync=False)
    store.set_passphrase("correct horse battery")
    cfg = json.loads(store.salt_path.read_text())
    assert cfg["v"] == sessions.SALT_VERSION
    cfg["v"] = 1
    store.salt_path.write_text(json.dumps(cfg))
    with pytest.raises(sessions.SessionStorageError, match="written by an earlier version of shh-code"):
        SessionStore(fsync=False).set_passphrase("correct horse battery")


def test_the_labels_are_shh_codes_own():
    from shh_code import cachesalt

    assert sessions._HKDF_PREFIX == b"shh-code/session/v1/"
    assert sessions._KCV_TEXT == b"shh-code session key check"
    assert cachesalt.SALT_DOMAIN == b"shh-code/cache-salt/v1"
