"""Session names in the /resume suggestion menu (session_cli.SessionNames, menu_label; ptkinput.SlashCommands):
decrypted locally, cached in memory, clipped and sanitised, ids only while passphrase mode is locked."""
import os
from types import SimpleNamespace

import pytest

from shh_code import cli, keyfile, sessions
from shh_code.ptkinput import SlashCommands, make_completer
from shh_code.session_cli import (
    CANT_READ,
    IN_USE,
    MenuSession,
    SessionNames,
    age_text,
    clip_cells,
    menu_id,
    menu_label,
)
from shh_code.sessions import SessionBusy, SessionStore

FAST = (2 ** 4, 8, 1)
NOW = 1_800_000_000.0
SID = "3f2a9c1e0b7d4a55"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "shh"))
    monkeypatch.delenv(sessions.PASSPHRASE_ENV, raising=False)
    monkeypatch.setattr(keyfile, "_loaded", set())


def make_store(tmp_path, **kw):
    kw.setdefault("scrypt_params", FAST)
    return SessionStore(tmp_path / "data", tmp_path / "config", fsync=False, **kw)


def add(st, proj, title, prompts=1, rename=None):
    with st.new_session({"title": title, "created": "2026-11-20T10:00:00Z", "model": "m"}, proj) as w:
        for i in range(prompts):
            w.add_message({"role": "user", "content": f"prompt {i}"})
            w.add_message({"role": "assistant", "content": "ok"})
        if rename is not None:
            w.append({"type": "rename", "title": rename})
        return w.session_id


# ---------------------------------------------------------------- the display string

def test_label_shows_name_age_and_turns():
    e = MenuSession(SID, NOW - 2 * 3600, title="Fix the floor skip test", turns=12)
    assert menu_id(e) == "3f2a9c1e…"
    assert menu_label(e, 80, now=NOW) == "Fix the floor skip test · 2h ago · 12 turns"
    assert menu_label(MenuSession(SID, NOW - 30, title="x", turns=1), 80, now=NOW) == "x · just now · 1 turn"


def test_label_without_utf8_is_ascii():
    e = MenuSession(SID, NOW - 300, title="Fix it", turns=2)
    assert menu_id(e, utf8=False) == "3f2a9c1e~"
    assert menu_label(e, 80, now=NOW, utf8=False) == "Fix it - 5m ago - 2 turns"
    long = MenuSession(SID, NOW - 300, title="a" * 100, turns=2)
    assert menu_label(long, 40, now=NOW, utf8=False).isascii()


def test_age_text():
    assert age_text(NOW - 59, NOW) == "just now"
    assert age_text(NOW - 61, NOW) == "1m ago"
    assert age_text(NOW - 3 * 86400, NOW) == "3d ago"
    assert age_text(NOW - 90 * 86400, NOW).count("-") == 2  # a date


def test_clipping_keeps_age_and_fits_the_width():
    e = MenuSession(SID, NOW - 7200, title="Refactor the frobnicator " * 10, turns=3)
    for width in (20, 33, 50, 79):
        label = menu_label(e, width, now=NOW)
        assert clip_cells(label, width) == label and len(label) <= width
    label = menu_label(e, 50, now=NOW)
    assert label.endswith("… · 2h ago · 3 turns") and label.startswith("Refactor the")
    assert len(menu_label(e, 10, now=NOW)) <= 10  # too narrow for the tail: the name alone, clipped


def test_clipping_counts_wide_characters_as_two_cells():
    from rich.cells import cell_len

    assert clip_cells("日本語のタイトル", 7) == "日本語…"
    e = MenuSession(SID, NOW - 7200, title="日本語のタイトル" * 6, turns=1)
    assert cell_len(menu_label(e, 30, now=NOW)) <= 30


def test_title_with_escapes_and_newlines_is_shown_inert():
    evil = "ok\x1b[2J\x1b]0;pwned\x07 line\nnext\rback\u202eRTL\x9b31m"
    label = menu_label(MenuSession(SID, NOW - 60, title=evil, turns=1), 200, now=NOW)
    assert "\x1b" not in label and "\n" not in label and "\r" not in label and "\x07" not in label
    assert "\u202e" not in label and "\x9b" not in label
    assert "\\x1b[2J" in label and "\\n" in label and "\\u202e" in label
    # clipping never cuts a visible escape in a way that leaves a raw control character
    assert all(ch.isprintable() for ch in menu_label(MenuSession(SID, NOW, title=evil * 5, turns=1), 40, now=NOW))


def test_unreadable_and_locked_entries():
    assert menu_label(MenuSession(SID, NOW - 60, note=CANT_READ), 80, now=NOW) == "(can't read) · 1m ago"
    assert menu_label(MenuSession(SID, NOW - 60), 80, now=NOW) == "1m ago"  # id only (and its file's age)


def test_menu_inserts_the_full_id_and_shows_the_short_one():
    from prompt_toolkit.document import Document

    entries = [MenuSession(SID, NOW, title="Fix the floor skip test", turns=4)]
    slash = SlashCommands(sessions=lambda: entries, columns=lambda: 60)
    (c,) = list(make_completer(slash).get_completions(Document("/resume 3f"), None))
    assert c.text == SID and c.start_position == -2
    assert c.display[0][1] == "3f2a9c1e…"
    meta = c.display_meta[0][1]
    assert meta.startswith("Fix the floor skip test · ") and len(meta) <= 60 - 9 - 7
    assert [v for v, _ in slash.candidates("/resume ")[1]] == [SID]


def test_menu_width_follows_the_terminal():
    entries = [MenuSession(SID, NOW, title="word " * 40, turns=4)]
    for cols in (40, 80, 120):
        (_, meta), = SlashCommands(sessions=lambda: entries, columns=lambda c=cols: c).candidates("/resume ")[1]
        assert len(meta) <= cols - 16


def test_typing_slash_alone_reads_no_session():
    def boom():
        pytest.fail("sessions read while only the command name was typed")

    slash = SlashCommands(sessions=boom)
    slash.candidates("/")
    slash.candidates("/res")
    assert slash.replacement("/resume", True) == "/resume "


# ---------------------------------------------------------------- names from the encrypted records

def test_names_come_from_the_encrypted_records(tmp_path):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    a = add(st, proj, "first prompt summary", prompts=3)
    b = add(st, proj, "old title", rename="renamed later")
    os.utime(st.project_dir(proj) / f"{a}.vcs", (NOW - 100, NOW - 100))
    os.utime(st.project_dir(proj) / f"{b}.vcs", (NOW - 50, NOW - 50))
    got = SessionNames(st, str(proj))()
    assert [(e.id, e.title, e.turns) for e in got] == [(b, "renamed later", 1), (a, "first prompt summary", 3)]
    # nothing new on disk: no cache file, only the two sessions and the key
    files = sorted(p.name for p in tmp_path.rglob("*") if p.is_file())
    assert files == sorted([f"{a}.vcs", f"{b}.vcs", "session_key"])


def test_names_are_cached_until_the_file_changes(tmp_path, monkeypatch):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    sid = add(st, proj, "cached")
    calls = []
    real = SessionStore.peek
    monkeypatch.setattr(SessionStore, "peek", lambda self, *a, **k: calls.append(a) or real(self, *a, **k))
    names = SessionNames(st, str(proj))
    assert calls == []  # lazy: nothing until the menu asks
    for _ in range(5):
        assert names()[0].title == "cached"
    assert len(calls) == 1
    with st.open_append(sid, proj) as w:
        w.append({"type": "rename", "title": "new name"})
    assert names()[0].title == "new name" and len(calls) == 2


def test_cap_decrypts_only_the_most_recent(tmp_path, monkeypatch):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    ids = [add(st, proj, f"s{i}") for i in range(4)]
    for i, sid in enumerate(ids):
        os.utime(st.project_dir(proj) / f"{sid}.vcs", (NOW + i, NOW + i))
    got = SessionNames(st, str(proj), limit=2)()
    assert [e.id for e in got] == ids[::-1]
    assert [e.title for e in got] == ["s3", "s2", None, None]


def test_current_session_is_left_out(tmp_path):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    a, b = add(st, proj, "a"), add(st, proj, "b")
    assert [e.id for e in SessionNames(st, str(proj), current=lambda: a)()] == [b]


def test_locked_passphrase_mode_shows_ids_only_and_never_asks(tmp_path, monkeypatch):
    st, proj = make_store(tmp_path, passphrase="correct-horse"), tmp_path / "p"
    proj.mkdir()
    sid = add(st, proj, "secret title")
    locked = make_store(tmp_path)  # a later run: passphrase mode set up, not unlocked
    assert locked.passphrase_enabled() and not locked.unlocked()
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("prompted"))
    monkeypatch.setattr("getpass.getpass", lambda *a, **k: pytest.fail("prompted"))
    monkeypatch.setattr(SessionStore, "peek", lambda *a, **k: pytest.fail("decrypted while locked"))
    got = SessionNames(locked, str(proj))()
    assert got == [MenuSession(sid, got[0].mtime)]
    label = menu_label(got[0], 80)
    assert "secret" not in label and "(can't read)" not in label


def test_unlocked_passphrase_mode_shows_names(tmp_path):
    st, proj = make_store(tmp_path, passphrase="correct-horse"), tmp_path / "p"
    proj.mkdir()
    add(st, proj, "passphrase title")
    assert SessionNames(make_store(tmp_path, passphrase="correct-horse"), str(proj))()[0].title == "passphrase title"


def test_a_session_that_fails_to_decrypt_says_cant_read(tmp_path):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    good, bad = add(st, proj, "good"), add(st, proj, "bad")
    f = st.project_dir(proj) / f"{bad}.vcs"
    data = bytearray(f.read_bytes())
    data[-5] ^= 0xFF
    f.write_bytes(bytes(data))
    got = {e.id: e for e in SessionNames(st, str(proj))()}
    assert got[good].title == "good"
    assert got[bad].title is None and got[bad].note == CANT_READ


def test_a_busy_session_is_not_waited_for(tmp_path, monkeypatch):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    sid = add(st, proj, "busy")
    monkeypatch.setattr(sessions, "_lock_shared",
                        lambda fd, path, tries=10: (tries == 1 or pytest.fail("waited")) and
                        (_ for _ in ()).throw(SessionBusy("busy")))
    names = SessionNames(st, str(proj))
    assert names()[0] == MenuSession(sid, names()[0].mtime, note=IN_USE)
    assert sid not in names._cache  # asked again next time


# ---------------------------------------------------------------- the REPL wiring

def test_cli_wires_names_and_incognito_completes_nothing(tmp_path):
    st, proj = make_store(tmp_path), tmp_path / "p"
    proj.mkdir()
    sid = add(st, proj, "wired up")
    agent = SimpleNamespace(model=None, recorder=None)
    s = cli._slash_commands(agent, SimpleNamespace(store=st, project=str(proj)))
    ((value, meta),) = s.candidates("/resume ")[1]
    assert value == sid and meta.startswith("wired up")
    # --incognito and --sealed run without a store: /resume lists nothing there, and neither does the menu
    assert cli._slash_commands(agent, SimpleNamespace(store=None, project="p")).candidates("/resume ")[1] == []


def test_no_color_leaves_the_label_plain(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    label = menu_label(MenuSession(SID, NOW - 60, title="plain", turns=1), 80, now=NOW)
    assert "\x1b" not in label
    from prompt_toolkit.output.color_depth import ColorDepth

    assert ColorDepth.from_env() == ColorDepth.DEPTH_1_BIT  # prompt_toolkit draws the menu without colour
