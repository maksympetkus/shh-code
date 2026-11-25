"""Saved sessions end to end: the CLI flags, REPL commands, the `sessions` subcommand, the recorder and what
ends up on disk. Everything runs offline under the per-test XDG directories set up in conftest.py."""
import os
import stat
from pathlib import Path

import pytest

from shh_code import cachesalt, cli, keyfile, session_cli
from shh_code.attestation.tinfoil import SESSION_TTL_SECONDS
from shh_code.backends.base import (
    AttestationReport,
    Backend,
    Check,
    ModelInfo,
    ResponseVerification,
    StreamEvent,
    VerificationError,
)
from shh_code.sessions import SessionStore, default_data_dir, project_hash

FAKE_KEY = "tf-FAKEKEY-0123456789abcdef"


class SessionBackend(Backend):
    name = "stub"

    def __init__(self, replies=()):
        super().__init__()
        self.replies = list(replies)
        self.sent: list[list[dict]] = []
        self.attested: list[str] = []
        self.last_report = None

    def list_models(self):
        return [ModelInfo("m-one", "NEAR", 32000), ModelInfo("m-two", "NEAR", 32000)]

    clock = None  # a test sets [t] to give the stub a session age and the Tinfoil maximum age

    def attest(self, model, *, phase=None):
        self.attested.append(model)
        self.dropped = False
        self.attested_at = self.clock[0] if self.clock is not None else None
        self.last_report = AttestationReport(
            "stub", model, "NEAR", "", [Check("cpu", True, "ok")], [],
            audit={"enclave_host": "enclave.example", "release": "org/repo@v1.2.3", "platform": "SEV-SNP",
                   "gpus": 8, "attested_at": 1_760_000_000.0})
        return self.last_report

    def chat_stream(self, messages, *, max_tokens=None, temperature=None):
        self.sent.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else "ok"
        if isinstance(reply, Exception):
            raise reply
        yield StreamEvent("content", reply)

    def last_verification(self):
        return ResponseVerification(True, True)

    def session_model(self):
        return None if getattr(self, "dropped", True) or not self.attested else self.attested[-1]

    def session_age(self):
        at = getattr(self, "attested_at", None)
        return None if self.clock is None or at is None else self.clock[0] - at

    def session_expired(self):
        age = self.session_age()
        return getattr(self, "dropped", False) or (age is not None and age >= SESSION_TTL_SECONDS)

    def drop_session(self):
        self.dropped = True

    def clone(self):
        b = SessionBackend()
        b.on_status = self.on_status
        return b


@pytest.fixture
def env(monkeypatch, tmp_path):
    """A project directory as cwd and a backend factory; returns a helper to run the CLI."""
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    monkeypatch.setenv("TINFOIL_API_KEY", FAKE_KEY)
    made = []
    queue: list[list] = []

    def factory(args):
        keyfile.load_api_key("TINFOIL_API_KEY")  # as the real factory does: the key is now a known secret
        cachesalt.cache_salt()
        b = SessionBackend(queue.pop(0) if queue else ())
        b.args = args
        made.append(b)
        return b

    monkeypatch.setitem(cli.BACKENDS, cli.DEFAULT_BACKEND, factory)
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: False)

    class Env:
        backends = made
        project = proj

        def replies(self, *r):
            queue.append(list(r))

        def run(self, *argv, lines=None, interactive=False):
            if lines is not None:
                it = iter(lines)
                monkeypatch.setattr("builtins.input", lambda prompt="": next(it))
            monkeypatch.setattr(cli, "_stdin_interactive", lambda: interactive)
            return cli.main(list(argv))

        def files(self, project=None):
            d = default_data_dir() / project_hash(project or proj)
            return sorted(d.glob("*.vcs")) if d.exists() else []

    return Env()


def _store():
    return SessionStore(fsync=False)


def test_incognito_writes_nothing(env, capsys):
    assert env.run("--incognito", "-p", "hello there") == 0
    out = capsys.readouterr().err  # -p: everything but the answer on stderr
    assert "incognito: nothing from this conversation is saved" in out
    data_root = default_data_dir().parent
    # (the stub backend factory writes the cache secret whatever the mode; the real one does not, see
    # test_p11_backend_features)
    assert not [p for p in data_root.rglob("*") if p.is_file() and p != cachesalt.secret_path()]
    assert not (cachesalt.keys_dir() / "session_key").exists()


def test_one_shot_saves_messages_usage_and_audit(env, capsys):
    env.replies("hi back")
    assert env.run("-p", "hello there") == 0
    (f,) = env.files()
    s = _store().load(f.stem)
    assert [m["role"] for m in s.messages] == ["user", "assistant"]
    assert s.messages[0]["content"].endswith("hello there") and s.messages[1]["content"] == "hi back"
    assert s.title == "hello there" and s.meta["model"] == "m-one" and s.meta["backend"] == "tinfoil"
    assert s.usage and s.usage[0]["requests"] == 1
    (a,) = s.audits
    assert (a["backend"], a["model"], a["enclave_host"], a["release"], a["platform"], a["gpus"]) == \
        ("stub", "m-one", "enclave.example", "org/repo@v1.2.3", "SEV-SNP", 8)
    assert a["strict_result"] == "pass" and a["strict"] is True and a["replies_verified"] == 1
    assert a["attested_at"] == "2025-10-09T08:53:20Z" and a["timestamp"]


def test_continue_picks_latest_in_this_project_and_resends_history(env, tmp_path, monkeypatch, capsys):
    env.run("-p", "first question")
    env.run("-p", "second question")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    env.run("-p", "other project question")  # newer, but elsewhere
    monkeypatch.chdir(env.project)
    assert len(env.files()) == 2
    assert env.run("-c", "-p", "what did I ask before?") == 0
    b = env.backends[-1]
    assert b.attested == ["m-one"]  # a fresh attestation on resume
    sent = " ".join(m["content"] for m in b.sent[0])
    assert "second question" in sent and "first question" not in sent and "other project" not in sent
    assert "what did I ask before?" in sent
    assert len(env.files()) == 2  # appended to the same file
    latest = _store().latest(env.project)
    assert _store().load(latest.id).turns == 2


def test_resume_by_id_appends_to_the_same_file(env, capsys):
    env.run("-p", "remember PELICAN")
    (f,) = env.files()
    before = f.stat().st_size
    assert env.run("-r", f.stem[:6], "-p", "and now?") == 0
    assert "resumed session" in capsys.readouterr().err  # -p: everything but the answer on stderr
    sent = env.backends[-1].sent[0]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert "remember PELICAN" in sent[1]["content"]
    assert env.files() == [f] and f.stat().st_size > before
    s = _store().load(f.stem)
    assert len(s.messages) == 4 and [a["turn"] for a in s.audits] == [1, 2]


def test_resume_without_id_needs_a_terminal(env, capsys):
    env.run("-p", "x")
    assert env.run("-r", "-p", "y") == cli.EXIT_USAGE
    assert "needs a terminal" in capsys.readouterr().err


def test_resume_picker_on_a_terminal(env, capsys):
    env.run("-p", "alpha question")
    env.run("-p", "beta question")
    assert env.run("-r", lines=["2", "/exit"], interactive=True) == 0
    out = capsys.readouterr().out
    assert "alpha question" in out and "beta question" in out
    sent = env.backends[-1]
    assert sent.attested == ["m-one"]
    s = _store().load(_store().latest(env.project).id)
    assert "alpha question" in s.title or "beta question" in s.title


def test_resume_uses_saved_backend_and_model_unless_overridden(env, capsys):
    env.run("--model", "m-two", "-p", "x")
    capsys.readouterr()
    env.run("-c", "-p", "y")
    b = env.backends[-1]
    assert b.args.backend == "tinfoil" and b.attested == ["m-two"]
    assert "session's own backend and model: tinfoil / m-two" in capsys.readouterr().err  # -p: everything but the answer on stderr
    env.run("-c", "--model", "m-one", "-p", "z")
    b = env.backends[-1]
    assert b.args.backend == "tinfoil" and b.attested == ["m-one"]
    assert "saved with tinfoil / m-two; continuing on tinfoil / m-one as you asked" in capsys.readouterr().err  # -p: everything but the answer on stderr


def _removed_backend_session(env, monkeypatch, prompt="x"):
    """A session recorded on a backend this version does not have (record 0 says backend "retired")."""
    real = cli.session_meta
    monkeypatch.setattr(cli, "session_meta", lambda backend, model, mode: real("retired", model, mode))
    env.run("-p", prompt)
    monkeypatch.setattr(cli, "session_meta", real)
    s = _store().latest(env.project)
    assert _store().load(s.id).meta["backend"] == "retired"
    return s.id


def test_a_removed_backend_session_is_refused_with_the_reason_and_still_listed(env, capsys, monkeypatch):
    sid = _removed_backend_session(env, monkeypatch, "an old question")
    capsys.readouterr()
    made = len(env.backends)
    for argv in (("-c",), ("-r", sid), ("-r", sid, "--backend", "tinfoil")):
        assert env.run(*argv, "-p", "y") == cli.EXIT_USAGE
        err = capsys.readouterr().err
        assert len(env.backends) == made  # no backend was made, nothing was sent
        assert f"session {sid} was recorded on the retired backend, which has been removed" in err
        assert "cannot be resumed" in err and "Traceback" not in err
    assert cli.main(["sessions", "list"]) == 0
    out = capsys.readouterr().out
    assert sid in out and "an old question" in out
    assert cli.main(["sessions", "show", sid]) == 0
    assert "an old question" in capsys.readouterr().out


def test_repl_resume_of_a_removed_backend_session_is_refused_and_the_conversation_goes_on(env, capsys, monkeypatch):
    sid = _removed_backend_session(env, monkeypatch)
    capsys.readouterr()
    assert env.run(lines=[f"/resume {sid}", "still here", "/exit"], interactive=True) == 0
    err = capsys.readouterr().err
    assert "was recorded on the retired backend" in err and "The current conversation goes on." in err
    b = env.backends[-1]
    assert b.attested == ["m-one"]  # no second attestation for the refused session
    assert "still here" in b.sent[-1][-1]["content"]


def _flip_last_byte(path: Path) -> bytes:
    data = bytearray(path.read_bytes())
    data[-5] ^= 0x01
    path.write_bytes(bytes(data))
    return bytes(data)


def test_corrupt_session_stops_with_record_index_and_drops_nothing(env, capsys):
    env.run("-p", "one")
    (f,) = env.files()
    n = len(_store().load(f.stem).records)
    damaged = _flip_last_byte(f)
    assert env.run("-c", "-p", "two") == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert f"record {n - 1}" in err and "tampered" in err and "hint:" in err
    assert f.read_bytes() == damaged and env.files() == [f]  # untouched, nothing new
    assert len(env.backends) == 1  # the resume stopped before a backend was set up


def test_corrupt_session_interactive_offers_a_fresh_start(env, capsys):
    env.run("-p", "one")
    (f,) = env.files()
    damaged = _flip_last_byte(f)
    assert env.run("-c", lines=["n"], interactive=True) == cli.EXIT_USAGE
    assert env.run("-c", "-p", "fresh", lines=["y"], interactive=True) == 0
    assert f.read_bytes() == damaged
    files = env.files()
    assert len(files) == 2
    new = next(p for p in files if p != f)
    assert _store().load(new.stem).title == "fresh"


def test_repl_clear_rename_audit_and_sessions(env, capsys):
    assert env.run(lines=["hello", "/rename My title", "/audit", "/sessions", "/clear", "again", "/exit"],
                   interactive=True) == 0
    out = capsys.readouterr().out
    assert "Renamed session" in out and "turn 1" in out and "enclave.example" in out and "org/repo@v1.2.3" in out
    assert "Sessions in this project" in out and "The next prompt starts a new session." in out
    files = env.files()
    assert len(files) == 2
    titles = sorted(_store().load(p.stem).title for p in files)
    assert titles == ["My title", "again"]


def test_repl_resume_reuses_the_attested_session_within_its_maximum_age(env, capsys, monkeypatch):
    env.run("-p", "old topic")
    (f,) = env.files()
    clock = [1000.0]
    monkeypatch.setattr(SessionBackend, "clock", clock)

    def advance(prompt=""):
        clock[0] += 42
        return next(it)

    it = iter([f"/resume {f.stem[:5]}", "continue it", "/exit"])
    monkeypatch.setattr("builtins.input", advance)
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)
    capsys.readouterr()
    assert cli.main([]) == 0
    out = capsys.readouterr()
    b = env.backends[-1]
    assert b.attested == ["m-one"]  # startup only: /resume reused that session
    assert "✓ verified stub / m-one (attested 42s ago)" in out.out + out.err
    assert "re-attested" not in out.out + out.err
    assert "old topic" in b.sent[0][1]["content"]
    assert env.files() == [f] and _store().load(f.stem).turns == 2


def test_repl_resume_attests_again_once_the_session_has_expired(env, capsys, monkeypatch):
    env.run("-p", "old topic")
    (f,) = env.files()
    clock = [1000.0]
    monkeypatch.setattr(SessionBackend, "clock", clock)

    def advance(prompt=""):
        clock[0] += SESSION_TTL_SECONDS
        return next(it)

    it = iter([f"/resume {f.stem[:5]}", "/exit"])
    monkeypatch.setattr("builtins.input", advance)
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)
    capsys.readouterr()
    assert cli.main([]) == 0
    out = capsys.readouterr()
    assert env.backends[-1].attested == ["m-one", "m-one"]
    assert "✓ re-attested stub / m-one with a fresh nonce" in out.out + out.err


def test_repl_resume_after_attest_reuses_the_fresh_attestation(env, capsys, monkeypatch):
    env.run("-p", "old topic")
    (f,) = env.files()
    monkeypatch.setattr(SessionBackend, "clock", [1000.0])
    assert env.run(lines=["/attest", f"/resume {f.stem[:5]}", "/exit"], interactive=True) == 0
    # /attest forces a fresh attestation; the /resume after it reuses that one
    assert env.backends[-1].attested == ["m-one", "m-one"]


def test_resume_after_a_dropped_session_attests_again(env):
    from shh_code.backends.pool import ModelSessions

    main = SessionBackend()
    main.attest("m-one")
    pool = ModelSessions(main, "m-one", main.last_report)
    assert pool.ready("m-one") == (main, False) and main.attested == ["m-one"]
    main.drop_session()  # a failed check (or /attest) drops it: the next /resume attests first
    assert pool.ready("m-one") == (main, True) and main.attested == ["m-one", "m-one"]


def test_attest_command_forces_a_fresh_attestation_within_the_maximum_age(env, capsys, monkeypatch):
    monkeypatch.setattr(SessionBackend, "clock", [1000.0])
    assert env.run(lines=["/attest", "/exit"], interactive=True) == 0
    assert env.backends[-1].attested == ["m-one", "m-one"]


def test_repl_resume_of_a_session_saved_on_another_model_stays_on_the_current_one(env, capsys, monkeypatch):
    env.run("--model", "m-two", "-p", "old topic")
    (f,) = env.files()
    monkeypatch.setattr(SessionBackend, "clock", [1000.0])
    capsys.readouterr()
    assert env.run(lines=[f"/resume {f.stem[:5]}", "/exit"], interactive=True) == 0
    out = capsys.readouterr()
    err = out.out + out.err
    assert env.backends[-1].attested == ["m-one"]  # m-two is not used, so it is not attested
    assert "verified stub / m-one (attested 0s ago)" in err and "continuing on tinfoil / m-one" in err


def test_repl_resume_after_model_switch_reuses_that_models_session(env, capsys, monkeypatch):
    env.run("-p", "old topic")
    (f,) = env.files()
    monkeypatch.setattr(SessionBackend, "clock", [1000.0])
    clones = []
    real_clone = SessionBackend.clone
    monkeypatch.setattr(SessionBackend, "clone", lambda self: clones.append(real_clone(self)) or clones[-1])
    capsys.readouterr()
    assert env.run(lines=["/model m-two", f"/resume {f.stem[:5]}", "/exit"], interactive=True) == 0
    out = capsys.readouterr()
    err = out.out + out.err
    assert env.backends[-1].attested == ["m-one"] and [c.attested for c in clones] == [["m-two"]]
    assert "verified stub / m-two (attested 0s ago)" in err


def test_repl_resume_on_a_new_model_attests_that_model(env, capsys, monkeypatch):
    from shh_code.backends.pool import ModelSessions

    main = SessionBackend()
    main.attest("m-one")
    pool = ModelSessions(main, "m-one", main.last_report)
    b, fresh = pool.ready("m-two")  # a model this run has not attested yet
    assert fresh and b is not main and b.attested == ["m-two"]
    assert pool.ready("m-two") == (b, False) and b.attested == ["m-two"]


def test_startup_resume_attests_once(env, capsys):
    env.run("-p", "old topic")
    (f,) = env.files()
    for argv in (("-c",), ("-r", f.stem[:6])):
        assert env.run(*argv, lines=["more", "and more", "/exit"], interactive=True) == 0
        b = env.backends[-1]
        assert b.attested == ["m-one"] and len(b.sent) == 2
    assert env.run("-c", "-p", "once more") == 0
    assert env.backends[-1].attested == ["m-one"]


def test_merged_prompt_after_a_failed_reply_is_saved_as_sent(env, capsys):
    env.replies(VerificationError("forged"), "fine")
    assert env.run(lines=["first try", "second try", "/exit"], interactive=True) == 0
    (f,) = env.files()
    b = env.backends[-1]
    s = _store().load(f.stem)
    assert s.messages == b.sent[-1][1:] + [{"role": "assistant", "content": "fine"}]
    assert [a["strict_result"] for a in s.audits] == ["failed", "pass"]


def test_secrets_and_plaintext_never_on_disk(env, capsys):
    env.replies(f"your key is {FAKE_KEY}")
    assert env.run("-p", f"PELICAN-42 and my key {FAKE_KEY}") == 0
    secret_hex = cachesalt.secret_path().read_text().strip()
    salt = cachesalt.derive_salt(bytes.fromhex(secret_hex))
    (f,) = env.files()
    raw = b"".join(p.read_bytes() for p in default_data_dir().rglob("*") if p.is_file())
    for needle in (FAKE_KEY, secret_hex, salt, "PELICAN", "my key"):
        assert needle.encode() not in raw, needle
    s = _store().load(f.stem)
    text = repr(s.records)
    assert FAKE_KEY not in text and "[redacted]" in text and "PELICAN-42" in text


def test_permissions_are_private(env):
    env.run("-p", "x")
    (f,) = env.files()
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert stat.S_IMODE(f.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(default_data_dir().stat().st_mode) == 0o700
    key = cachesalt.keys_dir() / "session_key"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600


def test_session_id_flag(env):
    assert env.run("--session-id", "0123456789abcdef", "-p", "x") == 0
    assert [p.stem for p in env.files()] == ["0123456789abcdef"]
    assert env.run("--session-id", "XYZ", "-p", "x") == cli.EXIT_USAGE
    assert env.run("--session-id", "0123456789abcdef", "-c", "-p", "x") == cli.EXIT_USAGE


def test_flag_conflicts(env, capsys):
    assert env.run("-c", "-r", "abc", "-p", "x") == cli.EXIT_USAGE
    assert env.run("--incognito", "-c", "-p", "x") == cli.EXIT_USAGE
    assert env.run("-c", "-p", "x") == cli.EXIT_USAGE  # nothing to continue yet
    assert "no saved session" in capsys.readouterr().err


# ---------------------------------------------------------------- the sessions subcommand

def test_sessions_list_show_delete(env, capsys, monkeypatch):
    env.replies("an answer")
    env.run("-p", "a question")
    (f,) = env.files()
    capsys.readouterr()
    assert cli.main(["sessions", "list"]) == 0
    out = capsys.readouterr().out
    assert f.stem in out and "a question" in out and "m-one" in out and "1 turn" in out
    assert cli.main(["sessions", "show", f.stem[:6]]) == 0
    out = capsys.readouterr().out
    assert "[you]" in out and "a question" in out and "[assistant]" in out and "an answer" in out
    assert "Verification audit:" in out and "enclave.example" in out
    assert cli.main(["sessions", "delete", f.stem]) == cli.EXIT_USAGE  # no terminal, no -y
    assert f.exists()
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert cli.main(["sessions", "delete", f.stem]) == 0 and f.exists()
    assert cli.main(["sessions", "delete", "-y", f.stem]) == 0 and not f.exists()
    assert cli.main(["sessions", "show", f.stem]) == cli.EXIT_USAGE


def test_sessions_word_is_not_a_prompt(env, capsys):
    assert cli.main(["sessions"]) == 0
    assert "No saved sessions" in capsys.readouterr().out
    assert env.backends == []


def test_set_passphrase(env, capsys, monkeypatch):
    env.run("-p", "before the passphrase")
    answers = iter(["pw-one-long", "pw-two-long"])
    monkeypatch.setattr(session_cli, "ask_passphrase", lambda prompt="": next(answers))
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)
    assert cli.main(["sessions", "--set-passphrase"]) == cli.EXIT_USAGE  # mismatch
    assert not (cachesalt.keys_dir() / "session_salt").exists()
    answers = iter(["pw-correct-horse", "pw-correct-horse"])
    assert cli.main(["sessions", "--set-passphrase"]) == 0
    salt = cachesalt.keys_dir() / "session_salt"
    assert salt.exists() and stat.S_IMODE(salt.stat().st_mode) == 0o600
    assert "pw-correct-horse" not in capsys.readouterr().out
    assert cli.main(["sessions", "--set-passphrase"]) == cli.EXIT_USAGE  # cannot change it
    # without a terminal and without the variable, a new session cannot be written
    assert env.run("-p", "x") == cli.EXIT_USAGE
    assert "passphrase" in capsys.readouterr().err
    monkeypatch.setenv("SHH_CODE_SESSION_PASSPHRASE", "pw-correct-horse")
    assert env.run("-p", "after the passphrase") == 0
    assert "SHH_CODE_SESSION_PASSPHRASE" not in os.environ  # consumed by the store
    modes = sorted(SessionStore(fsync=False, passphrase="pw-correct-horse").load(p.stem).mode for p in env.files())
    assert modes == ["keyfile", "passphrase"]
    monkeypatch.setenv("SHH_CODE_SESSION_PASSPHRASE", "wrong-passphrase")
    assert env.run("-c", "-p", "y") == cli.EXIT_USAGE
    assert "wrong" in capsys.readouterr().err.lower()


def test_subagent_report_is_saved_not_its_transcript(env, capsys):
    import json

    call = '<tool_call>' + json.dumps({"name": "Agent", "arguments": {
        "subagent_type": "explore", "description": "look around", "prompt": "SUBPROMPT inspect things"}}) \
        + '</tool_call>'
    env.replies(call, "THE SUB REPORT", "main is done")
    assert env.run("-p", "delegate please") == 0
    (f,) = env.files()
    s = _store().load(f.stem)
    (r,) = s.subagent_summaries
    assert r["label"] == "explore#1" and r["status"] == "ok" and "THE SUB REPORT" in r["report"]
    assert "SUBPROMPT" not in repr([m for m in s.messages if m["role"] != "assistant"])  # only the call has it
    assert s.audits[0]["replies_verified"] == 3


# ---------------------------------------------------------------- review fixes

def test_ctrl_c_while_saving_a_turn_writes_nothing_twice(env, capsys, monkeypatch):
    from shh_code import sessions

    real = sessions.SessionWriter.append
    calls = {"n": 0}

    def flaky(self, record):
        calls["n"] += 1
        if calls["n"] == 2:  # meta is written by new_session; 1 is the first prompt, 2 the reply to it
            raise KeyboardInterrupt
        return real(self, record)

    monkeypatch.setattr(sessions.SessionWriter, "append", flaky)
    env.replies("answer one", "answer two")
    assert env.run(lines=["first", "second", "/exit"], interactive=True) == 0
    (f,) = env.files()
    s = _store().load(f.stem)
    assert [(m["role"], m["content"].split("\n")[-1]) for m in s.messages] == [
        ("user", "first"), ("assistant", "answer one"), ("user", "second"), ("assistant", "answer two")]


def test_continue_skips_newer_unreadable_sessions_and_names_them(env, capsys):
    env.run("-p", "oldest")
    env.run("-p", "middle")
    env.run("-p", "newest")
    files = env.files()
    by_title = {_store().load(p.stem).title: p for p in files}
    for n, title in enumerate(("oldest", "middle", "newest")):
        os.utime(by_title[title], (1_700_000_000 + n, 1_700_000_000 + n))
    _flip_last_byte(by_title["newest"])
    busy = _store().open_append(by_title["middle"].stem)  # another process holds the middle one
    try:
        capsys.readouterr()
        assert env.run("-c", "-p", "go on") == 0
    finally:
        busy.close()
    out = capsys.readouterr().err  # -p: everything but the answer on stderr
    assert f"warning: skipping session {by_title['newest'].stem}" in out and "corrupt" in out
    assert f"skipping session {by_title['middle'].stem}, which cannot be read" in out
    assert "oldest" in env.backends[-1].sent[0][1]["content"]
    assert _store().load(by_title["oldest"].stem).turns == 2


def test_resume_restores_from_the_read_made_under_the_lock(env, capsys, monkeypatch):
    env.run("-p", "one")
    (f,) = env.files()
    real_attest = SessionBackend.attest

    def attest_and_meanwhile_append(self, model):
        # between the first read (before attestation) and open_append, another run adds a turn
        with _store().open_append(f.stem) as w:
            w.add_message({"role": "user", "content": "added meanwhile"})
            w.add_message({"role": "assistant", "content": "reply meanwhile"})
        monkeypatch.setattr(SessionBackend, "attest", real_attest)
        return real_attest(self, model)

    monkeypatch.setattr(SessionBackend, "attest", attest_and_meanwhile_append)
    assert env.run("-c", "-p", "two") == 0
    sent = env.backends[-1].sent[0]
    assert any(m["content"] == "added meanwhile" for m in sent)
    s = _store().load(f.stem)
    assert [m["content"] for m in s.messages].count("added meanwhile") == 1


def test_failed_resume_keeps_history_and_todos(env, capsys):
    import json

    env.run("-p", "an older conversation")
    (f,) = env.files()
    call = "<tool_call>" + json.dumps({"name": "TodoWrite", "arguments": {"todos": [
        {"content": "KEEP-THIS-TODO", "status": "in_progress"}]}}) + "</tool_call>"
    env.replies(call, "noted", "still here")
    held = []
    real_load = SessionStore.load

    def load(self, sid, *a, **kw):
        loaded = real_load(self, sid, *a, **kw)
        if not held:  # /resume has read the session: meanwhile another process opens it
            held.append(None)
            held[0] = _store().open_append(f.stem)
        return loaded

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SessionStore, "load", load)
        try:
            assert env.run(lines=["plan it", f"/resume {f.stem}", "/todos", "after", "/exit"],
                           interactive=True) == 0
        finally:
            for w in held:
                w.close()
    out, err = capsys.readouterr()
    assert held and "in use by another shh-code process" in err
    assert "KEEP-THIS-TODO" in out[out.rfind("main:"):]  # /todos after the failed /resume
    sent = env.backends[-1].sent[-1]
    assert "plan it" in sent[1]["content"]
    assert not any("an older conversation" in str(m.get("content")) for m in sent)


def test_sessions_delete_stays_in_this_project_unless_asked(env, capsys, tmp_path, monkeypatch):
    env.run("-p", "here")
    (f,) = env.files()
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    assert cli.main(["sessions", "delete", "-y", f.stem]) == cli.EXIT_USAGE
    assert f.exists() and "no session matches" in capsys.readouterr().err
    assert cli.main(["sessions", "delete", "-y", "--any-project", f.stem]) == 0
    assert not f.exists()


def test_env_passphrase_alone_does_not_turn_on_passphrase_mode(env, capsys, monkeypatch):
    monkeypatch.setenv("SHH_CODE_SESSION_PASSPHRASE", "pw-correct-horse")
    assert env.run("-p", "hello") == 0
    err = capsys.readouterr().err
    assert err.count("SHH_CODE_SESSION_PASSPHRASE is set but no session passphrase is set up") == 1
    assert not (cachesalt.keys_dir() / "session_salt").exists()
    (f,) = env.files()
    assert _store().load(f.stem).mode == "keyfile"
    assert "SHH_CODE_SESSION_PASSPHRASE" not in os.environ


def test_set_passphrase_needs_eight_characters(env, capsys, monkeypatch):
    monkeypatch.setattr(session_cli, "ask_passphrase", lambda prompt="": "short")
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)
    assert cli.main(["sessions", "--set-passphrase"]) == cli.EXIT_USAGE
    assert "at least 8" in capsys.readouterr().err
    assert not (cachesalt.keys_dir() / "session_salt").exists()


def _eof(prompt=""):
    raise EOFError


def test_ctrl_d_at_a_passphrase_prompt_is_a_usage_error(env, capsys, monkeypatch):
    """Ctrl-D (EOFError) at any passphrase prompt ends with a message and exit code 2, never the internal-error
    catch-all: setting one up, the startup prompt, and `sessions show`."""
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)
    monkeypatch.setattr(session_cli, "ask_passphrase", _eof)
    assert cli.main(["sessions", "--set-passphrase"]) == cli.EXIT_USAGE
    assert "no passphrase given; nothing was changed" in capsys.readouterr().err
    assert not (cachesalt.keys_dir() / "session_salt").exists()
    answers = iter(["pw-correct-horse", "pw-correct-horse"])
    monkeypatch.setattr(session_cli, "ask_passphrase", lambda prompt="": next(answers))
    assert cli.main(["sessions", "--set-passphrase"]) == 0
    monkeypatch.setenv("SHH_CODE_SESSION_PASSPHRASE", "pw-correct-horse")
    assert env.run("-p", "under the passphrase") == 0
    monkeypatch.setattr(cli, "_stdin_interactive", lambda: True)  # env.run sets it for its own run
    capsys.readouterr()
    monkeypatch.setattr(session_cli, "ask_passphrase", _eof)
    with pytest.raises(session_cli.PassphraseRequired, match="no passphrase given"):
        session_cli.open_store(True)
    (f,) = env.files()
    assert cli.main(["sessions", "show", f.stem]) == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "no passphrase given" in err and "internal error" not in err


def test_data_dir_and_its_parent_are_private(env):
    env.run("-p", "hello")
    sessions_dir = default_data_dir()
    for d in (sessions_dir.parent, sessions_dir):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700, d


def test_ctrl_c_signal_while_saving_is_held_until_the_turn_is_on_disk(env, capsys, monkeypatch):
    import signal

    from shh_code import sessions

    real = sessions.SessionWriter.append
    calls = {"n": 0}

    def signalled(self, record):
        calls["n"] += 1
        if calls["n"] == 2:  # a real Ctrl-C arrives part way through the turn's records
            os.kill(os.getpid(), signal.SIGINT)
        return real(self, record)

    monkeypatch.setattr(sessions.SessionWriter, "append", signalled)
    before = signal.getsignal(signal.SIGINT)
    env.replies("answer one", "answer two")
    env.run(lines=["first", "second", "/exit"], interactive=True)
    assert signal.getsignal(signal.SIGINT) is before
    (f,) = env.files()
    s = _store().load(f.stem)
    assert [m["content"].split("\n")[-1] for m in s.messages] == ["first", "answer one", "second", "answer two"]
    assert [a["turn"] for a in s.audits] == [1, 2] and len(s.usage) == 2  # turn 1 was saved whole


def test_defer_sigint_raises_after_the_block_and_is_a_no_op_off_the_main_thread():
    import signal
    import threading

    from shh_code.recorder import _defer_sigint

    before = signal.getsignal(signal.SIGINT)
    done = []
    with pytest.raises(KeyboardInterrupt):
        with _defer_sigint():
            os.kill(os.getpid(), signal.SIGINT)
            done.append(1)
    assert done == [1] and signal.getsignal(signal.SIGINT) is before
    with _defer_sigint():
        pass  # no signal, no exception
    errors = []

    def worker():
        try:
            with _defer_sigint():
                done.append(2)
        except Exception as e:  # noqa: BLE001  # pragma: no cover - would mean signal.signal was called off the main thread
            errors.append(e)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert not errors and done == [1, 2]


# ---- third review round

def _cut_last_record(f, n=9):
    data = f.read_bytes()
    f.write_bytes(data[:-n])


def test_resume_after_a_crash_mid_write_warns_and_keeps_the_complete_records(env, capsys):
    env.replies("first answer")
    env.run("-p", "first question")
    (f,) = env.files()
    records_before = len(_store().load(f.stem).records)
    _cut_last_record(f)
    capsys.readouterr()
    assert cli.main(["sessions", "list"]) == 0
    out = capsys.readouterr().out
    assert "incomplete record" in out and "unreadable" not in out
    assert cli.main(["sessions", "show", f.stem]) == 0
    out = "".join(capsys.readouterr())
    assert "first question" in out and "incomplete record" in out and "bytes" in out
    env.replies("second answer")
    assert env.run("-c", "-p", "second question") == 0
    err = "".join(capsys.readouterr())
    assert f"record {records_before - 1}" in err and "bytes" in err and "removed from the file" in err
    s = _store().load(f.stem)
    assert s.warning is None
    assert [m["content"].split("\n")[-1] for m in s.messages][-2:] == ["second question", "second answer"]


def test_saving_off_message_says_why_and_what_was_kept(env, capsys, monkeypatch):
    import errno

    from shh_code import sessions

    real = sessions.SessionWriter.append
    calls = {"n": 0}

    def full_disk(self, record):
        calls["n"] += 1
        if calls["n"] == 7:  # turn 1 is 5 records (2 messages, usage, audit... ), so this is inside turn 2
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, record)

    monkeypatch.setattr(sessions.SessionWriter, "append", full_disk)
    env.replies("answer one", "answer two", "answer three")
    assert env.run(lines=["first", "second", "third", "/exit"], interactive=True) == 0
    err = "".join(capsys.readouterr())
    (f,) = env.files()
    assert "No space left on device" in err and "saving is off" in err
    assert f.stem in err and "-r " + f.stem[:8] in err and "everything written before the error" in err
    s = _store().load(f.stem)
    assert s.warning is None and [m["content"].split("\n")[-1] for m in s.messages][:2] == ["first", "answer one"]


def test_rename_is_written_whole_under_ctrl_c_and_the_repl_goes_on(env, capsys, monkeypatch):
    import signal

    from shh_code import sessions

    real = sessions.SessionWriter.append

    def signalled(self, record):
        if record.get("type") == "rename":
            os.kill(os.getpid(), signal.SIGINT)  # Ctrl-C arrives in the middle of the rename
        return real(self, record)

    monkeypatch.setattr(sessions.SessionWriter, "append", signalled)
    env.replies("answer one", "answer two")
    assert env.run(lines=["first", "/rename New name", "second", "/exit"], interactive=True) == 0
    (f,) = env.files()
    s = _store().load(f.stem)
    assert s.title == "New name"
    assert [m["content"].split("\n")[-1] for m in s.messages] == ["first", "answer one", "second", "answer two"]


def test_rename_write_error_is_reported_and_the_repl_goes_on(env, capsys, monkeypatch):
    from shh_code import sessions

    real = sessions.SessionWriter.append

    def failing(self, record):
        if record.get("type") == "rename":
            raise sessions.SessionError("disk on fire")
        return real(self, record)

    monkeypatch.setattr(sessions.SessionWriter, "append", failing)
    env.replies("answer one", "answer two")
    assert env.run(lines=["first", "/rename New name", "second", "/exit"], interactive=True) == 0
    out, err = capsys.readouterr()
    assert "Could not rename the session: disk on fire" in out + err
    (f,) = env.files()
    assert len(_store().load(f.stem).messages) == 4


def test_sessions_delete_refuses_a_session_in_use(env, capsys, monkeypatch):
    from shh_code import sessions

    monkeypatch.setattr(sessions, "_READ_LOCK_WAIT", 0.001)
    env.run("-p", "a question")
    (f,) = env.files()
    capsys.readouterr()
    with _store().open_append(f.stem):
        assert cli.main(["sessions", "delete", "-y", f.stem]) == cli.EXIT_USAGE
        err = "".join(capsys.readouterr())
        assert "cannot delete" in err and "in use" in err and f.exists()
    assert cli.main(["sessions", "delete", "-y", f.stem]) == 0 and not f.exists()


def test_ready_never_reuses_a_session_attested_for_another_model(env):
    from shh_code.backends.pool import ModelSessions

    main = SessionBackend()
    main.attest("m-one")
    pool = ModelSessions(main, "m-one", main.last_report)
    main.attested.append("m-two")  # the backend's live session now belongs to another model
    b, fresh = pool.ready("m-one")
    assert b is main and fresh and main.attested[-1] == "m-one"
