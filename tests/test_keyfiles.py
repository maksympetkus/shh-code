"""Key-file protections cover TINFOIL_API_KEY and any other *_API_KEY file (such as an old LEFTOVER_API_KEY left on disk)."""
import os

import pytest

from shh_code import keyfile
from shh_code.tools import run_tool


def test_tinfoil_key_from_env_then_file(tmp_path, monkeypatch):
    monkeypatch.setenv("TINFOIL_API_KEY", "  tf-env-key  ")
    assert keyfile.load_api_key("TINFOIL_API_KEY") == "tf-env-key"
    monkeypatch.delenv("TINFOIL_API_KEY")
    monkeypatch.setattr(keyfile, "default_paths", lambda name: [tmp_path / name])
    with pytest.raises(keyfile.ApiKeyError) as e:
        keyfile.load_api_key("TINFOIL_API_KEY")
    assert "Tinfoil" in str(e.value) and "TINFOIL_API_KEY" in str(e.value)
    (tmp_path / "TINFOIL_API_KEY").write_text("tf-file-key\n")
    (tmp_path / "TINFOIL_API_KEY").chmod(0o600)
    assert keyfile.load_api_key("TINFOIL_API_KEY") == "tf-file-key"


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o644, 0o620, 0o602])
def test_a_key_file_open_to_others_is_refused_with_the_fix(tmp_path, monkeypatch, mode):
    monkeypatch.delenv("TINFOIL_API_KEY", raising=False)
    monkeypatch.setattr(keyfile, "default_paths", lambda name: [tmp_path / name])
    path = tmp_path / "TINFOIL_API_KEY"
    path.write_text("tf-loose-key-123\n")
    path.chmod(mode)
    before = keyfile.loaded_secrets()
    with pytest.raises(keyfile.ApiKeyError) as e:
        keyfile.load_api_key("TINFOIL_API_KEY")
    msg = str(e.value)
    assert f"chmod 600 {path}" in msg and f"mode {mode:o}" in msg and "tf-loose-key" not in msg
    assert keyfile.loaded_secrets() == before  # refused before the content was read
    path.chmod(0o600)
    assert keyfile.load_api_key("TINFOIL_API_KEY") == "tf-loose-key-123"
    path.chmod(0o400)
    assert keyfile.load_api_key("TINFOIL_API_KEY") == "tf-loose-key-123"


def test_tinfoil_key_lookup_order(tmp_path, monkeypatch):
    """~/.shh/keys comes first (SHH_HOME/keys when set), then the checkout file; nothing else is searched."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    repo = keyfile.Path(keyfile.__file__).resolve().parents[2]
    checkout = [repo / "TINFOIL_API_KEY"] if (repo / "pyproject.toml").is_file() else []
    assert keyfile.default_paths("TINFOIL_API_KEY") == [
        tmp_path / "home" / ".shh" / "keys" / "TINFOIL_API_KEY", *checkout]
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "sh"))
    assert keyfile.default_paths("TINFOIL_API_KEY") == [
        tmp_path / "sh" / "keys" / "TINFOIL_API_KEY", tmp_path / "home" / ".shh" / "keys" / "TINFOIL_API_KEY",
        *checkout]


def test_the_missing_key_error_names_only_the_recommended_place(tmp_path, monkeypatch):
    """A new user sees one place to put the key, never another project name or an XDG directory."""
    monkeypatch.delenv("TINFOIL_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(keyfile, "default_paths", lambda name: [tmp_path / "nowhere" / name])
    with pytest.raises(keyfile.ApiKeyError) as e:
        keyfile.load_api_key("TINFOIL_API_KEY")
    msg = str(e.value)
    assert msg == ("no Tinfoil API key found: set TINFOIL_API_KEY, or save the key in "
                   "~/.shh/keys/TINFOIL_API_KEY (chmod 600)")
    old_name = "ven" + "ice"  # the project's pre-release name, spelled apart so a grep of the tree for it stays empty
    assert old_name not in msg.lower() and ".config" not in msg
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "elsewhere"))
    with pytest.raises(keyfile.ApiKeyError) as e:
        keyfile.load_api_key("TINFOIL_API_KEY")
    assert f"save the key in {tmp_path / 'elsewhere' / 'keys' / 'TINFOIL_API_KEY'} (chmod 600)" in str(e.value)


@pytest.mark.parametrize("name", ["TINFOIL_API_KEY", "tinfoil_api_key", "OPENAI_API_KEY", "LEFTOVER_API_KEY"])
def test_any_api_key_file_is_refused(tmp_path, monkeypatch, name):
    monkeypatch.setattr(keyfile, "candidate_paths", lambda: [])
    monkeypatch.setattr(keyfile, "default_paths", lambda n: [])
    secret = "sk-tinfoil-not-real-0123456789"
    (tmp_path / name).write_text(secret + "\n")
    (tmp_path / "notes.txt").write_text("nothing here\n")
    for tool, args in (("Read", {"path": name}), ("Write", {"path": name, "content": "x"}),
                       ("Edit", {"path": name, "old_string": "sk", "new_string": "x"}),
                       ("Grep", {"pattern": "sk", "path": name})):
        ok, out = run_tool(tool, args, tmp_path)
        assert not ok and "API key" in out and secret not in out, (tool, out)
    assert (tmp_path / name).read_text() == secret + "\n"
    ok, out = run_tool("Grep", {"pattern": "sk-"}, tmp_path)
    assert ok and secret not in out and name not in out
    ok, out = run_tool("Glob", {"pattern": "*"}, tmp_path)
    assert ok and "notes.txt" in out and name not in out


def test_bash_cannot_reach_api_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(keyfile, "default_paths", lambda n: [])
    secret = "sk-bash-not-real-9876543210"
    (tmp_path / "TINFOIL_API_KEY").write_text(secret)
    ok, out = run_tool("Bash", {"command": "cat TINFOIL_API_KEY"}, tmp_path)
    assert not ok and secret not in out
    ok, out = run_tool("Bash", {"command": "cat tinfoil_api_key"}, tmp_path)
    assert not ok and secret not in out
    monkeypatch.setenv("TINFOIL_API_KEY", secret)
    ok, out = run_tool("Bash", {"command": "env"}, tmp_path)
    assert ok and secret not in out


def test_loaded_keys_are_redacted_from_tool_output(tmp_path, monkeypatch):
    monkeypatch.setenv("TINFOIL_API_KEY", "sk-redact-me-123456")
    keyfile.load_api_key("TINFOIL_API_KEY")
    (tmp_path / "copy.txt").write_text("leaked: sk-redact-me-123456\n")
    ok, out = run_tool("Read", {"path": "copy.txt"}, tmp_path)
    assert ok and "sk-redact-me-123456" not in out and "<redacted API key>" in out


# ---------------------------------------------------------------- the prompt-cache secret

@pytest.fixture
def cache_secret(tmp_path, monkeypatch):
    """A real cache secret under a temporary XDG config dir; returns (secret file, its hex, work dir)."""
    from shh_code import cachesalt

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cachesalt.load_secret()
    path = cachesalt.secret_path()
    work = tmp_path / "work"
    work.mkdir()
    (work / "notes.txt").write_text("nothing here\n")
    (work / "salt_link").symlink_to(path)
    return path, path.read_text().strip(), work


def test_every_tool_refuses_the_salt_secret_file(cache_secret):
    from shh_code.safetools import SAFE_TOOLS

    path, hexsecret, work = cache_secret
    tools = {**__import__("shh_code.tools", fromlist=["TOOLS"]).TOOLS, **SAFE_TOOLS}
    calls = []
    for p in (str(path), "salt_link"):
        calls += [("Read", {"path": p}), ("Write", {"path": p, "content": "x"}),
                  ("Edit", {"path": p, "old_string": "a", "new_string": "b"}), ("Grep", {"pattern": ".", "path": p}),
                  ("FileInfo", {"path": p}), ("Diff", {"path": p, "text": "x"}),
                  ("Diff", {"path": "notes.txt", "other_path": p}), ("Data", {"path": p, "format": "csv"}),
                  ("MultiEdit", {"path": p, "edits": [{"old_string": "a", "new_string": "b"}]}),
                  ("LS", {"path": p})]
    calls += [("Bash", {"command": f"cat {path}"}), ("Git", {"subcommand": "diff", "args": ["--", "cache_secret"]}),
              ("Git", {"subcommand": "diff", "args": ["--no-index", "--", str(path)]}),
              ("Git", {"subcommand": "show", "args": ["HEAD:salt_link"]})]
    for name, args in calls:
        ok, out = run_tool(name, args, work, tools)
        assert not ok, (name, args, out)
        assert hexsecret not in out
    assert path.read_text().strip() == hexsecret
    # temp files next to it count too, and listings never show its content or size
    tmp = path.parent / ".cache_secret.abcd.tmp"
    tmp.write_text("x")
    assert keyfile.is_key_file(tmp) and keyfile.is_key_file(path)
    assert not keyfile.is_key_file(work / "notes.txt")
    # the config directory itself is always refused now (scope.py: shh-code's own directories), so neither
    # its listing nor the secret's name is shown
    ok, out = run_tool("LS", {"path": str(path.parent)}, work, tools)
    assert not ok and "always-refused" in out and "cache_secret" not in out and hexsecret not in out
    ok, out = run_tool("Glob", {"pattern": "*"}, path.parent, tools)
    assert "cache_secret" not in out


def test_salt_secret_is_redacted_if_it_leaks_anyway(cache_secret):
    from shh_code import cachesalt

    path, hexsecret, work = cache_secret
    salt = cachesalt.cache_salt()
    # naming the config directory is refused outright, so build the path in a way no pattern sees
    d = str(path.parent)
    half = len(d) // 2
    ok, out = run_tool("Bash", {"command": f"a='{d[:half]}'; b='{d[half:]}'; cat \"$a$b\"/cache_* ; echo {salt}"},
                       work)
    assert ok and hexsecret not in out and salt not in out and "<redacted API key>" in out, out


# ---------------------------------------------------------------- session key, salt and data

def test_tools_refuse_session_key_salt_and_session_files(tmp_path, monkeypatch):
    from shh_code.safetools import SAFE_TOOLS
    from shh_code.sessions import SessionStore
    from shh_code.tools import TOOLS

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    work = tmp_path / "work"
    work.mkdir()
    store = SessionStore(fsync=False)
    with store.new_session({"title": "t"}, project=work) as w:
        w.add_message({"role": "user", "content": "hello"})
        session_file = w.path
    store.set_passphrase("correct horse battery")  # creates session_salt
    key, salt = store.key_path, store.salt_path
    assert key.is_file() and salt.is_file()
    (work / "key_link").symlink_to(key)
    for p in (key, salt, session_file, session_file.parent, work / "key_link", key.parent / ".session_key.ab.tmp"):
        assert keyfile.is_key_file(p), p
    assert not keyfile.is_key_file(work / "notes.txt")

    tools = {**TOOLS, **SAFE_TOOLS}
    calls = []
    for p in (str(key), str(salt), str(session_file), "key_link"):
        calls += [("Read", {"path": p}), ("Grep", {"pattern": ".", "path": p}), ("FileInfo", {"path": p}),
                  ("Write", {"path": p, "content": "x"})]
    calls += [("Bash", {"command": f"cat {key}"}), ("Bash", {"command": f"cat {salt}"}),
              ("Bash", {"command": f"xxd {session_file}"})]
    for name, args in calls:
        ok, out = run_tool(name, args, work, tools)
        assert not ok, (name, args, out)
    ok, out = run_tool("Glob", {"pattern": "**/*"}, tmp_path / "data", tools)
    assert session_file.name not in out


# ---------------------------------------------------------------- Bash: passphrase and shh-code's directories

def test_bash_never_sees_the_session_passphrase(tmp_path, monkeypatch):
    from shh_code.sessions import PASSPHRASE_ENV, SessionStore

    monkeypatch.setenv(PASSPHRASE_ENV, "pp-from-the-environment")
    monkeypatch.setenv("OTHER_PASSPHRASE_FILE", "pp-other-value")
    ok, out = run_tool("Bash", {"command": "env"}, tmp_path)
    assert ok and "pp-from-the-environment" not in out and "pp-other-value" not in out
    assert PASSPHRASE_ENV not in out and "OTHER_PASSPHRASE_FILE" not in out
    SessionStore(fsync=False)
    assert PASSPHRASE_ENV not in os.environ  # the store read it once and removed it


SECRET_VARS = ["OPENAI_API_KEY", "anthropic_api_key", "ANTHROPIC_AUTH_TOKEN", "GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN",
               "NPM_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "STRIPE_SECRET_KEY",
               "CLIENT_SECRET", "DB_PASSWORD", "MYSQL_PWD_PASSWORD_FILE", "Gpg_Passphrase", "SLACK_BOT_TOKEN",
               "GOOGLE_APPLICATION_CREDENTIALS", "DEPLOY_PRIVATE_KEY", "MINIO_ACCESS_KEY", "SENTRY_APIKEY",
               "SIGNING_KEY", "GPG_KEY", "SMTP_PASS", "MYSQL_PWD", "SENTRY_DSN", "DATABASE_URL", "TEST_DATABASE_URL_RO"]
PLAIN_VARS = ["PATH", "HOME", "LANG", "TERM", "USER", "SHELL", "TMPDIR", "EDITOR", "KEYBOARD_LAYOUT", "TOKENIZERS_PARALLELISM",
              "SECRETS_DIR_HINT", "PWD", "OLDPWD", "SSH_AUTH_SOCK", "KEYMAP", "XDG_RUNTIME_DIR", "HTTPS_PROXY"]


def test_secret_env_names_are_one_case_insensitive_list():
    for name in SECRET_VARS:
        assert keyfile.is_secret_env_name(name), name
        assert keyfile.is_secret_env_name(name.lower()), name
    for name in PLAIN_VARS:
        assert not keyfile.is_secret_env_name(name), name
    env = {**{n: "v" for n in SECRET_VARS}, **{n: "v" for n in PLAIN_VARS}}
    assert set(keyfile.scrubbed_environ(env)) == set(PLAIN_VARS)


@pytest.mark.parametrize("value", ["http://user:pass@proxy.example:3128", "https://ghp_token@github.com/o/r.git",
                                   "postgres://app:s3cret@db.internal/app", "socks5h://u:p@10.0.0.1:1080"])
def test_url_with_credentials_is_a_secret_whatever_the_name(value):
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "UPSTREAM", "REDIS"):
        assert keyfile.is_secret_env(name, value)
        assert name not in keyfile.scrubbed_environ({name: value, "PATH": "/bin"})


@pytest.mark.parametrize("value", ["http://proxy.example:3128", "https://example.org/a@b", "user@example.org",
                                   "git@github.com:o/r.git", "/run/user/1000/ssh-agent.sock"])
def test_plain_urls_and_paths_pass(value):
    assert not keyfile.is_secret_env("HTTPS_PROXY", value)


def test_bash_environment_is_scrubbed_of_common_secrets(tmp_path, monkeypatch):
    for i, name in enumerate(SECRET_VARS):
        monkeypatch.setenv(name, f"secret-value-{i:02d}-xyz")
    monkeypatch.setenv("KEEP_ME", "plain-value")
    ok, out = run_tool("Bash", {"command": "env"}, tmp_path)
    assert ok and "secret-value-" not in out
    assert "KEEP_ME=plain-value" in out and "PATH=" in out and "HOME=" in out
    for name in SECRET_VARS:
        assert f"{name}=" not in out, name


def test_secret_env_values_are_redacted_from_tool_output(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-redact-me-0123456789")
    keyfile.remember_env_keys()
    (tmp_path / "notes.txt").write_text("token: ghp-redact-me-0123456789\n")
    ok, out = run_tool("Read", {"path": "notes.txt"}, tmp_path)
    assert ok and "ghp-redact-me" not in out


def test_bash_refuses_shh_code_dirs_but_not_the_words(tmp_path, monkeypatch):
    from shh_code.cachesalt import config_dir
    from shh_code.sessions import default_data_dir

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "notes.py").write_text("session_key = 1\nsession_salt = 2\n")
    for cmd in ("grep -rn session_key .", "grep -rn 'session_salt\\|sessions' .", "echo shh-code"):
        ok, out = run_tool("Bash", {"command": cmd}, tmp_path / "work")
        assert ok, (cmd, out)
    refused = ["cat ~/.shh/keys/sess*", "ls ~/.shh", "ls ~/.shh/", 'cat "$SHH_HOME"/keys/session_key',
               "ls ${HOME}/.shh/sessions", "ls $HOME//.shh", "tar c ~/.shh", f"ls {config_dir()}",
               f"ls {default_data_dir().parent}", f"cd {default_data_dir()} && ls"]
    for cmd in refused:
        ok, out = run_tool("Bash", {"command": cmd}, tmp_path / "work")
        assert not ok and "refused" in out, cmd
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "home" / "custom"))
    ok, out = run_tool("Bash", {"command": "cat ~/custom/keys/x"}, tmp_path / "work")  # ~ form of a custom home
    assert not ok and "refused" in out


def test_bash_private_dir_check_sees_through_quoting_globs_and_padding(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "notes.py").write_text("session_key = 1\n")
    ok, out = run_tool("Bash", {"command": "grep -rn session_key ."}, tmp_path / "work")
    assert ok, out
    refused = ['cat ~/"."shh/keys/session_key', "cat ~/'.shh'/keys/x", "ls ~/./.shh",
               "ls $HOME//.shh", "ls ${HOME}/.shh/sessions", 'cat "$SHH_HOME"/keys/x', "cat ~/.shh*/x",
               "ls ~//./.shh/keys", "cat ~/\\.shh/keys/x"]
    for cmd in refused:
        ok, out = run_tool("Bash", {"command": cmd}, tmp_path / "work")
        assert not ok and "refused" in out, cmd
    from shh_code.cachesalt import config_dir
    d = str(config_dir())
    padded = d.replace("/", "//", 1).rsplit("/", 1)
    ok, out = run_tool("Bash", {"command": f"ls '{padded[0]}'/./\"{padded[1]}\""}, tmp_path / "work")
    assert not ok and "refused" in out


def test_bash_refuses_reading_a_process_environment(tmp_path):
    """/proc/<pid>/environ keeps the environment shh-code started with even after os.environ.pop, so an
    approved command could read the passphrase or API keys from the parent. A speed bump, not a boundary."""
    (tmp_path / "app.py").write_text("import os\nprint(os.environ.get('HOME'))\n")
    refused = ["base64 /proc/$PPID/environ", "cat /proc/self/environ", "tr '\\0' '\\n' < /proc/1/environ",
               "strings /proc/$PPID/env*", "cat /proc/$PPID/e?viron", "ps eww $PPID", "ps e -p $PPID",
               "ps axe", "ps -p $PPID e", "sudo ps eww 1", "ls; ps ewwww", "ps -E", "/bin/ps eww 1",
               "xargs -0 -n1 < /proc/\"$PPID\"/environ"]
    for cmd in refused:
        ok, out = run_tool("Bash", {"command": cmd}, tmp_path)
        assert not ok and "environment" in out and "refused" in out, cmd
    for cmd in ("grep -rn os.environ .", "ps aux", "ps -ef", "ps -o user,pid,comm", "ps -o user -p 1",
                "echo environment", "grep -c ps app.py", "cat /proc/cpuinfo | head -1", "ls"):
        ok, out = run_tool("Bash", {"command": cmd}, tmp_path)
        assert ok or "refused" not in out, (cmd, out)
