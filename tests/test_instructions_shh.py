"""SHH.md and SHH.local.md beside AGENTS.md: reading order and precedence labels, @imports (relative, ~, depth,
cycles, the size cap, the path scope, the sensitive table and key files, symlinks), the SHH.local.md gitignore
hint, chat mode and the banner. Offline; runs under the per-test XDG directories from conftest.py."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from shh_code import cachesalt, cli, instructions, settings
from shh_code.scope import Scope
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)


@pytest.fixture(autouse=True)
def _fresh_hint(monkeypatch):
    monkeypatch.setattr(instructions, "_hint_shown", False)


def _repo(d: Path) -> Path:
    (d / ".git").mkdir(parents=True)
    return d


def _user_dir() -> Path:
    d = cachesalt.config_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- order and labels

def test_order_within_each_place_and_precedence_labels(tmp_path):
    repo = _repo(tmp_path / "repo")
    sub = repo / "pkg"
    sub.mkdir()
    user = _user_dir()
    for d, tag in ((user, "user"), (repo, "root"), (sub, "sub")):
        for name in instructions.FILE_NAMES:
            (d / name).write_text(f"{tag}-{name}")
    got = instructions.load(sub)
    order = [f"{tag}-{name}" for tag in ("user", "root", "sub") for name in instructions.FILE_NAMES]
    positions = [got.text.index(x) for x in order]
    assert positions == sorted(positions)
    assert got.loaded == [*(settings.display_path(user / n) for n in instructions.FILE_NAMES),
                          *(f"../{n}" for n in instructions.FILE_NAMES), *instructions.FILE_NAMES]  # cwd-relative
    for path in (user / "SHH.md", repo / "SHH.local.md", sub / "AGENTS.md"):
        assert (f"# Instructions from {settings.display_path(path)} (later files override earlier ones where they "
                "conflict)") in got.text
    assert not got.warnings


def test_user_level_shh_files_alone(tmp_path):
    user = _user_dir()
    (user / "SHH.md").write_text("user shh")
    (user / "SHH.local.md").write_text("user local")
    got = instructions.load(tmp_path)
    assert got.text.index("user shh") < got.text.index("user local")
    assert got.loaded == [settings.display_path(user / "SHH.md"), settings.display_path(user / "SHH.local.md")]
    assert got.local_files == []  # the user-level local file is not a project file: no gitignore hint for it


def test_nested_directory_outside_git_reads_only_cwd(tmp_path):
    d = tmp_path / "a" / "b"
    d.mkdir(parents=True)
    (tmp_path / "a" / "SHH.md").write_text("parent")
    (d / "SHH.md").write_text("here")
    got = instructions.load(d)
    assert "here" in got.text and "parent" not in got.text


# ---------------------------------------------------------------- imports

def test_relative_import_inlined_in_place(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "style.md").write_text("Use four spaces.\n@more.md")
    (tmp_path / "docs" / "more.md").write_text("No tabs.")
    (tmp_path / "SHH.md").write_text("before\n@docs/style.md\nafter")
    got = instructions.load(tmp_path)
    t = got.text
    assert t.index("before") < t.index("[imported from") < t.index("Use four spaces.") < t.index("No tabs.") \
        < t.index("[end of") < t.index("after")
    assert "@docs/style.md" not in t
    assert got.loaded == ["SHH.md", "docs/style.md", "docs/more.md"]


def test_home_and_absolute_imports_inside_the_scope(tmp_path):
    home = Path(os.environ["HOME"])
    (home / "notes.md").write_text("from home")
    (tmp_path / "abs.md").write_text("from abs")
    (tmp_path / "SHH.md").write_text(f"@~/notes.md\n@{tmp_path / 'abs.md'}")
    got = instructions.load(tmp_path, scope=Scope([tmp_path, home]))
    assert "from home" in got.text and "from abs" in got.text and not got.warnings


def test_not_imports_in_fences_mid_sentence_or_mentions(tmp_path):
    (tmp_path / "x.md").write_text("SECRET-INLINE")
    (tmp_path / "SHH.md").write_text("mail me at bob@x.md please\n```\n@x.md\n```\n~~~~\n@x.md\n~~~~\n@alice\n"
                                     "    @x.md\n")
    got = instructions.load(tmp_path)
    assert "SECRET-INLINE" not in got.text and "@alice" in got.text and not got.warnings
    (tmp_path / "SHH.md").write_text("```\ncode\n```\n@x.md")  # a closed fence ends: the import after it counts
    assert "SECRET-INLINE" in instructions.load(tmp_path).text


def test_import_depth_limit(tmp_path):
    for i in range(1, 6):
        (tmp_path / f"d{i}.md").write_text(f"level{i}\n@d{i + 1}.md")
    (tmp_path / "SHH.md").write_text("@d1.md")
    got = instructions.load(tmp_path)
    assert all(f"level{i}" in got.text for i in (1, 2, 3)) and "level4" not in got.text
    assert any("nest at most 3 deep" in w for w in got.warnings)
    assert "[@d4.md not imported: imports nest at most 3 deep]" in got.text


def test_import_cycle_and_duplicates(tmp_path):
    (tmp_path / "a.md").write_text("AAA\n@b.md")
    (tmp_path / "b.md").write_text("BBB\n@a.md")
    (tmp_path / "SHH.md").write_text("@a.md\n@b.md")
    got = instructions.load(tmp_path)
    assert got.text.count("AAA") == 1 and got.text.count("BBB") == 1
    assert any("import cycle" in w for w in got.warnings)
    assert "already included above" in got.text
    (tmp_path / "SHH.md").write_text("@SHH.md")
    got = instructions.load(tmp_path)
    assert any("import cycle" in w for w in got.warnings)


def test_import_size_cap_shared(tmp_path):
    (tmp_path / "big.md").write_text("y" * 300)
    (tmp_path / "late.md").write_text("LATE")
    (tmp_path / "SHH.md").write_text("x" * 50 + "\n@big.md\n@late.md")
    got = instructions.load(tmp_path, max_chars=200)
    assert "LATE" not in got.text and "[instructions truncated: showed 200 of" in got.text
    assert any("their cap of ~50 tokens" in w for w in got.warnings)
    assert any("hold ~" in w and "only the first ~50 tokens are used" in w for w in got.warnings)
    assert "late.md" not in got.loaded


def test_import_outside_scope_refused_rest_loads(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (tmp_path / "outside.md").write_text("OUTSIDE")
    (proj / "SHH.md").write_text("first\n@../outside.md\nlast")
    got = instructions.load(proj, scope=Scope([proj]))
    assert "OUTSIDE" not in got.text and "first" in got.text and "last" in got.text
    assert any("outside the directories" in w for w in got.warnings)
    # an --add-dir (a session root) makes it reachable
    got = instructions.load(proj, scope=Scope([proj, tmp_path]))
    assert "OUTSIDE" in got.text


def test_import_symlink_leading_out_of_scope_refused(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (tmp_path / "outside.md").write_text("OUTSIDE")
    (proj / "link.md").symlink_to(tmp_path / "outside.md")
    (proj / "SHH.md").write_text("@link.md")
    got = instructions.load(proj, scope=Scope([proj]))
    assert "OUTSIDE" not in got.text and any("outside the directories" in w for w in got.warnings)


def test_import_sensitive_path_refused_even_in_scope(tmp_path):
    home = Path(os.environ["HOME"])
    (home / ".ssh").mkdir()
    (home / ".ssh" / "config").write_text("Host secret-host")
    (tmp_path / "SHH.md").write_text("@~/.ssh/config\nkept")
    got = instructions.load(tmp_path, scope=Scope([tmp_path, home]))
    assert "secret-host" not in got.text and "kept" in got.text
    assert any("always-refused" in w for w in got.warnings)


def test_import_symlink_to_key_file_refused(tmp_path):
    key = tmp_path / "TINFOIL_API_KEY"
    key.write_text("tf-secret-in-file")
    (tmp_path / "notes.md").symlink_to(key)
    (tmp_path / "SHH.md").write_text("@notes.md\nstill here")
    got = instructions.load(tmp_path)
    assert "tf-secret-in-file" not in got.text and "still here" in got.text
    assert any("key or secret file" in w for w in got.warnings)
    assert got.loaded == ["SHH.md"]


def test_missing_import_warns(tmp_path):
    (tmp_path / "SHH.md").write_text("@nope.md\nrest")
    got = instructions.load(tmp_path)
    assert "rest" in got.text and "[@nope.md not imported: no such file]" in got.text
    assert any("not importing @nope.md: no such file" in w for w in got.warnings)


def test_user_level_imports_from_config_dir_but_never_its_key_files(tmp_path):
    user = _user_dir()
    (user / "style.md").write_text("USER STYLE")
    cachesalt.keys_dir().mkdir(mode=0o700)
    cachesalt.secret_path().write_text("cache-secret-bytes")
    for sub in ("keys", "memory", "state"):  # ~/.shh's subdirectories are never reachable, whatever the name
        (user / sub).mkdir(mode=0o700, exist_ok=True)
        (user / sub / "notes.md").write_text(f"PRIVATE {sub}")
    (user / "SHH.md").write_text("@style.md\n@" + cachesalt.secret_path().name + ".md\n@keys/notes.md\n"
                                 "@memory/notes.md\n@state/notes.md")
    (user / (cachesalt.secret_path().name + ".md")).symlink_to(cachesalt.secret_path())
    got = instructions.load(tmp_path, scope=Scope([tmp_path]))
    assert "USER STYLE" in got.text and "cache-secret-bytes" not in got.text and "PRIVATE" not in got.text
    assert any("key or secret file" in w for w in got.warnings)
    assert sum("refused" in w for w in got.warnings) >= 4
    # a project file may not import from the user config directory
    (user / "SHH.md").unlink()
    (tmp_path / "SHH.md").write_text(f"@{user / 'style.md'}")
    got = instructions.load(tmp_path, scope=Scope([tmp_path]))
    assert "USER STYLE" not in got.text and any("refused" in w for w in got.warnings)


# ---------------------------------------------------------------- the SHH.local.md hint

def _git_init(d: Path) -> Path:
    if not shutil.which("git"):
        pytest.skip("git is not installed")
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(d)], check=True)
    return d


def test_hint_when_local_file_not_ignored_and_only_once(tmp_path):
    repo = _git_init(tmp_path / "repo")
    (repo / "SHH.local.md").write_text("mine")
    found = instructions.load(repo)
    hint = instructions.gitignore_hint(found, repo)
    assert hint and "SHH.local.md" in hint and ".gitignore" in hint
    assert instructions.gitignore_hint(instructions.load(repo), repo) is None


def test_no_hint_when_ignored(tmp_path):
    repo = _git_init(tmp_path / "repo")
    (repo / "SHH.local.md").write_text("mine")
    (repo / ".gitignore").write_text("SHH.local.md\n")
    assert instructions.gitignore_hint(instructions.load(repo), repo) is None


def test_no_hint_without_git_or_outside_a_repo(tmp_path, monkeypatch):
    (tmp_path / "SHH.local.md").write_text("mine")
    assert instructions.gitignore_hint(instructions.load(tmp_path), tmp_path) is None  # no repository
    repo = _repo(tmp_path / "r")
    (repo / "SHH.local.md").write_text("mine")
    monkeypatch.setattr("shh_code.sandbox.trusted_executable", lambda *a, **k: None)
    assert instructions.gitignore_hint(instructions.load(repo), repo) is None  # no trusted git: quiet


def test_hint_ignores_a_git_planted_in_the_project(tmp_path, monkeypatch):
    repo = _git_init(tmp_path / "repo")
    (repo / "SHH.local.md").write_text("mine")
    bin_dir = repo / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "git"
    fake.write_text(f"#!/bin/sh\ntouch {tmp_path / 'PWNED'}\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    instructions.gitignore_hint(instructions.load(repo), repo, Scope([repo]))
    assert not (tmp_path / "PWNED").exists()


# ---------------------------------------------------------------- CLI: banner, hint, chat mode

def test_banner_lists_every_file_including_imports_and_hint_once(env, capsys):
    _git_init(env.project)
    (env.project / "SHH.md").write_text("@docs/a.md")
    (env.project / "docs").mkdir()
    (env.project / "docs" / "a.md").write_text("A-RULE")
    (env.project / "SHH.local.md").write_text("LOCAL-RULE")
    b = env.use(PoolBackend(["ok"]))
    assert env.run("-p", "x") == 0
    err = capsys.readouterr().err
    assert "instructions: SHH.md, docs/a.md, SHH.local.md" in err
    assert err.count("hint: SHH.local.md") == 1
    assert "A-RULE" in str(b.sent[0]) and "LOCAL-RULE" in str(b.sent[0])
    env.use(PoolBackend(["ok"]))
    assert env.run("-p", "x") == 0
    assert "hint:" not in capsys.readouterr().err  # once per run


def test_chat_mode_loads_no_shh_files(env, capsys):
    (env.project / "SHH.md").write_text("SHH-PROJECT-RULE")
    (env.project / "SHH.local.md").write_text("SHH-LOCAL-RULE")
    (_user_dir() / "SHH.md").write_text("SHH-USER-RULE")
    b = env.use(PoolBackend(["Hi."]))
    assert env.run("chat", "-p", "hello") == cli.EXIT_OK
    err = capsys.readouterr().err
    sent = str(b.sent[0])
    assert "SHH-PROJECT-RULE" not in sent and "SHH-LOCAL-RULE" not in sent and "SHH-USER-RULE" not in sent
    assert "instructions:" not in err and "hint:" not in err
