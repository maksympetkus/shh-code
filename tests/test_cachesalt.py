import os
import stat

import pytest

from shh_code import cachesalt, cli
from test_prompt_stability import Quiet

SECRET = bytes(range(32))
VECTOR = "f84360e801a9dbee6cbf3b436f28360d140c6f16cda5647d68c5ab6ef4bfe651"  # SHA-256(b"shh-code/cache-salt/v1" || bytes(range(32)))


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return tmp_path / "home" / ".shh" / "keys"


def mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def test_salt_derivation_known_vector():
    assert cachesalt.derive_salt(SECRET) == VECTOR
    with pytest.raises(cachesalt.CacheSaltError):
        cachesalt.derive_salt(SECRET[:31])


def test_secret_created_private_and_reused(config):
    salt = cachesalt.cache_salt()
    path = config / "cache_secret"
    assert cachesalt.secret_path() == path
    assert mode(path) == 0o600 and mode(config) == 0o700
    assert len(path.read_text().strip()) == 64
    assert cachesalt.cache_salt() == salt == cachesalt.derive_salt(bytes.fromhex(path.read_text()))
    assert [p.name for p in config.iterdir()] == ["cache_secret"]  # no temp files left behind


def test_shh_home_holds_the_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHH_HOME", str(tmp_path / "elsewhere"))
    cachesalt.cache_salt()
    assert mode(tmp_path / "elsewhere" / "keys" / "cache_secret") == 0o600
    assert mode(tmp_path / "elsewhere" / "keys") == mode(tmp_path / "elsewhere") == 0o700
    assert not (tmp_path / ".shh").exists()


def test_rotate_changes_salt(config):
    before = cachesalt.cache_salt()
    cachesalt.rotate()
    after = cachesalt.cache_salt()
    assert after != before and mode(config / "cache_secret") == 0o600
    assert [p.name for p in config.iterdir()] == ["cache_secret"]


@pytest.mark.parametrize("content", [b"", b"abc\n", b"zz" * 32 + b"\n", b"00" * 33 + b"\n", b"x" * 500])
def test_corrupt_secret_is_an_error_not_regenerated(config, content):
    config.mkdir(parents=True)
    path = config / "cache_secret"
    fd = os.open(path, os.O_CREAT | os.O_WRONLY, 0o600)
    os.write(fd, content)
    os.close(fd)
    with pytest.raises(cachesalt.CacheSaltError, match="corrupt"):
        cachesalt.cache_salt()
    assert path.read_bytes() == content  # left alone
    cachesalt.rotate()  # the documented way out
    assert len(cachesalt.cache_salt()) == 64


def test_world_readable_secret_is_refused(config):
    cachesalt.cache_salt()
    path = config / "cache_secret"
    os.chmod(path, 0o644)
    with pytest.raises(cachesalt.CacheSaltError, match="readable by other users") as e:
        cachesalt.cache_salt()
    assert path.read_text().strip() not in str(e.value)


def test_symlinked_secret_is_refused(config, tmp_path):
    config.mkdir(parents=True)
    target = tmp_path / "elsewhere"
    target.write_text(SECRET.hex())
    os.chmod(target, 0o600)
    (config / "cache_secret").symlink_to(target)
    with pytest.raises(cachesalt.CacheSaltError):
        cachesalt.cache_salt()


# ---------------------------------------------------------------- CLI


def test_cache_salt_rotate_flag_parses():
    assert cli.build_parser().parse_args(["--cache-salt-rotate"]).cache_salt_rotate is True
    assert cli.build_parser().parse_args([]).cache_salt_rotate is False


def test_cache_salt_rotate_runs_then_continues(config, monkeypatch, capsys):
    monkeypatch.setitem(cli.BACKENDS, cli.DEFAULT_BACKEND, lambda args: Quiet(True))
    old = cachesalt.cache_salt()
    assert cli.main(["--cache-salt-rotate", "--list-models"]) == 0
    captured = capsys.readouterr()
    new = cachesalt.cache_salt()
    assert new != old and "cache salt rotated" in captured.out + captured.err and "m-one" in captured.out
    for secret_ish in (old, new, (config / "cache_secret").read_text().strip()):
        assert secret_ish not in captured.out + captured.err
