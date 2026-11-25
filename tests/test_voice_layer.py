"""The speech layer: interfaces, the pinned model cache, graceful errors, settings, and what cannot be selected.
Offline: no audio device, no model download (fetches are faked), no speech package needed."""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from shh_code import settings
from shh_code.voice import base, models
from shh_code.voice.base import Audio, AudioIO, MissingExtra, ModelError, NoDevice, SpeechToText, TextToSpeech
from shh_code.voice.models import MissingModel, ModelStore
from voice_fakes import FakeAudio, FakeSTT, FakeTTS

ROOT = Path(__file__).resolve().parent.parent
BODY = b"pretend this is a ggml model" * 100


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def pinned(monkeypatch):
    """Pin ggml-base.en.bin to BODY's hash; returns its ModelFile."""
    monkeypatch.setitem(models.PINS, "ggml-base.en.bin", sha(BODY))
    return models.STT_MODELS["base.en"]


def fetch_of(data: bytes, calls: list):
    def fetch(url):
        calls.append(url)
        yield len(data)
        for i in range(0, len(data), 1000):
            yield data[i:i + 1000]
    return fetch


def no_fetch(url):
    raise AssertionError(f"nothing may be downloaded here ({url})")
    yield  # pragma: no cover


# ---------------------------------------------------------------- interfaces

def test_fakes_satisfy_the_interfaces():
    assert isinstance(FakeSTT(), SpeechToText) and isinstance(FakeTTS(), TextToSpeech)
    assert isinstance(FakeAudio(), AudioIO)
    audio = FakeTTS().synthesize("hello")
    assert isinstance(audio, Audio) and audio.seconds == 1.0
    stop = threading.Event()
    stop.set()
    levels = []
    rec = FakeAudio(rate=100).record(stop, levels.append)
    assert rec.rate == 100 and len(rec.samples) == 100 and levels == [0.2]
    assert FakeSTT("hi").transcribe(rec.samples, rec.rate) == "hi"


def test_interfaces_are_abstract():
    for cls in (SpeechToText, TextToSpeech, AudioIO):
        with pytest.raises(TypeError):
            cls()


def test_all_zero():
    assert base.all_zero([0.0] * 10)
    assert not base.all_zero([0.0, 0.001])
    assert not base.all_zero([])


def test_core_imports_no_speech_packages():
    code = ("import sys, shh_code.cli, shh_code.voice_cli, shh_code.voice.models, "
            "shh_code.voice.session, shh_code.voice.speaker, shh_code.agent;"
            "bad = [m for m in ('numpy', 'pywhispercpp', 'piper', 'sounddevice', 'onnxruntime') if m in sys.modules];"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------- graceful errors

def test_missing_extra_names_the_install_command(monkeypatch):
    real = base.importlib.util.find_spec
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: None if name == "pywhispercpp" else real(name))
    with pytest.raises(MissingExtra) as e:
        base.require_extra()
    assert "pywhispercpp" in str(e.value) and "pip install" in str(e.value) and "[voice]" in str(e.value)


def fake_sounddevice(*, input_error=None, output_error=None):
    sd = types.ModuleType("sounddevice")

    def check_input_settings(**kw):
        if input_error:
            raise input_error

    def check_output_settings(**kw):
        if output_error:
            raise output_error

    sd.check_input_settings = check_input_settings
    sd.check_output_settings = check_output_settings
    return sd


@pytest.mark.parametrize("which, needle", [("input", "no usable microphone"), ("output", "no usable audio output")])
def test_no_device_is_a_clear_error(monkeypatch, which, needle):
    from shh_code.voice import audio_io

    err = RuntimeError("Error querying device -1")
    sd = fake_sounddevice(**{f"{which}_error": err})
    monkeypatch.setattr(audio_io, "_sounddevice", lambda: sd)
    with pytest.raises(NoDevice) as e:
        audio_io.SoundDeviceIO()
    assert needle in str(e.value)


def test_portaudio_missing_is_a_no_device_error(monkeypatch):
    from shh_code.voice import audio_io

    monkeypatch.setattr(audio_io, "require_extra", lambda *a: None)
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # import raises ImportError; make it OSError instead
    import builtins

    real_import = builtins.__import__

    def imp(name, *a, **k):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", imp)
    with pytest.raises(NoDevice, match="PortAudio"):
        audio_io._sounddevice()


# ---------------------------------------------------------------- TinfoilSpeech

def test_tinfoil_speech_cannot_be_constructed_or_selected():
    from shh_code.voice.tinfoil import TinfoilSpeech

    with pytest.raises(base.VoiceError, match="router-only"):
        TinfoilSpeech()
    assert TinfoilSpeech.available is False
    assert not any("tinfoil" in k.lower() for k in [*models.STT_MODELS, *models.TTS_VOICES])
    for key in ("stt_model", "tts_voice"):
        for value in ("tinfoil", "TinfoilSpeech", "whisper-large-v3-turbo"):
            with pytest.raises(settings.SettingsError):
                settings.check_voice({key: value}, "test")
    # nothing outside its own module refers to it, so no flag, setting or command can reach it
    src = ROOT / "src" / "shh_code"
    users = [p.name for p in src.rglob("*.py") if "TinfoilSpeech" in p.read_text() and p.name != "tinfoil.py"]
    assert users == []


# ---------------------------------------------------------------- model cache: pins and checksums

def test_unpinned_model_is_neither_downloaded_nor_loaded(tmp_path, monkeypatch):
    f = models.STT_MODELS["base.en"]
    monkeypatch.setitem(models.PINS, f.name, None)  # unpinned whatever this checkout pins
    assert f.sha256 is None
    store = ModelStore(tmp_path / "voice", fetch=no_fetch)
    for attempt in (store.download, store.verified, store.ensure):
        with pytest.raises(ModelError) as e:
            attempt(f)
        assert "not pinned" in str(e.value) and "pin_voice_models.py" in str(e.value)
    (tmp_path / "voice").mkdir()
    (tmp_path / "voice" / f.name).write_bytes(BODY)  # a file that is there is still not trusted
    with pytest.raises(ModelError, match="not pinned"):
        store.verified(f)


def test_download_is_checked_private_and_atomic(tmp_path, pinned):
    calls = []
    root = tmp_path / "voice"
    store = ModelStore(root, fetch=fetch_of(BODY, calls))
    progress = []
    path = store.ensure(pinned, lambda name, done, total: progress.append((done, total)))
    assert path == root / pinned.name and path.read_bytes() == BODY
    assert calls == [pinned.url] and pinned.url.startswith("https://huggingface.co/ggerganov/whisper.cpp/resolve/")
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o700 and stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert sorted(os.listdir(root)) == [pinned.name]  # no temp file left
    assert progress[-1] == (len(BODY), len(BODY))
    assert store.ensure(pinned) == path and len(calls) == 1  # verified again, not fetched again


def test_download_with_the_wrong_hash_is_refused_and_removed(tmp_path, pinned):
    calls = []
    root = tmp_path / "voice"
    store = ModelStore(root, fetch=fetch_of(BODY + b"tampered", calls))
    with pytest.raises(ModelError) as e:
        store.ensure(pinned)
    assert "does not match its pinned SHA-256" in str(e.value) and "refused" in str(e.value)
    assert os.listdir(root) == []


def test_cached_file_is_rehashed_before_every_load(tmp_path, pinned):
    root = tmp_path / "voice"
    store = ModelStore(root, fetch=fetch_of(BODY, []))
    path = store.ensure(pinned)
    path.write_bytes(b"swapped after the download")
    with pytest.raises(ModelError) as e:
        store.verified(pinned)
    assert "does not match its pinned SHA-256" in str(e.value) and "deleted" in str(e.value)
    assert not path.exists()


def test_symlinked_model_is_refused(tmp_path, pinned):
    root = tmp_path / "voice"
    root.mkdir(mode=0o700)
    real = tmp_path / "elsewhere.bin"
    real.write_bytes(BODY)
    (root / pinned.name).symlink_to(real)
    with pytest.raises(ModelError, match="must be a regular file"):
        ModelStore(root, fetch=no_fetch).verified(pinned)


@pytest.mark.parametrize("incognito", [False, True])
def test_cache_dir_open_to_others_is_refused_when_loading(tmp_path, pinned, incognito):
    root = tmp_path / "voice"
    root.mkdir(mode=0o700)
    (root / pinned.name).write_bytes(BODY)
    store = ModelStore(root, incognito=incognito, fetch=no_fetch)
    assert store.verified(pinned) == root / pinned.name
    os.chmod(root, 0o755)
    with pytest.raises(ModelError, match="open to other users.*chmod 700"):
        store.verified(pinned)
    assert stat.S_IMODE(os.stat(root).st_mode) == 0o755  # refused, not quietly changed on the read path
    assert (root / pinned.name).read_bytes() == BODY


def test_cache_dir_that_is_a_symlink_is_refused(tmp_path, pinned):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (real / pinned.name).write_bytes(BODY)
    (tmp_path / "voice").symlink_to(real)
    with pytest.raises(ModelError, match="not a directory"):
        ModelStore(tmp_path / "voice", fetch=no_fetch).verified(pinned)


def test_file_changed_after_the_check_is_refused_after_loading(tmp_path, pinned):
    root = tmp_path / "voice"
    store = ModelStore(root, fetch=fetch_of(BODY, []))
    path = store.ensure(pinned)
    store.unchanged([path])  # nothing happened in between
    replacement = root / "other"
    replacement.write_bytes(BODY)
    os.replace(replacement, path)  # same bytes, but another file than the one hashed
    with pytest.raises(ModelError, match="changed between its checksum check and loading"):
        store.unchanged([path])
    store.verified(pinned)
    with open(path, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ModelError, match="changed between"):
        store.unchanged([path])


def test_incognito_never_downloads_creates_or_deletes(tmp_path, pinned):
    root = tmp_path / "cache" / "shh-code" / "voice"
    store = ModelStore(root, incognito=True, fetch=no_fetch)
    with pytest.raises(MissingModel) as e:
        store.ensure(pinned)
    assert "incognito never downloads" in str(e.value) and "--download" in str(e.value)
    with pytest.raises(ModelError):
        store.download(pinned)
    assert not (tmp_path / "cache").exists()
    # a bad file is refused but left alone (deleting is a write)
    root.mkdir(parents=True, mode=0o700)
    (root / pinned.name).write_bytes(b"bad")
    with pytest.raises(ModelError, match="left in place"):
        store.verified(pinned)
    assert (root / pinned.name).exists()
    # a good, already downloaded file is used
    (root / pinned.name).write_bytes(BODY)
    assert store.ensure(pinned) == root / pinned.name


def test_cache_dir_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert models.cache_dir() == tmp_path / "shh-code" / "voice"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert models.cache_dir() == Path.home() / ".cache" / "shh-code" / "voice"


def test_model_table_shape():
    assert models.DEFAULT_STT == "base.en" and models.DEFAULT_VOICE == "en_US-lessac-medium"
    assert set(models.STT_MODELS) == {"base.en", "base", "small"}
    assert set(models.TTS_VOICES) == {"en_US-lessac-medium", "en_US-amy-medium", "en_GB-alan-medium"}
    assert {f.name for f in models.all_files()} == set(models.PINS)
    for f in models.all_files():
        # every file has an independent check for the pin script: a checksum, or the GitHub release's size
        assert f.sha1 or (f.md5 and f.size) or (f.release and f.size)
    onnx, config = models.TTS_VOICES["en_US-lessac-medium"]
    assert onnx.url.endswith("/en/en_US/lessac/medium/en_US-lessac-medium.onnx")
    assert config.url.endswith("/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json")


# ---------------------------------------------------------------- settings

def test_voice_settings_validate_and_survive_saves(tmp_path):
    path = settings.user_path()
    path.parent.mkdir(parents=True)
    path.write_text('{"voice": {"stt_model": "small", "tts_voice": "en_GB-alan-medium", "device_in": "USB",'
                    ' "device_out": 3, "confirm": true, "unknown": 1}}')
    assert settings.voice_settings() == {"stt_model": "small", "tts_voices": {"piper": "en_GB-alan-medium"},
                                         "device_in": "USB", "device_out": 3, "confirm": True}
    settings.save_user({"effort": "high"})  # /effort must not drop the voice settings
    assert settings.voice_settings()["stt_model"] == "small"


@pytest.mark.parametrize("voice, needle", [
    ('"base.en"', "voice must be an object"),
    ('{"stt_model": "large"}', "voice.stt_model must be one of"),
    ('{"tts_voice": "en_US-ryan-high"}', "voice.tts_voice 'en_US-ryan-high' is not a Kokoro voice"),
    ('{"tts": "piper", "tts_voice": "af_heart"}', "voice.tts_voice 'af_heart' is not a Piper voice"),
    ('{"tts": "festival"}', "voice.tts must be one of kokoro, piper, say"),
    ('{"tts": "say", "tts_voice": "Ava; rm -rf ~"}', "is not a say voice name"),
    ('{"tts_voice": {"kokoro": "af_heart", "espeak": "x"}}', "voice.tts_voice must be a voice name or an object"),
    ('{"tts_voice": {"say": 3}}', "voice.tts_voice must be a voice name or an object"),
    ('{"speed": 3}', "voice.speed must be a number from 0.5 to 2.0"),
    ('{"speed": true}', "voice.speed must be a number"),
    ('{"kokoro_model": "fp16"}', "voice.kokoro_model must be one of int8, full"),
    ('{"device_in": true}', "voice.device_in"),
    ('{"device_out": -1}', "voice.device_out"),
    ('{"confirm": "yes"}', "voice.confirm must be true or false"),
])
def test_bad_voice_settings_name_the_key(voice, needle):
    path = settings.user_path()
    path.parent.mkdir(parents=True)
    path.write_text(f'{{"voice": {voice}}}')
    with pytest.raises(settings.SettingsError, match=needle.replace(".", r"\.")):
        settings.voice_settings()


def _redirecting(target):
    import httpx

    def handler(request):
        if request.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": target})
        return httpx.Response(200, content=b"model bytes", headers={"content-length": "11"})
    return httpx.MockTransport(handler)


def test_downloads_follow_only_https_redirects():
    url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
    body = list(models.httpx_fetch(url, transport=_redirecting("https://cdn-lfs.hf.co/x/ggml-base.en.bin")))
    assert body[0] == 11 and b"".join(body[1:]) == b"model bytes"
    with pytest.raises(ModelError, match="non-https"):
        list(models.httpx_fetch(url, transport=_redirecting("http://cdn-lfs.hf.co/x/ggml-base.en.bin")))
    with pytest.raises(ModelError, match="only https|anything but https"):
        list(models.httpx_fetch(url.replace("https", "http", 1)))


def test_whisper_refuses_a_file_it_cannot_load(tmp_path):
    from shh_code.voice.base import missing_extra

    if missing_extra():
        pytest.skip("the voice extra is not installed")
    from shh_code.voice.whisper_stt import WhisperCppSTT

    bad = tmp_path / "ggml-bad.bin"
    bad.write_bytes(b"not a ggml model at all")
    with pytest.raises(ModelError, match="could not load"):
        WhisperCppSTT(bad)
