"""The model pins and the real engines.

test_voice_pins_filled (marker voice_pins) fails for as long as a default model has no SHA-256 pin, so the
gap stays visible: `pytest -m voice_pins`. The default run excludes it (see pyproject.toml).

test_voice_round_trip (marker voice_live) speaks a sentence with Piper and transcribes it with whisper.cpp,
entirely in memory, using the pinned models from the voice cache; it skips, saying why, when they are not
there. Neither needs an audio device.

The pin script itself is tested offline here, against a mocked Hugging Face.
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

import httpx
import pytest

from shh_code.voice import models

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "pin_voice_models.py"


@pytest.mark.voice_pins
def test_voice_pins_filled():
    defaults = [models.STT_MODELS[models.DEFAULT_STT], *models.tts_files(models.DEFAULT_TTS)]
    missing = [f.name for f in defaults if f.sha256 is None]
    assert not missing, (f"no SHA-256 pin yet for {', '.join(missing)}: run `python scripts/pin_voice_models.py "
                         "--write` on a machine that can reach huggingface.co, then commit voice/models.py")
    others = [f.name for f in models.all_files() if f.sha256 is None]
    assert not others, f"optional models still unpinned: {', '.join(others)} (same script)"


@pytest.mark.voice_live
def test_voice_round_trip():
    from shh_code.voice.base import missing_extra

    if missing_extra():
        pytest.skip(f"the voice extra is not installed ({', '.join(missing_extra())})")
    store = models.ModelStore(incognito=True)  # read only: nothing is downloaded or deleted here
    paths = []
    for f in models.files_for(models.DEFAULT_STT, models.DEFAULT_VOICE):
        if f.sha256 is None:
            pytest.skip(f"{f.name} has no SHA-256 pin yet (scripts/pin_voice_models.py --write)")
        try:
            paths.append(store.verified(f))
        except models.MissingModel:
            pytest.skip(f"{f.name} is not in {store.root} (shh-code voice --download)")
    from shh_code.voice.piper_tts import PiperTTS
    from shh_code.voice.whisper_stt import RATE, WhisperCppSTT, resample

    sentence = "The quick brown fox jumps over the lazy dog near the river bank."
    tts = PiperTTS(paths[1], paths[2])
    audio = tts.synthesize(sentence)
    assert audio.seconds > 1.0
    pcm = resample(audio.samples, audio.rate, RATE)
    text = WhisperCppSTT(paths[0]).transcribe(pcm, RATE)

    def words(s):
        return set(re.findall(r"[a-z]+", s.lower()))

    overlap = len(words(sentence) & words(text)) / len(words(sentence))
    assert overlap >= 0.7, f"heard {text!r}"


# ---------------------------------------------------------------- the pin script, offline

def load_script():
    spec = importlib.util.spec_from_file_location("pin_voice_models", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mock_client(files: dict[str, bytes], commit="a" * 40):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith("/api/models/"):
            return httpx.Response(200, json={"sha": commit})
        name = path.rsplit("/", 1)[1]
        if f"/resolve/{commit}/" not in path or name not in files:
            return httpx.Response(404)
        return httpx.Response(200, content=files[name])
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_pin_script_checks_the_published_checksum(monkeypatch):
    script = load_script()
    body = b"ggml model bytes"
    f = models.ModelFile("ggml-test.bin", models.WHISPER_REPO, "ggml-test.bin",
                         sha1=hashlib.sha1(body).hexdigest())
    client = mock_client({"ggml-test.bin": body})
    rev = script.repo_commit(client, models.WHISPER_REPO)
    assert script.check(client, f, rev, None) == hashlib.sha256(body).hexdigest()
    bad = mock_client({"ggml-test.bin": body + b"!"})
    with pytest.raises(SystemExit, match="REFUSED ggml-test.bin"):
        script.check(bad, f, rev, None)


def test_pin_script_checks_md5_and_size_for_piper(tmp_path):
    script = load_script()
    body = b"onnx bytes" * 10
    f = models.ModelFile("v.onnx", models.PIPER_REPO, "en/v.onnx", size=len(body), md5=hashlib.md5(body).hexdigest())
    client = mock_client({"v.onnx": body})
    assert script.check(client, f, "a" * 40, tmp_path / "save") == hashlib.sha256(body).hexdigest()
    assert (tmp_path / "save" / "v.onnx").read_bytes() == body
    wrong_size = models.ModelFile("v.onnx", models.PIPER_REPO, "en/v.onnx", size=len(body) + 1,
                                  md5=hashlib.md5(body).hexdigest())
    with pytest.raises(SystemExit, match="size"):
        script.check(client, wrong_size, "a" * 40, tmp_path / "save2")
    assert list((tmp_path / "save2").iterdir()) == []  # nothing kept from a refused download


def test_pin_script_writes_pins_and_revisions(tmp_path, monkeypatch):
    script = load_script()
    copy = tmp_path / "models.py"
    copy.write_text(script.MODULE.read_text())
    monkeypatch.setattr(script, "MODULE", copy)
    pins = {f.name: hashlib.sha256(f.name.encode()).hexdigest() for f in models.all_files()}
    revs = {models.WHISPER_REPO: "b" * 40, models.PIPER_REPO: "c" * 40}
    script.write_pins(pins, revs)
    text = copy.read_text()
    for name, digest in pins.items():
        assert f'    "{name}": "{digest}",' in text
    assert f'    WHISPER_REPO: "{"b" * 40}",' in text and f'    PIPER_REPO: "{"c" * 40}",' in text
    compile(text, str(copy), "exec")
    script.write_pins({"ggml-base.bin": "d" * 64}, {})  # pins can be replaced again
    assert f'    "ggml-base.bin": "{"d" * 64}",' in copy.read_text()


def test_pin_script_writes_a_revision_only_for_fully_checked_repos():
    script = load_script()
    revs = {models.WHISPER_REPO: "b" * 40, models.PIPER_REPO: "c" * 40}
    whisper = {f.name for f in models.all_files() if f.repo == models.WHISPER_REPO}
    assert script.complete_revisions(whisper, revs) == {models.WHISPER_REPO: "b" * 40}
    assert script.complete_revisions({"ggml-base.en.bin", "en_US-lessac-medium.onnx"}, revs) == {}
    assert script.complete_revisions({f.name for f in models.all_files()}, revs) == revs


def test_pin_script_refuses_non_https():
    script = load_script()
    with pytest.raises(SystemExit, match="non-https"):
        script.https_only(httpx.Request("GET", "http://cdn-lfs.hf.co/x"))
    script.https_only(httpx.Request("GET", "https://cdn-lfs.hf.co/x"))


def github_client(files: dict[str, bytes], listed: dict[str, dict] | None = None):
    """A mocked github.com: the release API lists each asset (size, optional digest), downloads serve it."""
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.url.host == "api.github.com":
            assets = [{"name": n, "size": len(b), **(listed or {}).get(n, {})} for n, b in files.items()]
            return httpx.Response(200, json={"assets": assets})
        name = path.rsplit("/", 1)[1]
        if f"/releases/download/{models.KOKORO_RELEASE}/" not in path or name not in files:
            return httpx.Response(404)
        return httpx.Response(200, content=files[name])
    return httpx.Client(transport=httpx.MockTransport(handler))


def kokoro_file(body: bytes) -> models.ModelFile:
    return models.ModelFile("k.onnx", models.KOKORO_REPO, "k.onnx", size=len(body), release=models.KOKORO_RELEASE)


def test_pin_script_checks_kokoro_against_the_github_release():
    script = load_script()
    body = b"kokoro onnx" * 20
    f = kokoro_file(body)
    client = github_client({"k.onnx": body})
    assets = script.release_assets(client, models.KOKORO_REPO, models.KOKORO_RELEASE)
    assert script.check(client, f, None, None, assets["k.onnx"]) == hashlib.sha256(body).hexdigest()
    with pytest.raises(SystemExit, match="lists no asset"):
        script.check(client, f, None, None, None)
    longer = github_client({"k.onnx": body + b"!"})
    with pytest.raises(SystemExit, match="REFUSED k.onnx.*size"):
        script.check(longer, f, None, None, script.release_assets(longer, models.KOKORO_REPO, "x")["k.onnx"])
    wrong = github_client({"k.onnx": body}, {"k.onnx": {"digest": "sha256:" + "0" * 64}})
    with pytest.raises(SystemExit, match="listed by the GitHub release"):
        script.check(wrong, f, None, None, script.release_assets(wrong, models.KOKORO_REPO, "x")["k.onnx"])


def test_pin_script_never_writes_a_revision_for_kokoro():
    script = load_script()
    every = {f.name for f in models.all_files()}
    assert models.KOKORO_REPO not in script.complete_revisions(every, {models.KOKORO_REPO: "d" * 40})
