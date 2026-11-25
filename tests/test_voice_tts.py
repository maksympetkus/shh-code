"""The text-to-speech backends: Kokoro (the default), Piper and macOS say.

Offline and without audio devices: the engines' constructors are fakes, say runs as a fake process, and the
model files are tiny stand-ins pinned for the test (voice_fakes.pin_fake_models), except where the real pins
are the point. test_kokoro_real_synthesis (marker voice_live) runs the real Kokoro model when it is in the
voice cache.
"""
from __future__ import annotations

import io
import os
import subprocess
import threading
import time

import pytest

from shh_code import settings, voice_cli
from shh_code.ui import UI
from shh_code.voice import audio_io, base, kokoro_tts, models, piper_tts, say_tts, whisper_stt
from shh_code.voice.base import MissingExtra, ModelError, VoiceError
from shh_code.voice.models import PinMismatch
from shh_code.voice.speaker import Speaker
from voice_fakes import FakeAudio, pin_fake_models

# ---------------------------------------------------------------- fakes

class FakeEngine:
    """Stands in for WhisperCppSTT, KokoroTTS and PiperTTS: remembers what it was built with."""
    description = "whisper.cpp"
    made: list = []

    def __init__(self, *args, **kw):
        self.args = args
        FakeEngine.made.append((type(self).__name__, args))


class FakeKokoro(FakeEngine):
    name = "Kokoro"


class FakePiper(FakeEngine):
    name = "Piper"


class FakeSay:
    name = "macOS say"
    made: list = []

    def __init__(self, voice=None, speed=1.0, *, platform=None):
        if platform != "darwin":
            raise VoiceError('voice.tts "say" uses the macOS say command, which this system does not have')
        FakeSay.made.append((voice, speed))


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """make_engines with fake engines and devices, a private cache under tmp_path and a fetch that serves the
    pinned stand-in bytes (and records each URL)."""
    pin_fake_models(monkeypatch)
    FakeEngine.made, FakeSay.made = [], []
    monkeypatch.setattr(audio_io, "SoundDeviceIO", lambda *a, **k: FakeAudio())
    monkeypatch.setattr(whisper_stt, "WhisperCppSTT", FakeEngine)
    monkeypatch.setattr(kokoro_tts, "KokoroTTS", FakeKokoro)
    monkeypatch.setattr(piper_tts, "PiperTTS", FakePiper)
    monkeypatch.setattr(say_tts, "SayTTS", FakeSay)
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: object())  # every package "installed"

    class Rig:
        root = tmp_path / "voice"
        urls: list[str] = []
        out = io.StringIO()
        ui = UI(out=out, err=io.StringIO(), color=False)

        def fetch(self, url):
            self.urls.append(url)
            body = url.rsplit("/", 1)[1].encode()
            yield len(body)
            yield body

        def run(self, cfg, *, platform="linux", incognito=False):
            monkeypatch.setattr(voice_cli, "platform", lambda: platform)
            store = models.ModelStore(self.root, incognito=incognito, fetch=self.fetch)
            return voice_cli.make_engines(cfg, store, self.ui)

    return Rig()


def no_package(monkeypatch, missing: str):
    monkeypatch.setattr(base.importlib.util, "find_spec", lambda name: None if name == missing else object())


# ---------------------------------------------------------------- choosing the backend

def test_kokoro_is_the_default(rig):
    stt, tts, audio, description = rig.run(voice_cli.VoiceConfig())
    assert isinstance(tts, FakeKokoro)
    model, voices, voice, speed = tts.args
    assert (model.name, voices.name, voice, speed) == ("kokoro-v1.0.int8.onnx", "voices-v1.0.bin", "af_heart", 1.0)
    assert description == "whisper.cpp (base.en), Kokoro voice af_heart"
    assert all(u.startswith("https://") for u in rig.urls)
    assert sorted(os.listdir(rig.root)) == ["ggml-base.en.bin", "kokoro-v1.0.int8.onnx", "voices-v1.0.bin"]


def test_kokoro_settings_pick_the_model_voice_and_speed(rig):
    cfg = voice_cli.VoiceConfig(tts_voices={"kokoro": "bf_emma"}, speed=1.25, kokoro_model="full")
    _, tts, _, description = rig.run(cfg)
    assert tts.args[0].name == "kokoro-v1.0.onnx" and tts.args[2:] == ("bf_emma", 1.25)
    assert description.endswith("Kokoro voice bf_emma, full model")


def test_piper_still_works(rig):
    _, tts, _, description = rig.run(voice_cli.VoiceConfig(tts="piper", tts_voices={"piper": "en_GB-alan-medium"}))
    assert isinstance(tts, FakePiper) and tts.args[0].name == "en_GB-alan-medium.onnx"
    assert description.endswith("Piper voice en_GB-alan-medium")


def test_say_needs_no_download_and_no_pin(rig, monkeypatch):
    for f in models.all_files():
        if f.name != "ggml-base.en.bin":
            monkeypatch.setitem(models.PINS, f.name, None)
    cfg = voice_cli.VoiceConfig(tts="say", tts_voices={"say": "Ava (Premium)"}, speed=1.2)
    _, tts, _, description = rig.run(cfg, platform="darwin")
    assert isinstance(tts, FakeSay) and FakeSay.made == [("Ava (Premium)", 1.2)]
    assert description.endswith("macOS say voice 'Ava (Premium)'")
    assert [u.rsplit("/", 1)[1] for u in rig.urls] == ["ggml-base.en.bin"]


def test_say_on_linux_is_a_clear_error(rig):
    with pytest.raises(VoiceError, match="macOS say command"):
        rig.run(voice_cli.VoiceConfig(tts="say"), platform="linux")


@pytest.mark.parametrize("reason", ["extra", "unpinned", "incognito"])
def test_kokoro_unavailable_falls_back_to_say_on_macos(rig, monkeypatch, reason):
    if reason == "extra":
        no_package(monkeypatch, "kokoro_onnx")
    elif reason == "unpinned":
        monkeypatch.setitem(models.PINS, "kokoro-v1.0.int8.onnx", None)
    else:  # incognito: the whisper model is there, Kokoro is not, and nothing may be downloaded
        rig.run(voice_cli.VoiceConfig(tts="say"), platform="darwin")
        rig.urls.clear()
    cfg = voice_cli.VoiceConfig(tts_voices={"kokoro": "af_heart", "say": "Samantha"})
    _, tts, _, description = rig.run(cfg, platform="darwin", incognito=reason == "incognito")
    assert isinstance(tts, FakeSay) and FakeSay.made[-1] == ("Samantha", 1.0)  # say keeps its own voice setting
    note = [line for line in rig.out.getvalue().splitlines() if "Kokoro is not available" in line]
    assert len(note) == 1 and "macOS say" in note[0]
    assert not any("kokoro" in u or "voices-v1.0" in u for u in rig.urls)  # nothing fetched for Kokoro
    assert "macOS say" in description


@pytest.mark.parametrize("reason, error, needle", [
    ("extra", MissingExtra, "kokoro-onnx"),
    ("unpinned", ModelError, "not pinned"),
])
def test_kokoro_unavailable_on_linux_is_an_error(rig, monkeypatch, reason, error, needle):
    if reason == "extra":
        no_package(monkeypatch, "kokoro_onnx")
    else:
        monkeypatch.setitem(models.PINS, "voices-v1.0.bin", None)
    with pytest.raises(error, match=needle):
        rig.run(voice_cli.VoiceConfig(), platform="linux")
    assert FakeSay.made == []


def test_a_tampered_kokoro_model_is_refused_not_replaced_by_say(rig):
    rig.run(voice_cli.VoiceConfig(), platform="darwin")  # downloads and verifies the stand-ins
    model = rig.root / "kokoro-v1.0.int8.onnx"
    model.write_bytes(b"X" * len(model.read_bytes()))  # same size, other bytes
    with pytest.raises(PinMismatch, match="does not match its pinned SHA-256"):
        rig.run(voice_cli.VoiceConfig(), platform="darwin", incognito=True)
    assert FakeSay.made == [] and model.exists()  # incognito deletes nothing, but it is refused all the same
    with pytest.raises(PinMismatch):
        rig.run(voice_cli.VoiceConfig(), platform="darwin")
    assert not model.exists()  # outside incognito it is deleted; the next start downloads it again


def test_kokoro_files_changed_while_loading_drop_the_engines(rig, monkeypatch):
    class Tampers(FakeKokoro):
        def __init__(self, model_path, voices_path, *a, **k):
            with open(voices_path, "ab") as fh:
                fh.write(b"!")

    monkeypatch.setattr(kokoro_tts, "KokoroTTS", Tampers)
    with pytest.raises(ModelError, match="changed between its checksum check and loading"):
        rig.run(voice_cli.VoiceConfig())


def test_start_voice_says_where_say_speech_comes_from(monkeypatch):
    class Agent:
        speech = None

        class permissions:
            before_ask = None

    class Say:
        name = "macOS say"

    monkeypatch.setattr(voice_cli, "ENGINES", lambda cfg, store, ui: (object(), Say(), FakeAudio(), "say"))
    monkeypatch.setattr(voice_cli, "load_config", lambda flag: voice_cli.VoiceConfig(tts="say"))
    out = io.StringIO()
    voice = voice_cli.start_voice(UI(out=out, err=io.StringIO(), color=False), Agent(), incognito=True)
    voice.close()
    text = out.getvalue()
    assert "no audio is sent anywhere" in text and "Apple's on-device voices" in text


# ---------------------------------------------------------------- the Kokoro pins

def test_kokoro_files_are_pinned_with_their_size():
    files = [*models.KOKORO_MODELS.values(), models.KOKORO_VOICES_FILE]
    for f in files:
        assert f.sha256 is not None and len(f.sha256) == 64 and f.size and f.release == models.KOKORO_RELEASE
        assert f.url == f"https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/{f.name}"
    assert models.tts_files("kokoro") == [models.KOKORO_MODELS["int8"], models.KOKORO_VOICES_FILE]
    assert models.tts_files("say") == []
    assert models.DEFAULT_TTS == "kokoro" and models.DEFAULT_KOKORO_VOICE in models.KOKORO_VOICES
    assert all(v[0] in models.KOKORO_LANGS for v in models.KOKORO_VOICES)


def _cache(tmp_path):
    root = tmp_path / "voice"
    root.mkdir(mode=0o700)
    return root


def test_a_kokoro_file_of_the_right_size_but_other_bytes_is_rejected(tmp_path):
    root = _cache(tmp_path)
    f = models.KOKORO_VOICES_FILE
    with open(root / f.name, "wb") as fh:  # sparse: the pinned size without the disk space
        fh.truncate(f.size)
    with pytest.raises(PinMismatch, match="does not match its pinned SHA-256"):
        models.ModelStore(root).verified(f)
    assert not (root / f.name).exists()


def test_a_kokoro_file_of_another_size_is_rejected_before_hashing(tmp_path, monkeypatch):
    root = _cache(tmp_path)
    f = models.KOKORO_MODELS["int8"]
    (root / f.name).write_bytes(b"tiny")
    monkeypatch.setattr(models, "sha256_fd", lambda fd: pytest.fail("hashed a file of the wrong size"))
    with pytest.raises(PinMismatch, match="size is 4 bytes"):
        models.ModelStore(root).verified(f)


def test_a_kokoro_download_is_cut_off_past_its_size(tmp_path):
    f = models.KOKORO_VOICES_FILE
    sent = []

    def fetch(url):
        yield None
        while True:  # a server that never stops
            sent.append(1)
            yield b"\0" * (1 << 20)

    store = models.ModelStore(tmp_path / "voice", fetch=fetch)
    with pytest.raises(PinMismatch, match="larger than the pinned file"):
        store.download(f)
    assert len(sent) == f.size // (1 << 20) + 1 and os.listdir(tmp_path / "voice") == []


# ---------------------------------------------------------------- macOS say

class FakeStdin:
    def __init__(self):
        self.data = b""
        self.closed = False

    def write(self, b):
        self.data += b

    def close(self):
        self.closed = True


class FakeProc:
    """A say process: finishes by itself after `runs` seconds of not being stopped (None: only when killed)."""
    made: list = []
    refuse_signals = False

    def __init__(self, argv, runs=0.0, code=0, complaint=b"", **kw):
        self.argv, self.kw = argv, kw
        self.stdin = FakeStdin()
        self.stderr = io.BytesIO(complaint)
        self.killed = threading.Event()
        self.started = time.monotonic()
        self.runs, self.code = runs, code
        self.signals: list = []
        self.stopped, self.stopped_at = False, 0.0
        self.refuse_signals = FakeProc.refuse_signals
        FakeProc.made.append(self)

    def poll(self):
        if self.killed.is_set():
            return -9
        if self.stopped:
            return None
        if self.runs is not None and time.monotonic() - self.started >= self.runs:
            return self.code
        return None

    def wait(self, timeout=None):
        end = time.monotonic() + (timeout or 0)
        while (code := self.poll()) is None:
            if time.monotonic() >= end:
                raise subprocess.TimeoutExpired(self.argv, timeout)
            time.sleep(0.005)
        return code

    def kill(self):
        assert not self.stopped, "a stopped say must get SIGCONT before it is killed"
        self.killed.set()

    def send_signal(self, sig):
        import signal as _signal

        if self.refuse_signals:
            raise PermissionError("no signals here")
        self.signals.append(sig)
        if sig == _signal.SIGSTOP and not self.stopped:
            self.stopped, self.stopped_at = True, time.monotonic()
        elif sig == _signal.SIGCONT and self.stopped:
            self.stopped = False
            self.started += time.monotonic() - self.stopped_at  # paused time does not count as speaking


def popen(**behaviour):
    FakeProc.made = []
    FakeProc.refuse_signals = False
    return lambda argv, **kw: FakeProc(argv, **behaviour, **kw)


def no_listing(*a, **k):
    raise AssertionError("say -v '?' asked although no voice was set")


def make_say(voice=None, speed=1.0, listing="", **behaviour):
    def run(argv, **kw):
        assert argv == [say_tts.SAY, "-v", "?"] and "shell" not in kw
        return subprocess.CompletedProcess(argv, 0, stdout=listing, stderr="")
    return say_tts.SayTTS(voice, speed, platform="darwin", popen=popen(**behaviour), run=run if voice else no_listing)


LISTING = """Albert              en_US    # Hello! My name is Albert.
Ava (Premium)       en_US    # Hello! My name is Ava.
Eddy (English (US)) en_US    # Hello! My name is Eddy.
Samantha            en_US    # Hello! My name is Samantha.
"""


def test_say_command_line():
    assert say_tts.command(None, 1.0) == ["/usr/bin/say"]
    assert say_tts.command("Ava (Premium)", 1.2) == ["/usr/bin/say", "-v", "Ava (Premium)", "-r", "210"]
    assert say_tts.command(None, 0.5) == ["/usr/bin/say", "-r", "88"]
    assert say_tts.installed_voices(lambda argv, **kw: subprocess.CompletedProcess(argv, 0, LISTING, "")) == [
        "Albert", "Ava (Premium)", "Eddy (English (US))", "Samantha"]


def test_say_gets_the_text_on_stdin_never_in_argv_or_a_shell():
    tts = make_say("Eddy (English (US))", listing=LISTING)
    text = "Run `ls; rm -rf ~` now.\x1b[31m red\x07 [[volm 0]] [[[rate 500]] end\n"
    assert tts.speak(text, FakeAudio(), threading.Event()) is True
    (proc,) = FakeProc.made
    assert proc.argv == ["/usr/bin/say", "-v", "Eddy (English (US))"] and os.path.isabs(proc.argv[0])
    assert "shell" not in proc.kw and proc.kw["stdin"] == subprocess.PIPE and proc.kw["close_fds"] is True
    assert not any("rm" in a for a in proc.argv)
    said = proc.stdin.data.decode()
    assert proc.stdin.closed and "rm -rf" in said
    assert "\x1b" not in said and "\x07" not in said and "[[" not in said and said.endswith("end\n")


def test_say_is_killed_when_interrupted():
    tts = make_say(runs=None)  # would speak forever
    interrupt = threading.Event()
    threading.Timer(0.1, interrupt.set).start()
    started = time.monotonic()
    assert tts.speak("A very long sentence.", FakeAudio(), interrupt) is False
    assert FakeProc.made[0].killed.is_set() and time.monotonic() - started < 2


def test_speaker_stop_kills_say():
    tts = make_say(runs=None)
    speaker = Speaker(tts, FakeAudio())
    try:
        speaker.say("Hello there, this goes on and on.")
        deadline = time.monotonic() + 3
        while not FakeProc.made and time.monotonic() < deadline:
            time.sleep(0.01)
        assert FakeProc.made and speaker.stop() is True
        assert FakeProc.made[0].killed.wait(2)
        assert speaker.wait_idle(3) and list(speaker.spoken) == []
    finally:
        speaker.close()


def test_say_that_finishes_counts_as_spoken():
    tts = make_say(runs=0.05)
    speaker = Speaker(tts, FakeAudio())
    try:
        speaker.say("Short.")
        assert speaker.wait_idle(3) and list(speaker.spoken) == ["Short."]
        assert not FakeProc.made[0].killed.is_set()
    finally:
        speaker.close()


def test_say_failure_is_a_voice_error():
    tts = make_say(code=1, complaint=b"Voice `Nobody' not found.\n")
    with pytest.raises(VoiceError, match="exit status 1.*not found"):
        tts.speak("Hello.", FakeAudio(), threading.Event())


def test_say_voice_must_be_installed_and_say_must_be_on_macos():
    with pytest.raises(VoiceError, match="not installed"):
        make_say("Zarvox", listing=LISTING)
    with pytest.raises(VoiceError, match="not a voice name"):
        make_say("$(reboot)", listing=LISTING)
    with pytest.raises(VoiceError, match="macOS say command"):
        say_tts.SayTTS(platform="linux")


def test_nothing_to_say_starts_no_process():
    tts = make_say()
    assert tts.speak(" \x00 ", FakeAudio(), threading.Event()) is True and FakeProc.made == []


# ---------------------------------------------------------------- settings

def _voice(json_text: str) -> dict:
    path = settings.user_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{{"voice": {json_text}}}')
    return settings.voice_settings()


def test_tts_settings():
    assert _voice('{"tts": "say", "tts_voice": "Ava (Premium)", "speed": 1.1}') == {
        "tts": "say", "tts_voices": {"say": "Ava (Premium)"}, "speed": 1.1}
    assert _voice('{"tts_voice": "bf_emma"}') == {"tts_voices": {"kokoro": "bf_emma"}}  # kokoro, the default
    assert _voice('{"tts_voice": "en_US-amy-medium"}') == {"tts_voices": {"piper": "en_US-amy-medium"}}
    both = _voice('{"tts_voice": {"kokoro": "am_adam", "say": "Samantha"}, "kokoro_model": "full"}')
    assert both == {"tts_voices": {"kokoro": "am_adam", "say": "Samantha"}, "kokoro_model": "full"}
    cfg = voice_cli.VoiceConfig(**both)
    assert (cfg.tts, cfg.tts_voice, cfg.voice_for("say"), cfg.voice_for("piper")) == (
        "kokoro", "am_adam", "Samantha", "en_US-lessac-medium")
    assert voice_cli.VoiceConfig(tts="say").tts_voice is None  # the system voice


def test_a_say_voice_without_tts_say_points_at_the_setting():
    with pytest.raises(settings.SettingsError, match='set voice.tts to "say"'):
        _voice('{"tts_voice": "Samantha"}')


# ---------------------------------------------------------------- the real engine

@pytest.mark.voice_live
def test_kokoro_real_synthesis():
    if base.missing_extra(base.TTS_MODULES["kokoro"]):
        pytest.skip("kokoro-onnx is not installed")
    store = models.ModelStore(incognito=True)  # read only
    paths = []
    for f in models.tts_files("kokoro"):
        try:
            paths.append(store.verified(f))
        except models.MissingModel:
            pytest.skip(f"{f.name} is not in {store.root} (shh-code voice --download)")
    tts = kokoro_tts.KokoroTTS(*paths)
    store.unchanged(paths)
    audio = tts.synthesize("The quick brown fox jumps over the lazy dog.")
    assert audio.rate == 24_000 and 1.5 < audio.seconds < 6
