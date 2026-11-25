"""Voice in the CLI and REPL: `shh-code voice`, /voice in code and chat mode, push-to-talk, confirmation,
stopping speech, permission prompts, incognito, -p, --download and what ends up in the session record.
Offline: the engines are fakes (voice_cli.ENGINES), no audio device or model download."""
from __future__ import annotations

import builtins
import io
import json
import os
import threading
import time
from pathlib import Path

import pytest

from shh_code import cli, voice_cli
from shh_code.sessions import CHAT_PROJECT, SessionStore
from shh_code.status import RECORD, StatusLine
from shh_code.ui import UI
from shh_code.voice import models
from shh_code.voice.session import VoiceMode
from test_agent_loop import call, make_agent
from test_p11_cli_main import PoolBackend, env, files_under  # noqa: F401  (env is a fixture)
from voice_fakes import FakeAudio, FakeSTT, FakeTTS, pin_fake_models


@pytest.fixture(autouse=True)
def not_a_mac(monkeypatch):
    """The same behaviour on every test machine: no macOS say fallback unless a test asks for one."""
    monkeypatch.setattr(voice_cli, "platform", lambda: "linux")


class Engines:
    def __init__(self, stt=None, audio=None):
        self.stt = stt or FakeSTT()
        self.tts = FakeTTS()
        self.audio = audio or FakeAudio()
        self.calls = 0

    def __call__(self, cfg, store, ui):
        self.calls += 1
        self.cfg, self.store = cfg, store
        return self.stt, self.tts, self.audio, "fake STT, fake voice"


@pytest.fixture
def engines(monkeypatch):
    e = Engines()
    monkeypatch.setattr(voice_cli, "ENGINES", e)
    return e


def typed(monkeypatch, *items):
    """builtins.input answering from `items`; a callable item is called (it may wait or raise) for its answer."""
    it = iter(items)
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        item = next(it)
        return item() if callable(item) else item

    monkeypatch.setattr(builtins, "input", fake_input)
    return prompts


def idle(engines):
    def wait():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and (engines.tts.said == [] or engines.audio.played < len(engines.tts.said)):
            time.sleep(0.01)
        return "/exit"
    return wait


def eventually(cond, timeout=3.0) -> bool:
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.01)
    return cond()


def write_voice_settings(voice_json: str) -> None:
    from shh_code import settings

    settings.user_path().parent.mkdir(parents=True, exist_ok=True)
    settings.user_path().write_text(f'{{"voice": {voice_json}}}')


def user_texts(backend) -> list[str]:
    return [m["content"] for m in backend.sent[-1] if m["role"] == "user"] if backend.sent else []


# ---------------------------------------------------------------- startup and flags

def test_voice_with_p_is_a_usage_error(env, capsys, engines):
    assert env.run("voice", "-p", "hello") == cli.EXIT_USAGE
    assert "cannot go with -p" in capsys.readouterr().err
    assert env.backends == [] and engines.calls == 0


def test_download_cannot_go_with_incognito(env, capsys):
    assert env.run("voice", "--download", "--incognito") == cli.EXIT_USAGE
    assert "--incognito" in capsys.readouterr().err
    assert not models.cache_dir().exists()


def test_download_refuses_unpinned_models(env, capsys, monkeypatch):
    for name in models.PINS:  # unpinned whatever this checkout pins
        monkeypatch.setitem(models.PINS, name, None)
    monkeypatch.setattr(models, "httpx_fetch", lambda url: (_ for _ in ()).throw(AssertionError(url)))
    assert env.run("voice", "--download") == cli.EXIT_USAGE
    err = capsys.readouterr().err
    assert "not pinned" in err and "pin_voice_models.py" in err
    assert files_under(models.cache_dir()) == []


def test_download_fetches_and_verifies_the_configured_models(env, capsys, monkeypatch):
    pin_fake_models(monkeypatch, lambda name: name.encode() * 50)
    urls = []

    def fetch(url):
        urls.append(url)
        body = url.rsplit("/", 1)[1].encode() * 50
        yield len(body)
        yield body

    monkeypatch.setattr(models, "httpx_fetch", fetch)
    assert env.run("voice", "--download") == cli.EXIT_OK
    out = capsys.readouterr().out
    # the default: whisper base.en and Kokoro (the int8 model and the voices file, from the GitHub release)
    assert sorted(os.listdir(models.cache_dir())) == sorted(["ggml-base.en.bin", "kokoro-v1.0.int8.onnx",
                                                              "voices-v1.0.bin"])
    assert out.count("SHA-256 matches its pin") == 3 and env.backends == []
    assert urls[1] == ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
                       "kokoro-v1.0.int8.onnx")


def test_download_for_piper_and_say(env, capsys, monkeypatch):
    pin_fake_models(monkeypatch)

    def fetch(url):
        body = url.rsplit("/", 1)[1].encode()
        yield len(body)
        yield body

    monkeypatch.setattr(models, "httpx_fetch", fetch)
    write_voice_settings('{"tts": "piper", "tts_voice": "en_GB-alan-medium"}')
    assert env.run("voice", "--download") == cli.EXIT_OK
    assert sorted(os.listdir(models.cache_dir())) == sorted(["ggml-base.en.bin", "en_GB-alan-medium.onnx",
                                                              "en_GB-alan-medium.onnx.json"])
    write_voice_settings('{"tts": "say"}')
    assert env.run("voice", "--download") == cli.EXIT_OK
    assert capsys.readouterr().out.count("SHA-256 matches its pin") == 4  # say adds nothing to download


def test_voice_mode_is_chat_mode_with_voice(env, capsys, engines, monkeypatch):
    typed(monkeypatch, "/mode", "/voice", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "voice mode" in out and "voice: on" in out and "no audio is sent anywhere" in out
    assert "mode: chat" in out
    assert engines.calls == 1 and engines.store.incognito is False


def test_help_lists_voice(env, capsys, monkeypatch):
    typed(monkeypatch, "/help", "/exit")
    env.run()
    assert "/voice [on|off]" in capsys.readouterr().out


# ---------------------------------------------------------------- push-to-talk

def test_push_to_talk_sends_the_transcript_and_speaks_the_reply(env, capsys, engines, monkeypatch):
    backend = env.use(PoolBackend(["It is noon. Have a nice day."]))
    prompts = typed(monkeypatch, "", "", idle(engines))
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "› what time is it\n" in out  # the transcript is shown as the user's message block
    assert user_texts(backend)[-1].endswith("what time is it")
    assert engines.tts.said == ["It is noon.", "Have a nice day."] and engines.audio.records == 1
    assert engines.stt.heard == [(16000, 16000)]
    assert prompts[1] == ""  # the line that stops the recording has no prompt of its own


def test_session_record_holds_the_transcript_and_no_audio(env, engines, monkeypatch):
    env.use(PoolBackend(["Noon."]))
    typed(monkeypatch, "", "", idle(engines))
    assert env.run("voice") == cli.EXIT_OK
    store = SessionStore(fsync=False)
    [info] = store.list_sessions(CHAT_PROJECT)
    loaded = store.load(info.id, CHAT_PROJECT)
    users = [m for m in loaded.messages if m["role"] == "user"]
    assert len(users) == 1 and users[0]["content"].endswith("what time is it")
    assert all(isinstance(m.get("content"), (str, type(None))) for m in loaded.messages)
    dump = json.dumps(loaded.records)
    assert "0.1, 0.1" not in dump and "samples" not in dump and "audio" not in dump.lower()
    # nothing besides the session store was written: no recording, no temp file, no model
    xdg = Path(os.environ["XDG_CACHE_HOME"])
    assert files_under(xdg) == [] and files_under(env.project) == []


def test_empty_transcript_sends_nothing(env, capsys, engines, monkeypatch):
    engines.stt.text = "   "
    backend = env.use(PoolBackend([]))
    typed(monkeypatch, "", "", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    assert "Heard nothing; nothing was sent." in capsys.readouterr().out
    assert backend.sent == []


def test_silent_microphone_points_at_the_macos_permission(env, capsys, engines, monkeypatch):
    engines.audio.samples = [0.0] * 16000
    backend = env.use(PoolBackend([]))
    typed(monkeypatch, "", "", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "Privacy & Security" in out and "Microphone" in out and backend.sent == []
    assert engines.stt.heard == []


def test_ctrl_c_cancels_a_recording(env, capsys, engines, monkeypatch):
    backend = env.use(PoolBackend([]))

    def interrupt():
        raise KeyboardInterrupt

    typed(monkeypatch, "", interrupt, "/exit")
    assert env.run("voice") == cli.EXIT_OK
    assert "Recording cancelled" in capsys.readouterr().out and backend.sent == [] and engines.stt.heard == []


def test_typing_still_works_in_voice_mode(env, engines, monkeypatch):
    backend = env.use(PoolBackend(["Typed answer."]))
    typed(monkeypatch, "typed question", idle(engines))
    assert env.run("voice") == cli.EXIT_OK
    assert user_texts(backend)[-1].endswith("typed question") and engines.audio.records == 0


def test_a_spoken_hash_is_a_message_not_a_memory_command(env, engines, monkeypatch):
    engines.stt.text = "# remember this"
    backend = env.use(PoolBackend(["Sure."]))
    typed(monkeypatch, "", "", idle(engines))
    assert env.run("voice") == cli.EXIT_OK
    assert user_texts(backend)[-1].endswith("# remember this")


@pytest.mark.parametrize("answer, sent", [("what time is it in Paris", "what time is it in Paris"), ("", None)])
def test_confirm_lets_the_user_edit_or_cancel(env, capsys, engines, monkeypatch, answer, sent):
    backend = env.use(PoolBackend(["Noon."]))
    prompts = typed(monkeypatch, "", "", answer, idle(engines) if sent else "/exit")
    assert env.run("voice", "--confirm") == cli.EXIT_OK
    assert "send (edit, Enter sends, empty cancels)" in prompts[2]
    if sent:
        assert user_texts(backend)[-1].endswith(sent)
    else:
        assert backend.sent == [] and "Cancelled; nothing was sent." in capsys.readouterr().out


def test_confirm_setting(env, engines, monkeypatch):
    from shh_code import settings

    settings.user_path().parent.mkdir(parents=True)
    settings.user_path().write_text('{"voice": {"confirm": true}}')
    backend = env.use(PoolBackend([]))
    typed(monkeypatch, "", "", "", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    assert backend.sent == [] and engines.cfg.confirm is True


# ---------------------------------------------------------------- stopping speech

def _speaking_then(engines, then):
    def wait():
        assert engines.audio.playing.wait(3)
        return then() if callable(then) else then
    return wait


def test_enter_while_speaking_stops_it_and_does_not_record(env, engines, monkeypatch):
    engines.audio.hold = True
    env.use(PoolBackend(["A long answer that keeps going. And going."]))
    typed(monkeypatch, "question", _speaking_then(engines, ""), "/exit")
    assert env.run("voice") == cli.EXIT_OK
    assert eventually(lambda: engines.audio.interrupted == 1)
    assert engines.audio.records == 0 and engines.audio.played == 0


def test_ctrl_c_at_the_prompt_stops_speaking(env, engines, monkeypatch):
    engines.audio.hold = True
    env.use(PoolBackend(["A long answer. More."]))

    def interrupt():
        raise KeyboardInterrupt

    typed(monkeypatch, "question", _speaking_then(engines, interrupt), "/exit")
    assert env.run("voice") == cli.EXIT_OK
    assert eventually(lambda: engines.audio.interrupted == 1) and engines.audio.records == 0


def test_permission_prompts_read_the_keyboard_and_silence_speech(tmp_path):
    keyboard = []
    agent, backend, out, err = make_agent(tmp_path, ["I will write it. " + call("Write", path="f.txt", content="x"),
                                                     "Left it alone."])
    agent.permissions.input_fn = lambda q: (keyboard.append(q), "n")[1]
    stt, tts, audio = FakeSTT("write the file"), FakeTTS(), FakeAudio()
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    voice = VoiceMode(ui, stt, tts, audio)
    stops = []
    real_stop = voice.stop_speaking
    voice.stop_speaking = lambda: (stops.append(len(keyboard)), real_stop())[1]
    voice_cli.attach(agent, voice)
    sessions = cli.Sessions(None, "proj", {}, None, True, voice=voice)
    lines = iter(["", "", "/exit"])
    assert cli.repl(agent, ui, True, input_fn=lambda p: next(lines), sessions=sessions) == cli.EXIT_OK
    assert len(keyboard) == 1 and "Allow" in keyboard[0]
    assert audio.records == 1  # only the push-to-talk itself; the question was never recorded
    assert 0 in stops  # speech was stopped before the question was asked
    assert not (tmp_path / "f.txt").exists()
    voice.close()


# ---------------------------------------------------------------- /voice in both modes

@pytest.mark.parametrize("mode", [[], ["chat"]])
def test_voice_command_toggles(env, capsys, engines, monkeypatch, mode):
    env.use(PoolBackend(["Hi there."]))
    typed(monkeypatch, "/voice", "", "/voice on", "/voice", "/voice on", "/voice off", "/voice", "",
          "/voice bogus", "/voice on", "/exit")
    assert env.run(*mode) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.count("voice: off   (/voice on turns it on)") == 2
    assert "voice: on   fake STT, fake voice" in out and "Voice is already on." in out
    assert "Voice off." in out and "usage: /voice [on|off|mute|unmute]" in out and "Voice on" in out
    assert engines.calls == 1 and engines.audio.records == 0  # empty Enters with voice off do nothing


def test_voice_off_detaches_the_reply_speech(env, engines, monkeypatch):
    env.use(PoolBackend(["Not spoken."]))
    typed(monkeypatch, "/voice off", "hello", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    assert engines.tts.said == []


# ---------------------------------------------------------------- failures leave the chat working

@pytest.mark.parametrize("installed", [True, False], ids=["extra-but-kokoro", "no-extra"])
def test_missing_extra_turns_voice_off_and_chat_goes_on(env, capsys, monkeypatch, installed):
    # both states are simulated, so the test does not depend on whether the [voice] extra is installed here:
    # every speech package present but kokoro-onnx, or none of them
    from importlib.machinery import ModuleSpec

    from shh_code.voice import base

    real = base.importlib.util.find_spec

    def find_spec(name):
        if name not in base.EXTRA_MODULES:
            return real(name)
        return ModuleSpec(name, None) if installed and name != "kokoro_onnx" else None

    monkeypatch.setattr(base.importlib.util, "find_spec", find_spec)
    backend = env.use(PoolBackend(["Typed answer."]))
    typed(monkeypatch, "hello", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    # the check names what is missing: kokoro-onnx alone, or (speech-to-text checked first) its packages
    missing = "(kokoro-onnx missing)" if installed else "(numpy, pywhispercpp, sounddevice missing)"
    assert "voice: off" in out and missing in out and "pip install" in out
    assert user_texts(backend)[-1].endswith("hello")


def test_no_microphone_turns_voice_off(env, capsys, monkeypatch):
    from shh_code.voice import audio_io
    from shh_code.voice.base import NoDevice

    def no_device(*a, **k):
        raise NoDevice("no usable microphone: a microphone cannot record (Error querying device -1)")

    monkeypatch.setattr(voice_cli, "require_extra", lambda *a: None)
    monkeypatch.setattr(audio_io, "SoundDeviceIO", no_device)
    typed(monkeypatch, "", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "voice: off. no usable microphone" in out


def test_device_failure_while_recording_turns_voice_off(env, capsys, engines, monkeypatch):
    from shh_code.voice.base import NoDevice

    engines.audio.fail = NoDevice("recording failed: device unplugged")
    typed(monkeypatch, "", "", "", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "device unplugged" in out and "Voice is off now" in out
    assert engines.audio.records == 1  # the third (empty) Enter did not record again


def test_incognito_uses_no_network_and_writes_nothing(env, capsys, monkeypatch):
    from shh_code.voice import audio_io

    for f in models.all_files():
        monkeypatch.setitem(models.PINS, f.name, "0" * 64)
    monkeypatch.setattr(voice_cli, "require_extra", lambda *a: None)
    monkeypatch.setattr(audio_io, "SoundDeviceIO", lambda *a, **k: FakeAudio())
    monkeypatch.setattr(models, "httpx_fetch", lambda url: (_ for _ in ()).throw(AssertionError(url)))
    backend = env.use(PoolBackend(["Typed answer."]))
    typed(monkeypatch, "hello", "/voice on", "/exit")
    assert env.run("voice", "--incognito") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.count("incognito never downloads") == 2 and user_texts(backend)[-1].endswith("hello")
    root = Path(os.environ["XDG_CACHE_HOME"]).parent
    assert files_under(root) == [] and not models.cache_dir().exists()
    assert files_under(env.project) == []


def test_incognito_uses_models_already_verified(env, capsys, monkeypatch, engines):
    typed(monkeypatch, "/exit")
    assert env.run("voice", "--incognito") == cli.EXIT_OK
    assert engines.store.incognito is True


# ---------------------------------------------------------------- the status line while recording

def test_recording_status_line_shows_time_and_level():
    stream = io.StringIO()
    now = [100.0]
    st = StatusLine(stream, enabled=True, color=False, clock=lambda: now[0], animate=False)
    st.meter = lambda: 0.1  # -20 dBFS
    st.set(RECORD)
    now[0] += 3.24
    st._draw()
    text = stream.getvalue()
    assert "● recording 0.0s" in text and "● recording 3.2s" in text and "▮" in text and "▯" in text
    assert "Enter stops" in text


# ---------------------------------------------------------------- an abandoned transcription

class OverlapSTT(FakeSTT):
    """The first call interrupts the main thread (Ctrl-C during "transcribing…") and keeps running until
    released; any two calls running at once are recorded as an overlap."""

    def __init__(self):
        super().__init__("second try")
        self.release = threading.Event()
        self.active = 0
        self.overlaps = 0
        self.calls = 0
        self.lock = threading.Lock()

    def transcribe(self, pcm, rate):
        import _thread

        with self.lock:
            self.calls += 1
            first = self.calls == 1
            self.active += 1
            if self.active > 1:
                self.overlaps += 1
        try:
            if first:
                _thread.interrupt_main()
                self.release.wait(5)
                return "first try"
            return super().transcribe(pcm, rate)
        finally:
            with self.lock:
                self.active -= 1


def test_cancelled_transcription_never_overlaps_the_next():
    stt = OverlapSTT()
    out = io.StringIO()
    voice = VoiceMode(UI(out=out, err=io.StringIO(), color=False), stt, FakeTTS(), FakeAudio())
    try:
        assert voice.listen(lambda p: "") is None
        assert "Transcription cancelled" in out.getvalue() and voice._transcribing.is_alive()
        threading.Timer(0.2, stt.release.set).start()
        assert voice.listen(lambda p: "") == "second try"
        assert "Finishing the previous transcription" in out.getvalue()
        assert stt.calls == 2 and stt.overlaps == 0
    finally:
        stt.release.set()
        voice.close()


def test_engines_are_dropped_if_a_model_changed_while_loading(tmp_path, monkeypatch):
    from shh_code.voice import audio_io, piper_tts, whisper_stt
    from shh_code.voice.base import ModelError

    root = tmp_path / "voice"
    root.mkdir(mode=0o700)
    pin_fake_models(monkeypatch)
    files = models.files_for(models.DEFAULT_STT, models.DEFAULT_VOICE)
    for f in files:
        (root / f.name).write_bytes(f.name.encode())
    store = models.ModelStore(root, fetch=lambda url: (_ for _ in ()).throw(AssertionError(url)))

    class LoadsAndTampers:
        description = "fake"

        def __init__(self, path, *a, **k):
            with open(path, "ab") as fh:  # someone swaps the file while the engine reads it
                fh.write(b"!")

    class Loads:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(voice_cli, "require_extra", lambda *a: None)
    monkeypatch.setattr(audio_io, "SoundDeviceIO", lambda *a, **k: FakeAudio())
    monkeypatch.setattr(whisper_stt, "WhisperCppSTT", LoadsAndTampers)
    monkeypatch.setattr(piper_tts, "PiperTTS", Loads)
    ui = UI(out=io.StringIO(), err=io.StringIO(), color=False)
    with pytest.raises(ModelError, match="changed between its checksum check and loading"):
        voice_cli.make_engines(voice_cli.VoiceConfig(tts="piper"), store, ui)


def test_recording_at_the_time_limit_says_so():
    out = io.StringIO()
    audio = FakeAudio()
    audio.cap = True
    voice = VoiceMode(UI(out=out, err=io.StringIO(), color=False), FakeSTT(), FakeTTS(), audio)

    def enter(prompt):
        assert eventually(lambda: "five-minute limit" in out.getvalue())
        return ""

    try:
        assert voice.listen(enter) == "what time is it"
        assert "Recording stopped at the five-minute limit; press Enter to send it." in out.getvalue()
    finally:
        voice.close()


def test_a_projects_voice_key_is_ignored(tmp_path):
    from shh_code import settings

    p = tmp_path / "proj.json"
    p.write_text('{"model": null, "voice": {"stt_model": "nonsense"}}')
    assert "voice" not in settings.load(p)  # neither validated nor used, so it cannot stop the program


def test_voice_on_again_checks_the_devices(env, capsys, engines, monkeypatch):
    from shh_code.voice.base import NoDevice

    def gone():
        raise NoDevice("no usable microphone: a microphone cannot record (unplugged)")

    def unplug():
        engines.audio.check = gone
        return "/voice on"

    typed(monkeypatch, "/voice off", unplug, "", "/voice", "/exit")
    assert env.run("voice") == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "voice: off. no usable microphone" in out and out.count("voice: off   (/voice on turns it on)") == 1
    assert engines.audio.records == 0
