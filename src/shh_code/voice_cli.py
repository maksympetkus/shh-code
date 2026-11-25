"""Voice in the CLI: `shh-code voice`, /voice on|off, push-to-talk in the REPL, `shh-code voice --download`.

`shh-code voice` is chat mode with voice switched on at startup; /voice on and /voice off work in chat and
code mode alike. Starting voice checks, in this order, that the speech packages are installed, that there is
a microphone and a speaker, that the models are in the cache (downloading any that are missing, except in
incognito) and match their pins, and then loads them. Any failure is one message and voice stays off; the
conversation itself is never affected.

Text-to-speech has three backends, all on this machine (voice.tts): Kokoro (the default), Piper and macOS
say. On macOS, Kokoro that cannot be used (the extra lacks kokoro-onnx, a model is unpinned, or it is not
downloaded and this run is incognito) falls back to say with a one-line note; elsewhere that is an error. A
model that fails its pin never falls back: it is refused and voice stays off. Speech runs inside this
process, never through the Bash tool, so the model has no way to start it.

Settings come from the "voice" object of the user settings file (settings.py); --confirm turns on transcript
confirmation for the run whatever voice.confirm says. Voice itself never writes settings.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

from . import settings
from .status import DOWNLOAD, IDLE, VOICE_LOAD
from .voice.base import STT_MODULES, TTS_MODULES, VoiceError, require_extra
from .voice.models import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_KOKORO_VOICE,
    DEFAULT_STT,
    DEFAULT_TTS,
    DEFAULT_VOICE,
    STT_MODELS,
    MissingModel,
    ModelError,
    ModelStore,
    PinMismatch,
    tts_files,
)

EXIT_OK, EXIT_VERIFY, EXIT_USAGE, EXIT_INCOMPLETE = 0, 1, 2, 3
PRIVACY = "speech runs on this machine; no audio is sent anywhere"
SAY_PRIVACY = "the say voice is one of Apple's on-device voices"
DEFAULT_TTS_VOICES = {"kokoro": DEFAULT_KOKORO_VOICE, "piper": DEFAULT_VOICE}  # say: the system voice


@dataclass
class VoiceConfig:
    stt_model: str = DEFAULT_STT
    tts: str = DEFAULT_TTS
    tts_voices: dict = field(default_factory=dict)  # backend -> voice; see voice_for()
    speed: float = 1.0
    kokoro_model: str = DEFAULT_KOKORO_MODEL
    device_in: str | int | None = None
    device_out: str | int | None = None
    confirm: bool = False

    def voice_for(self, backend: str) -> str | None:
        """The configured voice of `backend`, or its default (None for say: the system voice)."""
        return self.tts_voices.get(backend) or DEFAULT_TTS_VOICES.get(backend)

    @property
    def tts_voice(self) -> str | None:
        return self.voice_for(self.tts)


def platform() -> str:
    return sys.platform  # a function, so tests can pretend to be on macOS or Linux


def load_config(confirm_flag: bool = False) -> VoiceConfig:
    """The user's voice settings, with --confirm on top. Raises settings.SettingsError."""
    cfg = VoiceConfig(**settings.voice_settings())
    if confirm_flag:
        cfg.confirm = True
    return cfg


def _progress(ui):
    shown = [None]

    def report(name: str, done: int, total: int | None) -> None:
        detail = f"{name} {done * 100 // total}%" if total else f"{name} {done >> 20} MB"
        if detail != shown[0]:
            shown[0] = detail
            ui.set_status(DOWNLOAD, detail)

    return report


def model_files(cfg: VoiceConfig) -> list:
    """The model files the configuration loads: the whisper model, then the text-to-speech backend's."""
    return [STT_MODELS[cfg.stt_model], *tts_files(cfg.tts, cfg.tts_voice, cfg.kokoro_model)]


def fetch_models(cfg: VoiceConfig, store: ModelStore, ui, files=None) -> list:
    """The verified paths of `files` (default: the configured model files), downloading missing ones (never in
    incognito)."""
    paths = []
    for f in model_files(cfg) if files is None else files:
        try:
            paths.append(store.verified(f))
            continue
        except MissingModel:
            if store.incognito:
                raise MissingModel(f"{f.name} is not downloaded, and incognito never downloads; run "
                                   "`shh-code voice --download` once without --incognito") from None
        ui.info(f"Downloading {f.name} into {settings.display_path(store.root)} (checked against its pinned "
                "SHA-256 before it is kept)…")
        try:
            paths.append(store.download(f, _progress(ui)))
        finally:
            ui.set_status(IDLE)
    return paths


def make_engines(cfg: VoiceConfig, store: ModelStore, ui):
    """(stt, tts, audio, description) for the configuration. Raises VoiceError. Tests replace ENGINES."""
    require_extra(STT_MODULES)
    if not (cfg.tts == "kokoro" and platform() == "darwin"):  # there, a missing Kokoro falls back to say
        require_extra(TTS_MODULES[cfg.tts])
    from .voice.audio_io import SoundDeviceIO

    audio = SoundDeviceIO(cfg.device_in, cfg.device_out)  # no microphone: say so before downloading anything
    (stt_path,) = fetch_models(cfg, store, ui, [STT_MODELS[cfg.stt_model]])
    tts, tts_paths, spoken_by = load_tts(cfg, store, ui)
    ui.set_status(VOICE_LOAD)
    try:
        from .voice.whisper_stt import WhisperCppSTT

        stt = WhisperCppSTT(stt_path, english_only=cfg.stt_model.endswith(".en"))
        try:
            store.unchanged([stt_path, *tts_paths])
        except ModelError:
            del stt, tts  # dropped, never used
            raise
    finally:
        ui.set_status(IDLE)
    return stt, tts, audio, f"{stt.description} ({cfg.stt_model}), {spoken_by}"


def load_tts(cfg: VoiceConfig, store: ModelStore, ui):
    """(tts, the model paths it loaded, what it is called) for voice.tts, with Kokoro's fallback to say on
    macOS. Raises VoiceError."""
    backend = cfg.tts
    if backend == "kokoro":
        try:
            return _load_model_tts(cfg, store, ui, "kokoro")
        except PinMismatch:
            raise  # a tampered or corrupted model is refused out loud, not papered over
        except VoiceError as e:
            if platform() != "darwin":
                raise
            ui.info(f"voice: Kokoro is not available, so replies are spoken with macOS say instead ({e})")
            backend = "say"
    if backend == "say":
        from .voice.say_tts import SayTTS

        voice = cfg.voice_for("say")
        return (SayTTS(voice, cfg.speed, platform=platform()), [],
                f"macOS say voice {voice!r}" if voice else "macOS say (the system voice)")
    return _load_model_tts(cfg, store, ui, backend)


def _load_model_tts(cfg: VoiceConfig, store: ModelStore, ui, backend: str):
    require_extra(TTS_MODULES[backend])  # before downloading anything for it
    voice = cfg.voice_for(backend)
    paths = fetch_models(cfg, store, ui, tts_files(backend, voice, cfg.kokoro_model))
    ui.set_status(VOICE_LOAD)
    try:
        if backend == "kokoro":
            from .voice.kokoro_tts import KokoroTTS

            model = "" if cfg.kokoro_model == DEFAULT_KOKORO_MODEL else f", {cfg.kokoro_model} model"
            return KokoroTTS(paths[0], paths[1], voice or DEFAULT_KOKORO_VOICE, cfg.speed), paths, \
                f"Kokoro voice {voice}{model}"
        from .voice.piper_tts import PiperTTS

        return PiperTTS(paths[0], paths[1], cfg.speed), paths, f"Piper voice {voice}"
    finally:
        ui.set_status(IDLE)


ENGINES = make_engines


def start_voice(ui, agent, *, incognito: bool, confirm_flag: bool = False):
    """A running VoiceMode attached to `agent`, or None (after one message saying why voice is off)."""
    from .voice.session import VoiceMode

    try:
        cfg = load_config(confirm_flag)
    except settings.SettingsError as e:
        ui.warn(f"voice: off ({e})")
        return None
    store = ModelStore(incognito=incognito)
    try:
        stt, tts, audio, description = ENGINES(cfg, store, ui)
    except VoiceError as e:
        ui.warn(f"voice: off. {e}")
        return None
    except KeyboardInterrupt:
        ui.ensure_newline()
        ui.warn("voice: off (interrupted while starting)")
        return None
    voice = VoiceMode(ui, stt, tts, audio, confirm=cfg.confirm, description=description)
    attach(agent, voice)
    ui.line(f"voice: on   {description}", "bold")
    say = " (" + SAY_PRIVACY + ")" if getattr(tts, "name", "") == "macOS say" else ""
    ui.info(f"Enter on an empty prompt starts talking, Enter again sends; typing works as usual. {PRIVACY[0].upper()}"
            f"{PRIVACY[1:]}{say}." + (" Each transcript waits for your confirmation." if cfg.confirm else ""))
    return voice


def attach(agent, voice) -> None:
    """Route the agent's verified reply text to the voice, stop speaking before every permission question, and
    give the playback keys (speechkeys.py) to this voice."""
    from . import speechkeys

    agent.speech = voice.reply
    agent.permissions.before_ask = voice.stop_speaking
    speechkeys.install(voice)


def detach(agent, voice) -> None:
    from . import speechkeys

    voice.stop_speaking()
    if speechkeys.current() is voice:
        speechkeys.install(None)
    agent.speech = None
    if getattr(agent.permissions, "before_ask", None) == voice.stop_speaking:
        agent.permissions.before_ask = None


def active(sessions):
    voice = getattr(sessions, "voice", None) if sessions is not None else None
    return voice if voice is not None and voice.on else None


def listen(voice, agent, ui, input_fn) -> str | None:
    """Push-to-talk once; a device failure turns voice off with a message."""
    try:
        return voice.listen(input_fn)
    except VoiceError as e:
        voice.on = False
        detach(agent, voice)
        ui.warn(f"{e}. Voice is off now; /voice on tries again.")
        return None


def voice_command(rest: str, agent, ui, sessions) -> None:
    """/voice [on|off|mute|unmute]: show the state, switch voice on or off, or (un)mute the spoken replies."""
    word = rest.strip().lower()
    voice = getattr(sessions, "voice", None) if sessions is not None else None
    if not word:
        if voice is not None and voice.on:
            muted = "   replies muted (/voice unmute speaks them)" if getattr(voice, "muted", False) else ""
            ui.info(f"voice: on   {voice.description}{muted}   (/voice off turns it off)")
        else:
            ui.info("voice: off   (/voice on turns it on)")
        return
    if word not in ("on", "off", "mute", "unmute"):
        ui.warn("usage: /voice [on|off|mute|unmute]")
        return
    if word in ("mute", "unmute"):
        if voice is None or not voice.on:
            ui.info("Voice is off; /voice on turns it on.")
        elif word == "mute":
            voice.mute()
            ui.success("Replies muted: they are printed, not spoken; push-to-talk still works (/voice unmute).")
        else:
            voice.unmute()
            ui.success("Replies are spoken again, from the next one on.")
        return
    if sessions is None:
        ui.warn("Voice is not available here.")
        return
    if word == "off":
        if voice is None or not voice.on:
            ui.info("Voice is already off.")
            return
        voice.on = False
        detach(agent, voice)
        ui.success("Voice off.")
        return
    if voice is not None:
        if voice.on:
            ui.info("Voice is already on.")
            return
        check = getattr(voice.audio, "check", None)  # the microphone may have gone since voice was turned off
        if check is not None:
            try:
                check()
            except VoiceError as e:
                ui.warn(f"voice: off. {e}")
                return
        voice.on = True
        attach(agent, voice)
        ui.success(f"Voice on   {voice.description}")
        return
    sessions.voice = start_voice(ui, agent, incognito=bool(sessions.incognito))


def replay_command(ui, sessions) -> None:
    """/replay: say the last reply again (also while muted, since it was asked for)."""
    voice = active(sessions)
    if voice is None:
        ui.info("Voice is off; /voice on turns it on.")
        return
    if not voice.replay():
        ui.info("Nothing to replay yet.")


def close(sessions) -> None:
    voice = getattr(sessions, "voice", None) if sessions is not None else None
    if voice is not None:
        voice.close()


def download_main(args, ui) -> int:
    """`shh-code voice --download`: fetch and verify the configured models, then exit."""
    if args.incognito:
        ui.error("error: --download writes the models to disk; it cannot go with --incognito")
        return EXIT_USAGE
    try:
        cfg = load_config(False)
    except settings.SettingsError as e:
        ui.error(f"error: {e}")
        return EXIT_USAGE
    store = ModelStore()
    try:
        paths = fetch_models(cfg, store, ui)
    except ModelError as e:
        ui.error(f"error: {e}")
        text = str(e)
        if "not pinned" in text:
            return EXIT_USAGE
        return EXIT_VERIFY if isinstance(e, PinMismatch) or "SHA-256" in text else EXIT_INCOMPLETE
    except KeyboardInterrupt:
        ui.ensure_newline()
        ui.warn("Interrupted; nothing partial was kept.")
        return 130
    for p in paths:
        ui.check(True, f"{p.name}: SHA-256 matches its pin")
    ui.info(f"The voice models are in {settings.display_path(store.root)}.")
    from .voice.base import missing_extra

    missing = missing_extra((*STT_MODULES, *TTS_MODULES[cfg.tts]))
    if missing:
        from .voice.base import INSTALL_HINT

        ui.warn(f"The speech packages are not installed yet ({', '.join(missing)}): {INSTALL_HINT}")
    return EXIT_OK
