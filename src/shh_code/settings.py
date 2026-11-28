"""User and project settings: the default model and reasoning effort.

Two optional JSON files, each an object with the keys "model", "chat_model", "effort", "memory", "steps",
"history_search", "voice", "web" and "ui" (anything else is ignored):

  user     ~/.shh/settings.json (SHH_HOME/settings.json when SHH_HOME is set)
  project  <project root>/.shh-code/settings.json, where the project root is the enclosing git work tree,
           or the current directory outside one

Precedence, first hit wins: --model/--effort > SHH_CODE_MODEL/SHH_CODE_EFFORT > project file > user
file > built in (the backend's default model, glm-5-3 on Tinfoil; no effort, i.e. the model's default).
A value that is not valid (bad JSON, a model id that is not a plain name, an effort not in
low/medium/high/off, a memory value other than true or false) is an error naming where it came from, never
silently skipped. "memory": false in either file turns saved memories off (like --no-memory); memory is on
otherwise, and a project file cannot turn it back on once the user file has turned it off. "steps": true or
false offers the model the Steps tool (calls run as ordered steps that stop at the first failure; agent.py) or
not; the project file wins over the user file, and STEPS_DEFAULT applies when neither says. Code mode only.
"history_search": true or false offers the SearchHistory tool (historysearch.py), with the same precedence and
HISTORY_SEARCH_DEFAULT; in chat mode only the user file counts.

Chat mode (`shh-code chat`) is not tied to a directory, so it reads the user file only, and there
"chat_model" comes before "model": --model > SHH_CODE_MODEL > user chat_model > user model > built in.
"chat_model" means nothing to code mode.

Voice settings (`shh-code voice`, /voice) sit in one nested object, read from the user file only: they
pick this machine's microphone and speaker and decide which models get downloaded, which is no business of a
project checked out from somewhere else. Each key is optional; the dotted names are how messages refer to them:

  "voice": {
    "stt_model": "base.en",              voice.stt_model: base.en (default), base (multilingual) or small
    "tts": "kokoro",                     voice.tts: kokoro (default), piper or say (macOS only); on macOS
                                         Kokoro falls back to say when it cannot be used (extra missing,
                                         model not downloaded in incognito, no pin)
    "tts_voice": "af_heart",             voice.tts_voice: the voice of the voice.tts backend: a Kokoro voice
                                         (af_heart default; models.KOKORO_VOICES), a Piper voice
                                         (en_US-lessac-medium default, en_US-amy-medium, en_GB-alan-medium)
                                         or a say voice (`say -v '?'`; default: the system voice). An object
                                         such as {"kokoro": "bf_emma", "say": "Ava (Premium)"} sets one per
                                         backend. Without voice.tts, a Piper voice name selects Piper.
    "speed": 1.0,                        voice.speed: 0.5 to 2.0, 1.0 the voice's normal pace
    "kokoro_model": "int8",              voice.kokoro_model: int8 (default, 92 MB) or full (fp32, 326 MB)
    "device_in": "MacBook Pro Microphone",  voice.device_in: input device name (or part of it) or number
    "device_out": 3,                     voice.device_out: output device, the same way
    "confirm": false                     voice.confirm: edit or confirm each transcript before it is sent
  }

Web access settings (WebSearch, WebFetch; see web/webtools.py) are one more nested object read from the user
file only, since they decide what leaves this machine and from which IP address:

  "web": {
    "search": "tinfoil",                 web.search: tinfoil (default; the attested Tinfoil websearch enclave),
                                         local (from this machine, through web.local_search) or off
    "local_search": "auto",              web.local_search: auto (default: your SearXNG if web.searxng_url is
                                         a URL, else Brave if a BRAVE_API_KEY exists, else a random public
                                         SearXNG instance from searx.space, else DuckDuckGo, whose HTML
                                         results page is read since it has no results API and can be blocked
                                         as automated traffic), or duckduckgo, brave or searxng explicitly
                                         (brave without a key is an error, never a fallback; searxng without
                                         a URL uses the public pool and says so plainly when none answers)
    "fetch": "tinfoil-then-local",       web.fetch: tinfoil-then-local (default: Tinfoil first, then from this
                                         machine if the user agrees each time), tinfoil, local or off
    "searxng_url": "http://localhost:8888",  web.searxng_url: the SearXNG instance local search uses, or
                                         "auto" (the same as leaving it out): a random healthy public instance
                                         from searx.space's list (cached a day in ~/.shh/state; in memory only
                                         with --incognito), test-searched before first use, the next one
                                         tried when it fails; /web searxng URL|auto|next|retry for the
                                         session, /web searxng keep saves an instance here (forget removes it)
    "searxng_public": true,              web.searxng_public: written by /web searxng keep next to a public
                                         instance (forget removes both): it is a stranger's server, asked about
                                         as one, with its own "always". Without it, a searxng_url counts as your
                                         own SearXNG only when its host is on this machine or a private
                                         network, or the public list can be checked and doesn't have it
    "searxng_rotate": false,             web.searxng_rotate: true picks a fresh random public instance every
                                         session; false (default) prefers one that answered searches before
                                         (~/.shh/state/searx-good.json), which lets that operator see more of
                                         your queries in exchange for fewer new hosts
    "raw": false,                        web.raw: give the model search snippets as they are instead of a
                                         summary from the web reader (fetched pages always go through it)
    "proxy_dns": false,                  web.proxy_dns: behind an HTTP(S) proxy, let a local fetch go to any
                                         name this machine cannot resolve without asking (the proxy resolves
                                         it unchecked); otherwise the fetch question asks, per host
    "outbound_scrub": "rules",           web.outbound_scrub: how personal details (email, phone, IP and MAC
                                         addresses, home paths, host name, your name, key-like tokens, card
                                         numbers, IBANs) are removed from a search query before it leaves
                                         this machine (web/outbound.py): rules (default; local rules only,
                                         also applied to Tinfoil search queries) or model (local search only:
                                         the rule-scrubbed query is rewritten by web.outbound_model in its
                                         attested enclave, then the rules run again; if that fails the search
                                         is refused, never sent with the rules alone); /web scrub rules|model
                                         for the session
    "outbound_model": "auto"             web.outbound_model: the model of the "model" pass. auto (default):
                                         the cheapest priced chat model whose enclave attests at that
                                         moment, tried in price order (one refused, e.g. for a stale
                                         release, is skipped with a note; none attests: the search is
                                         refused), kept for the session. A model id: that model only, no
                                         fallback
  }

"web": false turns both off, so the model gets no web tools (like --no-web); "web": true means the defaults.

Precedence, per operation: --no-web (or --sealed) > --web-search / --web-fetch > the file > built in. With
--no-web or --sealed nothing in the file can turn web access back on, and /web cannot either: the tools are
not registered for the run. --web-search or --web-fetch on the command line wins over "web": false for that
operation. /web changes the routing for the session only, and only while the tools exist.

Display settings, also from the user file only:

  "ui": {
    "animations": true,                  ui.animations: the secure-activity animation on the status line (lock
                                         and ciphertext strip while sealed work runs); false also stops the
                                         spinner. --no-animations wins over the file.
    "esc_interrupt": true                ui.esc_interrupt: Esc stops the turn in progress like Ctrl-C does
                                         (escwatch.py); false leaves Esc to the terminal as before
  }

Sandbox settings (scope.py for the file tools; the Bash sandbox reads the rest):

  "sandbox": {
    "enabled": true,                     sandbox.enabled: run Bash inside the OS sandbox (default true)
    "network_default": false,            sandbox.network_default: Bash gets the network without asking
                                         (default false)
    "additional_dirs": ["~/src/lib"],    sandbox.additional_dirs: more directories the tools may use, like
                                         --add-dir (absolute or ~/...)
    "refused_paths": ["~/secrets"]       sandbox.refused_paths: more always-refused paths, added to the
                                         built-in ones (which cannot be removed); absolute or ~/..., globs
                                         (* ? [ ]) only in the last part
  }

Only refused_paths counts in a project file, and there it can only add to the list: a project checked out from
somewhere else must not widen what the tools may reach or switch the sandbox off. The other sandbox keys are
read from the user file only.

Only /model, /effort and /web searxng keep and forget write, and only the user file: atomically (a fresh
0600 temp file in the private 0700 directory, fsynced, then renamed over the old one), never through a
symlink, and never in incognito mode (the caller checks that).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backends.sampling import EFFORTS
from .cachesalt import config_dir

SETTINGS_NAME = "settings.json"
PROJECT_DIR = ".shh-code"
MODEL_ENV, EFFORT_ENV = "SHH_CODE_MODEL", "SHH_CODE_EFFORT"
KEYS = ("model", "chat_model", "effort")
MAX_BYTES = 64 * 1024
STEPS_DEFAULT = False  # the Steps tool (ordered steps) is offered only when a settings file says "steps": true
HISTORY_SEARCH_DEFAULT = False  # SearchHistory; see scripts/compaction_eval_results.md for why
MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
BUILTIN = "built-in default"


class SettingsError(ValueError):
    """A settings file or variable holds something unusable, or the file cannot be read or written."""


def user_path() -> Path:
    return config_dir() / SETTINGS_NAME


def project_path(root: str | os.PathLike) -> Path:
    return Path(root) / PROJECT_DIR / SETTINGS_NAME


def check_model(value, source: str) -> str:
    if not isinstance(value, str) or not MODEL_RE.fullmatch(value):
        raise SettingsError(f"{source}: model must be a model id such as glm-5-3 (got {value!r})")
    return value


def check_effort(value, source: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in EFFORTS:
        raise SettingsError(f"{source}: effort must be one of {', '.join(EFFORTS)} (got {value!r})")
    return value.lower()


def _read_json(path: Path) -> dict:
    """The JSON object in `path` as written ({} when there is no file). Raises SettingsError."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))  # a FIFO must not hang us
    except FileNotFoundError:
        return {}
    except OSError as e:
        raise SettingsError(f"cannot read {path}: {e.strerror or e}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SettingsError(f"{path} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as f:
            raw = f.read(MAX_BYTES + 1)
    except OSError as e:
        raise SettingsError(f"cannot read {path}: {e.strerror or e}") from None
    finally:
        os.close(fd)
    if len(raw) > MAX_BYTES:
        raise SettingsError(f"{path} is larger than {MAX_BYTES // 1024} KB")
    try:
        data = json.loads(raw.decode("utf-8")) if raw.strip() else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SettingsError(f"{path} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must hold a JSON object such as {{\"model\": \"glm-5-3\"}}")
    return data


def _raw(path: Path) -> dict:
    """The file's JSON object as written, after checking that it validates (so a save keeps keys and spellings
    it does not touch, and never overwrites a damaged file). Raises SettingsError."""
    load(path)
    return _read_json(path)


def load(path: Path) -> dict:
    """The validated settings in `path` ({} when there is no file). Raises SettingsError."""
    data = _read_json(path)
    out: dict[str, Any] = {}
    for key in ("model", "chat_model"):
        if data.get(key) is not None:
            out[key] = check_model(data[key], f"{path} ({key})" if key != "model" else str(path))
    if data.get("effort") is not None:
        out["effort"] = check_effort(data["effort"], str(path))
    if data.get("memory") is not None:
        if not isinstance(data["memory"], bool):
            raise SettingsError(f"{path}: memory must be true or false (got {data['memory']!r})")
        out["memory"] = data["memory"]
    if data.get("steps") is not None:
        if not isinstance(data["steps"], bool):
            raise SettingsError(f"{path}: steps must be true or false (got {data['steps']!r})")
        out["steps"] = data["steps"]
    if data.get("history_search") is not None:
        if not isinstance(data["history_search"], bool):
            raise SettingsError(f"{path}: history_search must be true or false (got {data['history_search']!r})")
        out["history_search"] = data["history_search"]
    if data.get("voice") is not None and Path(path) == user_path():
        # only your own file can set voice (voice_settings); a project's "voice" key is ignored unread, so a
        # bad one cannot stop the program
        out["voice"] = check_voice(data["voice"], str(path))
    if data.get("web") is not None and Path(path) == user_path():
        out["web"] = check_web(data["web"], str(path))  # likewise: a project cannot change where queries go
    if data.get("ui") is not None and Path(path) == user_path():
        out["ui"] = check_ui(data["ui"], str(path))
    if data.get("sandbox") is not None:
        out["sandbox"] = check_sandbox(data["sandbox"], str(path), user=Path(path) == user_path())
    return out


def _path_list(value, source: str, key: str, check) -> list[str]:
    if not isinstance(value, list) or len(value) > 200:
        raise SettingsError(f"{source}: sandbox.{key} must be a list of paths such as [\"~/src/lib\"]")
    out = []
    for v in value:
        try:
            out.append(check(v))
        except ValueError as e:
            raise SettingsError(f"{source}: sandbox.{key}: {v!r} {e}") from None
    return out


def _check_dir_entry(value) -> str:
    if not isinstance(value, str) or not value or "\0" in value or len(value) > 4096:
        raise ValueError("must be a non-empty path")
    if not (value.startswith("/") or value == "~" or value.startswith("~/")):
        raise ValueError("must be an absolute path or start with ~/")
    return value


def check_sandbox(value, source: str, *, user: bool = True) -> dict:
    """The validated "sandbox" object (see the module docstring). user=False (a project file): only
    refused_paths is read; the other keys are ignored unread."""
    from .scope import check_refused_pattern

    if not isinstance(value, dict):
        raise SettingsError(f"{source}: sandbox must be an object such as {{\"enabled\": true}}")
    out = {}
    if value.get("refused_paths") is not None:
        out["refused_paths"] = _path_list(value["refused_paths"], source, "refused_paths", check_refused_pattern)
    if not user:
        return out
    for key in ("enabled", "network_default"):
        if value.get(key) is not None:
            if not isinstance(value[key], bool):
                raise SettingsError(f"{source}: sandbox.{key} must be true or false (got {value[key]!r})")
            out[key] = value[key]
    if value.get("additional_dirs") is not None:
        out["additional_dirs"] = _path_list(value["additional_dirs"], source, "additional_dirs", _check_dir_entry)
    return out


@dataclass
class Sandbox:
    enabled: bool = True  # Bash runs inside the OS sandbox
    network_default: bool = False  # Bash gets the network without asking
    additional_dirs: tuple[str, ...] = ()  # from the user file only
    refused_paths: tuple[str, ...] = ()  # user file, then project file: additions to scope.REFUSED


def sandbox_settings(project_root: str | os.PathLike | None) -> Sandbox:
    """The sandbox settings: everything from the user file, plus the project file's refused_paths (project_root
    None: the user file only). Raises SettingsError."""
    user = load(user_path()).get("sandbox", {})
    project = load(project_path(project_root)).get("sandbox", {}) if project_root is not None else {}
    return Sandbox(enabled=user.get("enabled", True), network_default=user.get("network_default", False),
                   additional_dirs=tuple(user.get("additional_dirs", ())),
                   refused_paths=tuple(dict.fromkeys([*user.get("refused_paths", ()),
                                                      *project.get("refused_paths", ())])))


def check_ui(value, source: str) -> dict:
    """The validated "ui" object (see the module docstring); unknown keys are ignored like elsewhere."""
    if not isinstance(value, dict):
        raise SettingsError(f"{source}: ui must be an object such as {{\"animations\": false}}")
    out = {}
    if value.get("animations") is not None:
        if not isinstance(value["animations"], bool):
            raise SettingsError(f"{source}: ui.animations must be true or false (got {value['animations']!r})")
        out["animations"] = value["animations"]
    if value.get("esc_interrupt") is not None:
        if not isinstance(value["esc_interrupt"], bool):
            raise SettingsError(f"{source}: ui.esc_interrupt must be true or false (got {value['esc_interrupt']!r})")
        out["esc_interrupt"] = value["esc_interrupt"]
    return out


def animations_enabled() -> bool:
    """ui.animations from the user file (default true). Raises SettingsError."""
    return load(user_path()).get("ui", {}).get("animations", True)


def esc_interrupt_enabled() -> bool:
    """ui.esc_interrupt from the user file (default true). Raises SettingsError."""
    return load(user_path()).get("ui", {}).get("esc_interrupt", True)


WEB_SEARCH = ("tinfoil", "local", "off")
WEB_FETCH = ("tinfoil-then-local", "tinfoil", "local", "off")
WEB_LOCAL_SEARCH = ("auto", "duckduckgo", "brave", "searxng")
WEB_OUTBOUND_SCRUB = ("rules", "model")
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,99}")
MAX_URL = 2000


def check_searxng_url(value, source: str) -> str:
    """A SearXNG URL, or "auto" (a public instance; webtools treats it like no URL)."""
    from urllib.parse import urlsplit

    if value == "auto":
        return value

    ok = isinstance(value, str) and 0 < len(value) <= MAX_URL and not any(c.isspace() or ord(c) < 32 for c in value)
    if ok:
        try:
            parts = urlsplit(value)
            ok = parts.scheme in ("http", "https") and bool(parts.hostname) and not parts.username
        except ValueError:
            ok = False
    if not ok:
        raise SettingsError(f"{source}: web.searxng_url must be \"auto\" or an http:// or https:// URL "
                            f"without a user name, such as http://localhost:8888 (got {value!r})")
    return value


def check_web(value, source: str) -> dict:
    """The validated "web" object (see the module docstring); unknown keys are ignored like elsewhere. false
    turns both operations off ({"search": "off", "fetch": "off", "off": True}); true is the defaults."""
    if value is False:
        return {"search": "off", "fetch": "off", "off": True}
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise SettingsError(f"{source}: web must be false or an object such as {{\"search\": \"tinfoil\"}}")
    out = {}
    for key, choices in (("search", WEB_SEARCH), ("fetch", WEB_FETCH), ("local_search", WEB_LOCAL_SEARCH),
                         ("outbound_scrub", WEB_OUTBOUND_SCRUB)):
        v = value.get(key)
        if v is not None:
            if v not in choices:
                raise SettingsError(f"{source}: web.{key} must be one of {', '.join(choices)} (got {v!r})")
            out[key] = v
    if value.get("searxng_url") is not None:
        out["searxng_url"] = check_searxng_url(value["searxng_url"], source)
    model = value.get("outbound_model")
    if model is not None:
        if not isinstance(model, str) or not _MODEL_ID.fullmatch(model):
            raise SettingsError(f"{source}: web.outbound_model must be \"auto\" or a model id such as "
                                f"\"gemma4-31b\" (got {model!r})")
        out["outbound_model"] = model
    for key in ("raw", "proxy_dns", "searxng_rotate", "searxng_public"):
        if value.get(key) is not None:
            if not isinstance(value[key], bool):
                raise SettingsError(f"{source}: web.{key} must be true or false (got {value[key]!r})")
            out[key] = value[key]
    return out


def web_settings() -> tuple[dict, str]:
    """(the user file's validated "web" object ({} if none), the file's path for messages). Raises
    SettingsError."""
    path = user_path()
    return load(path).get("web", {}), str(path)


def check_voice(value, source: str) -> dict:
    """The validated "voice" object (see the module docstring); unknown keys are ignored like elsewhere.
    voice.tts_voice comes back as "tts_voices", a {backend: voice} object."""
    from .voice.models import KOKORO_MODELS, KOKORO_VOICES, STT_MODELS, TTS_BACKENDS, TTS_VOICES  # tables only
    from .voice.say_tts import VOICE_NAME

    if not isinstance(value, dict):
        raise SettingsError(f"{source}: voice must be an object such as {{\"stt_model\": \"base.en\"}}")
    out: dict = {}
    for key, choices in (("stt_model", STT_MODELS), ("tts", TTS_BACKENDS), ("kokoro_model", KOKORO_MODELS)):
        v = value.get(key)
        if v is not None:
            if v not in choices:
                raise SettingsError(f"{source}: voice.{key} must be one of {', '.join(choices)} (got {v!r})")
            out[key] = v
    tv = value.get("tts_voice")
    if tv is not None:
        if isinstance(tv, str):
            backend = out.get("tts") or ("piper" if tv in TTS_VOICES else "kokoro")
            voices = {backend: tv}
        elif isinstance(tv, dict) and all(k in TTS_BACKENDS and (v is None or isinstance(v, str))
                                          for k, v in tv.items()):
            voices = {k: v for k, v in tv.items() if v is not None}
        else:
            raise SettingsError(f"{source}: voice.tts_voice must be a voice name or an object with the keys "
                                f"{', '.join(TTS_BACKENDS)} (got {tv!r})")
        for backend, name in voices.items():
            if backend == "kokoro" and name not in KOKORO_VOICES:
                hint = ' (for a macOS say voice, set voice.tts to "say")' if "tts" not in out else ""
                raise SettingsError(f"{source}: voice.tts_voice {name!r} is not a Kokoro voice; Kokoro has "
                                    f"{', '.join(KOKORO_VOICES)}{hint}")
            if backend == "piper" and name not in TTS_VOICES:
                raise SettingsError(f"{source}: voice.tts_voice {name!r} is not a Piper voice; Piper has "
                                    f"{', '.join(TTS_VOICES)}")
            if backend == "say" and not (isinstance(name, str) and VOICE_NAME.fullmatch(name)):
                raise SettingsError(f"{source}: voice.tts_voice {name!r} is not a say voice name (`say -v '?'` "
                                    "lists them)")
        out["tts_voices"] = voices
    speed = value.get("speed")
    if speed is not None:
        if isinstance(speed, bool) or not isinstance(speed, int | float) or not 0.5 <= speed <= 2.0:
            raise SettingsError(f"{source}: voice.speed must be a number from 0.5 to 2.0 (got {speed!r})")
        out["speed"] = float(speed)
    for key in ("device_in", "device_out"):
        v = value.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not (isinstance(v, int) and v >= 0 or isinstance(v, str) and 0 < len(v) <= 200):
            raise SettingsError(f"{source}: voice.{key} must be a device name or number (got {v!r})")
        out[key] = v
    if value.get("confirm") is not None:
        if not isinstance(value["confirm"], bool):
            raise SettingsError(f"{source}: voice.confirm must be true or false (got {value['confirm']!r})")
        out["confirm"] = value["confirm"]
    return out


def voice_settings() -> dict:
    """The user file's validated "voice" object ({} if none). Raises SettingsError."""
    return load(user_path()).get("voice", {})


@dataclass
class Resolved:
    model: str | None  # None: the backend's own default
    model_source: str
    effort: str | None  # None: the model's default
    effort_source: str


def resolve(flag_model: str | None, flag_effort: str | None, project_root: str | os.PathLike | None,
            env: Mapping[str, str] | None = None, *, chat: bool = False) -> Resolved:
    """Apply the precedence in the module docstring (chat: the user file only, chat_model before model).
    Raises SettingsError."""
    environ = os.environ if env is None else env
    paths = [user_path()] if chat or project_root is None else [project_path(project_root), user_path()]
    files = [(str(p), load(p)) for p in paths]

    def pick(keys: tuple[str, ...], flag, env_name: str, check):
        if flag is not None:
            return check(flag, f"--{keys[-1]}"), f"--{keys[-1]}"
        if environ.get(env_name):
            return check(environ[env_name], env_name), env_name
        for where, data in files:
            for key in keys:
                if data.get(key) is not None:
                    return data[key], where + (f" ({key})" if key != keys[-1] else "")
        return None, BUILTIN

    model, model_source = pick(("chat_model", "model") if chat else ("model",), flag_model, MODEL_ENV, check_model)
    effort, effort_source = pick(("effort",), flag_effort, EFFORT_ENV, check_effort)
    return Resolved(model, model_source, effort, effort_source)


def memory_enabled(project_root: str | os.PathLike | None) -> bool:
    """False when the project or the user settings file says "memory": false (the user file only when
    project_root is None, as in chat mode). Raises SettingsError."""
    paths = [user_path()] if project_root is None else [project_path(project_root), user_path()]
    return all(load(p).get("memory") is not False for p in paths)


def steps_enabled(project_root: str | os.PathLike | None) -> bool:
    """Whether the model is offered the Steps tool (ordered steps that stop at the first failure): the project
    file's "steps" if it has one, else the user file's, else STEPS_DEFAULT. Raises SettingsError."""
    paths = [user_path()] if project_root is None else [project_path(project_root), user_path()]
    for p in paths:
        value = load(p).get("steps")
        if value is not None:
            return bool(value)
    return STEPS_DEFAULT


def history_search_enabled(project_root: str | os.PathLike | None) -> bool:
    """Whether the model is offered SearchHistory (historysearch.py): the project file's "history_search" if it has
    one, else the user file's, else HISTORY_SEARCH_DEFAULT (the user file only when project_root is None, as in chat
    mode). Raises SettingsError."""
    paths = [user_path()] if project_root is None else [project_path(project_root), user_path()]
    for p in paths:
        value = load(p).get("history_search")
        if value is not None:
            return bool(value)
    return HISTORY_SEARCH_DEFAULT


def project_sets(project_root: str | os.PathLike, key: str) -> bool:
    """Whether the project file sets `key` (so it would override the user file); False if unreadable."""
    try:
        return load(project_path(project_root)).get(key) is not None
    except SettingsError:
        return False


def save_user(updates: dict, path: Path | None = None) -> Path:
    """Merge `updates` into the user settings file (a value of None removes the key) and write it atomically.
    Returns the path. Raises SettingsError; an existing file that does not validate is left alone."""
    checked: dict = {}
    for k, v in updates.items():
        if k not in KEYS:
            raise SettingsError(f"unknown setting {k!r}")
        checked[k] = None if v is None else check_effort(v, k) if k == "effort" else check_model(v, k)

    def merge(current: dict) -> None:
        for k, v in checked.items():
            if v is None:
                current.pop(k, None)
            else:
                current[k] = v

    return _save(merge, path or user_path())


WEB_SAVE_KEYS = ("searxng_url", "searxng_public")


def save_web(updates: dict, path: Path | None = None) -> Path:
    """Merge `updates` into the user settings file's "web" object (a value of None removes the key), written
    like save_user. Raises SettingsError, also when "web" is false (web access is off there)."""
    checked: dict = {}
    for k, v in updates.items():
        if k not in WEB_SAVE_KEYS:
            raise SettingsError(f"unknown web setting {k!r}")
        if v is None:
            checked[k] = None
        elif k == "searxng_public":
            if not isinstance(v, bool):
                raise SettingsError("web.searxng_public must be true or false")
            checked[k] = v
        else:
            checked[k] = check_searxng_url(v, f"web.{k}")
    path = path or user_path()

    def merge(current: dict) -> None:
        web = current.get("web", {})
        if web is False:
            raise SettingsError(f'{display_path(path)} has "web": false, so there is no web search to set up')
        web = {} if web is True else dict(web)
        for k, v in checked.items():
            if v is None:
                web.pop(k, None)
            else:
                web[k] = v
        if web:
            current["web"] = web
        else:
            current.pop("web", None)

    return _save(merge, path)


def _save(merge: Callable[[dict], None], path: Path) -> Path:
    """Read the user settings file under its lock, let `merge` change the parsed object, and replace the file
    atomically (0600, never through a symlink). Raises SettingsError; a damaged file is left alone."""
    d = path.parent
    lock_fd = None
    try:
        from .paths import make_private_dir

        make_private_dir(d)
        st = os.stat(d, follow_symlinks=False)
        if not stat.S_ISDIR(st.st_mode):
            raise SettingsError(f"{d} is not a directory")
        getuid = getattr(os, "getuid", None)
        if getuid is not None and st.st_uid != getuid():
            raise SettingsError(f"{d} is owned by another user")
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.chmod(d, 0o700)
        # one save at a time: another process saving at the same moment (two windows, each changing /model)
        # is waited for, and its change is read back in below rather than overwritten
        lock_fd = _lock_settings(d)
        current = _raw(path)  # under the lock; raises on a damaged file rather than overwriting it
        merge(current)
        tmp = d / f".{SETTINGS_NAME}.{secrets.token_hex(8)}.tmp"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            try:
                os.write(fd, (json.dumps(current, indent=2, sort_keys=True) + "\n").encode())
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, path)  # replaces a symlink itself, never writes through it
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            dfd = os.open(d, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    except OSError as e:
        raise SettingsError(f"cannot write {path}: {e.strerror or e}") from None
    finally:
        if lock_fd is not None:
            os.close(lock_fd)  # releases the flock
    return path


LOCK_NAME = f".{SETTINGS_NAME}.lock"


def _lock_settings(d: Path) -> int | None:
    """An exclusive flock on the settings lock file in `d`, waited for (a save takes milliseconds); its fd, to
    close when done, or None where there is no flock. The settings file itself is replaced on every save, so
    the lock lives in a file of its own that is never replaced."""
    try:
        import fcntl
    except ImportError:
        return None
    fd = os.open(d / LOCK_NAME, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        os.close(fd)
        raise
    return fd


def display_path(path: str | os.PathLike) -> str:
    """The path with the home directory shown as ~."""
    p, home = str(path), str(Path.home())
    return "~" + p[len(home):] if home and (p == home or p.startswith(home + os.sep)) else p
