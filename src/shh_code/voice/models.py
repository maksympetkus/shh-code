"""The speech models: a pinned table, a private cache, a download that is checked before it is kept.

Every model file has a SHA-256 pin in PINS below. A file is only ever used after it has been hashed and
matched against its pin, and that happens again before every load, not just after the download: a file is
never trusted because it is in the cache. A file that does not match is refused, deleted (outside
incognito) and never loaded. A pin that is still None refuses both the download and the load, with a
pointer to scripts/pin_voice_models.py, which downloads each file on a networked machine, checks it
against the checksums its publishers list (SHA-1 in the whisper.cpp README, MD5 and size in Piper's
voices.json, the size in the GitHub release for Kokoro) and writes the SHA-256 pins and the commit the
URLs point at into this file. A file with a published size is also refused when its size differs, before
it is hashed, and a download is cut off as soon as it grows past that size.

Where the files come from: whisper.cpp and Piper from huggingface.co (redirected to its CDN), Kokoro from
the kokoro-onnx GitHub release (github.com, redirected to release-assets.githubusercontent.com).

The cache is $XDG_CACHE_HOME/shh-code/voice (default ~/.cache/shh-code/voice): a 0700 directory of
0600 files. A download streams (httpx) into a fresh temp file in that directory, is hashed on the way, and
is renamed into place only when the hash matches; a failed or refused download leaves nothing behind.

Incognito (ModelStore(incognito=True)) only reads: no download, no directory created, nothing deleted.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .base import ModelError

HF = "https://huggingface.co"
GITHUB = "https://github.com"
WHISPER_REPO = "ggerganov/whisper.cpp"
PIPER_REPO = "rhasspy/piper-voices"
KOKORO_REPO = "thewh1teagle/kokoro-onnx"  # a GitHub repository: its release assets, not Hugging Face
KOKORO_RELEASE = "model-files-v1.0"  # the release tag; a tag can be moved, the SHA-256 pins cannot

# HF repo -> the revision the URLs use. "main" until scripts/pin_voice_models.py --write pins a commit; the
# SHA-256 pins hold the files to fixed contents either way, so a changed upstream file is refused, not used.
REVISIONS: dict[str, str] = {
    WHISPER_REPO: "main",
    PIPER_REPO: "main",
}

# file name -> SHA-256 of its contents. Written by scripts/pin_voice_models.py --write; None: not pinned yet,
# so the file is neither downloaded nor loaded.
PINS: dict[str, str | None] = {
    "ggml-base.en.bin": "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
    "ggml-base.bin": None,
    "ggml-small.bin": None,
    "en_US-lessac-medium.onnx": "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f",
    "en_US-lessac-medium.onnx.json": "efe19c417bed055f2d69908248c6ba650fa135bc868b0e6abb3da181dab690a0",
    "en_US-amy-medium.onnx": None,
    "en_US-amy-medium.onnx.json": None,
    "en_GB-alan-medium.onnx": None,
    "en_GB-alan-medium.onnx.json": None,
    "kokoro-v1.0.int8.onnx": "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    "kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}

NOT_PINNED = ("its SHA-256 checksum is not pinned yet, so it is neither downloaded nor loaded; run "
              "scripts/pin_voice_models.py --write on a networked machine (it checks the publishers' own "
              "checksums first) and reinstall")
CHUNK = 1 << 16
MAX_BYTES = 2 << 30  # no model here comes near this; a server that sends more is cut off


class PinMismatch(ModelError):
    """A model file (in the cache or just downloaded) is not the one pinned: refused, never a reason to fall
    back to something else quietly."""


@dataclass(frozen=True)
class ModelFile:
    name: str  # file name in the cache, and the key into PINS
    repo: str
    path: str  # path inside the repo, or the asset name of a GitHub release
    size: int | None = None  # published size in bytes (Piper's voices.json, the GitHub release); enforced
    # independent published checksums, used only by scripts/pin_voice_models.py before it pins SHA-256
    sha1: str | None = None
    md5: str | None = None
    release: str | None = None  # a GitHub release tag: the file is that release's asset `path`

    @property
    def sha256(self) -> str | None:
        return PINS.get(self.name)

    @property
    def url(self) -> str:
        if self.release is not None:
            return f"{GITHUB}/{self.repo}/releases/download/{self.release}/{self.path}"
        return f"{HF}/{self.repo}/resolve/{REVISIONS[self.repo]}/{self.path}"


def _whisper(name: str, sha1: str) -> ModelFile:
    return ModelFile(name, WHISPER_REPO, name, sha1=sha1)


def _piper(lang: str, speaker: str, quality: str, onnx: tuple[int, str], config: tuple[int, str]):
    family = lang.split("_")[0]
    base = f"{lang}-{speaker}-{quality}"
    folder = f"{family}/{lang}/{speaker}/{quality}"
    return (ModelFile(f"{base}.onnx", PIPER_REPO, f"{folder}/{base}.onnx", size=onnx[0], md5=onnx[1]),
            ModelFile(f"{base}.onnx.json", PIPER_REPO, f"{folder}/{base}.onnx.json", size=config[0], md5=config[1]))


# voice.stt_model -> the ggml file (SHA-1 from the whisper.cpp models README)
STT_MODELS: dict[str, ModelFile] = {
    "base.en": _whisper("ggml-base.en.bin", "137c40403d78fd54d454da0f9bd998f78703390c"),
    "base": _whisper("ggml-base.bin", "465707469ff3a37a2b9b8d8f89f2f99de7299dac"),
    "small": _whisper("ggml-small.bin", "55356645c2b361a969dfd0ef2c5a50d530afd8d5"),
}
DEFAULT_STT = "base.en"

# voice.tts_voice -> (model, config) (MD5 and size from Piper's voices.json, as bundled by wyoming-piper)
TTS_VOICES: dict[str, tuple[ModelFile, ModelFile]] = {
    "en_US-lessac-medium": _piper("en_US", "lessac", "medium", (63201294, "2fc642b535197b6305c7c8f92dc8b24f"),
                                  (4885, "c1f2b7bddefe113f3255ff9ef234cfd3")),
    "en_US-amy-medium": _piper("en_US", "amy", "medium", (63201294, "778d28aeb95fcdf8a882344d9df142fc"),
                               (4882, "7f37dadb26340c90ebc8088e0b252310")),
    "en_GB-alan-medium": _piper("en_GB", "alan", "medium", (63201294, "8f6b35eeb8ef6269021c6cb6d2414c9b"),
                                (4888, "b11d9afd0a8f5372c42a52fbd6e021d4")),
}
DEFAULT_VOICE = "en_US-lessac-medium"  # Piper's


def _kokoro(name: str, size: int) -> ModelFile:
    return ModelFile(name, KOKORO_REPO, name, size=size, release=KOKORO_RELEASE)


# voice.kokoro_model -> the ONNX export (sizes from the GitHub release). int8 is the default: a quarter of the
# size and a little faster on the CPU, and in a spectral comparison it was as close to the full-precision model
# as the fp16 export (half the distance between two different Kokoro speakers); "full" is the fp32 original.
KOKORO_MODELS: dict[str, ModelFile] = {
    "int8": _kokoro("kokoro-v1.0.int8.onnx", 92361271),
    "full": _kokoro("kokoro-v1.0.onnx", 325532387),
}
DEFAULT_KOKORO_MODEL = "int8"
KOKORO_VOICES_FILE = _kokoro("voices-v1.0.bin", 28214398)  # every voice's style vectors, one npz archive
# the voices in voices-v1.0.bin; the first letter is the language (KOKORO_LANGS), the second f or m
KOKORO_VOICES = (
    "af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky am_adam "
    "am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa bf_alice bf_emma bf_isabella bf_lily "
    "bm_daniel bm_fable bm_george bm_lewis ef_dora em_alex em_santa ff_siwis hf_alpha hf_beta hm_omega hm_psi "
    "if_sara im_nicola jf_alpha jf_gongitsune jf_nezumi jf_tebukuro jm_kumo pf_dora pm_alex pm_santa zf_xiaobei "
    "zf_xiaoni zf_xiaoxiao zf_xiaoyi zm_yunjian zm_yunxi zm_yunxia zm_yunyang").split()
DEFAULT_KOKORO_VOICE = "af_heart"
# the espeak-ng language each voice's text is phonemized in
KOKORO_LANGS = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "j": "ja",
                "p": "pt-br", "z": "cmn"}

TTS_BACKENDS = ("kokoro", "piper", "say")
DEFAULT_TTS = "kokoro"


def all_files() -> list[ModelFile]:
    return [*STT_MODELS.values(), *(f for pair in TTS_VOICES.values() for f in pair), *KOKORO_MODELS.values(),
            KOKORO_VOICES_FILE]


def files_for(stt_model: str, tts_voice: str) -> list[ModelFile]:
    """The whisper model and a Piper voice."""
    return [STT_MODELS[stt_model], *TTS_VOICES[tts_voice]]


def tts_files(tts: str, voice: str | None = None, kokoro_model: str = DEFAULT_KOKORO_MODEL) -> list[ModelFile]:
    """The files the text-to-speech backend `tts` loads (none for macOS say)."""
    if tts == "kokoro":
        return [KOKORO_MODELS[kokoro_model], KOKORO_VOICES_FILE]
    if tts == "piper":
        return list(TTS_VOICES[voice or DEFAULT_VOICE])
    return []


def cache_dir() -> Path:
    from ..paths import cache_dir as app_cache

    return app_cache() / "voice"


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def sha256_fd(fd: int) -> str:
    h = hashlib.sha256()
    while block := os.read(fd, CHUNK):
        h.update(block)
    return h.hexdigest()


def identity(st: os.stat_result) -> tuple[int, int, int, int]:
    """What must not change between hashing a model file and the engine having loaded it."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


class MissingModel(ModelError):
    """The model file is not in the cache."""


# A fetch opens a URL and yields its body in blocks; the first item is the announced size (or None).
Fetch = Callable[[str], Iterator]
Progress = Callable[[str, int, int | None], None]  # (file name, bytes so far, total or None)


MAX_REDIRECTS = 10


def httpx_fetch(url: str, *, transport=None) -> Iterator:
    """GET `url` and yield its announced size, then the body in blocks. Redirects (Hugging Face sends file
    downloads to its CDN) are followed by hand, and only to https URLs."""
    import httpx

    if not url.startswith("https://"):
        raise ModelError(f"refusing to download over anything but https: {url}")
    with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(30.0, read=120.0), transport=transport) as client:
        for _ in range(MAX_REDIRECTS + 1):
            with client.stream("GET", url) as r:
                if r.is_redirect:
                    target = r.url.join(r.headers.get("location", ""))
                    if target.scheme != "https":
                        raise ModelError(f"downloading {url} failed: redirected to a non-https URL ({target})")
                    url = str(target)
                    continue
                if r.status_code != 200:
                    raise ModelError(f"downloading {url} failed: HTTP {r.status_code}")
                length = r.headers.get("content-length")
                yield int(length) if length and length.isdigit() else None
                yield from r.iter_bytes(CHUNK)
                return
        raise ModelError(f"downloading {url} failed: more than {MAX_REDIRECTS} redirects")


class ModelStore:
    def __init__(self, root: Path | None = None, *, incognito: bool = False, fetch: Fetch | None = None) -> None:
        self.root = Path(root) if root is not None else cache_dir()
        self.incognito = incognito
        self.fetch = fetch or httpx_fetch
        self._seen: dict[Path, tuple[int, int, int, int]] = {}  # identity of each file when it was hashed

    def path(self, f: ModelFile) -> Path:
        return self.root / f.name

    def verified(self, f: ModelFile) -> Path:
        """The path of `f` after hashing it now and matching its pin. Raises MissingModel or ModelError; a file
        that does not match is deleted (kept, but still refused, in incognito)."""
        if f.sha256 is None:
            raise ModelError(f"{f.name}: {NOT_PINNED}")
        self._check_dir()
        p = self.path(f)
        try:
            fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            raise MissingModel(f"{f.name} is not downloaded yet") from None
        except OSError as e:  # ELOOP: a symlink, refused by O_NOFOLLOW
            raise ModelError(f"cannot use {p}: {e.strerror or e} (a model must be a regular file)") from None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ModelError(f"{p} is not a regular file; refusing to use it")
            digest = sha256_fd(fd) if f.size is None or st.st_size == f.size else None
        except OSError as e:
            raise ModelError(f"cannot read {p}: {e.strerror or e}") from None
        finally:
            os.close(fd)
        self._seen[p] = identity(st)
        if digest != f.sha256:
            self._seen.pop(p, None)
            what = "left in place (incognito deletes nothing)" if self.incognito else "deleted"
            if not self.incognito:
                try:
                    os.unlink(p)
                except OSError:
                    what = "could not be deleted"
            got = (f"got {digest[:16]}…, expected {f.sha256[:16]}…" if digest is not None else
                   f"its size is {st.st_size} bytes, the pinned file has {f.size}")
            raise PinMismatch(f"{p} does not match its pinned SHA-256 ({got}); refused, never loaded, and {what}. "
                              + ("" if self.incognito else "The next start downloads it again."))
        return p

    def unchanged(self, paths) -> None:
        """Raise ModelError unless every path is still the very file verified() hashed (same inode, size and
        modification time): call it after the engines have loaded them, to close the gap between the
        check and the load."""
        for p in paths:
            p = Path(p)
            try:
                now = identity(os.stat(p, follow_symlinks=False))
            except OSError as e:
                raise ModelError(f"{p} went away while it was being loaded ({e.strerror or e})") from None
            if self._seen.get(p) != now:
                raise ModelError(f"{p} changed between its checksum check and loading; refused")

    def _check_dir(self) -> None:
        """The cache directory must be ours and private (0700). Read only: never created or fixed here."""
        d = self.root
        try:
            st = os.stat(d, follow_symlinks=False)
        except FileNotFoundError:
            raise MissingModel(f"{d} does not exist yet") from None
        except OSError as e:
            raise ModelError(f"cannot use {d}: {e.strerror or e}") from None
        if not stat.S_ISDIR(st.st_mode):
            raise ModelError(f"{d} is not a directory; refusing to load models from it")
        getuid = getattr(os, "getuid", None)
        if getuid is not None and st.st_uid != getuid():
            raise ModelError(f"{d} is owned by another user; refusing to load models from it")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise ModelError(f"{d} is open to other users (mode {stat.S_IMODE(st.st_mode):o}); refusing to load "
                             f"models from it. `chmod 700 {d}` fixes it")

    def ensure(self, f: ModelFile, progress: Progress | None = None) -> Path:
        """`f` verified, downloading it first if it is missing (never in incognito)."""
        try:
            return self.verified(f)
        except MissingModel:
            if self.incognito:
                raise MissingModel(f"{f.name} is not downloaded, and incognito never downloads; run "
                                   "`shh-code voice --download` once without --incognito") from None
        return self.download(f, progress)

    def download(self, f: ModelFile, progress: Progress | None = None) -> Path:
        if self.incognito:
            raise ModelError("incognito never downloads")
        if f.sha256 is None:
            raise ModelError(f"{f.name}: {NOT_PINNED}")
        d = self._private_dir()
        tmp = d / f".{f.name}.{secrets.token_hex(8)}.part"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
        h = hashlib.sha256()
        done = 0
        try:
            try:
                body = self.fetch(f.url)
                total = next(body)
                for block in body:
                    done += len(block)
                    if done > MAX_BYTES:
                        raise ModelError(f"{f.name}: the server sent more than {MAX_BYTES >> 20} MB; refused")
                    if f.size is not None and done > f.size:
                        raise PinMismatch(f"the download of {f.name} is larger than the pinned file ({f.size} "
                                          "bytes); refused and deleted")
                    h.update(block)
                    os.write(fd, block)
                    if progress is not None:
                        progress(f.name, done, total)
                os.fsync(fd)
            finally:
                os.close(fd)
            digest = h.hexdigest()
            if digest != f.sha256:
                raise PinMismatch(f"the download of {f.name} does not match its pinned SHA-256 (got {digest[:16]}…, "
                                  f"expected {f.sha256[:16]}…); refused and deleted")
            os.replace(tmp, self.path(f))
        except BaseException as e:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            if isinstance(e, OSError):
                raise ModelError(f"downloading {f.name} failed: {e.strerror or e}") from None
            if isinstance(e, ModelError) or not isinstance(e, Exception):
                raise
            raise ModelError(f"downloading {f.name} failed: {e}") from None  # httpx errors and the like
        _fsync_dir(d)
        return self.verified(f)  # hashed once more, from the file now in place, so unchanged() can vouch for it

    def _private_dir(self) -> Path:
        d = self.root
        try:
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = os.stat(d, follow_symlinks=False)
        except OSError as e:
            raise ModelError(f"cannot create {d}: {e.strerror or e}") from None
        if not stat.S_ISDIR(st.st_mode):
            raise ModelError(f"{d} is not a directory")
        getuid = getattr(os, "getuid", None)
        if getuid is not None and st.st_uid != getuid():
            raise ModelError(f"{d} is owned by another user")
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.chmod(d, 0o700)
        return d


def _fsync_dir(d: Path) -> None:
    try:
        dfd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
