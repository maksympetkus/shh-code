"""The secure-activity animation on the status line: what is happening, and how far it is protected.

While the model works (sending, waiting, thinking, writing, verifying) or a web call runs, the status line can
show a small animation instead of the plain spinner:

  sealed    a lock and a shimmering strip of "ciphertext": the request goes encrypted to an enclave that was
            attested and whose every reply is checked against that attestation (the Tinfoil model enclave), or
            to the attested Tinfoil websearch enclave.
            "🔒 9f▒c4░e1▓0b thinking 4s · sealed to SEV-SNP enclave (glm-5-3, 4 GPUs)"
  local     no lock and no ciphertext: a plain dot travelling to the right, because the request leaves this
            machine in the clear for the site (a local fetch or local search). "↗ ··•·· fetching locally 2s ·
            the site sees your IP"
  plain     anything else (attesting, no verified session yet): the old spinner and label

The labels are decided from the live state each time the line is drawn (activity_for): "sealed" needs an
attested session whose report passed every check, so a dropped session or a
failed check shows the plain spinner until the enclave has been attested again.

Rendering (render) is pure: it takes the frame number, the width in terminal cells, whether the terminal
takes UTF-8 and whether colour is allowed, so every frame can be tested. Without UTF-8 everything falls back
to ASCII ("[#] 9f:c4.e1-0b thinking 4s - sealed to ..."); without colour (NO_COLOR) the shimmer is left out and
only the characters change. The line never grows past the width: the strip goes first, then the text is cut.
"""
from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass

from .backends.base import SEND, THINK, VERIFY, WAIT, WRITE

SEALED, LOCAL = "sealed", "local"
WEB = "web"  # status phase of a WebSearch/WebFetch network step; detail "<op>:<route>[:<state>]" (webtools.py)

MODEL_VERBS = {SEND: "sending", WAIT: "waiting", THINK: "thinking", WRITE: "writing", VERIFY: "verifying"}
STRIP_PAIRS = 4  # byte groups of two hex digits in the ciphertext strip, a shade mark between groups
STRIP_CELLS = 3 * STRIP_PAIRS - 1  # 11: "9f▒c4░e1▓0b", always ending on a full pair
HEX = "0123456789abcdef"
BLOCKS = "░▒▓"
ASCII_MARKS = ":.-"
LOCK, LOCK_ASCII = "🔒", "[#]"
ARROW, ARROW_ASCII = "↗", "->"
DOTS, DOT, DOTS_ASCII, DOT_ASCII = "·", "•", ".", "o"
TRAVEL = 5  # cells of the local animation's track

DIM, BRIGHT, RESET = "\033[2m", "\033[1m", "\033[0m"
# Faint (SGR 2) grey text is only about 3:1 on white, so where COLORFGBG says the background is light, dim text
# is an explicit grey instead: 242 (#6c6c6c) is 5.3:1 on white. Dark backgrounds, and terminals that report
# nothing, keep SGR 2.
DIM_LIGHT = "\033[38;5;242m"


def light_background(env=None) -> bool:
    """True when COLORFGBG (set by rxvt, Konsole, iTerm2 and others) names a light background colour."""
    env = os.environ if env is None else env
    return env.get("COLORFGBG", "").split(";")[-1] in ("7", "15")


def dim(env=None) -> str:
    """The escape for dim text on this terminal: SGR 2, or DIM_LIGHT on a light background."""
    return DIM_LIGHT if light_background(env) else DIM
GREEN, CYAN = "\033[32m", "\033[36m"
ASCII_FOLD = str.maketrans({"·": "-", "…": "...", "•": "o", "—": "-", "–": "-", "→": "->", "↗": "->",
                            "✓": "ok", "✗": "x"})


@dataclass(frozen=True)
class Activity:
    kind: str  # SEALED | LOCAL
    verb: str  # "thinking", "searching", ...
    text: str  # "sealed to SEV-SNP enclave (glm-5-3, 4 GPUs)"


# ---------------------------------------------------------------- what to show

def model_activity(backend, phase: str, count: int | None = None) -> Activity | None:
    """The model's side of a turn, or None when nothing verified can be claimed (plain spinner)."""
    verb = MODEL_VERBS.get(phase)
    if verb is None or backend is None:
        return None
    if phase == THINK and count:
        verb += f" ({count / 1000:.1f}k chars)" if count >= 1000 else f" ({count} chars)"
    report = getattr(backend, "last_report", None)
    if report is None or not getattr(report, "ok", False) or not getattr(backend, "session_active", False):
        return None
    model = getattr(report, "model", "") or "model"
    audit = getattr(report, "audit", None) or {}
    platform = audit.get("platform") or "TEE"
    gpus = audit.get("gpus")
    where = model + (f", {gpus} GPU{'' if gpus == 1 else 's'}" if isinstance(gpus, int) and gpus > 0 else "")
    return Activity(SEALED, verb, f"sealed to {platform} enclave ({where})")


def web_activity(detail: str) -> Activity | None:
    """A web call's network step. Details come from webtools.py: search:tinfoil (after the enclave verified),
    search:local:<provider>, fetch:tinfoil, fetch:local; anything else (attesting) is plain."""
    op, _, rest = detail.partition(":")
    route, _, extra = rest.partition(":")
    verb = {"search": "searching", "fetch": "fetching"}.get(op)
    if verb is None:
        return None
    if route == "tinfoil":
        if extra:  # "attesting": nothing verified yet, so nothing is claimed
            return None
        what = "query redacted" if op == "search" else "URL not shown"
        return Activity(SEALED, verb, f"via attested websearch enclave · {what}")
    if route == "local":
        who = f"{extra} sees your query and IP" if op == "search" and extra else "the site sees your IP"
        return Activity(LOCAL, f"{verb} locally", who)
    return None


def web_label(detail: str) -> str:
    """The plain label for a web step (animation off, or a step that claims nothing)."""
    op, _, rest = detail.partition(":")
    route, _, state = rest.partition(":")
    noun = "Searching" if op == "search" else "Fetching"
    if route == "tinfoil" and state == "attesting":
        return "Attesting the websearch enclave"
    if route == "tinfoil":
        return f"{noun} via the Tinfoil websearch enclave"
    if route == "local":
        return f"{noun} from this machine"
    return f"{noun} the web"


def activity_for(backend, phase: str, detail: str, count: int | None = None) -> Activity | None:
    if phase == WEB:
        return web_activity(detail)
    return model_activity(backend, phase, count)


# ---------------------------------------------------------------- drawing

def cells(text: str) -> int:
    """Terminal cells `text` takes (wide characters such as the lock count two; escape codes none)."""
    n, i = 0, 0
    while i < len(text):
        ch = text[i]
        if ch == "\033":  # skip a CSI sequence
            j = i + 1
            if j < len(text) and text[j] == "[":
                j += 1
                while j < len(text) and not ("@" <= text[j] <= "~"):
                    j += 1
            i = j + 1
            continue
        if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
            pass
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            n += 2
        else:
            n += 1
        i += 1
    return n


def cut(text: str, width: int, ellipsis: str = "…") -> str:
    """Plain `text` (no escapes) cut to `width` cells, ending in `ellipsis` when it was cut."""
    if cells(text) <= width:
        return text
    room = max(0, width - cells(ellipsis))
    out, used = [], 0
    for ch in text:
        w = cells(ch)
        if used + w > room:
            break
        out.append(ch)
        used += w
    return "".join(out) + (ellipsis if width >= cells(ellipsis) else "")


def fold_ascii(text: str) -> str:
    """ASCII stand-ins for the few non-ASCII characters the status line uses; anything else becomes '?'."""
    return text.translate(ASCII_FOLD).encode("ascii", "replace").decode("ascii")


def _rand(frame: int, i: int) -> int:
    """A small deterministic hash: the same frame always draws the same strip (testable), frames differ."""
    x = (frame * 2654435761 + i * 40503 + 0x9E3779B9) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return x


def strip_cells(n: int) -> int:
    """The longest strip of complete groups (two hex digits, a mark between groups) that fits in n cells, and
    at least one group: 10 becomes 8 ("9f▒c4░e1"), never a strip ending on a lone digit."""
    return 3 * max(1, (n + 1) // 3) - 1


def cipher_strip(frame: int, n: int = STRIP_CELLS, *, utf8: bool = True) -> str:
    """'Ciphertext' of at most n cells (rounded down to whole groups, see strip_cells): pairs of hex digits
    with a block shade between them (ASCII: ':' '.' '-'), so it always ends on a full pair."""
    marks = BLOCKS if utf8 else ASCII_MARKS
    out = []
    for i in range(strip_cells(n)):
        r = _rand((frame + 2 * i) // 3, i)  # each cell changes every third frame, staggered: a shimmer, not noise
        out.append(marks[r % len(marks)] if i % 3 == 2 else HEX[r % 16])
    return "".join(out)


def _shimmer(strip: str, frame: int) -> str:
    """Colour the strip: a bright band two cells wide sweeps across a dim green strip."""
    pos = frame % (len(strip) + 4) - 2
    out = []
    for i, ch in enumerate(strip):
        out.append((BRIGHT + GREEN if abs(i - pos) <= 1 else DIM + GREEN) + ch + RESET)
    return "".join(out)


def travel(frame: int, *, utf8: bool = True) -> str:
    """The local animation: one dot moving along a short track ('··•··')."""
    dots, dot = (DOTS, DOT) if utf8 else (DOTS_ASCII, DOT_ASCII)
    pos = frame % TRAVEL
    return "".join(dot if i == pos else dots for i in range(TRAVEL))


def render(act: Activity, frame: int, width: int, *, elapsed: str = "", utf8: bool = True, color: bool = True,
           still: bool = False) -> tuple[str, int]:
    """(the line, its width in cells) for one frame of `act`, never wider than `width` cells.

    still=True draws a frozen frame (animations off): the same glyphs every time, so nothing moves."""
    frame = 0 if still else frame
    head_text = f"{act.verb} {elapsed}".rstrip()
    sep = " · " if utf8 else " - "
    body = act.text if utf8 else fold_ascii(act.text)
    if act.kind == LOCAL:
        glyph = ARROW if utf8 else ARROW_ASCII
        anim = travel(frame, utf8=utf8)
    else:
        glyph = LOCK if utf8 else LOCK_ASCII
        anim = cipher_strip(frame, utf8=utf8)
    if not utf8:
        head_text = fold_ascii(head_text)
    # what fits: glyph, strip, verb + timer, then as much of the text as there is room for
    full_prefix = f"{glyph} {anim} "
    if cells(full_prefix) + cells(head_text) + 8 > width:  # too narrow for the strip: keep the glyph only
        anim = ""
        full_prefix = f"{glyph} "
    if cells(full_prefix) + cells(head_text) > width:
        plain = cut(full_prefix + head_text, width, "…" if utf8 else ".")
        return plain, cells(plain)
    room = width - cells(full_prefix) - cells(head_text) - cells(sep)
    tail = cut(body, room, "…" if utf8 else "...") if room >= 4 else ""
    plain_len = cells(full_prefix) + cells(head_text) + (cells(sep) + cells(tail) if tail else 0)
    if not color:
        return full_prefix + head_text + (sep + tail if tail else ""), plain_len
    tone = {SEALED: GREEN, LOCAL: CYAN}[act.kind]
    styled_anim = _shimmer(anim, frame) if anim and act.kind != LOCAL else (dim() + anim + RESET if anim else "")
    line = (tone + glyph + RESET + " " + (styled_anim + " " if anim else "") + dim() + head_text
            + (sep + RESET + tone + tail + RESET if tail else RESET))
    return line, plain_len
