"""The interactive startup printout, laid out in blocks under the logo:

    shh-code 0.5.0 · glm-5-3 · code mode · incognito

    ✓ verified  glm-5-3 · AMD Turin + 4× NVIDIA GH100 · v0.0.7 (latest)
                14/14 checks in 4.2s · /attest for details
    Not covered: what the code does inside, GPU-to-GPU links, proof to others, which enclave you get; see /attest

    • a warning or notice, one per item, wrapped with a hanging indent

    project   ~/proj (git)
    sandbox   bwrap · writes in project only · network asks · unsandboxed asks
    ...

    /help commands · Esc stops a reply · Ctrl-D exits

The header names the version, the model, the mode and incognito or sealed. The verdict is one line (green, or
yellow "(previous release)" when not on the newest listed release) with the attested machine and code release, and a dim
summary line under it; the per-check list is for /attest and --verbose. What attestation does not cover is one
yellow line under that (the report's limits_line); /attest lists each item. The settings block has its labels
in a dim column and only the rows that mean something for the run.

A failed attestation is not laid out here: every check and every limit is printed in full, and there is no
settings block. -p prints none of this (cli.py keeps its plain lines on stderr).

Everything is built as rows of (text, style) segments, so the layout can be tested without a terminal and the
UI only sanitises, colours and writes them (UI.rows). Below NARROW columns the summary goes under the verdict and
long values are cut with an ellipsis; nothing wraps in the middle of a label. Without UTF-8 the glyphs are ASCII.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field

from rich.cells import cell_len

from .ui import Bold, Marked, emph, unmark

Segment = tuple[str, "str | None"]  # (text, style); None is the normal colour
Row = list[Segment]

NARROW = 70  # below this many columns: the summary under the verdict, long values cut
INDENT = "  "
POINTER = "/attest for details"
LIMITS_HEAD = "Not covered"  # /attest's list of what the attestation does not cover, in plain words
LIMITS_DETAIL = "Full technical detail: SECURITY.md"
# the settings rows in this order, whatever order startup finds them out in; other labels go last
ORDER = ("project", "add-dir", "tools", "effort", "sandbox", "memory", "web", "rules", "saving")
PATH_ROWS = ("project", "add-dir")  # cut at the start, so the directory's own name stays
LIST_ROWS = ("add-dir", "tools", "rules")  # lists: their items joined with commas, not the separator


@dataclass(frozen=True)
class Glyphs:
    check: str
    sep: str
    more: str
    times: str
    bullet: str


UTF8 = Glyphs("✓", " · ", "…", "×", "•")
ASCII = Glyphs("ok", " - ", "...", "x", "*")


def glyphs(utf8: bool) -> Glyphs:
    return UTF8 if utf8 else ASCII


@dataclass
class Notice:
    text: str
    tone: str = "yellow"  # "yellow" for a warning, "dim" for a note or hint


@dataclass
class Startup:
    """What the interactive start has to say, collected while it starts: the settings rows and the warnings
    and notices, printed together once the session is ready (cli.py). `header` holds the parts after the
    version (model, mode, incognito or sealed)."""
    rows: list[tuple[str, list[str]]] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    logo: bool = False  # the logo is on screen above the banner (a blank line then sets the header apart)

    def row(self, label: str, *parts: str) -> None:
        """A settings row; a second row with the same label replaces the first, in its place."""
        for n, (have, _) in enumerate(self.rows):
            if have == label:
                self.rows[n] = (label, list(parts))
                return
        self.rows.append((label, list(parts)))

    def notice(self, text: str, tone: str = "yellow") -> None:
        if text:
            self.notices.append(Notice(text, tone))

    def take_notices(self) -> list[Notice]:
        out, self.notices = self.notices, []
        return out


# ---------------------------------------------------------------- the verdict


@dataclass
class Verdict:
    model: str
    cpu: str  # "AMD Turin", "Intel TDX", or the platform or provider when nothing more is known
    gpus: int
    gpu_model: str
    release: str  # the code release tag ("v0.0.7"), "" when the backend names none
    previous: bool  # the code release is not the newest listed one
    grace: bool  # anything (code or platform endorsements) runs a release other than the newest listed one
    grace_detail: str  # those lines, joined
    passed: int
    total: int
    seconds: float | None
    extras: list[str] = field(default_factory=list)  # more summary parts ("re-attests every request")
    older_detail: str = ""  # the older releases still listed, joined ("" when none)
    withdrawn_detail: str = ""  # the withdrawn releases the user accepted this session, joined ("" when none)

    def machine(self, g: Glyphs) -> str:
        if not self.gpus:
            return self.cpu
        gpu = f"NVIDIA {self.gpu_model}" if self.gpu_model else "NVIDIA GPU"
        return f"{self.cpu} + {self.gpus}{g.times} {gpu}"


def verdict_of(report, seconds: float | None = None, *, reattest: bool = False) -> Verdict:
    """The verdict's facts from an attestation report (backends.base.AttestationReport)."""
    audit = dict(getattr(report, "audit", None) or {})
    release = str(audit.get("release") or "")
    repo, _, tag = release.rpartition("@")
    grace_text = str(audit.get("release_grace") or "")
    warned = any(c.ok and getattr(c, "warn", False) for c in report.checks)
    cpu = str(audit.get("cpu") or audit.get("platform") or report.provider or "")
    gpus = audit.get("gpus")
    gpus = gpus if isinstance(gpus, int) and not isinstance(gpus, bool) else 0
    return Verdict(model=report.model, cpu=cpu, gpus=gpus, gpu_model=str(audit.get("gpu_model") or ""),
                   release=tag, previous=bool(repo) and f"{repo}: " in grace_text, grace=bool(grace_text) or warned,
                   grace_detail=grace_text, passed=sum(1 for c in report.checks if c.ok), total=len(report.checks),
                   seconds=seconds, extras=["re-attests every request"] if reattest else [],
                   older_detail=str(audit.get("release_older") or ""),
                   withdrawn_detail=str(audit.get("withdrawn") or ""))


def grace_short(detail: str) -> str:
    """The summary's word for a release other than the newest listed one."""
    return "withdrawn release" if "withdrawn" in detail else "older release"


def emphasize(text: str, words) -> Marked:
    """`text` with each whole occurrence of `words` in bold (ui.emph): our choice of what stands out in an
    attestation line (the hardware, the release tag, "AEAD-bound"); the text itself is sanitised as always."""
    words = sorted({w for w in words if w}, key=len, reverse=True)
    if not words:
        return emph(text)
    pattern = re.compile(r"(?<![\w.-])(" + "|".join(map(re.escape, words)) + r")(?![\w])")
    parts: list[str] = []
    pos = 0
    for m in pattern.finditer(text):
        parts += [text[pos:m.start()], Bold(m.group(1))]
        pos = m.end()
    return emph(*parts, text[pos:])


ALWAYS_BOLD = ("AEAD-bound", "end-to-end encrypted")


def attestation_words(report) -> list[str]:
    """What stands out in /attest's lines for this report: the platform, the GPUs and their confidential-computing
    mode, the release tag."""
    audit = dict(getattr(report, "audit", None) or {})
    words = [*ALWAYS_BOLD, str(audit.get("platform") or ""), str(audit.get("cpu") or ""),
             str(audit.get("gpu_model") or ""), str(audit.get("gpu_mode") or "")]
    gpus = audit.get("gpus")
    if isinstance(gpus, int) and not isinstance(gpus, bool) and gpus:
        words += [f"{gpus} NVIDIA GPU(s)", f"{gpus} GPU(s)", f"{gpus} NVIDIA GPU{'' if gpus == 1 else 's'}"]
    release = str(audit.get("release") or "")
    if "@" in release:
        words.append(release.rpartition("@")[2])
    return words


def check_tone(c) -> str | None:
    """The ✓ colour of a passed check: yellow only for a withdrawn release the user chose to continue with. An
    older release that is still listed passed in full, so it is green like the rest."""
    return "yellow" if c.ok and getattr(c, "warn", False) and c.name == "withdrawn release" else None


def verdict_rows(v: Verdict, g: Glyphs, width: int | None) -> list[Row]:
    """The verdict line (with its facts) and the dim summary under it. Green and bold when the attestation
    passed; yellow only when a withdrawn release was accepted at the user's answer. An older release that is
    still listed is noted dim in the summary. The hardware and the release tag are bold."""
    withdrawn = bool(v.withdrawn_detail)
    tone = "yellow+bold" if withdrawn else "green+bold"
    head = f"{g.check} verified" + (" (withdrawn release)" if withdrawn else "")
    release = (emph(Bold(v.release), f" ({'older' if v.previous else 'latest'})") if v.release else "")
    facts = [x for x in (v.model, emph(Bold(v.machine(g))), release) if x]
    checks = f"{v.passed}/{v.total} checks" + (f" in {v.seconds:.1f}s" if v.seconds is not None else "")
    summary = [checks, *v.extras, *([grace_short(v.grace_detail)] if v.grace else []),
               POINTER]
    narrow = width is not None and width < NARROW
    # the facts start two cells after "✓ verified" ("ok verified" in ASCII); a longer head stands alone
    col = 4 if narrow else cell_len(f"{INDENT}{g.check} verified") + 2
    rows: list[Row] = []
    lead = INDENT + head
    if not narrow and cell_len(lead) + 2 <= col:
        lead_row: Row = [(INDENT, None), (head, tone), (" " * (col - cell_len(lead)), None)]
        lines = flow(facts, g, width, col)
        rows.append(lead_row + _parts(lines[0], g, None))
        rows += [[(" " * col, None), *_parts(ln, g, None)] for ln in lines[1:]]
    else:
        rows.append([(INDENT, None), (head, tone)])
        rows += [[(" " * col, None), *_parts(ln, g, None)] for ln in flow(facts, g, width, col)]
    rows += [[(" " * col, None), *_parts(ln, g, "dim")] for ln in flow(summary, g, width, col)]
    return rows


def limits_line_rows(text: str, width: int | None) -> list[Row]:
    """The one-line summary of what the attestation does not cover (it points to /attest, which lists each
    item), in yellow under the verdict; wrapped when the terminal is too narrow for it."""
    from .ui import _wrap_cells

    if not text:
        return []
    room = width - cell_len(INDENT) if width is not None else None
    lines = _wrap_cells(text, room) if room is not None and room >= 20 else [text]
    return [[(INDENT, None), (ln, "yellow")] for ln in lines]


# ---------------------------------------------------------------- notices, settings, hint


def notice_rows(notices: list[Notice], g: Glyphs, width: int | None) -> list[Row]:
    rows: list[Row] = []
    for n in notices:
        rows += hanging(INDENT, g.bullet, n.text, width, n.tone)
    return rows


def settings_rows(rows: list[tuple[str, list[str]]], g: Glyphs, width: int | None) -> list[Row]:
    """The label column (dim) and the values (normal colour). A value is its parts joined by the separator,
    flowed onto more lines at the value column when wide, cut with an ellipsis when narrow."""
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: ORDER.index(r[0]) if r[0] in ORDER else len(ORDER))
    label_w = max(cell_len(label) for label, _ in rows) + 3
    col = len(INDENT) + label_w
    out: list[Row] = []
    narrow = width is not None and width < NARROW
    for label, parts in rows:
        lead: Row = [(INDENT, None), (label, "dim"), (" " * (label_w - cell_len(label)), None)]
        tail = label in PATH_ROWS
        sep = ", " if label in LIST_ROWS else g.sep
        if narrow:
            text = fit(sep.join(parts), max(width - col, 1) if width else None, g, tail=tail)
            out.append(lead + [(text, None)])
            continue
        lines = flow(parts, g, width, col, tail=tail, sep=sep)
        body = [_parts(ln, g, None, sep) for ln in lines]
        if sep == ", ":  # a list broken across lines keeps its comma at the end of the line
            for r in body[:-1]:
                r.append((",", "dim"))
        out.append(lead + body[0])
        out += [[(" " * col, None), *r] for r in body[1:]]
    return out


def header_row(version: str, parts: list[str], g: Glyphs) -> Row:
    row: Row = [(INDENT, None), (f"shh-code {version}", "bold")]
    for p in parts:
        row += [(g.sep, "dim"), (p, None)]
    return row


def hint(esc: bool, g: Glyphs) -> str:
    """The REPL's first line (dim)."""
    stop = "Esc stops a reply" if esc else "Ctrl-C stops a reply"
    return INDENT + g.sep.join(("/help commands", stop, "Ctrl-D exits"))


def plain(rows: list[Row]) -> str:
    """The rows as plain text, one line each (for tests and logs)."""
    return "".join(unmark("".join(t for t, _ in r)).rstrip() + "\n" for r in rows)


# ---------------------------------------------------------------- layout helpers


def fit(text: str, room: int | None, g: Glyphs, *, tail: bool = False) -> str:
    """`text` cut to `room` cells with the ellipsis at the end, or at the start with `tail` (a path, whose end
    matters most); unchanged when it fits or room is None."""
    if room is None or cell_len(text) <= room:
        return text
    keep = max(room - cell_len(g.more), 0)
    out, used = "", 0
    for ch in (reversed(text) if tail else text):
        w = cell_len(ch)
        if used + w > keep:
            break
        out += ch
        used += w
    cut = g.more + out[::-1].lstrip() if tail else out.rstrip() + g.more
    return Marked(cut) if isinstance(text, Marked) else cut  # still sanitised; a cut-off bold part ends with it


def flow(parts: list[str], g: Glyphs, width: int | None, col: int, *, tail: bool = False,
         sep: str | None = None) -> list[list[str]]:
    """The parts in lines of at most width - col cells, joined by `sep` (the separator glyph by default) and
    broken only between parts, the trailing comma of a list kept on the line; a part that does not fit a line
    on its own is cut. No width: one line."""
    sep = g.sep if sep is None else sep
    parts = [p for p in parts if p]
    if not parts:
        return [[]]
    if width is None:
        return [parts]
    room = max(width - col - (1 if sep == ", " else 0), 8)
    lines: list[list[str]] = [[]]
    used = 0
    for p in parts:
        p = fit(p, room, g, tail=tail)
        need = cell_len(p) + (cell_len(sep) if lines[-1] else 0)
        if lines[-1] and used + need > room:
            lines.append([])
            used, need = 0, cell_len(p)
        lines[-1].append(p)
        used += need
    return lines


def _parts(line: list[str], g: Glyphs, style: str | None, sep: str | None = None) -> Row:
    row: Row = []
    for n, p in enumerate(line):
        if n:
            row.append((g.sep if sep is None else sep, "dim"))
        row.append((p, style))
    return row


def hanging(indent: str, mark: str, text: str, width: int | None, style: str | None) -> list[Row]:
    """`mark` and `text` after `indent`, the text wrapped at the width with its later rows indented under its
    first character."""
    from .ui import _wrap_cells

    col = cell_len(indent) + cell_len(mark) + 1
    room = width - col if width is not None else None
    lines = _wrap_cells(text, room) if room is not None and room >= 20 else [text]
    rows: list[Row] = [[(indent, None), (mark, style), (" ", None), (lines[0], style)]]
    rows += [[(" " * col, None), (ln, style)] for ln in lines[1:]]
    return rows


def width_of(stream) -> int | None:
    """The columns to lay out in (one less than the terminal's, so a full row never wraps), or None when the
    output is not a terminal."""
    try:
        tty = stream.isatty()
    except (AttributeError, ValueError):
        tty = False
    if not tty:
        return None
    return max(shutil.get_terminal_size((80, 24)).columns - 1, 20)
