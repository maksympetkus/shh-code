"""The interactive startup printout (banner.py): the verdict line and its summary, the one-line "Not covered"
summary (the list itself is /attest's), the notices block, the aligned settings block, narrow terminals, NO_COLOR and
ASCII; a failed attestation printed in full with no settings; -p left as it was. Offline: the attestation
report is tests/banner_fakes.tinfoil_report, through cli.main in-process and once through a PTY."""
import io
import re

import httpx
import pytest

from banner_fakes import GRACE, NAMES, tinfoil_report
from shh_code import banner, cli
from shh_code.backends.tinfoil import LIMITS, LIMITS_LINE, skipped_lines, unreachable_reason
from shh_code.ui import UI
from test_exit_codes import pty  # noqa: F401  (a fixture)
from test_p11_cli_main import PoolBackend, env  # noqa: F401  (env is a fixture)

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def layout(report, *, width=100, utf8=True, seconds=4.2):
    g = banner.glyphs(utf8)
    return banner.plain(banner.verdict_rows(banner.verdict_of(report, seconds), g, width))


# ---------------------------------------------------------------- the layout itself


def test_strict_verdict_and_summary():
    assert layout(tinfoil_report()) == (
        "  ✓ verified  glm-5-3 · AMD Turin + 4× NVIDIA GB110 · v0.0.7 (latest)\n"
        "              14/14 checks in 4.2s · /attest for details\n")


def test_strict_verdict_is_green_and_the_summary_dim():
    rows = banner.verdict_rows(banner.verdict_of(tinfoil_report(), 4.2), banner.UTF8, 100)
    assert ("✓ verified", "green+bold") in rows[0]
    assert all(style in ("dim", None) for _, style in rows[1]) and ("/attest for details", "dim") in rows[1]
    # the hardware and the release tag are bold (ui.emph marks); plain() drops the marks
    assert "\x0eAMD Turin + 4× NVIDIA GB110\x0f" in [t for t, _ in rows[0]]
    assert "\x0ev0.0.7\x0f (latest)" in [t for t, _ in rows[0]]
    assert "\x0e" not in banner.plain(rows)


def test_older_listed_release_is_green_with_a_dim_note_on_the_summary():
    rows = banner.verdict_rows(banner.verdict_of(tinfoil_report(kind="grace"), 4.2), banner.UTF8, 100)
    assert ("✓ verified", "green+bold") in rows[0] and not any("yellow" in str(s) for r in rows for _, s in r)
    assert banner.plain(rows) == (
        "  ✓ verified  glm-5-3 · AMD Turin + 4× NVIDIA GB110 · v0.0.6 (older)\n"
        "              14/14 checks in 4.2s · older release · /attest for details\n")
    assert ("older release", "dim") in rows[1]


def test_accepted_withdrawn_release_keeps_the_verdict_yellow():
    rows = banner.verdict_rows(banner.verdict_of(tinfoil_report(kind="withdrawn"), 4.2), banner.UTF8, 100)
    assert ("✓ verified (withdrawn release)", "yellow+bold") in rows[0]
    assert "withdrawn release" in banner.plain(rows)


def test_attest_checks_are_green_for_an_older_release_and_bold_where_it_matters(monkeypatch):
    import io

    from shh_code.ui import UI

    class Tty(io.StringIO):
        def isatty(self):
            return True

    out = Tty()
    cli.print_attestation(UI(out=out, err=out, color=True), tinfoil_report(kind="grace"))
    text = out.getvalue()
    assert "\033[33m✓" not in text and "\033[32m✓\033[0m latest release" in text
    for word in ("SEV-SNP", "4 NVIDIA GPU(s)", "v0.0.6", "AEAD-bound"):
        assert f"\033[1m{word}\033[22m" in text, word
    out = Tty()
    cli.print_attestation(UI(out=out, err=out, color=True), tinfoil_report(kind="withdrawn"))
    assert "\033[33m✓\033[0m withdrawn release" in out.getvalue()
    out = io.StringIO()
    cli.print_attestation(UI(out=out, err=out, color=False), tinfoil_report(kind="grace"))
    assert "\033" not in out.getvalue() and "\x0e" not in out.getvalue() and "AEAD-bound" in out.getvalue()


def test_the_not_covered_line_is_one_short_line_and_wraps_to_two_at_most():
    assert len(LIMITS_LINE) <= 110 and LIMITS_LINE.startswith("Not covered: ") and "/attest" in LIMITS_LINE
    rows = banner.limits_line_rows(LIMITS_LINE, 120)
    assert banner.plain(rows) == f"  {LIMITS_LINE}\n" and {s for r in rows for t, s in r if t.strip()} == {"yellow"}
    lines = banner.plain(banner.limits_line_rows(LIMITS_LINE, 70)).splitlines()
    assert len(lines) == 2 and all(ln.startswith("  ") and len(ln) <= 70 for ln in lines)
    assert " ".join(ln.strip() for ln in lines) == LIMITS_LINE


def test_the_limits_are_short_and_plain():
    for lim in LIMITS:
        assert len(lim) <= 220 and lim.count(". ") <= 1, lim
        assert not any(w in lim for w in ("EHBP", "AEAD", "HPKE", "NRAS", "KDS", "TCB", "AES-GCM")), lim


def test_narrow_puts_everything_under_the_verdict():
    text = layout(tinfoil_report(), width=50)
    lines = text.splitlines()
    assert lines[0] == "  ✓ verified"
    assert all(ln.startswith("    ") and len(ln) <= 50 for ln in lines[1:])
    assert "14/14 checks in 4.2s" in text and "v0.0.7 (latest)" in text


def test_ascii_glyphs():
    text = layout(tinfoil_report(), utf8=False)
    assert text == ("  ok verified  glm-5-3 - AMD Turin + 4x NVIDIA GB110 - v0.0.7 (latest)\n"
                    "               14/14 checks in 4.2s - /attest for details\n")
    assert banner.plain(banner.notice_rows([banner.Notice("watch out")], banner.ASCII, None)) == "  * watch out\n"
    assert banner.hint(True, banner.ASCII) == "  /help commands - Esc stops a reply - Ctrl-D exits"
    assert banner.fit("abcdefghij", 6, banner.ASCII) == "abc..."


def test_a_report_without_machine_facts_names_the_provider():
    from shh_code.backends.base import AttestationReport, Check

    r = AttestationReport("fake", "m", "TEST", "", [Check("quote", True)], [])
    assert layout(r, seconds=None) == "  ✓ verified  m · TEST\n              1/1 checks · /attest for details\n"


def test_settings_labels_line_up_in_a_dim_column():
    rows = [("saving", ["off (incognito)"]), ("project", ["~/proj (git)"]), ("rules", ["SHH.md", "sub/SHH.md"]),
            ("memory", ["0 user", "0 project (read-only)"])]
    out = banner.settings_rows(rows, banner.UTF8, 100)
    assert banner.plain(out) == ("  project   ~/proj (git)\n"
                                 "  memory    0 user · 0 project (read-only)\n"
                                 "  rules     SHH.md, sub/SHH.md\n"
                                 "  saving    off (incognito)\n")
    assert all(r[1][1] == "dim" for r in out)
    assert all(style is None for r in out for t, style in r[3:] if t not in (" · ", ", "))


def test_settings_wrap_between_parts_when_wide_and_cut_when_narrow():
    parts = ["search: tinfoil", "fetch: tinfoil, then local", "asks each time"]
    wide = banner.plain(banner.settings_rows([("web", ["a" * 30, "b" * 30, "c" * 10])], banner.UTF8, 72))
    assert wide.splitlines() == [f"  web   {'a' * 30} · {'b' * 30}", f"        {'c' * 10}"]
    narrow = banner.plain(banner.settings_rows([("web", parts), ("project", ["/very/long/path/to/the/proj"])],
                                               banner.UTF8, 30)).splitlines()
    assert narrow[1] == "  web       search: tinfoil ·…"  # project comes first, whatever the order given
    assert narrow[0].startswith("  project   …") and narrow[0].endswith("/to/the/proj")  # a path keeps its end
    assert all(len(ln) <= 30 for ln in narrow)


def test_a_wrapped_list_keeps_its_commas():
    files = [f"dir{n}/SHH.md" for n in range(8)]
    lines = banner.plain(banner.settings_rows([("rules", files)], banner.UTF8, 80)).splitlines()
    assert len(lines) > 1 and all(ln.endswith(",") for ln in lines[:-1])
    assert re.sub(r"\s+", " ", " ".join(lines)).strip() == "rules " + ", ".join(files)


def test_notices_wrap_with_a_hanging_indent():
    text = "warning: " + "word " * 30
    lines = banner.plain(banner.notice_rows([banner.Notice(text.strip())], banner.UTF8, 50)).splitlines()
    assert lines[0].startswith("  • warning:") and all(ln.startswith("    ") and len(ln) <= 50 for ln in lines[1:])


def test_ui_rows_colour_and_no_colour():
    rows = banner.settings_rows([("web", ["off"])], banner.UTF8, None)
    coloured, plain = io.StringIO(), io.StringIO()
    UI(out=coloured, color=True).rows(rows)
    UI(out=plain, color=False).rows(rows)
    assert "\x1b[2mweb\x1b[0m" in coloured.getvalue()
    assert plain.getvalue() == "  web   off\n"


def test_ui_rows_sanitise_what_they_show():
    out = io.StringIO()
    UI(out=out, color=False).rows([[("evil\x1b[2Jname", None)]])
    assert out.getvalue() == "evil\\x1b[2Jname\n"


# ---------------------------------------------------------------- through cli.main


class ReportBackend(PoolBackend):
    def __init__(self, kind="tinfoil", **kw):
        super().__init__(**kw)
        self.kind = kind

    def attest(self, model, phase=None):
        super().attest(model, phase)
        self.last_report = tinfoil_report(model, self.kind)
        return self.last_report


def start(env, capsys, *argv, kind="tinfoil"):
    env.use(ReportBackend(kind))
    code = env.run(*argv, lines=["/exit"])
    out, err = capsys.readouterr()
    return code, out, err


def blocks(out: str) -> list[str]:
    return [b for b in out.split("\n\n") if b.strip()]


def test_strict_startup_has_the_one_line_summary(env, capsys):
    code, out, err = start(env, capsys)
    assert code == cli.EXIT_OK and "✓ document format" not in out + err
    b = blocks(out)
    assert b[0] == "  shh-code " + cli.package_version() + " · m-one · code mode"
    assert b[1].startswith("  ✓ verified  m-one · AMD Turin + 4× NVIDIA GB110 · v0.0.7 (latest)\n")
    assert re.fullmatch(r"\s+14/14 checks in \d+\.\ds · /attest for details", b[1].splitlines()[1])
    assert b[1].splitlines()[2] == f"  {LIMITS_LINE}" and not any(lim in out for lim in LIMITS)
    labels = [ln.split()[0] for ln in b[2].splitlines()]
    assert labels == ["project", "sandbox", "memory", "web", "rules", "saving"]
    assert re.search(r"^  rules +none$", b[2], re.M) and re.search(r"^  saving +on · encrypted", b[2], re.M)
    assert b[3].startswith("  /help commands · ")

    code, again, err = start(env, capsys)
    assert "14/14 checks in" in again and f"  {LIMITS_LINE}" in again  # the same line every run


def test_incognito_shows_the_same_one_line(env, capsys):
    code, out, err = start(env, capsys, "--incognito")
    assert code == cli.EXIT_OK and f"  {LIMITS_LINE}" in out and "/attest for details" in out
    assert blocks(out)[0].endswith("· code mode · incognito")
    assert re.search(r"^  saving +off \(incognito\)$", out, re.M)
    assert re.search(r"^  memory +0 user · 0 project \(read-only\)$", out, re.M)


def test_sealed(env, capsys):
    code, out, err = start(env, capsys, "--sealed")
    assert code == cli.EXIT_OK and f"  {LIMITS_LINE}" in out
    assert blocks(out)[0].endswith("· code mode · sealed")
    assert re.search(r"^  web +off \(sealed\)$", out, re.M) and re.search(r"^  saving +off \(sealed\)$", out, re.M)
    assert re.search(r"^  memory +off \(sealed", out, re.M)
    sandbox = re.search(r"^  sandbox +(.*)$", out, re.M).group(1)
    assert "network never · unsandboxed refused" in sandbox or sandbox.startswith("unavailable")
    assert "sealed: no web tools" not in out  # the header and rows say it


def test_grace_notice_goes_between_the_verdict_and_the_settings(env, capsys):
    code, out, err = start(env, capsys, "--incognito", kind="grace")
    b = blocks(out)
    assert b[1].startswith("  ✓ verified  ") and "(withdrawn" not in b[1] and "older release" in b[1]
    assert b[2] == "  • older release, still listed: " + GRACE
    assert b[3].startswith("  project")


def test_failure_prints_every_check_and_no_settings(env, capsys):
    code, out, err = start(env, capsys, kind="fail")
    assert code == cli.EXIT_VERIFY
    assert all(f"{'✗' if n == 'measurements' else '✓'} {n}:" in out for n in NAMES)
    assert f"{banner.LIMITS_HEAD}\n" in out and all(lim in out for lim in LIMITS) and "ATTESTATION FAILED" in err
    assert banner.LIMITS_DETAIL in out
    assert not re.search(r"^  (project|sandbox|memory|saving) ", out, re.M) and "/help commands" not in out


def test_verbose_adds_the_per_check_list(env, capsys):
    code, out, err = start(env, capsys, "--verbose", "--incognito")
    assert all(f"✓ {n}:" in out for n in NAMES) and "14/14 checks in" in out


class SkippedBackend(ReportBackend):
    def attest(self, model, phase=None):
        report = super().attest(model, phase)
        report.summary[1:1] = skipped_lines({f"h{i}.tinfoil.containers.tinfoil.dev": unreachable_reason(err) for i, err in
                                             enumerate([httpx.ProxyError("502"), httpx.ReadTimeout("x"),
                                                        httpx.ConnectTimeout("x")])})
        return report


@pytest.mark.parametrize("verbose", [False, True])
def test_skipped_hosts_are_a_count_and_the_details_need_verbose(env, capsys, verbose):
    env.use(SkippedBackend())
    code = env.run(*(["--verbose"] if verbose else []), "--incognito", lines=["/exit"])
    out, _ = capsys.readouterr()
    assert code == cli.EXIT_OK and "  • skipped 3 unreachable hosts" in out
    assert ("skipped hosts: couldn't reach h0.tinfoil.containers.tinfoil.dev: blocked by the network or a proxy"
            in out) == verbose
    assert "ProxyError" not in out and "Timeout" not in out


def test_chat_mode_banner(env, capsys):
    code, out, err = start(env, capsys, "chat", "--incognito")
    b = blocks(out)
    assert b[0].endswith("· m-one · chat mode · incognito") and b[1].startswith("  ✓ verified  m-one")
    labels = [ln.split()[0] for ln in b[2].splitlines()]
    assert labels == ["tools", "memory", "web", "saving"] and "chat mode   tools" not in out


def test_warnings_from_startup_go_into_the_notices_block(env, capsys, tmp_path):
    code, out, err = start(env, capsys, "--incognito", "--no-sandbox", "--no-web")
    b = blocks(out)
    assert b[2].startswith("  • warning: the OS sandbox is off (--no-sandbox)") and "warning" not in err
    assert re.search(r"^  sandbox +off \(--no-sandbox\) · Bash runs unsandboxed$", out, re.M)
    assert re.search(r"^  web +off \(--no-web\)$", out, re.M)


def test_add_dir_rows(env, capsys, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (env.project / ".git").mkdir()
    code, out, err = start(env, capsys, "--incognito", "--add-dir", str(other))
    assert re.search(r"^  project +.*proj \(git\)$", out, re.M)
    assert re.search(r"^  add-dir +.*other$", out, re.M)


def test_oneshot_keeps_the_plain_lines_on_stderr(env, capsys):
    env.use(ReportBackend())
    assert env.run("-p", "hi") == cli.EXIT_OK
    out, err = capsys.readouterr()
    assert out == "ok\n"
    assert "backend: tinfoil   model: m-one   provider: Tinfoil" in err and "strict mode: on" in err
    assert all(f"✓ {n}:" in err for n in NAMES) and LIMITS_LINE in err and not any(lim in err for lim in LIMITS)
    assert "verified  " not in err and "/help commands" not in err


def test_no_color_is_plain(env, capsys, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")

    class Tty(io.StringIO):
        def isatty(self):
            return True

    out = Tty()
    monkeypatch.setattr("sys.stdout", out)
    env.use(ReportBackend())
    env.run("--incognito", lines=["/exit"])
    text = out.getvalue()
    assert "✓ verified  m-one" in text and not ANSI.search(text)


# ---------------------------------------------------------------- the real terminal


def test_pty_banner_structure(pty):
    t = pty(conf={"report": "tinfoil"}, rows=80)
    t.pump(lambda s: "/help commands" in s and t.at_prompt())
    lines = t.text().splitlines()
    at = next(i for i, ln in enumerate(lines) if ln.startswith("  shh-code "))
    rest = lines[at:]
    assert rest[0].endswith("· fake-model · code mode") and rest[1] == ""
    assert rest[2].startswith("  ✓ verified  fake-model · AMD Turin + 4× NVIDIA GB110 · v0.0.7 (latest)")
    assert re.fullmatch(r" {14}14/14 checks in \d+\.\ds · /attest for details", rest[3])
    assert rest[4] == f"  {LIMITS_LINE}" and rest[5] == ""
    settings_at = next(i for i, ln in enumerate(rest) if ln.startswith("  project "))
    labels = []
    for ln in rest[settings_at:]:
        if not ln:
            break
        labels.append(ln.split()[0])
    assert labels == ["project", "sandbox", "memory", "web", "rules", "saving"]
    values = {ln[:12].strip(): ln[12:] for ln in rest[settings_at:settings_at + len(labels)]}
    assert all(ln[12] != " " for ln in rest[settings_at:settings_at + len(labels)])  # one value column
    assert values["saving"].startswith("on · ")
    assert any(ln.startswith("  /help commands · Esc stops a reply · Ctrl-D exits") for ln in rest)
    t.send("/exit\r")
    assert t.wait_exit() == 0

    t = pty(conf={"report": "tinfoil"})  # the same ~/.shh: the same one line again
    t.pump(lambda s: "/help commands" in s and t.at_prompt())
    assert LIMITS_LINE in t.text() and "/attest for details" in t.text()
    t.send("/exit\r")
    assert t.wait_exit() == 0


def test_pty_narrow_banner(pty):
    cols = 60
    t = pty("--incognito", conf={"report": "tinfoil"}, cols=cols)
    t.pump(lambda s: "/help commands" in s and t.at_prompt())
    lines = t.text().splitlines()
    at = lines.index("  ✓ verified")
    assert lines[at + 1].startswith("    fake-model · ") and all(len(ln) < cols for ln in lines)
    t.send("/exit\r")
    assert t.wait_exit() == 0
