"""The user documentation (README.md and the pages under docs/ it links to) against the code: every command-line
flag, subcommand, REPL command and exit code the program has is documented, nothing documented is gone, and every
host name in the code is in docs/network.md. All offline; the parsers are built, never run."""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import pytest

from shh_code import cli, commands, memory_cli, sealed, session_cli

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
DOC_PAGES = ("install", "usage", "configuration", "sessions-and-memory", "sandbox", "web", "network", "attestation",
             "models-and-costs", "files-and-keys", "voice", "development")


def _page(name: str) -> str:
    return (ROOT / "docs" / f"{name}.md").read_text()


# the user documentation as one text; docs/PRIVACY-AUDIT.md and docs/mac-acceptance.md are records and checklists,
# not the reference, and may name old flags
DOCS = "\n".join([README, *(_page(n) for n in DOC_PAGES)])

# --flags the docs name that belong to other programs (git, uv, pip, pipx, curl, xcode-select, the voice pin
# script) or are arguments of a REPL command rather than of shh-code
FOREIGN_FLAGS = {
    "--abbrev", "--all", "--branches", "--list", "--exec", "--ext-diff", "--format", "--git-dir", "--glob",
    "--ignore-submodules", "--no-ext-diff", "--no-index", "--no-textconv", "--output", "--pickaxe-", "--remotes",
    "--short", "--sort", "--stat", "--tags", "--textconv", "--work-tree",  # git
    "--editable", "--force-reinstall", "--no-binary", "--python", "--reinstall", "--with",  # uv, pip, pipx
    "--extra", "--generate-hashes", "--locked", "--no-deps", "--python-version", "--require-hashes",
    "--universal",  # uv sync / uv pip compile and pip, for the lock files
    "--unix-socket",  # curl
    "--install",  # xcode-select
    "--save", "--write",  # scripts/pin_voice_models.py
    "--session-only",  # /model NAME --session-only, /effort LEVEL --session-only
    "--user",  # /memory add --user
}


def _options(p: argparse.ArgumentParser) -> set[str]:
    out: set[str] = set()
    for a in p._actions:
        out.update(a.option_strings)
        if isinstance(a, argparse._SubParsersAction):
            for sub in a.choices.values():
                out |= _options(sub)
    return out - {"-h", "--help"}


def _all_options() -> set[str]:
    out: set[str] = set()
    for mode, voice in ((cli.CODE, False), (cli.CHAT, False), (cli.CHAT, True)):
        out |= _options(cli.build_parser(mode, voice))
    out |= _options(session_cli.build_parser()) | _options(memory_cli.build_parser())
    from shh_code import sandbox_check

    assert "--network" in Path(sandbox_check.__file__).read_text()
    return out | {"--check", "--help", "--network"}  # prices_main parses --check and --help by hand; sandbox_check's --network


def _mentioned(flag: str, text: str = DOCS) -> bool:
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", text) is not None


def _section(text: str, title: str, level: str = "## ") -> str:
    start = text.index(level + title)
    nxt = text.find("\n" + level, start + len(level))
    return text[start:nxt if nxt != -1 else len(text)]


def test_every_doc_page_is_linked_from_the_readme():
    for name in DOC_PAGES:
        assert f"](docs/{name}.md)" in README, name


@pytest.mark.parametrize("flag", sorted(_all_options()))
def test_every_flag_is_in_the_docs(flag):
    assert _mentioned(flag), f"{flag} is accepted by the CLI but the docs never mention it"


def test_every_flag_in_the_docs_exists():
    named = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]*)", DOCS))
    gone = named - _all_options() - FOREIGN_FLAGS
    assert not gone, f"the docs name flags the CLI does not accept: {sorted(gone)}"


def test_foreign_flags_are_not_shh_code_flags():
    # if one of these becomes a real flag, it has to come off the list so the check above covers it
    assert not FOREIGN_FLAGS & _all_options()


@pytest.mark.parametrize("parser,actions", [
    (session_cli.build_parser(), ("list", "show", "delete")),
    (memory_cli.build_parser(), ("list", "show", "delete", "export")),
])
def test_every_subcommand_action_is_documented(parser, actions):
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == set(actions), "update this test and the docs together"
    word = parser.prog.split()[-1]
    for action in actions:
        assert re.search(rf"\b{word}\b[^\n]*\b{action}\b", DOCS), f"`shh-code {word} {action}` is not in the docs"


@pytest.mark.parametrize("sub", ["chat", "voice", "sessions", "memory", "prices"])
def test_every_subcommand_is_documented(sub):
    assert f"shh-code {sub}" in DOCS


@pytest.mark.parametrize("name", commands.names())
def test_every_repl_command_is_documented(name):
    assert re.search(r"`" + re.escape(name) + r"(?:[ `])", DOCS), f"{name} is a REPL command the docs lack"


def test_every_documented_repl_command_exists():
    usage = _page("usage")
    part = usage[usage.index("REPL commands:"):usage.index("Ctrl-C cancels the reply in progress")]
    named = set(re.findall(r"`(/[a-z][a-z-]*)", part))
    assert named <= set(commands.names()), f"documented but not a command: {sorted(named - set(commands.names()))}"
    assert set(commands.names()) <= named, f"commands missing from the list: {sorted(set(commands.names()) - named)}"


def test_exit_codes_match_the_help():
    in_help = {int(n) for n in re.findall(r"(?:^\s*|; )(\d+) ", cli.EXIT_CODES_HELP.split(":", 1)[1])}
    table = _section(_page("usage"), "Exit codes", "### ")
    in_docs = {int(n) for n in re.findall(r"^\| (\d+) \|", table, re.M)}
    assert in_help == in_docs == {0, 1, 2, 3, 4, 5, 130, 141}


def test_the_docs_show_the_current_version():
    from shh_code import __version__

    assert f"shh-code {__version__}\n" in _page("usage")  # the banner example
    assert f"shh_code-{__version__}-py3-none-any.whl" in _page("install")
    assert f"## [{__version__}]" in (ROOT / "CHANGELOG.md").read_text()


# ---------------------------------------------------------------------------- hosts

TLD = r"(?:com|dev|sh|network|net|org|io|ai|co|app|internal|local|space)"
HOST = re.compile(r"(?<![\w.*-])(\*\.)?((?:[a-z0-9-]+\.)+" + TLD + r")(?![\w-])")
# host-like strings in the code that are not hosts shh-code needs: examples in the prompt eval and cloud metadata
# names the local fetcher refuses outright
NOT_HOSTS = {
    "docs.example.com", "setup.docs-example.net", "init.sh",  # scripts/prompt_eval.py tasks
    "limits.local",  # local/limits.local.toml, a file in scripts/compaction_eval_long.py
    "example.com",  # the page scripts/live_dogfood.py fetches
    "metadata.google.internal", "instance-data.ec2.internal", "metadata.azure.com",
    "metadata.platformequinix.com", "metadata.tencentyun.com",  # web/localfetch.py blocklist
    "duckduckgo.com",  # web/localsearch.py: the host of DuckDuckGo's /l/?uddg= result links, decoded, never contacted
}
ENCLAVES = "*.tinfoil.containers.tinfoil.dev"


def _host_literals() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    files = [*(ROOT / "src" / "shh_code").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for m in HOST.finditer(node.value):
                    found.setdefault((m.group(1) or "") + m.group(2), set()).add(f.name)
    return found


def test_host_scan_finds_the_known_hosts():
    hosts = _host_literals()
    for h in ("api.github.com", "nras.attestation.nvidia.com", "kdsintf.amd.com", "websearch.tinfoil.sh",
              "api.search.brave.com", "huggingface.co", ENCLAVES):
        assert h in hosts


def test_every_host_in_the_code_is_in_the_network_section():
    section = _page("network")
    missing = []
    for host, where in sorted(_host_literals().items()):
        if host in NOT_HOSTS:
            continue
        if host.endswith(".tinfoil.containers.tinfoil.dev"):
            host = ENCLAVES
        if f"`{host}`" not in section and f"{host}," not in section:
            missing.append(f"{host} ({', '.join(sorted(where))})")
    assert not missing, "hosts in the code that docs/network.md does not list: " + "; ".join(missing)


# names in the code that shh-code never connects to (docs/network.md, "Names that are never contacted"): the
# README's short table leaves them out
NEVER_CONTACTED = {"tinfoil.sh", "token.actions.githubusercontent.com", "pii-filter.tinfoil.sh", "ghcr.io",
                   # identifiers in the config-registry layout's signed statements and bundles (configlayout.py)
                   "registry.tinfoil.sh", "in-toto.io", "slsa.dev", "vnd.dev", "rekor.sigstore.dev"}


def test_the_readme_network_table_covers_every_host_and_agrees_with_the_network_page():
    readme = _section((ROOT / "README.md").read_text(), "Network access")
    page = _page("network")
    never = _section(page, "Names that are never contacted", "### ")
    for name in NEVER_CONTACTED:
        assert f"`{name}`" in never, name
    missing = []
    for host, where in sorted(_host_literals().items()):
        if host in NOT_HOSTS or host in NEVER_CONTACTED:
            continue
        if host.endswith(".tinfoil.containers.tinfoil.dev"):
            host = ENCLAVES
        if f"`{host}`" not in readme:
            missing.append(f"{host} ({', '.join(sorted(where))})")
    assert not missing, "hosts in the code that the README's Network access table leaves out: " + "; ".join(missing)
    for host in re.findall(r"`([a-z0-9*.-]+\.[a-z]+)`", readme):  # nothing in the README the page lacks
        assert f"`{host}`" in page, host
    one_line = re.compile(r"```\n(\*\.tinfoil[^\n]+)\n```")
    assert one_line.search(readme).group(1) == one_line.search(page).group(1)


def test_sealed_hosts_match_the_docs():
    section = _page("network")
    line = re.search(r"```\n(\*\.tinfoil[^\n]+)\n```", section).group(1).split(",")
    assert set(line) - {"websearch.tinfoil.sh"} == set(sealed.ALLOWED_HOSTS)
    table = _section(_page("sessions-and-memory"), "Sealed")
    for host in sealed.ALLOWED_HOSTS:
        assert f"`{host}`" in table


def test_attested_age_examples_are_what_fmt_age_prints():
    from shh_code.attest_cli import fmt_age

    ages = re.findall(r"\(attested ([^)]*) ago\)", DOCS)
    assert ages and all(fmt_age(int(m) * 60 + int(s)) == a
                        for a in ages for m, s in [re.fullmatch(r"(\d+)m (\d+)s", a).groups()])

# ---------------------------------------------------------------- SECURITY.md

SECURITY = ROOT / "SECURITY.md"


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation other than - and _ dropped, spaces to -."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _anchors(text: str) -> set[str]:
    seen: dict[str, int] = {}
    out = set()
    fence = False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        m = None if fence else re.match(r"#{1,6} (.+)", line)
        if m:
            slug = _slug(m.group(1))
            n = seen.get(slug, 0)
            seen[slug] = n + 1
            out.add(slug if n == 0 else f"{slug}-{n}")
    return out


def test_security_md_exists_and_is_linked_from_the_readme():
    text = SECURITY.read_text()
    assert "## Covered" in text and "## Reporting a vulnerability" in text
    top = README[:README.index("\n## ")]  # before the first section: near the start
    assert "[SECURITY.md](SECURITY.md)" in top
    airtight = next(p for p in _page("web").split("\n\n") if "None of this is airtight" in p)
    assert "[SECURITY.md](../SECURITY.md)" in airtight


def test_security_md_links_point_at_real_sections_and_files():
    text = SECURITY.read_text()
    for target, anchor in re.findall(r"\]\(((?!https?:)[^)#]+)(?:#([^)]+))?\)", text):
        assert (ROOT / target).exists(), target
        if anchor:
            assert anchor in _anchors((ROOT / target).read_text()), f"{target}#{anchor}"
    assert "README.md#" not in text  # the details moved to docs/; the README is short


def test_security_md_names_only_modules_that_exist():
    import importlib

    text = SECURITY.read_text()
    pkg = ROOT / "src" / "shh_code"
    for path in re.findall(r"`([\w/]+\.py|[\w]+/)`", text):
        assert (pkg / path).exists(), path
    for dotted in re.findall(r"`((?:tools|scope|sandbox)\.(?!py`)[\w.]+)`", text):
        mod, *attrs = dotted.split(".")
        obj = importlib.import_module(f"shh_code.{mod}")
        for a in attrs:
            obj = getattr(obj, a)


# ---------------------------------------------------------------------------- images and placeholders

def test_readme_images_are_relative_and_live_under_docs_media():
    """GitHub renders a relative image path; MANIFEST.in prunes docs/media, so the archives stay small and the
    image is only checked for in a checkout."""
    images = re.findall(r"!\[([^\]]*)\]\(([^)\s]+)\)", README)
    assert images, "the README shows the demo GIF"
    for alt, target in images:
        assert alt.strip(), target
        assert not re.match(r"^[a-z]+:", target) and target.startswith("docs/media/"), target
        if (ROOT / ".git").exists():
            assert (ROOT / target).is_file(), target
    assert re.search(r"^prune docs/media$", (ROOT / "MANIFEST.in").read_text(), re.M)


def test_funding_and_support_links_have_no_placeholders():
    """The Sponsor button and the README's Support links point at real accounts, not a USERNAME placeholder. A
    commented-out entry may wait for its account to be set up."""
    support = re.sub(r"<!--.*?-->", "", _section(README, "Support"), flags=re.S)
    assert "USERNAME" not in support and "TODO" not in support, support
    funding = ROOT / ".github" / "FUNDING.yml"
    if funding.exists():
        live = [ln for ln in funding.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        assert live
        assert not any("USERNAME" in ln for ln in live), live
