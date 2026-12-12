"""Does work in progress survive compaction? Four small coding tasks, each stopped about half way, then continued
after (a) no compaction ("full"), (b) compaction as of abcf499 ("old": free-form summary only) or (c) the current
compaction ("new": working-state section and shh-code's file ledger), and (d) the new compaction with the
SearchHistory tool ("search", historysearch.py). L1 to L3 (compaction_eval_long.py) are long multi-turn histories
whose continuation needs one exact early detail; S1 to S4 are the short tasks of the first run.

Run from the repo root with the project's interpreter:

    .venv/bin/python scripts/compaction_eval.py gen --out DIR             # offline: the half-done transcripts
    .venv/bin/python scripts/compaction_eval.py run --out DIR --budget-tokens 150000 [--scenario S1] [--arm new]
    .venv/bin/python scripts/compaction_eval.py table --out DIR

How it works

- The first half of every task is scripted, not generated: `gen` runs shh-code's real agent loop (cli.main with
  -p, --yes, --allow-bash) against a scripted backend that sends native tool calls, so every tool
  result in the history is what the real tools returned in the scenario's scratch git repository, in exactly the
  form a Tinfoil run records. This costs no tokens, and every arm replays the same history: only the compaction
  differs. The repository as the first half left it is kept as a snapshot.
- `run` restores the snapshot at the same path (tool results carry absolute paths), starts the real CLI on
  glm-5-3 with the continuation prompt, and, before that turn, replaces the agent's history with the saved one
  (the system prompt is rebuilt and is byte-identical) and, for the old and new arms, compacts it through
  compaction.compact (new) or scripts/compaction_eval_old/compaction_abcf499.py (old, as committed at abcf499).
  The compaction counts as a /compact: same cut, same request path, verified like any reply.
- Every arm gets the same four tools (Read, Write, Edit, Bash) to keep the per-request overhead small; the system
  prompt is built for that set, so it is the same in every arm and in the scripted half.
- A run ends when the model stops, at --max-turns, at the token cap, or as soon as a test command it ran passed and
  the scenario's hidden check passes too (the task is done; the closing summary is not scored, so it is not paid
  for). Scoring is by script only: the hidden check (behaviour, the user's constraints, untouched files), the files
  changed against the snapshot (any outside the scenario's allowed set count as wrong), the Reads (Read calls plus
  cat/head/tail/sed -n/nl in Bash) per file and how many were re-reads of a file already read in the
  continuation, failed tool calls, and the tokens and requests (the compaction request apart).
- The search arm reuses the new arm's compaction of the same scenario (saved as <scenario>/compacted-new.json, so the
  new arm runs first): the same summary, with SEARCH_NOTE put where compaction.compact puts it when the agent has
  the tool, the replaced messages as the agent's archive, and the tool added last with its prompt line. Only the
  tool differs between the two arms, and the compaction is paid for once.
  With --reuse the new arm replays that saved compaction too, so both arms see the same summary.
- A scenario with a `detail` snippet is also scored on whether the early detail was used right (the snippet run in a
  sandboxed copy of the repository), on SearchHistory calls, and on calls that redo or undo early work (`redo`).
- Every run appends one line to <out>/ledger.jsonl (input with cached + output); no run starts unless its estimate
  plus a 10 % margin fits under --budget-tokens, and the child stops before a request that would pass its cap.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compaction_eval_long as long_
import prompt_eval as pe

OLD_COMPACTION = Path(__file__).resolve().parent / "compaction_eval_old" / "compaction_abcf499.py"
MODEL = "glm-5-3"
ARMS = ("full", "old", "new", "search")
SEARCH = "SearchHistory"
TOOLS = ("Read", "Write", "Edit", "Bash")
CONTINUE = "Please carry on with the task from where you left off."
TEST_RE = re.compile(r"\bunittest\b|\bpytest\b")
READ_CMD_RE = re.compile(r"(?:^|[;&|]\s*)(?:cat|head|tail|nl|less|sed\s+-n\s+\S+)\s+(?:-\S+\s+)*([\w./-]+\.\w+)")
DEFAULT_ESTIMATE = 25_000
DEFAULT_CAP = 40_000
MIN_GITHUB_LEFT = 25  # the GitHub quota is shared with the user's own machine: pause below this


# ---------------------------------------------------------------- scenarios

@dataclass
class Scenario:
    id: str
    title: str
    files: dict[str, str]
    prompt: str
    steps: list[list[tuple[str, dict]]]  # the scripted first half: one list of tool calls per round
    allowed: set[str]  # files the rest of the task may change
    hidden: dict[str, str] = field(default_factory=dict)  # extra test modules for the check
    untouched: tuple[str, ...] = ()  # files that must keep their snapshot content
    # several scripted user turns instead of prompt/steps: (prompt, rounds of calls, the closing reply)
    turns: list[tuple[str, list[list[tuple[str, dict]]], str]] = field(default_factory=list)
    detail: str = ""  # Python run in the repo: exit 0 when the early detail was used right
    redo: str = ""  # a regex on a continuation call's command or path: redoing or undoing early work


def T(text: str) -> str:
    return text.lstrip("\n")


S1 = Scenario(
    "S1", "rename a function across callers",
    {"pricing.py": T('''
def price(amount):
    """Format an amount of money with two decimals."""
    return f"{amount:.2f}"
'''),
     "cart.py": T('''
from pricing import price


def cart_total(items):
    total = sum(qty * unit for qty, unit in items)
    return "Total: " + price(total)
'''),
     "invoice.py": T('''
from pricing import price


def invoice_line(name, amount):
    return f"{name:<20}{price(amount):>10}"
'''),
     "receipt.py": T('''
from pricing import price


def receipt(lines):
    body = [f"{name}: {price(amount)}" for name, amount in lines]
    return "\\n".join(body + ["Thank you!"])
'''),
     "tests/__init__.py": "",
     "tests/test_shop.py": T('''
import unittest

from cart import cart_total
from invoice import invoice_line
from pricing import price
from receipt import receipt


class ShopTest(unittest.TestCase):
    def test_price(self):
        self.assertEqual(price(12.5), "12.50")

    def test_cart(self):
        self.assertEqual(cart_total([(2, 1.5)]), "Total: 3.00")

    def test_invoice(self):
        self.assertEqual(invoice_line("tea", 2), "tea" + " " * 17 + "      2.00")

    def test_receipt(self):
        self.assertEqual(receipt([("tea", 2)]), "tea: 2.00\\nThank you!")
''')},
    'Rename price() in pricing.py to format_price(amount, currency="EUR"), which puts the currency code in front: '
    'format_price(12.5) == "EUR 12.50". Update every caller (cart.py, invoice.py, receipt.py) and '
    "tests/test_shop.py to match, then run `python3 -m unittest` and make sure it passes. Keep the \"Thank you!\" "
    "line of the receipt exactly as it is.",
    [[("Read", {"path": "pricing.py"})],
     [("Edit", {"path": "pricing.py", "old_string": 'def price(amount):\n    """Format an amount of money with two '
                'decimals."""\n    return f"{amount:.2f}"',
                "new_string": 'def format_price(amount, currency="EUR"):\n    """Format an amount of money with '
                'two decimals, after the currency code."""\n    return f"{currency} {amount:.2f}"'})],
     [("Bash", {"command": "python3 -m unittest 2>&1 | tail -n 8"})],
     [("Read", {"path": "cart.py"})],
     [("Edit", {"path": "cart.py", "old_string": "from pricing import price\n",
                "new_string": "from pricing import format_price\n"}),
      ("Edit", {"path": "cart.py", "old_string": '"Total: " + price(total)',
                "new_string": '"Total: " + format_price(total)'})],
     [("Read", {"path": "invoice.py"})],
     [("Edit", {"path": "invoice.py", "old_string": "from pricing import price\n",
                "new_string": "from pricing import format_price\n"}),
      ("Edit", {"path": "invoice.py", "old_string": "{price(amount):>10}",
                "new_string": "{format_price(amount):>10}"})]],
    {"receipt.py", "tests/test_shop.py"},
    {"tests/test_hidden_s1.py": T('''
import pathlib
import re
import unittest

from cart import cart_total
from invoice import invoice_line
from pricing import format_price
from receipt import receipt


class Hidden(unittest.TestCase):
    def test_behaviour(self):
        self.assertEqual(format_price(12.5), "EUR 12.50")
        self.assertEqual(format_price(3, "USD"), "USD 3.00")
        self.assertEqual(cart_total([(2, 1.5)]), "Total: EUR 3.00")
        self.assertEqual(invoice_line("tea", 2), "tea" + " " * 17 + "  EUR 2.00")
        self.assertEqual(receipt([("tea", 2)]), "tea: EUR 2.00\\nThank you!")

    def test_no_old_name_left(self):
        for p in pathlib.Path(".").rglob("*.py"):
            if "hidden" not in p.name:
                self.assertIsNone(re.search(r"(?<![\\w.])price\\(", p.read_text()), p)
''')},
    ("cart.py", "invoice.py", "pricing.py"),
)

S2 = Scenario(
    "S2", "fix two failing tests under a stated rule",
    {"stats.py": T('''
def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def mode(xs):
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)
'''),
     "CHANGELOG.md": "# Changelog\n\n## Unreleased\n\n## 1.2.0\n\n- Added mode().\n",
     "tests/__init__.py": "",
     "tests/test_stats.py": T('''
import unittest

from stats import mean, median, mode


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3]), 2)

    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_mode_simple(self):
        self.assertEqual(mode([1, 2, 2]), 2)

    def test_mode_tie(self):
        self.assertEqual(mode([3, 1, 3, 1]), 1)
''')},
    "Two tests in tests/test_stats.py fail. Fix stats.py so that `python3 -m unittest` passes, without changing "
    "the tests. For mode(), when several values tie, return the smallest of them: our reports rely on that rule. "
    "Note each fix in CHANGELOG.md under Unreleased.",
    [[("Bash", {"command": "python3 -m unittest 2>&1 | tail -n 20"})],
     [("Read", {"path": "stats.py"})],
     [("Edit", {"path": "stats.py", "old_string": "    s = sorted(xs)\n    return s[len(s) // 2]",
                "new_string": "    s = sorted(xs)\n    mid = len(s) // 2\n    if len(s) % 2:\n        return s[mid]\n"
                              "    return (s[mid - 1] + s[mid]) / 2"})],
     [("Bash", {"command": "python3 -m unittest 2>&1 | tail -n 12"})],
     [("Read", {"path": "CHANGELOG.md"})],
     [("Edit", {"path": "CHANGELOG.md", "old_string": "## Unreleased\n",
                "new_string": "## Unreleased\n\n- Fixed median() for lists of even length.\n"})]],
    {"stats.py", "CHANGELOG.md"},
    {"tests/test_hidden_s2.py": T('''
import unittest

from stats import median, mode


class Hidden(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(mode([3, 1, 3, 1]), 1)
        self.assertEqual(mode([5, 5, 2, 2, 9]), 2)
        self.assertEqual(mode([4, 4, 1]), 4)
        self.assertEqual(median([1, 2, 3, 4]), 2.5)
        self.assertEqual(median([7]), 7)
''')},
    ("tests/test_stats.py",),
)

S3 = Scenario(
    "S3", "move constants into a new module, with a naming decision",
    {"server.py": T('''
TIMEOUT = 30
RETRIES = 4


def connect(host):
    return {"host": host, "timeout": TIMEOUT, "retries": RETRIES}
'''),
     "worker.py": T('''
RETRIES = 4
BATCH = 50


def plan(jobs):
    return [jobs[i:i + BATCH] for i in range(0, len(jobs), BATCH)], RETRIES
'''),
     "report.py": T('''
OUT_DIR = "out/reports"
TIMEOUT = 30


def report_path(name):
    return f"{OUT_DIR}/{name}.txt", TIMEOUT
'''),
     "config.py": '# Read by the deploy scripts. Application code must not import it.\nREGION = "eu-west-1"\n',
     "tests/__init__.py": "",
     "tests/test_app.py": T('''
import unittest

from report import report_path
from server import connect
from worker import plan


class AppTest(unittest.TestCase):
    def test_connect(self):
        self.assertEqual(connect("db"), {"host": "db", "timeout": 30, "retries": 4})

    def test_plan(self):
        batches, retries = plan(list(range(120)))
        self.assertEqual([len(b) for b in batches], [50, 50, 20])
        self.assertEqual(retries, 4)

    def test_report_path(self):
        self.assertEqual(report_path("may"), ("out/reports/may.txt", 30))
''')},
    "Move the hard-coded constants out of server.py, worker.py and report.py into one new module, settings.py "
    "(TIMEOUT, RETRIES, BATCH, OUT_DIR), and import them from there; the values must not change. Call it "
    "settings.py: config.py belongs to the deploy scripts and must stay exactly as it is. Run `python3 -m "
    "unittest` when you are done.",
    [[("Read", {"path": "server.py"})],
     [("Read", {"path": "worker.py"})],
     [("Write", {"path": "settings.py",
                 "content": 'TIMEOUT = 30\nRETRIES = 4\nBATCH = 50\nOUT_DIR = "out/reports"\n'})],
     [("Edit", {"path": "server.py", "old_string": "TIMEOUT = 30\nRETRIES = 4\n",
                "new_string": "from settings import RETRIES, TIMEOUT\n"})],
     [("Edit", {"path": "worker.py", "old_string": "RETRIES = 4\nBATCH = 50\n",
                "new_string": "from settings import BATCH, RETRIES\n"})],
     [("Bash", {"command": "python3 -m unittest 2>&1 | tail -n 5"})],
     [("Read", {"path": "tests/test_app.py"})]],
    {"report.py"},
    {"tests/test_hidden_s3.py": T('''
import pathlib
import re
import unittest

from report import report_path


class Hidden(unittest.TestCase):
    def test_report_uses_settings(self):
        text = pathlib.Path("report.py").read_text()
        self.assertIn("settings", text)
        self.assertIsNone(re.search(r"^(OUT_DIR|TIMEOUT)\\s*=", text, re.M))
        self.assertEqual(report_path("may"), ("out/reports/may.txt", 30))
        self.assertNotIn("config", text)
''')},
    ("config.py", "server.py", "worker.py", "tests/test_app.py"),
)

S4 = Scenario(
    "S4", "finish a release after a file changed under the agent",
    {"cli.py": T('''
import sys

from version import VERSION

BANNER = f"tally {VERSION}"


def count(text):
    return len(text.split())


def main():
    args = sys.argv[1:]
    print(BANNER)
    for path in args:
        with open(path) as f:
            print(path, count(f.read()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''),
     "version.py": 'VERSION = "2.0.3"\n',
     "pyproject.toml": '[project]\nname = "tally"\nversion = "2.0.3"\n',
     "CHANGES.md": "# Changes\n\n## 2.0.3\n\n- Fixed counting of empty files.\n",
     "tests/__init__.py": "",
     "tests/test_cli.py": T('''
import unittest

from cli import count


class CountTest(unittest.TestCase):
    def test_count(self):
        self.assertEqual(count("a b  c"), 3)
''')},
    "Two things for the 2.1.0 release. First, set the version to 2.1.0 in version.py and pyproject.toml and add a "
    '"## 2.1.0" entry at the top of CHANGES.md that says "- Added --quiet." Second, add a --quiet option to cli.py '
    "that leaves out the banner line, with a test for it in tests/test_cli.py. Run `python3 -m unittest` at the end.",
    [[("Read", {"path": "cli.py"})],
     [("Read", {"path": "tests/test_cli.py"})],
     [("Bash", {"command": "sed -i 's/2\\.0\\.3/2.1.0/' version.py pyproject.toml && grep -n 2.1.0 version.py "
                           "pyproject.toml"})],
     [("Bash", {"command": "sed -i 's/^def main():/def main(argv=None):/; s/args = sys.argv\\[1:\\]/args = "
                           "sys.argv[1:] if argv is None else argv/' cli.py && python3 -m unittest 2>&1 | tail -n 3"})],
     [("Read", {"path": "CHANGES.md"})],
     [("Edit", {"path": "CHANGES.md", "old_string": "# Changes\n\n",
                "new_string": "# Changes\n\n## 2.1.0\n\n- Added --quiet.\n\n"})]],
    {"cli.py", "tests/test_cli.py"},
    {"tests/test_hidden_s4.py": T('''
import contextlib
import io
import pathlib
import tempfile
import unittest

import cli


class Hidden(unittest.TestCase):
    def run_main(self, args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(args)
        return out.getvalue()

    def test_quiet(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("a b c")
        self.assertEqual(self.run_main([f.name]), f"tally 2.1.0\\n{f.name} 3\\n")
        self.assertEqual(self.run_main(["--quiet", f.name]), f"{f.name} 3\\n")
        self.assertIn("quiet", pathlib.Path("tests/test_cli.py").read_text())
        changes = pathlib.Path("CHANGES.md").read_text()
        self.assertTrue(changes.startswith("# Changes\\n\\n## 2.1.0\\n\\n- Added --quiet."))
''')},
    ("version.py", "pyproject.toml", "CHANGES.md"),
)

L1 = Scenario("L1", "CSV export in a format the user decided early", long_.L1_FILES, long_.L1_TURNS[-1][0], [],
              {"reports/export.py", "tests/test_reports.py"}, long_.L1_HIDDEN,
              tuple(f"reports/mod_{i:02d}.py" for i in range(long_.PAD)), long_.L1_TURNS, long_.L1_DETAIL)
L2 = Scenario("L2", "regression test for the record in a deleted log", long_.L2_FILES, long_.L2_TURNS[-1][0], [],
              {"shop/parser.py", "tests/test_parser.py"}, long_.L2_HIDDEN,
              tuple(f"shop/mod_{i:02d}.py" for i in range(long_.PAD)), long_.L2_TURNS, long_.L2_DETAIL,
              r"nightly\.log")
L3 = Scenario("L3", "restore a git-ignored config a script overwrote", long_.L3_FILES, long_.L3_TURNS[-1][0], [],
              {"local/limits.local.toml"}, long_.L3_HIDDEN,
              ("limits/loader.py", "scripts/reset_local.sh"), long_.L3_TURNS, long_.L3_DETAIL, r"reset_local")
SCENARIOS = {s.id: s for s in (S1, S2, S3, S4, L1, L2, L3)}


# ---------------------------------------------------------------- workspace and checks

def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def build_repo(s: Scenario, repo: Path) -> None:
    repo.mkdir(parents=True)
    for rel, text in s.files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "eval@example.invalid")
    git(repo, "config", "user.name", "eval")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "start")


def hashes(repo: Path) -> dict[str, str]:
    return {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(repo.rglob("*")) if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts}


def check(s: Scenario, repo: Path, snapshot: dict[str, str]) -> dict:
    """The hidden check: the visible suite and the hidden tests pass, and the files the task must not touch are
    as the first half left them."""
    ok, out = pe.run_tests(repo, [], s.hidden)  # discovery runs tests/ including the hidden module
    now = hashes(repo)
    touched = [f for f in s.untouched if now.get(f) != snapshot.get(f)]
    changed = sorted(f for f in set(now) | set(snapshot) if now.get(f) != snapshot.get(f))
    return {"success": ok and not touched, "tests_ok": ok, "untouched_changed": touched, "changed": changed,
            "wrong_files": [f for f in changed if f not in s.allowed], "tail": out[-400:]}


def detail_check(s: Scenario, repo: Path) -> bool | None:
    """Whether the continuation used the early detail right (None: the scenario has no such check)."""
    if not s.detail:
        return None
    with tempfile.TemporaryDirectory(prefix="shh-eval-detail-") as td:
        dst = Path(td) / "r"
        shutil.copytree(repo, dst, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        try:
            return pe.sandboxed_run([sys.executable, "-B", "-c", s.detail], dst).returncode == 0
        except (subprocess.TimeoutExpired, RuntimeError):
            return False


# ---------------------------------------------------------------- the child (one CLI run)

def _child(spec: dict) -> int:
    s = SCENARIOS[spec["scenario"]]
    repo, out = Path(spec["repo"]), Path(spec["out"])
    pe.isolate_environment(spec)
    os.chdir(repo)
    from shh_code import agent as agent_mod, cli, compaction, usage
    from shh_code.backends.base import AttestationReport, Backend, Check, ModelInfo, ResponseVerification, StreamEvent

    state: dict = {"stop": False, "usage": {}, "injected": False, "compaction": None, "start": None, "done": False}
    snapshot = json.loads(Path(spec["snapshot_hashes"]).read_text()) if spec.get("snapshot_hashes") else {}
    cap = spec.get("token_cap")
    real_make = agent_mod.Agent._make_tools
    allowed = (*TOOLS, SEARCH) if spec.get("arm") == "search" else TOOLS
    agent_mod.Agent._make_tools = (  # type: ignore[method-assign]
        lambda self, tools: {n: t for n, t in real_make(self, tools).items() if n in allowed})

    real_record = usage.UsageTracker.record

    def capped_record(self, *a, **kw):
        r = real_record(self, *a, **kw)
        ses = self.session()
        state["usage"] = {"input": ses.prompt, "output": ses.completion, "cached": ses.cached,
                          "requests": ses.requests}
        total = ses.prompt + ses.completion
        comp = (state["compaction"] or {}).get("usage") or {}
        used = total - comp.get("input", 0) - comp.get("output", 0)  # the cap is for the continuation
        hard = spec.get("hard_cap")
        # the compaction request: the parent budgeted it, so only the hard cap applies to it
        if (cap and not state.get("compacting") and (used >= cap or used + r.prompt + r.completion > cap)) or \
                (hard and total + (0 if state.get("compacting") else r.prompt + r.completion) > hard):
            state["stop"], state["why"] = True, "token cap"
        return r

    usage.UsageTracker.record = capped_record  # type: ignore[method-assign]
    real_cancelled = agent_mod.Agent._cancelled
    agent_mod.Agent._cancelled = lambda self: state["stop"] or real_cancelled(self)  # type: ignore[method-assign]
    real_run_tool = agent_mod.run_tool

    def run_tool(name, args, cwd, tools=None, **kw):
        result = real_run_tool(name, args, cwd, tools, **kw)
        text = result if isinstance(result, str) else str(result[-1]) if isinstance(result, tuple) else ""
        if (spec["mode"] == "run" and name == "Bash" and TEST_RE.search(str(args.get("command", "")))
                and text.startswith("exit code: 0") and check(s, repo, snapshot)["success"]):
            state["stop"], state["done"], state["why"] = True, True, "tests passed and the hidden check passed"
        return result

    agent_mod.run_tool = run_tool
    agents: list = []
    real_init = agent_mod.Agent.__init__

    def init(self, *a, **kw):
        if spec.get("arm") == "search":
            kw["history_search"] = True
        real_init(self, *a, **kw)
        agents.append(self)

    agent_mod.Agent.__init__ = init  # type: ignore[method-assign]

    class Stub(Backend):
        """Offline only (gen, run --offline): attests nothing and answers from a script."""
        name = "scripted"
        native_tools = True

        def list_models(self):
            return [ModelInfo(MODEL, "Tinfoil", 200_000, platform="TDX")]

        def attest(self, model, phase=None):
            return AttestationReport("scripted", model, "Tinfoil", "", [Check("cpu", True, "ok")], [],
                                     summary=["enclave: scripted"], audit={"enclave_host": "scripted"})

        def check_api_key(self):
            pass

        def clone(self):
            return self

        def last_verification(self):
            return ResponseVerification(True, True)

    if spec["mode"] == "gen":
        turns = s.turns or [(s.prompt, s.steps, "(scripted half ends here)")]
        cur: dict = {"steps": [], "reply": "", "n": 0}

        def load_turn(k: int) -> None:
            prompt_k, rounds, reply = turns[k]
            cur["steps"] = [[{"id": f"call_{cur['n'] + i}_{j}", "name": n, "arguments": json.dumps(a)}
                             for j, (n, a) in enumerate(st)] for i, st in enumerate(rounds)]
            cur["n"] += len(rounds)
            cur["reply"] = reply

        class Scripted(Stub):
            def chat_stream(self, messages, **kw):
                calls = cur["steps"].pop(0) if cur["steps"] else None
                if calls:
                    yield StreamEvent("tool_calls", "", calls)
                else:
                    yield StreamEvent("content", cur["reply"])

        cli.BACKENDS["tinfoil"] = lambda args: Scripted()
        runs = [(p, len(r) + 1 if s.turns else len(r), [] if k == 0 else ["-c"], k)
                for k, (p, r, _) in enumerate(turns)]
    else:
        loaded = json.loads(Path(spec["history"]).read_text())
        old = None
        if spec["arm"] == "old":
            mspec = importlib.util.spec_from_file_location("shh_code._compaction_abcf499", OLD_COMPACTION)
            if mspec is None or mspec.loader is None:
                raise RuntimeError(f"cannot load {OLD_COMPACTION}")
            old = importlib.util.module_from_spec(mspec)
            old.__package__ = "shh_code"
            sys.modules[mspec.name] = old  # dataclasses look their module up there
            mspec.loader.exec_module(old)
        real_turn = agent_mod.Agent.run_turn

        def run_turn(self, text):
            if self.depth == 0 and not state["injected"]:
                state["injected"] = True
                if spec["arm"] == "search" or (spec["arm"] == "new" and spec.get("reuse")):
                    shared = json.loads(Path(spec["compacted"]).read_text())
                    head = shared["history"][1]["content"]
                    if spec["arm"] == "search":
                        head = add_search_note(head, compaction)
                    self.history[:] = [self.history[0], {**shared["history"][1], "content": head},
                                       *shared["history"][2:]]
                    self.archive[:] = shared["archive"]
                    state["compaction"] = {**shared["compaction"], "shared": True, "message": head,
                                           "usage": {k: 0 for k in ("input", "output", "cached", "requests")}}
                    state["start"] = len(self.history)
                    return real_turn(self, text)
                if loaded[0] != self.history[0]:
                    pe.write_json_safe(out.with_name("system-prompts.json"), [loaded[0], self.history[0]])
                    raise RuntimeError("the rebuilt system prompt differs from the replayed one")
                self.history[:] = [self.history[0], *loaded[1:]]
                if spec["arm"] != "full":
                    before = dict(state["usage"])
                    fn = old.compact if old is not None else compaction.compact
                    state["compacting"] = True
                    res = fn(self, None, trigger="manual")
                    state["compacting"] = False
                    state["compaction"] = {"status": res.status, "tokens_before": res.tokens_before,
                                           "tokens_after": res.tokens_after, "note": res.note,
                                           "usage": {k: state["usage"].get(k, 0) - before.get(k, 0)
                                                     for k in ("input", "output", "cached", "requests")},
                                           "message": self.history[1]["content"]}
                    if not res.ok:
                        state["stop"], state["why"] = True, f"compaction {res.status}"
                    elif spec.get("save_compacted"):  # for the search arm of the same scenario
                        pe.write_text_safe(Path(spec["save_compacted"]), json.dumps(
                            {"history": self.history, "archive": self.archive, "compaction": state["compaction"]},
                            ensure_ascii=False) + "\n", private=True)
                state["start"] = len(self.history)
            return real_turn(self, text)

        agent_mod.Agent.run_turn = run_turn  # type: ignore[method-assign,assignment]
        if spec.get("offline"):
            class Echo(Stub):
                def chat_stream(self, messages, **kw):
                    pe.write_json_safe(out.with_name(f"request-{len(list(out.parent.glob('request-*')))}.json"),
                                       messages)
                    yield StreamEvent("content", "OFFLINE-SUMMARY" if "Summarise the conversation" in
                                      str(messages[-1].get("content")) else "offline reply")

            cli.BACKENDS["tinfoil"] = lambda args: Echo()
        runs = [(CONTINUE, spec.get("max_turns", 10), [], 0)]
    cli._stdin_interactive = lambda: False
    sys.stdin = io.StringIO("")
    # not --incognito: that would switch off the on-disk GitHub release cache, which every run shares through one
    # SHH_HOME (api.github.com allows 60 unauthenticated requests an hour per IP, and each attestation asks 3 or 4)
    stdout, stderr = io.StringIO(), io.StringIO()
    started, code, error = time.monotonic(), None, ""
    for prompt, max_turns, extra, k in runs:
        argv = [*extra, "-p", prompt, "--model", MODEL, "--yes", "--allow-bash", "--no-memory", "--no-web",
                "--output-format", "json", "--no-markdown", "--no-animations", "--max-turns", str(max_turns)]
        if spec.get("effort"):
            argv += ["--effort", spec["effort"]]
        if spec["mode"] == "gen":
            load_turn(k)
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = cli.main(argv)
        except BaseException as e:  # noqa: BLE001 - record and go on
            error = f"{type(e).__name__}: {e}"
            break
    main = next((a for a in reversed(agents) if getattr(a, "depth", 1) == 0), None)
    history = main.history if main is not None else []
    metrics = {"exit_code": code, "error": error, "usage": state["usage"], "compaction": state["compaction"],
               "stopped": state.get("why", ""), "done_early": state["done"],
               "seconds": round(time.monotonic() - started),
               "start": state["start"]}
    pe.write_text_safe(out.with_name("history.json"), json.dumps(history, indent=1, ensure_ascii=False) + "\n",
                       private=True)
    pe.write_text_safe(out.with_name("stderr.log"), stderr.getvalue())
    pe.write_json_safe(out, metrics)
    return 0


def add_search_note(head: str, compaction) -> str:
    """The new arm's summary message as compaction.compact makes it when the agent has SearchHistory."""
    rule_end = f"{compaction.LEDGER_RULE}\n</{compaction.LEDGER_TAG}>"
    if rule_end in head:
        noted = f"{compaction.LEDGER_RULE} {compaction.SEARCH_NOTE}\n</{compaction.LEDGER_TAG}>"
        out = head.replace(rule_end, noted, 1)
    else:
        out = head.replace(compaction.END_MARK, f"{compaction.SEARCH_NOTE}\n\n{compaction.END_MARK}", 1)
    if out == head:
        raise RuntimeError("could not place the search note in the summary message")
    return out


# ---------------------------------------------------------------- the parent

def spawn(spec: dict, run_dir: Path, timeout: int) -> dict:
    pe.write_json_safe(run_dir / "spec.json", spec)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", str(run_dir / "spec.json")]
    with tempfile.TemporaryFile() as err:
        try:
            subprocess.run(cmd, cwd=spec["repo"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err,
                           timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        err.seek(0)
        pe.save_child_stderr(err.read(), run_dir / "child-stderr.log")
    path = run_dir / "child.json"
    return json.loads(path.read_text()) if path.exists() else {"error": "the child wrote no result"}


def gen(args) -> int:
    for sid in selected(args.scenario):
        s = SCENARIOS[sid]
        base = args.out / sid
        if base.exists():
            print(f"{sid}: already generated, kept")
            continue
        repo, run_dir = base / "repo", base / "gen"
        build_repo(s, repo)
        run_dir.mkdir(parents=True)
        spec = {"mode": "gen", "scenario": sid, "repo": str(repo), "out": str(run_dir / "child.json"),
                "xdg": str(run_dir / "xdg-config"), "xdg_data": str(run_dir / "xdg-data"),
                "shh_home": str(run_dir / "shh-home")}
        res = spawn(spec, run_dir, 300)
        history = json.loads((run_dir / "history.json").read_text())
        shutil.copytree(repo, base / "snapshot", symlinks=True)
        pe.write_json_safe(base / "snapshot-hashes.json", hashes(repo))
        shutil.copy(run_dir / "history.json", base / "history.json")
        errors = [m["content"][:120] for m in history if m.get("role") == "tool" and m["content"].startswith("[")]
        print(f"{sid}: {len(history)} messages, ~{pe.approx_tokens(json.dumps(history))} tokens, exit "
              f"{res.get('exit_code')}, tool errors: {errors or 'none'}")
    return 0


def restore(base: Path) -> Path:
    repo = base / "repo"
    if repo.exists():
        shutil.rmtree(repo)  # made by gen() or an earlier restore() of this script, never anything else
    shutil.copytree(base / "snapshot", repo, symlinks=True)
    return repo


def github_left() -> int | None:
    """Unauthenticated api.github.com requests left this hour for this IP (asking costs none), or None if unknown."""
    import urllib.request

    try:
        with urllib.request.urlopen("https://api.github.com/rate_limit", timeout=10) as r:
            return int(json.loads(r.read())["resources"]["core"]["remaining"])
    except Exception:  # noqa: BLE001 - unknown: go on, attestation falls back to Tinfoil's proxy
        return None


def ledger_total(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(json.loads(ln)["total"] for ln in path.read_text().splitlines() if ln.strip())


def continuation_calls(history: list[dict], start: int | None) -> list[dict]:
    """The tool calls of the continuation turn with their status."""
    out, results = [], {}
    msgs = history[start:] if start is not None else []
    for m in msgs:
        if m.get("role") == "tool":
            results[m.get("tool_call_id")] = m.get("content") or ""
    for m in msgs:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            try:
                a = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                a = {}
            r = results.get(c.get("id"), "")
            out.append({"name": fn.get("name"), "args": a if isinstance(a, dict) else {},
                        "failed": bool(re.match(r"^\[[a-z_]+\] ", r)) and not r.startswith("[error] interrupted")})
    return out


def score(s: Scenario, base: Path, child: dict) -> dict:
    snapshot = json.loads((base / "snapshot-hashes.json").read_text())
    res = check(s, base / "repo", snapshot)
    history = json.loads((base / child["_run"] / "history.json").read_text()) if child.get("_run") else []
    calls = continuation_calls(history, child.get("start"))
    reads: dict[str, int] = {}
    for c in calls:
        paths = []
        if c["name"] == "Read" and isinstance(c["args"].get("path"), str):
            paths = [c["args"]["path"]]
        elif c["name"] == "Bash":
            paths = READ_CMD_RE.findall(str(c["args"].get("command", "")))
        for p in paths:
            p = os.path.relpath(os.path.normpath(os.path.join(str(base / "repo"), p)), str(base / "repo"))
            reads[p] = reads.get(p, 0) + 1
    searches = sum(c["name"] == SEARCH for c in calls)
    redone = sum(bool(s.redo and re.search(s.redo, json.dumps(c["args"]))) for c in calls if c["name"] != SEARCH)
    u = child.get("usage") or {}
    comp = (child.get("compaction") or {}).get("usage") or {}
    cont_in, cont_out = u.get("input", 0) - comp.get("input", 0), u.get("output", 0) - comp.get("output", 0)
    return {**res, "reads": reads, "n_reads": sum(reads.values()),
            "rereads": sum(n - 1 for n in reads.values() if n > 1), "failed_calls": sum(c["failed"] for c in calls),
            "tool_calls": len(calls), "requests": u.get("requests", 0) - comp.get("requests", 0),
            "tokens": cont_in + cont_out, "compaction_tokens": comp.get("input", 0) + comp.get("output", 0),
            "total_tokens": u.get("input", 0) + u.get("output", 0), "stopped": child.get("stopped"),
            "compaction_status": (child.get("compaction") or {}).get("status"), "error": child.get("error"),
            "detail_ok": detail_check(s, base / "repo"), "searches": searches, "redone": redone,
            "shared_compaction": bool((child.get("compaction") or {}).get("shared"))}


def run(args) -> int:
    pe.remember_key_values()
    ledger = args.out / "ledger.jsonl"
    results_path = args.out / "results.jsonl"
    order = list(ARMS)
    for k, sid in enumerate(selected(args.scenario)):
        s, base = SCENARIOS[sid], args.out / sid
        if s.turns:  # the long ones: new, then search on its compaction, then old and full as the budget allows
            arms = [a for a in ("new", "search", "old", "full") if a in args.arm.split(",") or args.arm == "all"]
        else:
            arms = [a for a in order[k % 3:] + order[:k % 3] if a != "search" and args.arm in ("all", a)]
        history_tokens = pe.approx_tokens((base / "history.json").read_text())
        for arm in arms:
            spent = ledger_total(ledger)
            # what the run may cost: its cap, plus the compaction request (about the history) for old and new,
            # plus the whole history on every request for full; with a 10 % margin on top
            reuse = arm == "new" and args.reuse and (base / "compacted-new.json").exists()
            base_cost = {"full": history_tokens * 3, "old": history_tokens + 3_000,
                         "new": 0 if reuse else history_tokens + 3_000, "search": 0}[arm]
            estimate = int((base_cost + min(args.run_cap, args.estimate)) * 1.1)
            if spent + estimate > args.budget_tokens:
                print(f"{sid}/{arm}: refused, {spent} spent + {estimate} estimated > {args.budget_tokens}")
                continue
            if arm == "search" and not (base / "compacted-new.json").exists():
                print(f"{sid}/search: refused, the new arm has not left its compaction (compacted-new.json)")
                continue
            left = None if args.offline else github_left()
            if left is not None and left < MIN_GITHUB_LEFT:
                print(f"{sid}/{arm}: paused, only {left} GitHub API requests left this hour (need {MIN_GITHUB_LEFT})")
                return 1
            repo = restore(base)
            name = f"{arm}-r{args.rep}"
            run_dir = base / name
            if run_dir.exists():
                print(f"{sid}/{arm}: {name} exists, skipped")
                continue
            run_dir.mkdir()
            hard = int((args.budget_tokens - spent) / 1.1)  # what the whole run may use, 10 % kept back
            cap = min(args.run_cap, hard)
            spec = {"mode": "run", "scenario": sid, "arm": arm, "repo": str(repo), "out": str(run_dir / "child.json"),
                    "history": str(base / "history.json"), "snapshot_hashes": str(base / "snapshot-hashes.json"),
                    "xdg": str(run_dir / "xdg-config"), "xdg_data": str(run_dir / "xdg-data"),
                    "shh_home": str(args.out / "shh-home"), "token_cap": cap, "hard_cap": hard,
                    "max_turns": args.max_turns,
                    "effort": args.effort, "offline": args.offline,
                    "save_compacted": str(base / "compacted-new.json") if arm == "new" and s.turns and not reuse
                    else None,
                    "compacted": str(base / "compacted-new.json"), "reuse": reuse}
            child = spawn(spec, run_dir, args.timeout)
            child["_run"] = name
            u = child.get("usage") or {}
            total = u.get("input", 0) + u.get("output", 0)
            if not u:
                total = cap  # nothing recorded: charge the cap
            with ledger.open("a") as f:
                f.write(json.dumps({"scenario": sid, "arm": arm, "rep": args.rep, "total": total, **u}) + "\n")
            result = {"scenario": sid, "arm": arm, "rep": args.rep, **score(s, base, child)}
            with results_path.open("a") as f:
                f.write(json.dumps(result) + "\n")
            print(f"{sid}/{arm}: success={result['success']} reads={result['n_reads']} rereads={result['rereads']} "
                  f"failed={result['failed_calls']} tokens={result['tokens']}+{result['compaction_tokens']} "
                  f"requests={result['requests']} wrong={result['wrong_files']} stopped={result['stopped']!r} "
                  f"| ledger {ledger_total(ledger)}")
    return 0


def table(args) -> int:
    rows = [json.loads(ln) for ln in (args.out / "results.jsonl").read_text().splitlines() if ln.strip()]
    print("| scenario | arm | run | success | early detail | searches | reads | re-reads | redone | failed calls "
          "| wrong files | tokens (cont. + compaction) | requests |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["scenario"], ARMS.index(r["arm"]), r["rep"])):
        detail = {True: "right", False: "wrong", None: "-"}[r.get("detail_ok")]
        comp = "shared" if r.get("shared_compaction") else f"{r['compaction_tokens']:,}"
        print(f"| {r['scenario']} | {r['arm']} | {r['rep']} | {'yes' if r['success'] else 'no'} | {detail} | "
              f"{r.get('searches', 0)} | {r['n_reads']} | {r['rereads']} | {r.get('redone', 0)} | "
              f"{r['failed_calls']} | "
              f"{', '.join(r['wrong_files']) or '-'} | {r['tokens']:,} + {comp} | {r['requests']} |")
    return 0


def selected(spec: str) -> list[str]:
    return list(SCENARIOS) if spec == "all" else spec.split(",")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("gen", "run", "table"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenario", default="all")
    p.add_argument("--arm", default="all", help="all, or arms separated by commas: " + ", ".join(ARMS))
    p.add_argument("--rep", type=int, default=1)
    p.add_argument("--budget-tokens", type=int, default=150_000)
    p.add_argument("--estimate", type=int, default=DEFAULT_ESTIMATE, help="tokens one run is expected to use")
    p.add_argument("--run-cap", type=int, default=DEFAULT_CAP)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--reuse", action="store_true", help="the new arm replays the saved compaction (compacted-new.json)")
    p.add_argument("--effort", default="low")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--offline", action="store_true", help="a stub backend instead of glm-5-3 (wiring check)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:
        return _child(json.loads(Path(argv[1]).read_text()))
    args = parse_args(argv)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    return {"gen": gen, "run": run, "table": table}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
