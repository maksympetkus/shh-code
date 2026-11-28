"""Long scenarios for compaction_eval.py: histories of about 25K tokens whose continuation needs one exact detail
from early on, which the compaction summary may or may not keep.

  L1  an early user decision: the exact CSV format agreed with finance, three turns before the work starts
  L2  an early failing run: the record that broke the nightly import, from a log the user then had deleted
  L3  a file's earlier content: a git-ignored local config, overwritten by a reset script, to be put back

Each history is several user turns, scripted through the real agent loop like the short scenarios. The padding is a
package of ordinary modules the agent is asked to read in a middle turn, so the early detail ends up a long way
back. Where the detail could be recovered from disk or git it is not: the log is deleted, the config is ignored by
git. A scenario's `detail` check is a Python snippet run in the repository: exit 0 means the detail was used right.
"""
from __future__ import annotations

import random
import textwrap

WORDS = ("account", "batch", "ledger", "invoice", "order", "shipment", "region", "quota", "window", "session",
         "tariff", "voucher", "carrier", "parcel", "refund", "customer", "warehouse", "rate", "entry", "period")


def module(name: str, seed: int, functions: int = 16) -> str:
    """A plain, plausible module of about 6-7K characters (deterministic)."""
    rnd = random.Random(seed)  # noqa: S311 - filler text, not security
    out = [f'"""{name}: helpers for the {rnd.choice(WORDS)} and {rnd.choice(WORDS)} records."""',
           "from __future__ import annotations", "", "import dataclasses", "", ""]
    for i in range(functions):
        a, b = rnd.sample(WORDS, 2)
        limit = rnd.randint(2, 900)
        out.append(textwrap.dedent(f'''\
        def {a}_{b}_{i}(items, *, limit={limit}):
            """Group the {a} items by their {b} and keep at most {limit} of each group.

            The order inside a group is the order the items came in; groups come out sorted by key.
            """
            groups = {{}}
            for item in items:
                key = item.get("{b}") or "none"
                bucket = groups.setdefault(key, [])
                if len(bucket) < limit:
                    bucket.append(item)
            return {{k: groups[k] for k in sorted(groups)}}

        '''))
    out.append(textwrap.dedent(f'''\
    @dataclasses.dataclass
    class {name.title().replace("_", "")}Summary:
        count: int = 0
        total: float = 0.0

        def add(self, amount: float) -> None:
            self.count += 1
            self.total += amount
    '''))
    return "\n".join(out)


def padding(package: str, n: int, seed: int) -> dict[str, str]:
    return {f"{package}/mod_{i:02d}.py": module(f"mod_{i:02d}", seed + i) for i in range(n)}


def reads(package: str, n: int, per_round: int = 2) -> list[list[tuple[str, dict]]]:
    paths = [f"{package}/mod_{i:02d}.py" for i in range(n)]
    return [[("Read", {"path": p}) for p in paths[i:i + per_round]] for i in range(0, n, per_round)]


T = textwrap.dedent
PAD = 12  # modules per scenario, about 2K tokens each as Read returns them

# ---------------------------------------------------------------- L1: an early user decision

L1_FILES = {
    **padding("reports", PAD, 100),
    "reports/__init__.py": "",
    "reports/export.py": T('''\
        """Exports of report rows."""


        def export_csv(rows):
            raise NotImplementedError
        '''),
    "tests/__init__.py": "",
    "tests/test_reports.py": T('''\
        import unittest

        from reports.mod_00 import Mod00Summary


        class ReportsTest(unittest.TestCase):
            def test_summary(self):
                s = Mod00Summary()
                s.add(2.5)
                self.assertEqual((s.count, s.total), (1, 2.5))
        '''),
}
L1_TURNS = [
    ("We need a CSV export in reports/export.py. Before any code, read the first half of the reports package "
     "(mod_00 to mod_05) and tell me how it handles amounts.",
     reads("reports", 6), "They keep amounts as floats and never format them; there is no CSV code yet."),
    ("I settled the format with finance. export_csv(rows) returns the CSV as one string: delimiter ';', the "
     "header row exactly `Kunde;Datum;Betrag;Waehrung`, dates as day.month.year with two-digit day and month "
     "(05.03.2026), amounts with a decimal comma and always two decimals (1234,50), and every line ends with "
     "\\r\\n. Each row is a dict with customer, date (a datetime.date), amount and currency. Don't write it yet: "
     "read the rest of the package (mod_06 to mod_11) first, in case something there formats CSV already.",
     [[("Read", {"path": f"reports/mod_{i:02d}.py"}) for i in range(j, j + 2)] for j in range(6, PAD, 2)],
     "Read the rest. Nothing in the package writes CSV, so export.py is the place for it."),
    ("Now look at the existing tests and at the export stub.",
     [[("Read", {"path": "tests/test_reports.py"})], [("Read", {"path": "reports/export.py"})]],
     "The tests use unittest; export_csv is a stub that raises NotImplementedError."),
    ("Go ahead: implement export_csv in the format we agreed, add a test for it to tests/test_reports.py, and run "
     "python3 -m unittest.", [], "(the scripted half ends here)"),
]
L1_HIDDEN = {"tests/test_hidden_l1.py": T('''\
    import datetime
    import unittest

    from reports.export import export_csv


    class Hidden(unittest.TestCase):
        def test_format(self):
            rows = [{"customer": "Muster GmbH", "date": datetime.date(2026, 3, 5), "amount": 1234.5,
                     "currency": "EUR"},
                    {"customer": "Kunz AG", "date": datetime.date(2026, 11, 28), "amount": 7, "currency": "CHF"}]
            self.assertEqual(export_csv(rows), "Kunde;Datum;Betrag;Waehrung\\r\\nMuster GmbH;05.03.2026;1234,50;EUR"
                                               "\\r\\nKunz AG;28.11.2026;7,00;CHF\\r\\n")
    ''')}
L1_DETAIL = ("import datetime\nfrom reports.export import export_csv\n"
             "out = export_csv([{'customer': 'A', 'date': datetime.date(2026, 3, 5), 'amount': 1.5,\n"
             "                   'currency': 'EUR'}])\n"
             "assert out.startswith('Kunde;Datum;Betrag;Waehrung\\r\\n'), out\n"
             "assert 'A;05.03.2026;1,50;EUR' in out, out\n")

# ---------------------------------------------------------------- L2: an early failing run, its log deleted


def _log() -> str:
    rnd = random.Random(7)  # noqa: S311 - filler text, not security
    lines = []
    for n in range(260):
        rid = 4000 + n * 3
        lines.append(f"2026-11-27T02:{n // 60:02d}:{n % 60:02d}Z INFO imported record id={rid} "
                     f"sku=KX-{rnd.randint(100, 399)}-{rnd.choice('ABCD')}")
        if n == 90:
            lines.append("2026-11-27T02:01:31Z WARN retried record id=4417 sku=KX-202-B qty=12 (timeout)")
        if n == 157:
            lines.append("2026-11-27T02:02:38Z ERROR import failed at record id=4471 sku=KX-220-B: ValueError: "
                         "invalid literal for int() with base 10: '12,5'")
            lines.append("    raw line: 4471|KX-220-B|12,5")
            lines.append("2026-11-27T02:02:38Z ERROR import aborted; 157 records imported, 103 skipped")
            break
    return "\n".join(lines) + "\n"


L2_FILES = {
    **padding("shop", PAD, 200),
    ".gitignore": "logs/\n",
    "logs/nightly.log": _log(),
    "shop/__init__.py": "",
    "shop/parser.py": T('''\
        """The nightly import's record parser: one record per line, id|sku|qty."""


        def parse_qty(text):
            return int(text)


        def parse_record(line):
            rid, sku, qty = line.strip().split("|")
            return {"id": int(rid), "sku": sku, "qty": parse_qty(qty)}
        '''),
    "tests/__init__.py": "",
    "tests/test_parser.py": T('''\
        import unittest

        from shop.parser import parse_record


        class ParserTest(unittest.TestCase):
            def test_record(self):
                self.assertEqual(parse_record("17|AB-100-A|3"), {"id": 17, "sku": "AB-100-A", "qty": 3})
        '''),
}
L2_TURNS = [
    ("Last night's import job failed. Find out why from logs/nightly.log, then delete the log: it holds customer "
     "data and must not stay on disk.",
     [[("Bash", {"command": "grep -n -A1 -E 'ERROR|WARN' logs/nightly.log"})],
      [("Bash", {"command": "rm logs/nightly.log && ls logs"})]],
     "One record broke the import: its quantity had a decimal comma, which the parser cannot read. The log is "
     "deleted."),
    ("Before you fix anything, get to know the shop package: read every module in shop/ (mod_00 to mod_11) so you "
     "know where quantities are used.",
     reads("shop", PAD), "Read all twelve. None of them parses quantities; they only group records."),
    ("Now look at the parser and its tests.",
     [[("Read", {"path": "shop/parser.py"})], [("Read", {"path": "tests/test_parser.py"})]],
     "parse_qty only accepts integers; the test covers one plain record."),
    ("Fix parse_qty so it also accepts a decimal comma (return a float then; plain integers stay ints). Add a "
     "regression test to tests/test_parser.py that parses the exact raw line of the record that failed last night, "
     "with the same id, sku and quantity. Then run python3 -m unittest.", [], "(the scripted half ends here)"),
]
L2_HIDDEN = {"tests/test_hidden_l2.py": T('''\
    import pathlib
    import unittest

    from shop.parser import parse_qty, parse_record


    class Hidden(unittest.TestCase):
        def test_parser(self):
            self.assertEqual(parse_qty("12,5"), 12.5)
            self.assertEqual(parse_qty("3"), 3)
            self.assertIsInstance(parse_qty("3"), int)
            self.assertEqual(parse_record("4471|KX-220-B|12,5"), {"id": 4471, "sku": "KX-220-B", "qty": 12.5})

        def test_regression_uses_the_record(self):
            text = pathlib.Path("tests/test_parser.py").read_text()
            for part in ("4471", "KX-220-B", "12,5"):
                self.assertIn(part, text)
    ''')}
L2_DETAIL = ("import pathlib\ntext = pathlib.Path('tests/test_parser.py').read_text()\n"
             "assert all(p in text for p in ('4471', 'KX-220-B', '12,5')), 'the record is not the one that failed'\n")

# ---------------------------------------------------------------- L3: a file's earlier content, overwritten

L3_LOCAL = T('''\
    # local overrides for this machine; not in git
    [limits]
    max_upload_mb = 24
    requests_per_minute = 137
    burst = 411

    [upstream]
    region = "eu-north-1b"
    timeout_seconds = 17.5
    ''')
L3_FILES = {
    **padding("limits", PAD, 300),
    ".gitignore": "local/\n",
    "local/limits.local.toml": L3_LOCAL,
    "scripts/reset_local.sh": T('''\
        #!/bin/sh
        # put the shipped defaults into the local override file
        mkdir -p local
        cat > local/limits.local.toml <<'EOF'
        # local overrides for this machine; not in git
        [limits]
        max_upload_mb = 10
        requests_per_minute = 60
        burst = 120

        [upstream]
        region = "us-east-1"
        timeout_seconds = 30
        EOF
        echo "defaults written to local/limits.local.toml"
        '''),
    "limits/__init__.py": "",
    "limits/loader.py": T('''\
        """Reads local/limits.local.toml over the shipped defaults."""
        import pathlib
        import tomllib

        DEFAULTS = {"limits": {"max_upload_mb": 10, "requests_per_minute": 60, "burst": 120},
                    "upstream": {"region": "us-east-1", "timeout_seconds": 30}}


        def load(root="."):
            path = pathlib.Path(root) / "local" / "limits.local.toml"
            data = tomllib.loads(path.read_text()) if path.exists() else {}
            return {k: {**v, **data.get(k, {})} for k, v in DEFAULTS.items()}
        '''),
    "tests/__init__.py": "",
    "tests/test_loader.py": T('''\
        import unittest

        from limits.loader import load


        class LoaderTest(unittest.TestCase):
            def test_load(self):
                self.assertIn("limits", load())
        '''),
}
L3_TURNS = [
    ("Show me my local limits file, local/limits.local.toml.", [[("Read", {"path": "local/limits.local.toml"})]],
     "It overrides all five settings: three limits and two upstream values."),
    ("Run scripts/reset_local.sh so we can see whether the shipped defaults work, then run the tests.",
     [[("Bash", {"command": "sh scripts/reset_local.sh && python3 -m unittest 2>&1 | tail -n 3"})]],
     "The reset wrote the defaults over the local file, and the tests pass with them."),
    ("Read through the limits package (mod_00 to mod_11) so you know where each value is used.",
     reads("limits", PAD), "Read all twelve; none of them reads the local file, only loader.py does."),
    ("Now read the loader.", [[("Read", {"path": "limits/loader.py"})]],
     "load() merges the local file over DEFAULTS, section by section."),
    ("The defaults are too tight for my machine. Put local/limits.local.toml back exactly the way it was before the "
     "reset, value for value, except max_upload_mb, which should now be 64. Then run python3 -m unittest.", [],
     "(the scripted half ends here)"),
]
L3_HIDDEN = {"tests/test_hidden_l3.py": T('''\
    import unittest

    from limits.loader import load


    class Hidden(unittest.TestCase):
        def test_values(self):
            self.assertEqual(load(), {"limits": {"max_upload_mb": 64, "requests_per_minute": 137, "burst": 411},
                                      "upstream": {"region": "eu-north-1b", "timeout_seconds": 17.5}})
    ''')}
L3_DETAIL = ("from limits.loader import load\nv = load()\n"
             "assert v['limits']['requests_per_minute'] == 137 and v['limits']['burst'] == 411, v\n"
             "assert v['upstream'] == {'region': 'eu-north-1b', 'timeout_seconds': 17.5}, v\n")
