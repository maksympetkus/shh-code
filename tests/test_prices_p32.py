"""Phase 32 prices: the table matches Tinfoil's list of 2026-11-13 (W07), an old table says so, `shh-code prices
--help` prints help and exits 0 (O02), and the --check download is capped like the other small JSON replies."""
import datetime
import gzip
import io
import json

import httpx
import pytest

from shh_code import cli, pricing
from shh_code.ui import UI
from shh_code.usage import UsageTracker

PINNED = datetime.date.fromisoformat(pricing.PRICES_CHECKED)


def test_the_table_is_tinfoils_list_of_2026_11_13():
    assert pricing.PRICES_CHECKED == "2026-11-13"
    assert pricing.PRICES["deepseek-v4-1-flash"] == pricing.Price(0.60, 1.45, 0.01)
    assert pricing.PII_FILTER_PER_CALL == 0.0002


def test_stale_note_after_thirty_days():
    assert pricing.stale_note(PINNED) == ""
    assert pricing.stale_note(PINNED + datetime.timedelta(days=pricing.STALE_AFTER_DAYS)) == ""
    note = pricing.stale_note(PINNED + datetime.timedelta(days=pricing.STALE_AFTER_DAYS + 1))
    assert note.startswith("the pinned prices are 31 days old") and "shh-code prices --check" in note


def test_prices_and_usage_show_the_stale_note(monkeypatch, capsys):
    monkeypatch.setattr(pricing, "stale_note", lambda today=None: "the pinned prices are 99 days old")
    assert cli.prices_main([], UI(out=io.StringIO(), err=io.StringIO(), color=False)) == 0
    assert "  note: the pinned prices are 99 days old" in capsys.readouterr().out
    u = UsageTracker()
    u.begin_turn()
    u.record("main", 1000, 100, 0, model="glm-5-3")
    assert "(the pinned prices are 99 days old)" in u.table()


def test_no_stale_note_while_recent(monkeypatch, capsys):
    monkeypatch.setattr(pricing, "stale_note", lambda today=None: "")
    assert cli.prices_main([], UI(out=io.StringIO(), err=io.StringIO(), color=False)) == 0
    assert "note:" not in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["--check", "--help"]])
def test_prices_help_exits_zero(argv, capsys):
    err = io.StringIO()
    assert cli.prices_main(argv, UI(out=io.StringIO(), err=err, color=False),
                           fetch=lambda: pytest.fail("help must not fetch")) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("usage: shh-code prices [-h] [--check]") and "--check" in out and "exit 0 when" in out
    assert err.getvalue() == ""


def test_an_unknown_argument_is_still_a_usage_error():
    err = io.StringIO()
    assert cli.prices_main(["--frob"], UI(out=io.StringIO(), err=err, color=False)) == cli.EXIT_USAGE
    assert "usage: shh-code prices [-h] [--check]" in err.getvalue()


# --- the --check download -----------------------------------------------------------------------------------

@pytest.fixture
def served(monkeypatch):
    """Point httpx.Client at a mock transport; `served.body` / `served.headers` set what Tinfoil answers."""
    class S:
        body = json.dumps([{"modelName": "glm-5-3", "pricing": {}}]).encode()
        headers: dict = {}
        seen: list = []

    real = httpx.Client

    def handler(request):
        S.seen.append(request)
        return httpx.Response(200, content=S.body, headers=S.headers)

    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    return S


def test_the_price_list_is_read_raw_and_parsed(served):
    assert cli._fetch_prices() == [{"modelName": "glm-5-3", "pricing": {}}]
    req = served.seen[0]
    assert req.headers["accept-encoding"] == "identity" and "python-httpx" not in req.headers["user-agent"]


def test_an_oversized_price_list_is_refused(served, monkeypatch):
    monkeypatch.setattr(cli, "PRICES_MAX_BYTES", 1000)
    served.body = b"[" + b"0," * 2000 + b"0]"
    with pytest.raises(Exception, match="larger than the 1,000 byte limit"):
        cli._fetch_prices()


def test_a_gzip_bomb_is_capped_by_its_unpacked_size(served, monkeypatch):
    monkeypatch.setattr(cli, "PRICES_MAX_BYTES", 10_000)
    served.body = gzip.compress(b" " * 5_000_000)
    served.headers = {"content-encoding": "gzip"}
    with pytest.raises(Exception, match="byte limit"):
        cli._fetch_prices()


def test_deeply_nested_json_is_an_error_not_a_crash(served):
    served.body = b"[" * 100_000 + b"]" * 100_000
    with pytest.raises(ValueError):
        cli._fetch_prices()


def test_a_failed_download_makes_check_exit_one(served, capsys):
    served.body = b"not json"
    err = io.StringIO()
    assert cli.prices_main(["--check"], UI(out=io.StringIO(), err=err, color=False)) == 1
    assert "could not read" in err.getvalue()
