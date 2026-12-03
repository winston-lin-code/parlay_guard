"""Unit tests for the paper-only EV tracker; no network or real orders."""
from datetime import datetime, timedelta, timezone

import pytest

from src import paper_ev


NOW = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)


def snapshot(token="token-one", *, probability=.75, cost=.50, quote_time=None):
    at = quote_time or NOW
    event = "nba-aaa-bbb-2026-12-03"
    return {
        "games": [{
            "event": event, "slug": event, "sport": "Basketball", "league": "NBA",
            "title": "AAA @ BBB", "start_utc": (NOW + timedelta(hours=1)).isoformat(),
        }],
        "opportunities": [{
            "event": event, "matchup": "AAA @ BBB", "side": "AAA",
            "market": "Match winner", "market_type": "moneyline", "phase": "pregame",
            "token_id": token, "probability": probability, "break_even_probability": cost,
            "quote_utc": at.isoformat(), "screened_ev": .40,
        }],
    }


def test_candidates_use_haircut_and_ignore_stale_and_negative_ev():
    rows = paper_ev.candidates(snapshot(), now=NOW)
    assert len(rows) == 1
    assert rows[0]["screened_ev"] == pytest.approx(.40)
    assert rows[0]["unit_cost"] == .5
    assert rows[0]["max_quote_cost"] == 10
    assert not paper_ev.candidates(snapshot(quote_time=NOW - timedelta(minutes=2)), now=NOW)
    assert not paper_ev.candidates(snapshot(probability=.55, cost=.55), now=NOW)


def test_quarter_kelly_cap_compounds_after_settlement(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    trade = paper_ev.record(snapshot(), "clob:token-one", path=path, now=NOW)
    assert trade["stake"] == 2.00
    with pytest.raises(paper_ev.PaperError, match="Already recorded"):
        paper_ev.record(snapshot(), "clob:token-one", path=path, now=NOW)
    open_stats = paper_ev.dashboard(snapshot(), path)["stats"]
    assert open_stats["available_cash"] == pytest.approx(98)
    assert open_stats["equity_at_cost"] == 100
    assert open_stats["settled_roi"] is None
    win = paper_ev.settle(trade["trade_id"], "win", path=path, now=NOW + timedelta(minutes=3))
    assert win["realized_pnl"] == pytest.approx(2)
    assert win["payout"] == pytest.approx(4)
    stats = paper_ev.dashboard(snapshot(), path)["stats"]
    assert stats["available_cash"] == pytest.approx(102)
    assert stats["bankroll_return"] == pytest.approx(.02)
    assert stats["settled_roi"] == pytest.approx(1.)
    assert stats["wins"] == 1
    with pytest.raises(paper_ev.PaperError, match="already been settled"):
        paper_ev.settle(trade["trade_id"], "loss", path=path)
    second = paper_ev.record(snapshot("token-two", quote_time=NOW + timedelta(minutes=5)), "clob:token-two", path=path,
                             now=NOW + timedelta(minutes=5))
    assert second["stake"] == pytest.approx(2.04)


def test_daily_limit_and_available_quote_liquidity(tmp_path):
    path = tmp_path / "test.sqlite3"
    # With uncapped Quarter-Kelly the formula would stake $10,
    # but the shared daily 5% cap reduces it to $5.
    first = paper_ev.record(snapshot(), "clob:token-one",
                            cap_label="none", path=path, now=NOW)
    assert first["stake"] == 5.00
    with pytest.raises(paper_ev.PaperError, match="daily limits"):
        paper_ev.record(snapshot("token-two"), "clob:token-two",
                        cap_label="none", path=path, now=NOW)
    stats = paper_ev.dashboard(snapshot(), path)["stats"]
    assert stats["open_stake"] == 5
    assert stats["available_cash"] == 95


def test_losses_and_voids_do_not_create_profit(tmp_path):
    path = tmp_path / "test.sqlite3"
    first = paper_ev.record(snapshot(), "clob:token-one", path=path, now=NOW)
    paper_ev.settle(first["trade_id"], "loss", path=path, now=NOW + timedelta(minutes=1))
    stats = paper_ev.dashboard(snapshot(), path)["stats"]
    assert stats["equity_at_cost"] == 98
    assert stats["settled_roi"] == pytest.approx(-1)
    second = paper_ev.record(snapshot("two", quote_time=NOW + timedelta(hours=1)), "clob:two", path=path,
                             now=NOW + timedelta(hours=1))
    paper_ev.settle(second["trade_id"], "void", path=path, now=NOW + timedelta(hours=2))
    stats = paper_ev.dashboard(snapshot(), path)["stats"]
    assert stats["voids"] == 1
    assert stats["realized_pnl"] == pytest.approx(-2)
    assert stats["settled_roi"] == pytest.approx(-1)


def test_other_sports_and_sources_are_normalized():
    snap = {
        "opportunities": [], "games": [],
        "pro_halftime": {"scans": [{"games": [{
            "event": "mlb-mia-nyy-2026-12-03", "league": "mlb",
            "title": "Miami @ Yankees", "quotes": {"home": {
                "side": "Yankees", "probability": .75, "quantity": 10,
                "total_estimate": 4.00, "quote_utc": NOW.isoformat()
            }}
        }]}]},
        "cs2": {"games": [{
            "event": "cs2-alpha-beta", "title": "Alpha vs Beta",
            "sides": [{"name": "Alpha", "probability_low": .72,
                "shares": 6, "total_cost": 3, "quote_utc": NOW.isoformat()}]
        }]},
        "halftime_paper": {"picks": [{
            "event": "wcbb-foo-bar", "league": "WCBB", "title": "Foo @ Bar",
            "side": "Foo", "quote_utc": NOW.isoformat(), "probability": .75,
            "cost": .5
        }]},
    }
    rows = paper_ev.candidates(snap, now=NOW)
    assert {r["league"] for r in rows} == {"MLB", "CS2", "WCBB"}
    assert all(r["screened_ev"] > 0 for r in rows)


def test_remote_writes_require_a_paper_key(monkeypatch):
    monkeypatch.delenv("PG_PAPER_EV_TOKEN", raising=False)
    monkeypatch.delenv("PG_PAPER_EV_ALLOW_LOCAL", raising=False)
    with pytest.raises(paper_ev.PaperError, match="Set PG_PAPER_EV_TOKEN"):
        paper_ev.require_write("127.0.0.1", "")
    monkeypatch.setenv("PG_PAPER_EV_TOKEN", "a-strong-test-key")
    with pytest.raises(paper_ev.PaperError, match="Invalid"):
        paper_ev.require_write("198.51.100.20", "not-the-key")
    paper_ev.require_write("198.51.100.20", "a-strong-test-key")
    monkeypatch.delenv("PG_PAPER_EV_TOKEN")
    monkeypatch.setenv("PG_PAPER_EV_ALLOW_LOCAL", "1")
    paper_ev.require_write("127.0.0.1", "")


def test_csv_export_contains_full_settlement_audit(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    order = paper_ev.record(snapshot(), "clob:token-one", path=path, now=NOW)
    paper_ev.settle(order["trade_id"], "win", path=path,
                    now=NOW + timedelta(minutes=1))
    csv_text = paper_ev.history_csv(path)
    assert "opportunity_key" in csv_text.splitlines()[0]
    assert "clob:token-one" in csv_text
    assert ",win," in csv_text


def test_passwordless_paper_access_only_with_explicit_local_optin(monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_NO_AUTH", "1")
    monkeypatch.delenv("PG_PAPER_EV_TOKEN", raising=False)
    paper_ev.require_access("127.0.0.1", "", host="127.0.0.1:8000",
                            origin="http://127.0.0.1:8000",
                            fetch_site="same-origin")
    # Uvicorn may see the remote tailnet peer's address through a proxy header.
    paper_ev.require_access("100.82.2.10", "", host="hp-laptop.example.ts.net",
                            origin="https://hp-laptop.example.ts.net",
                            fetch_site="same-origin")
    with pytest.raises(paper_ev.PaperError, match="only configured"):
        paper_ev.require_access("198.51.100.5", "", host="untrusted-public.example",
                                fetch_site="same-origin")
    with pytest.raises(paper_ev.PaperError, match="Cross-origin"):
        paper_ev.require_access("127.0.0.1", "", host="hp-laptop.example.ts.net",
                                origin="https://malicious.example", fetch_site="same-origin")
    with pytest.raises(paper_ev.PaperError, match="Cross-site"):
        paper_ev.require_access("127.0.0.1", "", host="127.0.0.1:8000",
                                fetch_site="cross-site")
    with pytest.raises(paper_ev.PaperError, match="requires HTTPS"):
        paper_ev.require_access("127.0.0.1", "", host="hp-laptop.example.ts.net",
                                origin="http://hp-laptop.example.ts.net",
                                fetch_site="same-origin")


def test_passwordless_mode_is_off_by_default(monkeypatch):
    monkeypatch.delenv("PG_PAPER_EV_NO_AUTH", raising=False)
    monkeypatch.delenv("PG_PAPER_EV_TOKEN", raising=False)
    monkeypatch.delenv("PG_PAPER_EV_ALLOW_LOCAL", raising=False)
    with pytest.raises(paper_ev.PaperError, match="Set PG_PAPER_EV_TOKEN"):
        paper_ev.require_access("127.0.0.1", "", host="127.0.0.1:8000")
