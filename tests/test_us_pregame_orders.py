from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from src import us_pregame_orders as runner

NOW = datetime(2026, 12, 6, 15, tzinfo=timezone.utc)


@pytest.mark.parametrize("league,ev,starts_in,changed,submitted", [
    ("nba", .16, 30, False, True),
    ("nfl", .16, 30, False, True),
    ("cbb", .16, 30, False, True),
    ("cfb", .16, 30, False, True),
    ("cbb", .149, 30, False, False),
    ("cbb", .16, 4, False, False),
    ("cbb", .16, 30, True, False),
])
def test_pregame_runner_requires_current_signal_and_fresh_us_ev(
        monkeypatch, league, ev, starts_in, changed, submitted):
    slug = f"{league}-away-home-2026-12-06"
    pick = {"event": slug, "token_id": "pick", "side": "Away", "phase": "pregame",
            "market": "winner", "market_type": "moneyline", "probability": .91,
            "quote_utc": NOW.isoformat()}
    start = NOW + timedelta(minutes=starts_in)
    state = {"opportunities": [pick], "games": [
        {"event": slug, "phase": "pregame", "start_utc": start.isoformat()}]}
    latest = {**state, "opportunities": [{**pick, "phase": "live"}]} if changed else state
    snapshots = iter((state, latest))
    monkeypatch.setattr(runner, "now", lambda: NOW)
    monkeypatch.setattr(runner, "public", lambda path, **kw: (
        {"event": {}} if "events" in path else {"marketData": {}}))
    market = {"slug": "market", "marketSides": [{"long": True}]}
    monkeypatch.setattr(runner, "match_contract", lambda selected, event, tip: (market, True))
    monkeypatch.setattr(runner, "best_order_quote", lambda *args, **kw: (
        {"marketSlug": "market"}, {"screened_ev": ev}))
    calls = []

    def place(entry, payload):
        calls.append((entry, payload))
        return {"status": "live_order_recorded"}

    orders = SimpleNamespace(recent=lambda **kw: [], stake_cap=lambda: Decimal("2.50"), place=place)
    results = runner.scan(lambda: next(snapshots), orders)
    assert bool(calls) is submitted
    assert sum(row["submitted"] for row in results) == int(submitted)
    if submitted:
        assert calls[0][0]["stake_cap"] == "2.50"
        assert calls[0][0]["event"] == slug
