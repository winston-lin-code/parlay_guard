"""All fixtures are synthetic. No scanner startup or exchange access."""

from copy import deepcopy
from datetime import datetime, timezone, timedelta
import socket
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src import adaptive_lab as lab, reader, inplay_api, paper_strategies
from src import wcbb_anytime as wcbb

NOW = datetime(2026, 12, 25, 22, 0, tzinfo=timezone.utc)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "legacy.sqlite"))
    monkeypatch.delenv("PG_PAPER_EV_NO_AUTH", raising=False)
    monkeypatch.setenv("PG_PAPER_EV_TOKEN", "sample")
    monkeypatch.setattr(
        socket.socket, "connect", lambda *args: pytest.fail("Network call")
    )
    app = FastAPI()
    app.include_router(inplay_api.router)
    return TestClient(app, headers={"x-paper-key": "sample"})


def pick(i, league="NBA", period=1, market=None, line=210.5, price=0.55):
    def book(p):
        return dict(
            timestamp=NOW.timestamp() * 1000,
            min_order_size=1,
            asks=[dict(price=p, size=500)],
        )

    token = str(market or i)
    game = dict(espn_id=str(i), period=period, clock="08:23")
    row = lab.capture(
        game,
        dict(
            conditionId=token,
            question=f"NY vs GS: O/U {line}",
            sportsMarketType="totals",
        ),
        [(token + "a", "Under", 0.8), (token + "b", "Over", 0.2)],
        (0, 1),
        {token + "a": book(0.4), token + "b": book(price)},
        NOW,
        "live",
        league,
        "NY @ GS",
        f"{league.lower()}-ny-gs-2026-12-25",
    )[0]
    return row | dict(reader=True)


def get(c, **params):
    res = c.get("/api/adaptive/reader", params=params)
    assert res.status_code == 200, res.text
    return res.json()


def settle(i, total):
    lab.grade_game(
        None,
        f"NBA:{i}",
        dict(home_score=100, away_score=total - 100),
        (NOW + timedelta(hours=2)).isoformat(),
    )


def test_live_reader_private_default_and_legacy(client):
    assert "Live Reader" in client.get("/inplay").text
    assert "Live EV Scanner" in client.get("/inplay?legacy=1").text
    assert "Live Reader" in client.get("/live-reader").text
    assert (
        client.get("/api/adaptive/reader", headers={"x-paper-key": "wrong"}).status_code
        == 403
    )
    lab.ingest([pick(0) | {"reader": False}], now=NOW)
    assert not get(client)["feed"]
    s = get(client)
    assert len(s["stats"]) == 32 and all(r["roi"] is None for r in s["stats"])
    assert get(client, since=s["revision"]) == {"unchanged": True}
    assert s["paper_only"] and s["settings"]["daily_cap"] is None


@pytest.mark.parametrize(
    "league,period,allowed,side",
    [
        ("CBB", 1, True, "Over"),
        ("CBB", 2, False, "Over"),
        ("NBA", 2, True, "Over"),
        ("WCBB", 2, True, "Under"),
        ("NFL", 1, True, "Under"),
        ("WCBB", 3, False, "Under"),
        ("NFL", 3, False, "Under"),
        ("NBA", 5, False, "Over"),
        ("NBA", None, False, "Over"),
    ],
)
def test_league_period_policy(client, league, period, allowed, side):
    lab.ingest([pick(1, league, period)], now=NOW)
    item = get(client, feed="wagers" if allowed else "rejected")["feed"][0]
    assert item["selection"] == side and item["league"] == league
    assert item["entry"] == (0.55 if side == "Over" else 0.4)
    assert item["stake"] == (5 if allowed else 0)
    if not allowed:
        assert item["reason"] == "period_excluded"


def test_category_and_version_isolation(client):
    lab.ingest([pick(1)], now=NOW)
    c = deepcopy(lab.DEFAULT)
    c["reader"]["NBA"]["under"] = "enable"
    c["reader"]["NFL"]["under"] = "reverse"
    lab.save_settings(c, expected_version=1)
    lab.ingest([pick(2), pick(3, "NFL")], now=NOW)
    settle(1, 220)
    assert get(client, version=1)["feed"][0]["status"] == "win"
    assert len(get(client)["feed"]) == 2
    assert get(client, league="NBA")["feed"][0]["category"] == "Natural Under"
    assert (
        get(client, sport="Football", source="reversed")["feed"][0]["category"]
        == "Reversed Under to Over"
    )
    assert get(client, market="Over")["feed"] == []
    assert get(client, probability_min=0.9)["feed"] == []
    assert get(client, day_max="2026-12-24")["feed"] == []
    assert (
        get(
            client,
            price_min=0.54,
            ev_min=0.2,
            phase="live",
            period="Q1",
            status="pending",
        )["feed"][0]["league"]
        == "NFL"
    )


def test_incremental_roi_drawdown_reopen_and_void(client):
    lab.ingest(
        [pick(1), pick(2), pick(3), pick(4, line=210), pick(5), pick(6)], now=NOW
    )
    settle(1, 220)
    settle(2, 200)
    settle(3, 200)
    settle(4, 210)
    lab.confirm_void("NBA:5", "5", "https://example.org/result")
    lab.confirm_void("NBA:5", "5", "https://example.org/result")
    settle(1, 201)
    full = get(client)
    record = next(x for x in full["stats"] if x["total"])
    assert (record["total"], record["pending"], record["settled"]) == (6, 1, 5)
    assert (record["wins"], record["losses"], record["pushes"], record["voids"]) == (
        1,
        2,
        1,
        1,
    )
    assert record["win_rate"] == pytest.approx(1 / 3)
    assert record["roi"] == pytest.approx((5 / 0.55 - 15) / 25)
    assert record["streak"] == 2 and record["drawdown"] == pytest.approx(10)
    assert record["staked"] == 30 and record["avg_price"] == pytest.approx(0.55)
    assert get(client, period="Q1")["stats"] == full["stats"]
    assert get(client, status="loss")["feed"][0]["pnl"] == -5
    lab.ingest([pick(7)], now=NOW)
    assert get(client)["feed"][0]["stake"] == 4.70


def test_limits_and_missing_opposite(client):
    rows = [
        pick(1, market="first"),
        pick(1, market="second", line=212.5),
        pick(1, market="third", line=214.5),
        pick(2) | dict(opposite=None),
    ]
    lab.ingest(rows, now=NOW)
    assert len(get(client)["feed"]) == 2
    assert {p["reason"] for p in get(client, feed="rejected")["feed"]} == {
        "limit_or_minimum",
        "missing_opposite_quote",
    }
    lab.ingest([pick(i) for i in range(10, 30)], now=NOW)
    assert sum(x["stake"] for x in get(client)["feed"]) == 100
    assert get(client, feed="rejected")["feed"][0]["reason"] == "insufficient_cash"


def test_categories():
    for kind, side, index, rev in [
        ("moneyline", "Away", 0, 7),
        ("spreads", "Away", 1, 6),
        ("totals", "Over", 2, 5),
        ("totals", "Under", 3, 4),
    ]:
        for act, i in (("enable", index), ("reverse", rev)):
            assert (
                reader.category(dict(market_type=kind, side=side), dict(action=act))
                == reader.CATEGORIES[i]
            )


def test_wcbb_reuses_verified_book(client, monkeypatch, tmp_path):
    from test_wcbb_anytime import NOW as at, EVENT, inputs, fixture

    contract, summary, book = inputs(1, 0.73, ".50")
    monkeypatch.setattr(wcbb, "now", lambda: at)
    monkeypatch.setattr(wcbb, "read_json", lambda *a, **k: summary)
    monkeypatch.setattr(wcbb, "public", lambda *a, **k: {"marketData": book})
    monkeypatch.setattr(wcbb.halftime_paper, "scores", lambda *a: [fixture()])
    monkeypatch.setattr(
        wcbb.halftime_paper,
        "live_inventory",
        lambda *a, **k: ({"WCBB": [(EVENT, contract)]}, []),
    )
    path = tmp_path / "legacy_wcbb.sqlite"
    result = wcbb.scan(path, adaptive=True)
    assert not path.exists() and len(result["adaptive"]) == 1
    r = result["adaptive"][0]
    assert (
        r["league"] == "WCBB" and r["period"] == "Q1" and r["opposite"]["quote"] is None
    )
    lab.ingest([r | {"reader": True}], now=at)
    assert get(client)["feed"][0]["category"] == "Moneyline"


def test_legacy_engine_skips_reader(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        paper_strategies.paper_ev,
        "candidates",
        lambda *args: [dict(event="a", league="NBA"), dict(event="b", league="NFL")],
    )
    assert (
        paper_strategies.tick({}, tmp_path / "legacy.sqlite", exclude_reader=True)[
            "inserted"
        ]
        == 0
    )


def test_record_snapshot_and_bounded_dashboard(client, monkeypatch):
    candidate = pick(77)
    candidate.pop("reader")
    snapshot = {"adaptive": [candidate]}
    ingest = lab.ingest
    monkeypatch.setattr(lab, "ingest", lambda rows: ingest(rows, now=NOW))
    lab.record_snapshot(snapshot)
    assert snapshot == {}
    with lab.database(read_only=True) as db:
        trace = []
        db.set_trace_callback(trace.append)
        result = reader.query(db, {}, *lab.settings(db))
    assert result["feed"][0]["selection"] == "Over"
    assert any("FROM reader_stats" in sql for sql in trace)
    reads = [sql for sql in trace if "observations" in sql or "positions" in sql]
    assert len(reads) == 1 and "LIMIT 31" in reads[0]
    assert get(client)["stats"] == result["stats"]


def test_verified_nfl_half_payout(client):
    candidate = pick(27, "NFL")
    candidate.update(
        market_type="moneyline",
        market="Full-game moneyline",
        side="Home",
        bound=("margin", "home", 0),
        half_payout_tie=True,
    )
    lab.ingest([candidate], now=NOW)
    lab.grade_game(None, "NFL:27", dict(home_score=21, away_score=21), NOW.isoformat())
    row = get(client, league="NFL", market="Moneyline")["stats"][0]
    assert row["half"] == 1 and row["win_rate"] is None
    assert row["profit"] == pytest.approx(1.25)
    assert row["roi"] == pytest.approx(0.25)


def test_duplicate_conflict_and_version_preserve_cash(client):
    first = pick(1)
    duplicate = pick(1, market="same")
    lab.ingest([first, first, duplicate], now=NOW)
    c = deepcopy(lab.DEFAULT)
    c["reader"]["NBA"]["under"] = "enable"
    lab.save_settings(c)
    lab.ingest([pick(1, market="conflict")], now=NOW)
    assert get(client, feed="rejected")["feed"][0]["reason"] == "opposing_position"
    assert get(client, version=1, feed="rejected")["feed"][0]["reason"] == "duplicate"
    assert len(get(client, version=1)["feed"]) == 1


def test_reader_activity_tracks_workers_without_wagers(client, monkeypatch):
    state = inplay_api.ScanState()
    monkeypatch.setattr(inplay_api, "scanner", state)
    url = "/api/adaptive/reader/activity"
    assert client.get(url, headers={"x-paper-key": "wrong"}).status_code == 403
    assert client.get(url).json()["NBA"]["state"] == "stopped"
    state.reader_started = inplay_api.time.monotonic()
    assert client.get(url).json()["NBA"]["state"] == "starting"
    state.record_live_check("NBA", {"adaptive": [], "warnings": []})
    state.record_live_check("NFL", {"waiting_for_feed": True})
    state.record_live_check("CBB", {"warnings": ["feed error"]})
    state.record_live_check("WCBB", {"adaptive": [pick(1, "WCBB", 4)]})
    checks = client.get(url).json()
    assert checks["NBA"]["state"] == "active" and checks["NBA"]["selections"] == 0
    assert checks["NFL"]["state"] == "waiting"
    assert checks["CBB"]["state"] == "limited"
    assert checks["WCBB"]["selections"] == 1
    assert get(client)["feed"] == []
    state.reader_checks["NBA"] = (state.reader_started - 61, "active", 0)
    assert client.get(url).json()["NBA"]["state"] == "stale"
    state.shutdown()
    assert client.get(url).json()["NBA"]["state"] == "stopped"


def test_scanner_warning_clears_on_next_pass(client, monkeypatch):
    state = inplay_api.ScanState()
    monkeypatch.setattr(inplay_api, "scanner", state)
    state.reader_started = inplay_api.time.monotonic()
    url = "/api/adaptive/reader/activity"
    state.record_live_check("NBA", {"warnings": ["CLOB quotes: HTTP 429"]})
    assert client.get(url).json()["NBA"]["warnings"] == ["CLOB quotes: HTTP 429"]
    state.record_live_check("NBA", {"warnings": []})
    assert "warnings" not in client.get(url).json()["NBA"]


def test_legacy_five_current_equity_no_daily_limit(client):
    c = get(client)["settings"]
    c.update(profile="all_percent_5", start=105.42, rules=[], daily_cap=None)
    for policy in c["reader"].values():
        policy["under"] = "enable"
    response = client.post("/api/adaptive/settings", json=dict(c, expected_version=1))
    assert response.status_code == 200
    lab.ingest([pick(i) for i in range(1, 6)], now=NOW)
    report = get(client)
    assert report["version"] == 2
    assert len(report["feed"]) == 4
    assert all(p["selection"] == "Under" and p["stake"] == 5.27 for p in report["feed"])
    assert get(client, feed="rejected")["feed"][0]["reason"] == "open_exposure_limit"
    settle(1, 200)
    lab.ingest([pick(6)], now=NOW + timedelta(seconds=1))
    assert get(client)["feed"][0]["stake"] == 5.66
    assert get(client, version=1)["feed"] == []
    for changed in [dict(stake=0.01), dict(daily_cap=0.05), dict(min_ev=0.1)]:
        assert (
            client.post("/api/adaptive/settings", json=c | changed).status_code == 422
        )


def test_legacy_one_percent_unchanged():
    row = dict(screened_probability=0.171, screened_ev=0.48, unit_cost=0.1151)
    original = paper_strategies.proposed_stake(
        paper_strategies.INDEX["all_percent"], row, 105.42
    )
    five = paper_strategies.proposed_stake(paper_strategies.LEGACY_FIVE, row, 105.42)
    assert original["proposed"] == pytest.approx(1.0542)
    assert original["global_cap"] == pytest.approx(3.1626)
    assert five["proposed"] == pytest.approx(5.271)


@pytest.mark.parametrize("league,period,clock,window", [
    ("CBB", "H1", "18:00", "Early"), ("NBA", "Q2", "08:00", "Middle"),
    ("WCBB", "Q1", "03:00", "Late"), ("NFL", "Q4", "15:01", "Unsplit"),
    ("NBA", "OT", "03:00", "Unsplit"), ("NBA", "Q2", "", "Unsplit"),
])
def test_signal_windows(league, period, clock, window):
    from src.reader_timing import timing
    assert timing(dict(league=league, period=period, phase="live", clock=clock)) == (period, window)


def test_timing_isolated_results(client):
    from contextlib import closing
    import json
    from unittest.mock import Mock
    from src import reader_timing as timing, adaptive_execution as executor

    url = "/api/adaptive/reader/timing?version=2"
    assert client.get(url, headers={"x-paper-key": "wrong"}).status_code == 403
    cfg = deepcopy(reader.DEFAULTS)
    cfg["NBA"]["pregame"] = True
    lab.save_settings({"reader": cfg})
    pre = pick(2) | dict(phase="pregame", period="Pre", start_utc=(NOW+timedelta(minutes=10)).isoformat())
    lab.ingest([pick(1), pre], now=NOW)
    settle(1, 200)
    paper = client.get(url+"&source=paper").json()["groups"]
    assert len(paper) == 2
    assert paper[0]["window"] == "Under 15 min before"
    assert paper[1]["losses"] == 1
    assert paper[1]["category"] == "Reversed Under to Over"
    assert client.get(url).json()["missing"]
    payload = dict(marketSlug="test", intent="ORDER_INTENT_BUY_SHORT", quantity=2)
    with closing(executor.ledger(lab.database_path().with_name("adaptive_us_orders.sqlite3"))) as db:
        with db:
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?)",
                       ("NBA:1",pick(1)["event"],1,2,"2026-12-25","1.50",
                        json.dumps(payload),timing.FILLED,"verified"))
            db.execute("INSERT INTO attempts(game,signal,version,state) VALUES('NBA:2',2,2,'submitted')")
    group, = client.get(url).json()["groups"]
    assert group["total"] == 1 and group["settled"] == 0
    exchange = Mock()
    exchange.orders.retrieve.return_value = dict(order=dict(
        **payload, state=timing.FILLED, cumQuantity="2", id="verified"))
    def amount(value):
        return dict(currency="USD",value=str(value))
    before = dict(marketMetadata=dict(slug="test"),netPosition="-3",
                  cost=amount("1.2"),realized=amount("0"))
    resolution = dict(beforePosition=before,afterPosition=dict(netPosition="0",realized=amount(".8")),
                      updateTime=(NOW+timedelta(hours=3)).isoformat())
    exchange.portfolio.activities.return_value = dict(activities=[
        dict(type=timing.RESOLUTION, positionResolution=resolution)])
    timing.sync(exchange)
    assert client.get(url).json()["groups"][0]["settled"] == 0
    before["netPosition"] = "-2"
    timing.sync(exchange)
    timing.sync(exchange)
    assert exchange.orders.retrieve.call_count == 2
    group, = client.get(url).json()["groups"]
    assert (group["stake"],group["profit"],group["wins"]) == (1.2,.8,1)
    assert client.get(url+"&source=paper").json()["groups"] == paper
    assert not client.get(url.replace("=2","=1")).json()["groups"]
    exchange.orders.create.assert_not_called()
