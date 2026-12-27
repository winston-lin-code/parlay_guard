import csv
import io
import json
import socket
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src import adaptive_lab as lab, adaptive_replay as replay, adaptive_api
from src.inplay_scan import market_probabilities
from statistics import NormalDist

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)


def rows(market="m1", event="1", line=210.5, age=0, opposite=True, now=NOW):
    def book(price):
        return dict(
            timestamp=(now.timestamp() - age) * 1000,
            min_order_size="1",
            asks=[dict(price=price, size="500")],
        )

    books = {"1": book(".40")}
    if opposite:
        books["2"] = book(".67")
    records = lab.capture(
        {"espn_id": event},
        dict(
            conditionId=market,
            question=f"NY vs GS: O/U {line}",
            sportsMarketType="totals",
        ),
        [("1", "Under", 0.8), ("2", "Over", 0.2)],
        (0, 1),
        books,
        now,
        "pregame",
        "NBA",
        "NY @ GS",
        "nba-ny-gs-2026-12-23",
    )
    # Different exchange contracts have different outcome tokens.
    for r in records:
        r["token"] = market + r["token"]
    return records


def final(total):
    return dict(
        home_score=100, away_score=total - 100, home_aliases={"gs"}, away_aliases={"ny"}
    )


def test_forward_pair_is_executable_and_paper_only(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    path = tmp_path / "lab"
    lab.ingest(rows(), path, NOW)
    v, c, positions, reasons = lab.rows(path)
    assert len(positions) == 1 and reasons == {"filter": 1}
    p = positions[0]
    assert (p["side"], p["stake"], p["price"]) == ("Over", 5, 0.67)
    with lab.database(path) as db:
        x = db.execute("SELECT data,decision FROM observations LIMIT 1").fetchone()
        assert json.loads(x["data"])["side"] == "Under"
        d = json.loads(x["decision"])
        assert d["signal"] == "experimental reversal" and d["ev"] == pytest.approx(
            0.15 / 0.67 - 1
        )


def test_missing_quote_and_staleness(tmp_path):
    path = tmp_path / "lab"
    lab.ingest(rows(opposite=False), path, NOW)
    lab.ingest(rows("m2"), path, NOW + timedelta(seconds=36))
    assert lab.rows(path)[3] == {"missing_opposite_quote": 1, "stale_quote": 2}


def test_concurrent_restart_duplicates_and_history_isolation(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy.db"
    legacy.write_bytes(b"existing account bytes")
    monkeypatch.setenv("PG_PAPER_EV_DB", str(legacy))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda _: lab.ingest(rows(), now=NOW), range(12)))
    lab.ingest(rows(now=NOW + timedelta(seconds=1)), now=NOW + timedelta(seconds=1))
    assert len(lab.rows()[2]) == 1 and lab.rows()[3]["duplicate"] == 1
    assert legacy.read_bytes() == b"existing account bytes"
    with lab.database() as db:
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 4


def test_caps_cash_conflicts_and_partial_stakes(tmp_path):
    path = tmp_path / "lab"
    lab.save_settings({"stake": 0.08}, path)
    for i in range(3):
        lab.ingest(rows(str(i), line=210.5 + i), path, NOW)
    assert [p["stake"] for p in lab.rows(path)[2]] == [8, 2]
    assert lab.rows(path)[3]["limit_or_minimum"] == 1
    lab.save_settings({"rules": []}, path)
    lab.ingest(rows("new", line=208.5), path, NOW)
    assert lab.rows(path)[3]["opposing_position"] == 1
    path = tmp_path / "cash"
    lab.save_settings({"stake": 1, "game_cap": None}, path)
    lab.ingest(rows(), path, NOW)
    lab.ingest(rows("other", "2"), path, NOW)
    assert lab.rows(path)[3]["insufficient_cash"] == 1


@pytest.mark.parametrize(
    "total,grade,pnl", [(211, "win", 5 / 0.67 - 5), (209, "loss", -5), (210, "push", 0)]
)
def test_settlement_compounds_once(tmp_path, total, grade, pnl):
    path = tmp_path / "lab"
    lab.ingest(rows(line=210), path, NOW)
    when = NOW + timedelta(hours=2)
    for _ in range(2):
        lab.grade_game(path, "NBA:1", final(total), when.isoformat())
    p = lab.rows(path)[2][0]
    assert p["grade"] == grade and p["pnl"] == pytest.approx(pnl)
    if grade == "push":
        assert lab.payout(p, "push") == 0
    lab.ingest(rows("new", "2", now=when), path, when)
    assert lab.rows(path)[2][1]["stake"] == int((100 + pnl) * 5) / 100


def test_one_game_and_drawdown_pause(tmp_path):
    path = tmp_path / "lab"
    lab.save_settings({"one_game": True, "pause_drawdown": 0.04}, path)
    lab.ingest(rows() + rows("second", line=211.5), path, NOW)
    assert lab.rows(path)[3]["one_per_game"] == 1
    lab.grade_game(path, "NBA:1", final(209), NOW.isoformat())
    lab.ingest(rows("third", "2"), path, NOW)
    assert lab.rows(path)[3]["paused"] >= 1


def test_replay_chronology_and_open_cash():
    entries = []
    for i in range(4):
        t = NOW + timedelta(hours=i)
        r = rows(str(i), str(i), now=t)[0]
        entries.append(
            (
                r,
                "loss" if i == 0 else None,
                (NOW + timedelta(minutes=90)).isoformat() if i == 0 else None,
            )
        )
    c = lab.config({"stake": 0.5, "game_cap": None})
    ps, reason = replay.replay(entries, c)
    assert ps[0]["grade"] == "win" and ps[1]["stake"] == 50
    assert ps[2]["stake"] == 62.31
    assert ps[3]["stake"] == 12.31
    assert replay.replay(entries, c) == (ps, reason)


def test_end_to_end_private_api_and_export_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "old.sqlite"))
    monkeypatch.setenv("PG_PAPER_EV_TOKEN", "test-token")
    app = FastAPI()
    app.include_router(adaptive_api.router)
    client = TestClient(app)
    assert client.get("/api/adaptive").status_code == 403
    client.headers.update({"x-paper-key": "test-token"})
    assert client.get("/adaptive-lab").status_code == 200
    assert (
        client.post("/api/adaptive/settings", json={"real_money": True}).status_code
        == 422
    )
    for i in range(5):
        t = NOW + timedelta(days=i)
        lab.ingest(rows(str(i), str(i), now=t), now=t)
        lab.grade_game(None, "NBA:" + str(i), final(211), t.isoformat())
    content = client.get("/api/adaptive/export/observations").text
    request = dict(csv=content, options={"compare": True})
    a = client.post("/api/adaptive/replay", json=request)
    assert (
        a.status_code == 200
        and a.json() == client.post("/api/adaptive/replay", json=request).json()
    )
    assert len(a.json()["comparisons"]) >= 60 and a.json()["sample"] == 4
    assert client.get("/api/adaptive/risk").json()["game"]["blocks"] == 5
    assert client.get("/api/adaptive").json()["metrics"]["settled"] == 5


@pytest.mark.parametrize("labels", [["Under", "Over"], ["Over", "Under"]])
def test_total_probability_orientation_in_both_token_orders(labels):
    market = dict(
        sportsMarketType="totals",
        question="NY vs GS: O/U 215.5",
        line=215.5,
        outcomes=labels,
        clobTokenIds=["1", "2"],
    )
    frame = (0.5, NormalDist(0, 10), NormalDist(200, 10))
    result = market_probabilities(market, dict(home="ny", away="gs"), frame)
    assert next(p for _, side, p in result if side == "Under") == pytest.approx(
        frame[2].cdf(215.5)
    )
    assert (
        market_probabilities(
            market | {"line": 205.5}, dict(home="ny", away="gs"), frame
        )
        is None
    )


def test_official_void_releases_reservation(tmp_path):
    path = tmp_path / "db"
    lab.ingest(rows(), path, NOW)
    for _ in range(2):
        lab.confirm_void("NBA:1", "m1", "https://example.org/official-result", path)
    p = lab.rows(path)[2][0]
    assert p["grade"] == "void" and p["pnl"] == 0
    assert replay.metrics([p], lab.DEFAULT)["cash"] == 100


def test_settlement_poll_uses_canonical_id(tmp_path, monkeypatch):
    from src import paper_auto_settlement as results

    path = tmp_path / "db"
    lab.ingest(rows(), path, NOW)
    monkeypatch.setattr(
        results,
        "fetch_results",
        lambda *a, **k: [final(205) | {"id": "2"}, final(211) | {"id": "1"}],
    )
    lab.settle_finals(path, NOW + timedelta(hours=4))
    assert lab.rows(path)[2][0]["grade"] == "win"


def test_legacy_duplicates_daily_budget_and_realized_cash():
    fields = dict(
        opportunity_key="1",
        event="nba-game",
        league="NBA",
        sport="Basketball",
        title="NY @ GS",
        market="NY vs GS: O/U 210.5",
        market_type="totals",
        side="Under",
        phase="pregame",
        price=".40",
        probability=".8",
        screened_probability=".75",
        ev=".875",
        quote_utc=NOW.isoformat(),
        opened_utc=NOW.isoformat(),
        status="win",
        settled_utc=(NOW + timedelta(hours=2)).isoformat(),
        stake_breakdown='{"limits":{"quote cap":3}}',
    )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(
        [fields, fields, fields | {"opportunity_key": "2", "event": "nba-other"}]
    )
    entries, gaps = replay.parse_csv(out.getvalue())
    assert gaps["duplicate rows"] == 1
    original, rejected = replay.replay(
        entries, lab.config({"rules": [], "daily_cap": 0.05})
    )
    assert [p["stake"] for p in original] == [3, 2]
    ps, rejected = replay.replay(entries, lab.DEFAULT)
    assert ps == [] and rejected == {"missing_opposite_quote": 2}


def test_pregame_probability_rule_and_cross_market_exposure(tmp_path):
    c = lab.config(
        {
            "rules": [
                dict(
                    league="CBB",
                    phase="pregame",
                    side="Under",
                    probability=[0.65, 0.8],
                    action="exclude",
                )
            ]
        }
    )
    r = rows()[0]
    assert lab.action(c, r | {"league": "CBB"}) == "exclude"
    assert lab.action(c, r | {"league": "CBB", "phase": "live"}) == "enable"
    account = lab.Account(lab.config({"stake": 0.08, "rules": []}))
    d = account.consider(r)
    account.reserve(lab.position(r, d))
    ml = r | dict(
        market="Full-game moneyline",
        market_type="moneyline",
        side="New York",
        market_id="winner",
        bound=None,
    )
    assert account.consider(ml)["stake"] == 2


def test_spread_reference_alias_uses_verified_outcome_order():
    levels = {
        "timestamp": NOW.timestamp() * 1000,
        "min_order_size": 1,
        "asks": [{"price": 0.5, "size": 20}],
    }
    market = dict(
        sportsMarketType="spreads",
        conditionId="m",
        question="Spread: NYK (-3.5)",
        line=-3.5,
    )
    pair = lab.capture(
        dict(espn_id="game", away="GSW", home="NYK"),
        market,
        [("1", "Knicks", 0.55), ("2", "Warriors", 0.45)],
        (0, 1),
        dict.fromkeys(("1", "2"), levels),
        NOW,
        "live",
        "NBA",
        "GS @ NY",
        "nba-game",
        "70–71",
    )
    assert pair[0]["bound"] == ("margin", "home", 3.5)
    assert pair[1]["bound"] == ("margin", "away", -3.5)


def test_position_links_and_log_versions(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "paper.sqlite"))
    original = rows()
    lab.ingest(original, now=NOW)
    lab.save_settings({"stake": 0.04})
    placed = NOW + timedelta(seconds=3)
    current = rows("m2", "2")
    for r in current:
        r["market_slug"] = "nba-ny-gs-2026-12-23-total-210pt5"
    lab.ingest(current, now=placed)
    summary = adaptive_api.summary()
    old, new = summary["positions"]
    assert old["event"] == original[0]["event"] and old["market_slug"] is None
    assert new["market_slug"] == current[0]["market_slug"]
    assert new["opened"] == placed.isoformat()
    assert old["version"] < new["version"] == summary["version"]
    active = adaptive_api.logs(version=summary["version"])
    assert len(active) == 2 and len(adaptive_api.logs()) == 4
    assert all(r["version"] == summary["version"] for r in active)


def test_active_strategy_preserves_wagers_across_pause_and_repeat_save(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "old.sqlite"))
    lab.ingest(rows(), now=NOW)
    lab.save_settings(lab.DEFAULT)
    assert adaptive_api.summary()["version"] == 1
    lab.save_settings({"paused": True})
    lab.save_settings({"paused": False})
    summary = adaptive_api.summary()
    assert summary["version"] == 3
    assert summary["activity"] == {"first_version": 1, "detected": 2}
    assert len(adaptive_api.logs(version=3, first=1)) == 2
    lab.save_settings({"stake": 0.04})
    lab.save_settings({"stake": 0.05})
    summary = adaptive_api.summary()
    assert summary["activity"] == {"first_version": 5, "detected": 0}
    assert len(summary["positions"]) == 1
    assert summary["positions"][0]["version"] == 1


def test_dashboard_snapshot_during_writer(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "paper.sqlite"))
    lab.ingest(rows(), now=NOW)
    connect = sqlite3.connect
    with lab.database() as writer:
        writer.execute("UPDATE positions SET stake=1")
        monkeypatch.setattr(sqlite3, "connect", lambda path, **kw: connect(path, timeout=0.1))
        assert adaptive_api.summary()["positions"][0]["stake"] == 5
        assert len(adaptive_api.logs()) == 2
        with lab.database(read_only=True) as reader:
            with pytest.raises(sqlite3.OperationalError):
                reader.execute("DELETE FROM positions")


def test_dashboard_survives_invalid_audit_json(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "paper.sqlite"))
    monkeypatch.setenv("PG_PAPER_EV_TOKEN", "test-token")
    lab.ingest(rows(), now=NOW)
    before = adaptive_api.summary()["metrics"]
    with lab.database() as db:
        db.execute("UPDATE observations SET data='bad', decision='{' WHERE id IN (SELECT id FROM positions)")
    app = FastAPI()
    app.include_router(adaptive_api.router)
    client = TestClient(app, headers={"x-paper-key": "test-token"})
    response = client.get("/api/adaptive")
    assert response.status_code == 200
    result = response.json()
    assert result["metrics"]["cash"] == before["cash"]
    assert result["positions"][0]["stake"] == 5
    assert result["activity"]["invalid_decisions"] == 1
    assert result["rejected"] == {"filter": 1}


def test_pending_poll_reads_during_writer(tmp_path, monkeypatch):
    from src import paper_auto_settlement as results

    path = tmp_path / "lab"
    lab.ingest(rows(), path, NOW)
    connect = sqlite3.connect
    calls = []
    monkeypatch.setattr(results, "fetch_results", lambda *a, **kw: calls.append(a) or [])
    with lab.database(path) as db:
        db.execute("UPDATE observations SET grade='void'")
        monkeypatch.setattr(sqlite3, "connect", lambda path, **kw: connect(path, timeout=0.1))
        lab.settle_finals(path, NOW)
    assert calls


def test_ingest_and_grade_without_sqlite_json(tmp_path, monkeypatch):
    path = tmp_path / "lab"
    connect = sqlite3.connect

    def limited(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.create_function("json_extract", 2, None)
        db.create_function("json_set", 5, None)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", limited)
        lab.ingest(rows(), path, NOW)
        lab.ingest(rows("m2", "2"), path, NOW)
        lab.grade_game(path, "NBA:1", final(211), NOW.isoformat())
        lab.grade_game(path, "NBA:1", final(210), NOW.isoformat())
    wagers = lab.rows(path)[2]
    assert [p["grade"] for p in wagers] == ["win", None]
    with lab.database(path, read_only=True) as db:
        record = json.loads(db.execute("SELECT data FROM observations WHERE id=1").fetchone()[0])
        assert record["final_home_score"] == 100 and record["final_away_score"] == 111
        assert record["event"] == rows()[0]["event"]


def test_quick_overview_and_deferred_data(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "paper.sqlite"))
    monkeypatch.setenv("PG_PAPER_EV_TOKEN", "test-token")
    app = FastAPI()
    app.include_router(adaptive_api.router)
    client = TestClient(app)
    for route in ("?quick=true", "/positions", "/activity?through=1&first=1&version=1"):
        assert client.get("/api/adaptive" + route).status_code == 403
    client.headers.update({"x-paper-key": "test-token"})
    lab.ingest(rows(), now=NOW)
    lab.grade_game(None, "NBA:1", final(211), NOW.isoformat())
    full = client.get("/api/adaptive").json()
    quick = client.get("/api/adaptive?quick=true").json()
    assert quick["metrics"] == full["metrics"]
    assert quick["positions"] is None and quick["rejected"] is None
    assert client.get("/api/adaptive/positions").json()["positions"] == full["positions"]
    lab.ingest(rows("m2", "2"), now=NOW)
    counts = client.get("/api/adaptive/activity", params={
        "through": quick["activity"]["through"],
        "first": quick["activity"]["first_version"],
        "version": quick["version"],
    }).json()
    assert counts["rejected"] == full["rejected"]
    assert counts["detected"] == full["activity"]["detected"]


def test_private_overview_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PAPER_EV_DB", str(tmp_path / "paper.sqlite"))
    monkeypatch.setenv("PG_PAPER_EV_TOKEN", "private-test-key")
    monkeypatch.delenv("PG_PAPER_EV_NO_AUTH", raising=False)
    app = FastAPI()
    app.include_router(adaptive_api.router)
    client = TestClient(app)
    headers = {"x-paper-key": "private-test-key"}
    lab.ingest(rows(), now=NOW)
    adaptive_api.warm_overview()
    snapshot = adaptive_api._snapshot_path()
    assert snapshot.exists()
    assert "private-test-key" not in snapshot.read_text()
    assert "positions" not in snapshot.read_text()
    assert "rules" not in snapshot.read_text()
    assert client.get("/api/adaptive/preview").status_code == 403
    assert 'id="preview"' not in client.get("/adaptive-lab").text
    page = client.get("/adaptive-lab", headers=headers)
    assert "no-store" in page.headers["cache-control"]
    assert 'id="preview"' in page.text
    assert client.get("/api/adaptive/preview", headers=headers).json()["metrics"]["cash"] == 95
    lab.grade_game(None, "NBA:1", final(211), NOW.isoformat())
    live = client.get("/api/adaptive?quick=true", headers=headers).json()
    assert adaptive_api._snapshot()["metrics"]["cash"] == live["metrics"]["cash"]
    stale = json.loads(snapshot.read_text())
    stale["as_of"] -= 86401
    snapshot.write_text(json.dumps(stale))
    assert adaptive_api._snapshot() is None
    snapshot.write_text("broken")
    assert 'id="preview"' not in client.get("/adaptive-lab", headers=headers).text
    assert client.get("/api/adaptive?quick=true", headers=headers).status_code == 200
    assert adaptive_api._snapshot() is not None
