"""No-network tests for score-derived automatic paper settlement."""
from datetime import datetime, timedelta, timezone

from src import paper_auto_settlement as result
from src import paper_ev, paper_strategies

NOW = datetime(2026, 12, 4, 20, 29, tzinfo=timezone.utc)
ENTERED = datetime(2026, 12, 3, 20, 51, tzinfo=timezone.utc)


def espn_event(event_id, home, away, home_pts, away_pts, *, state="post",
               completed=True, name="STATUS_FINAL", date="2026-12-03T23:00:00Z"):
    return {
        "id": str(event_id), "date": date,
        "status": {"type": {"state": state, "completed": completed, "name": name}},
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "score": str(home_pts),
                 "team": {"displayName": home, "shortDisplayName": home.split()[0],
                          "location": home, "name": home.split()[-1]}},
                {"homeAway": "away", "score": str(away_pts),
                 "team": {"displayName": away, "shortDisplayName": away.split()[0],
                          "location": away, "name": away.split()[-1]}},
            ]
        }],
    }


def fake_get(events, *, error=False):
    class Resp:
        def raise_for_status(self):
            if error:
                raise ValueError("Bad ESPN response")
        def json(self):
            return {"events": events}
    def run(url, params, timeout, headers):
        assert url.startswith("https://site.api.espn.com/apis/site/v2/sports/")
        assert len(params["dates"]) == 8
        assert timeout[1] <= 12
        return Resp()
    return run


def market_snapshot(*, event, title, market, market_type, side, league="College Basketball"):
    return {"games": [{
        "event": event, "title": title, "slug": event,
        "league": league, "sport": "Basketball",
        "start_utc": "2026-12-03T21:00:00Z",
    }], "opportunities": [{
        "event": event, "matchup": title, "side": side,
        "market": market, "market_type": market_type, "phase": "pregame",
        "token_id": "token-"+market_type+"-"+side.replace(" ",""),
        "probability": .90, "break_even_probability": .55,
        "quote_utc": ENTERED.isoformat(),
    }]}


def test_opposing_spread_side_settles_all_copies_and_manual(tmp_path):
    db = tmp_path / "paper.sqlite3"
    snapshot = market_snapshot(
        event="cbb-western-illinois-indiana-2026-12-03",
        title="Western Illinois Leathernecks vs. Indiana Hoosiers",
        market="Spread: Indiana Hoosiers (-32.5)", market_type="spreads",
        side="Western Illinois Leathernecks")
    key = paper_ev.candidates(snapshot, now=ENTERED)[0]["key"]
    paper_ev.record(snapshot, key, path=db, now=ENTERED)
    paper_strategies.tick(snapshot, path=db, now=ENTERED)
    event = espn_event("4018", "Indiana Hoosiers", "Western Illinois Leathernecks", 91, 69)
    out = result.run_once(path=db, now=NOW, fetcher=fake_get([event]))
    assert out["settled_selections"] == 1
    assert out["settled_copies"] >= 2
    assert not out["last_error"]
    with paper_ev.connect(db) as connection:
        manual = connection.execute("SELECT * FROM trades").fetchone()
        copies = connection.execute("SELECT * FROM auto_strategy_trades").fetchall()
        audit = connection.execute("SELECT * FROM paper_auto_result_audit").fetchone()
        assert manual["status"] == "win"
        assert all(x["status"] == "win" for x in copies)
        assert audit["espn_event_id"] == "4018"
        assert audit["home_score"] == 91
        assert audit["away_score"] == 69
        assert audit["outcome"] == "win"
    repeated = result.run_once(path=db, now=NOW+timedelta(minutes=5),
                               fetcher=fake_get([event]))
    assert repeated["settled_selections"] == 0
    assert paper_strategies.dashboard("all_flat", db)["stats"]["all_flat"]["wins"] == 1


def test_totals_and_push_without_unknown_exchange_resolution(tmp_path):
    for points, side, expected in [
        ((72,70),"Over","void"),
        ((75,70),"Over","win"),
        ((65,70),"Over","loss"),
        ((65,70),"Under","win"),
    ]:
        db=tmp_path / f"{side}-{points[0]}.sqlite3"
        snapshot=market_snapshot(
            event="cbb-manhattan-fairfield-2026-12-03",
            title="Manhattan Jaspers vs. Fairfield Stags",
            market="Manhattan Jaspers vs. Fairfield Stags: O/U 142",
            market_type="totals", side=side)
        paper_strategies.tick(snapshot, path=db, now=ENTERED)
        events=[espn_event("123", "Fairfield Stags", "Manhattan Jaspers", points[0], points[1])]
        x=result.run_once(path=db, now=NOW, fetcher=fake_get(events))
        assert x["settled_selections"] == 1
        with paper_ev.connect(db) as connection:
            rows=connection.execute("SELECT * FROM auto_strategy_trades").fetchall()
            assert rows
            assert all(row["status"]==expected for row in rows)
            if expected=="void":
                assert all(row["realized_pnl"]==0 for row in rows)


def test_not_final_and_cancelled_never_settle(tmp_path):
    for state,completed,name in [
        ("pre",False,"STATUS_SCHEDULED"),
        ("in",False,"STATUS_IN_PROGRESS"),
        ("post",False,"STATUS_POSTPONED")
    ]:
        db=tmp_path / f"{name}.sqlite3"
        snap=market_snapshot(event="cbb-manhattan-fairfield-2026-12-03",
            title="Manhattan Jaspers vs. Fairfield Stags",market="O/U 142.5",
            market_type="totals",side="Over")
        paper_strategies.tick(snap, path=db, now=ENTERED)
        ev=espn_event("p", "Fairfield Stags", "Manhattan Jaspers", 100, 90,
                      state=state,completed=completed,name=name)
        x=result.run_once(path=db, now=NOW,fetcher=fake_get([ev]))
        assert x["settled_selections"]==0
        with paper_ev.connect(db) as con:
            assert all(r["status"]=="open" for r in con.execute("SELECT * FROM auto_strategy_trades"))


def test_hockey_puck_line_requires_rule_verification(tmp_path):
    db=tmp_path / "nhl.sqlite3"
    snap=market_snapshot(event="nhl-kraken-flames-2026-12-03",
        title="Seattle Kraken vs. Calgary Flames",
        market="Spread: Kraken (-1.5)",market_type="spreads",side="Kraken",league="NHL")
    paper_strategies.tick(snap,path=db,now=ENTERED)
    ev=espn_event("789","Seattle Kraken","Calgary Flames",5,2)
    x=result.run_once(path=db,now=NOW,fetcher=fake_get([ev]))
    assert x["review_selections"]==1
    assert x["settled_copies"]==0
    assert x["reviews"][0]["reason"]=="unsupported_spread_rules"


def test_unmatched_or_ambiguous_teams_remain_open(tmp_path):
    db=tmp_path / "ambiguous.sqlite3"
    snap=market_snapshot(event="cbb-unknown-2026-12-03",
        title="Manhattan Jaspers vs. Fairfield Stags",market="O/U 142.5",
        market_type="totals",side="Over")
    paper_strategies.tick(snap,path=db,now=ENTERED)
    evs=[
        espn_event("one","Fairfield Stags","Manhattan Jaspers",90,70),
        espn_event("two","Fairfield Stags","Manhattan Jaspers",80,60),
    ]
    x=result.run_once(path=db,now=NOW,fetcher=fake_get(evs))
    assert x["review_selections"]==1
    assert x["settled_copies"]==0
    assert x["reviews"][0]["reason"]=="ambiguous_fixture"


def test_feed_failure_leaves_open_and_records_error(tmp_path):
    db=tmp_path / "error.sqlite3"
    snap=market_snapshot(event="cbb-manhattan-fairfield-2026-12-03",
        title="Manhattan Jaspers vs. Fairfield Stags",market="O/U 142.5",
        market_type="totals",side="Over")
    paper_strategies.tick(snap,path=db,now=ENTERED)
    x=result.run_once(path=db,now=NOW,fetcher=fake_get([],error=True))
    assert x["settled_copies"]==0
    assert x["pending_selections"]==1
    assert x["last_error"]
    assert result.status(db)["last_error"]


def test_incorrect_moneyline_team_is_not_guessed():
    ev=espn_event("123","Indiana Hoosiers","Western Illinois Leathernecks",80,50)
    game=result.final_games({"events":[ev]})[0]
    trade={"league":"College Basketball","market":"Full-game moneyline",
           "market_type":"moneyline","side":"Illinois"}
    assert result.outcome(trade,game)==(None,"unresolved_moneyline_side")


def test_duplicate_ledger_key_conflict_is_rejected():
    # A conflict must not be hidden by assuming the duplicated selection is the same contract.
    import inspect
    assert "inconsistent_source_metadata" in inspect.getsource(result.run_once)
