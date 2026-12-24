"""Observe NBA checkpoint scores and public US books for the strategy lab."""

import argparse
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
from threading import Event, Thread

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import numpy as np
import pandas as pd
import requests

from .elo import add_elo_features
from .env_config import env_value
from .halftime_paper import verified_contract
from .inplay_scan import ET, parse_games, read_json, scoreboard, utc
from .nba_live_strategy_lab import OUTPUT, ROOT, probabilities
from .tennis_paper import quote
from .us_wager import GATEWAY, public


EXPORTS = ("checkpoint_coverage", "checkpoint_predictions", "model_calibration",
           "historical_strategy_grid", "annual_results", "frozen_rules", "continuous_bankroll",
           "paper_positions", "bootstrap_results", "data_quality_audit")


def event_team_data(event):
    competition, = event["competitions"]
    return {team["homeAway"]: team["team"] for team in competition["competitors"]}


def scoreboard_stats(event):
    competition, = event["competitions"]
    allowed = {"fieldGoalsMade","fieldGoalsAttempted","freeThrowsMade","freeThrowsAttempted",
               "rebounds","offensiveRebounds","turnovers","assists","personalFouls"}
    return {team["homeAway"]: {stat["name"]:stat.get("displayValue")
                             for stat in team.get("statistics",[]) if stat.get("name") in allowed}
            for team in competition["competitors"]}


def completed(events, date):
    for event in events:
        competition, = event["competitions"]
        status = competition["status"]["type"]
        if event["season"]["type"] != 2 or not status.get("completed"):
            continue
        teams = parse_result(competition)
        if teams:
            home,away,winner = teams
            yield dict(GAME_ID=f"espn:{event['id']}", GAME_DATE=date, HOME_TEAM=home,
                       AWAY_TEAM=away, HOME_WIN=winner, SEASON=int(event["season"]["year"]))


def parse_result(competition):
    from .predict_today import normalize_schedule_team

    teams = {team["homeAway"]: team for team in competition["competitors"]}
    if set(teams) != {"home","away"} or sum(bool(team.get("winner")) for team in teams.values()) != 1:
        return None
    return (*[normalize_schedule_team(teams[side]["team"]["abbreviation"]) for side in ("home","away")],
            int(bool(teams["home"].get("winner"))))


def pregame(seed, events, day):
    """Replay prior dates and use placeholder outcomes only for the read today's Elo."""
    from .predict_today import normalize_schedule_team

    history = seed.copy()
    through = history.GAME_DATE.max().date()
    if (day-through).days > 7:
        raise ValueError("NBA seed older than seven days")
    while through < day-timedelta(days=1):
        through += timedelta(days=1)
        additional = list(completed(scoreboard(through),pd.Timestamp(through)))
        if additional:
            history = pd.concat([history,pd.DataFrame(additional)],ignore_index=True)
    slate = []
    for event in events:
        if event["season"]["type"] != 2:
            continue
        teams = event_team_data(event)
        slate.append(dict(GAME_ID=f"espn:{event['id']}",GAME_DATE=pd.Timestamp(day),
                          HOME_TEAM=normalize_schedule_team(teams["home"]["abbreviation"]),
                          AWAY_TEAM=normalize_schedule_team(teams["away"]["abbreviation"]),
                          HOME_WIN=0,SEASON=int(event["season"]["year"])))
    if not slate:
        return {}, history
    elo = add_elo_features(pd.concat([history,pd.DataFrame(slate)],ignore_index=True))
    return elo.tail(len(slate)).set_index("GAME_ID").ELO_DIFF.to_dict(), history


def observed_checkpoint(game, previous):
    period = int(game["period"])
    left = game["remaining"] - (4-period)*720
    if left == 0 and period in (1,2,3):
        yield {1:"q1_end",2:"halftime",3:"q3_end"}[period]
    if previous is None:
        return
    for label,target in (("q4_6m",360),("q4_3m",180)):
        if period==4 and previous["period"]==4 and 0 <= left-target <= 12 and previous["remaining"]>target+12:
            yield label


@lru_cache(maxsize=4)
def market_catalog(day, minute):
    start = datetime.combine(day,datetime.min.time(),tzinfo=ET)
    rows = []
    for offset in range(0, 500, 100):
        page = read_json("GET", f"{GATEWAY}/v1/events", max_age=45,
                         params={"seriesId":4, "active":"true", "closed":"false",
                                 "startDateMin":start.isoformat(),
                                 "startDateMax":(start+timedelta(days=1)).isoformat(),
                                 "limit":100,"offset":offset})["events"]
        rows.extend(page)
        if len(page)<100:
            return rows
    raise ValueError("NBA catalog pagination incomplete")


def matched_listing(game, event, catalog):
    identity = dict(league="NBA",teams=event_team_data(event),tip=game["tip"])
    matches = {}
    for listed in catalog:
        if not listed["slug"].startswith("nba-"):
            continue
        for market in listed.get("markets",[]):
            contract = verified_contract(identity,listed["slug"],market)
            if contract:
                matches[market["slug"]] = contract
    return next(iter(matches.values())) if len(matches)==1 else None


def capture_book(game, event, catalog):
    listing = matched_listing(game,event,catalog)
    if not listing:
        return None,{},{}
    _, market,sides = listing
    slug = market["slug"]
    path = f"/v1/markets/{slug}/book"
    book = public(path)["marketData"]
    observed = datetime.now(timezone.utc)
    return slug,{side:quote(book,slug,long,observed) for side,long in sides.items()},sides


def trigger_from_plays(game, event_id, reference, *, lead10, q1_change):
    """Verify event-driven triggers against the full ordered ESPN play feed."""
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
    summary = read_json("GET",url,max_age=20,params={"event":event_id})
    if str(summary.get("header",{}).get("id")) != str(event_id):
        return [], None
    plays = summary.get("plays") or []
    first = {}
    last_leader = 0
    for play in plays:
        home, away = play.get("homeScore"), play.get("awayScore")
        period = (play.get("period") or {}).get("number")
        if home is None or away is None or period is None:
            continue
        margin = int(home)-int(away)
        if not 1 <= int(period) <= 4:
            continue
        if lead10 and abs(margin)>=10:
            first.setdefault("first_10_point_lead",play)
        if q1_change and period==1 and margin:
            leader = 1 if margin>0 else -1
            if last_leader and leader!=last_leader:
                first.setdefault("q1_first_lead_change",play)
            last_leader = leader
    checkpoints = []
    for name,play in first.items():
        observed = utc(play.get("wallclock"))
        if (observed and 0 <= (reference-observed).total_seconds() <= 25
                and play.get("homeScore")==game["home_score"] and play.get("awayScore")==game["away_score"]
                and play.get("period",{}).get("number")==game["period"]):
            checkpoints.append(name)
    return checkpoints, len(plays)


def connect(path):
    db = sqlite3.connect(path,timeout=10)
    db.row_factory = sqlite3.Row
    return db


def evaluate_paper(db, rules, readings):
    for game_id, checkpoint, observed, payload in readings:
        snapshot = json.loads(payload)
        for rule in rules:
            if rule["checkpoint"] not in (checkpoint,"earliest_qualifying"):
                continue
            account = rule["rule_id"]
            if db.execute("SELECT 1 FROM positions WHERE account=? AND game_id=?",(account,game_id)).fetchone():
                continue
            probability = snapshot.get("home_probability")
            choices = []
            if probability is not None and rule["model"]==snapshot.get("model"):
                for side,p in (("home",probability),("away",1-probability)):
                    if not (book := snapshot.get("quotes",{}).get(side)):
                        continue
                    effective = Decimal(book["ask"])+Decimal(str(rule["cost"]))
                    edge = Decimal(str(p))-effective
                    if p>=rule["threshold"] and edge>0 and edge>=Decimal(str(rule["min_edge"])):
                        choices.append((edge,side,effective,Decimal(book["quantity"]),p))
            reason = "model_quote_or_threshold_unverified"
            if choices:
                _,side,effective,liquidity,prob = max(choices)
                cash = db.execute("SELECT cash FROM accounts WHERE id=?",(account,)).fetchone()[0]
                reserved = db.execute("""SELECT COALESCE(SUM(stake),0) FROM positions
                                         WHERE account=? AND settled_at IS NULL""",(account,)).fetchone()[0]
                fraction = Decimal(str(rule["stake_fraction"]))
                if rule["staking"]=="probability_scaled":
                    fraction *= Decimal(str(prob))
                stake = min(cash,int((cash+reserved)*fraction),int(liquidity*effective*100))
                reason = "insufficient_cash_or_liquidity"
                if stake>0:
                    shares = Decimal(stake)/(effective*100)
                    db.execute("INSERT INTO positions VALUES(?,?,?,?,?,?,?,?,NULL,NULL)",
                               (account,game_id,snapshot["market"],side,int(snapshot["long"][side]),
                                observed,stake,str(shares)))
                    db.execute("UPDATE accounts SET cash=cash-? WHERE id=?",(stake,account))
                    reason = "accepted"
            db.execute("INSERT OR IGNORE INTO decisions VALUES(?,?,?,?,?)",
                       (account,game_id,checkpoint,observed,reason))


def settle_positions(path):
    with closing(connect(path)) as db:
        positions = db.execute("SELECT DISTINCT market FROM positions WHERE settled_at IS NULL").fetchall()
    for row in positions:
        market = row["market"]
        metadata = public(f"/v1/market/slug/{market}")["market"]
        if metadata.get("slug")!=market or metadata.get("status")!="MARKET_STATUS_RESOLVED":
            continue
        result = public(f"/v1/markets/{market}/settlement")
        if result.get("slug")!=market:
            continue
        outcome = Decimal(str(result["settlement"]))
        if not outcome.is_finite() or not 0<=outcome<=1:
            continue
        with closing(connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for position in db.execute("SELECT * FROM positions WHERE market=? AND settled_at IS NULL",(market,)).fetchall():
                value = outcome if position["long"] else 1-outcome
                payout = int(Decimal(position["shares"])*value*100)
                db.execute("UPDATE positions SET settled_at=?,payout=? WHERE account=? AND game_id=?",
                           (datetime.now(timezone.utc).isoformat(),payout,position["account"],position["game_id"]))
                db.execute("UPDATE accounts SET cash=cash+? WHERE id=?",(payout,position["account"]))


def monitor(path, research, stop, interval):
    models = json.loads((research/"models.json").read_text(encoding="utf-8"))
    rules = pd.read_csv(research/"frozen_rules.csv").to_dict(orient="records")
    enabled = [rule for rule in rules if rule["live_paper_enabled"] is True and rule["model"]=="pregame_elo_score"]
    with closing(connect(path)) as db, db:
        db.executemany("INSERT OR IGNORE INTO accounts VALUES(?,20000)",[(r["rule_id"],) for r in enabled])
    seed = pd.read_csv(research/"pregame_seed.csv",parse_dates=["GAME_DATE"],
                       dtype={"GAME_ID":str})
    previous, elo, previous_day = {},{},None
    while not stop.is_set():
        reference = datetime.now(timezone.utc)
        day = reference.astimezone(ET).date()
        health = dict(status="observation only", games=[], scoring="waiting", market="waiting for checkpoint",
                      entries=f"{len(enabled)} paper rules enabled" if enabled
                      else "No rules enabled from executable historical results")
        try:
            events = scoreboard(day)
            if day != previous_day:
                elo,seed = pregame(seed,events,day)
                previous_day = day
            by_id = {row["id"]:row for row in events}
            games = parse_games(events,reference)
            health["scoring"] = f"ESPN reachable · {len(events)} fixtures"
            for game in games.values():
                if stop.is_set():
                    break
                if game["phase"] != "in":
                    health["games"].append({"home":game["home"],"away":game["away"],"phase":game["phase"],
                                           "tip":game["tip"].isoformat(),"espn_id":game["espn_id"]})
                    continue
                event_id = game["espn_id"]
                game_id = f"espn:{event_id}"
                old = previous.get(game_id)
                state = {k:game[k] for k in ("home","away","home_score","away_score","clock","period","remaining","slug")}
                health["games"].append(state)
                if old == state:
                    continue
                previous[game_id] = state.copy()
                checkpoints = list(observed_checkpoint(game,old))
                margin = game["home_score"]-game["away_score"]
                old_margin = (old["home_score"]-old["away_score"]) if old else 0
                lead10 = abs(margin)>=10 and abs(old_margin)<10
                q1_change = game["period"]==1 and margin*old_margin<0
                if lead10 or q1_change:
                    try:
                        triggered, count = trigger_from_plays(game,event_id,reference,lead10=lead10,q1_change=q1_change)
                        checkpoints.extend(triggered)
                        state["espn_play_count"] = count
                    except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
                        state["play_feed_error"] = type(exc).__name__
                readings = []
                for checkpoint in checkpoints:
                    with closing(connect(path)) as db:
                        if db.execute("SELECT 1 FROM checkpoints WHERE game_id=? AND checkpoint=?",
                                      (game_id,checkpoint)).fetchone():
                            continue
                    snapshot = {**state,"checkpoint":checkpoint,"home_probability":None,
                                "team_stats":scoreboard_stats(by_id[event_id])}
                    model = models.get(f"{checkpoint}/pregame_elo_score")
                    if model and game_id in elo:
                        margin = game["home_score"]-game["away_score"]
                        remaining = game["remaining"]
                        inputs = pd.DataFrame([dict(ELO_DIFF=elo[game_id],margin=margin,remaining=remaining,
                                                    margin_scaled=margin/np.sqrt(max(remaining,60)/720))])
                        snapshot["home_probability"] = float(probabilities(inputs,model)[0])
                        snapshot["model"] = "pregame_elo_score"
                    try:
                        catalog = market_catalog(day,int(reference.timestamp())//60)
                        market, quotes,long = capture_book(game,by_id[event_id],catalog)
                        snapshot.update(market=market,quotes=quotes,
                                        long=long,
                                        quote_checked_at=datetime.now(timezone.utc).isoformat())
                        health["market"] = "fresh ask observed" if any(quotes.values()) else "no fresh matched ask"
                    except (requests.RequestException,ValueError,KeyError,TypeError,ArithmeticError) as exc:
                        snapshot["quote_error"] = type(exc).__name__
                        health["market"] = "quote unavailable"
                    readings.append((game_id,checkpoint,reference.isoformat(),json.dumps(snapshot)))
                with closing(connect(path)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("INSERT INTO timeline VALUES(?,?,?)",(game_id,reference.isoformat(),json.dumps(state)))
                    db.executemany("INSERT OR IGNORE INTO checkpoints VALUES(?,?,?,?)",readings)
                    evaluate_paper(db,enabled,readings)
            if health["games"] and health["market"]=="waiting for checkpoint":
                try:
                    catalog = market_catalog(day,int(reference.timestamp())//60)
                    matched = sum(bool(matched_listing(game,by_id[game["espn_id"]],catalog))
                                  for game in games.values())
                    health["market"] = f"Polymarket US reachable · {matched}/{len(games)} moneylines matched"
                except (requests.RequestException,ValueError,KeyError,TypeError) as exc:
                    health["market"] = f"Polymarket US catalog unavailable ({type(exc).__name__})"
        except (requests.RequestException,ValueError,KeyError,TypeError,OSError) as exc:
            health.update(status="disconnected", scoring=f"ESPN or Elo inputs unavailable ({type(exc).__name__})")
        try:
            settle_positions(path)
        except (requests.RequestException,ValueError,KeyError,TypeError,ArithmeticError) as exc:
            health["settlement"] = f"unavailable ({type(exc).__name__})"
        health["heartbeat"] = datetime.now(timezone.utc).isoformat()
        with closing(connect(path)) as db, db:
            db.execute("INSERT OR REPLACE INTO health VALUES(1,?)",(json.dumps(health),))
        stop.wait(interval)


def make_app(path, research, interval):
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(connect(path)) as db, db:
        db.executescript("""
          PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS health (id INTEGER PRIMARY KEY,snapshot TEXT);
          CREATE TABLE IF NOT EXISTS timeline (game_id TEXT,observed_at TEXT,snapshot TEXT);
          CREATE TABLE IF NOT EXISTS checkpoints (game_id TEXT,checkpoint TEXT,observed_at TEXT,snapshot TEXT,
                                                 PRIMARY KEY(game_id,checkpoint));
          CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY,cash INTEGER NOT NULL CHECK(cash>=0));
          CREATE TABLE IF NOT EXISTS positions (account TEXT,game_id TEXT,market TEXT,side TEXT,long INTEGER,
                 opened_at TEXT,stake INTEGER,shares TEXT,settled_at TEXT,payout INTEGER,PRIMARY KEY(account,game_id));
          CREATE TABLE IF NOT EXISTS decisions (account TEXT,game_id TEXT,checkpoint TEXT,observed_at TEXT,
                 reason TEXT,PRIMARY KEY(account,game_id,checkpoint));
        """)

    @asynccontextmanager
    async def lifespan(app):
        stop = Event()
        worker = Thread(target=monitor,args=(path,research,stop,interval),daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join(timeout=15)

    app = FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

    @app.get("/nba-strategy-lab")
    def page():
        return FileResponse(ROOT/"static"/"nba_strategy_lab.html")

    @app.get("/nba-strategy-lab/api/status")
    def status():
        with closing(connect(path)) as db:
            current = db.execute("SELECT snapshot FROM health WHERE id=1").fetchone()
            checkpoints = db.execute("SELECT * FROM checkpoints ORDER BY observed_at DESC LIMIT 100").fetchall()
            accounts = [dict(row) for row in db.execute("SELECT * FROM accounts ORDER BY id")]
            positions = [dict(row) for row in db.execute("SELECT * FROM positions ORDER BY opened_at DESC LIMIT 100")]
        health = json.loads(current[0]) if current else {"status":"starting"}
        if (stamp := utc(health.get("heartbeat"))) and (datetime.now(timezone.utc)-stamp).total_seconds()>120:
            health["status"] = "stale"
        annual = pd.read_csv(research/"annual_results.csv")
        equity = pd.read_csv(research/"continuous_bankroll.csv")
        equity = equity[equity.date.eq(equity.groupby("rule_id").date.transform("min")) |
                        pd.to_datetime(equity.date).dt.dayofweek.eq(6) |
                        equity.date.eq(equity.groupby("rule_id").date.transform("max"))]
        return {"health":health,"checkpoints":[{**dict(row),"snapshot":json.loads(row["snapshot"])} for row in checkpoints],
                "annual":json.loads(annual.to_json(orient="records")),"exports":EXPORTS,
                "accounts":accounts,"positions":positions,
                "equity":equity[["date","bankroll","rule_id"]].to_dict(orient="records")}

    @app.get("/nba-strategy-lab/api/timeline")
    def timeline():
        with closing(connect(path)) as db:
            rows = db.execute("SELECT * FROM timeline ORDER BY observed_at DESC LIMIT 250").fetchall()
        return [{**dict(row),"snapshot":json.loads(row["snapshot"])} for row in rows]

    @app.get("/nba-strategy-lab/exports/{report}.csv")
    def download(report: str):
        if report not in EXPORTS:
            raise HTTPException(404)
        return FileResponse(research/f"{report}.csv",filename=f"{report}.csv",media_type="text/csv")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research",type=Path,default=OUTPUT/"final")
    parser.add_argument("--port",type=int,default=8767)
    args = parser.parse_args()
    import uvicorn

    interval = max(10,int(env_value("PG_NBA_LAB_POLL_SECONDS") or "10"))
    uvicorn.run(make_app(ROOT/"data/paper_trades/nba-strategy-lab.sqlite3",args.research,interval),
                host="127.0.0.1",port=args.port,access_log=False)
