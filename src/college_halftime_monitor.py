"""Independent men's and women's halftime paper accounts using public US books."""

import argparse
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from threading import Event, Thread

from fastapi import FastAPI
from fastapi.responses import FileResponse
import requests

from .env_config import env_value
from .halftime_paper import contract_and_sides, game_state, home_probability, live_inventory, scores
from .nba_strategy_monitor import connect, evaluate_paper, settle_positions
from .predict_today import ET
from .tennis_paper import quote
from .us_wager import public


LEAGUES = {"CBB":"men_halftime", "WCBB":"women_halftime"}
ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "paper_trades" / "college-halftime-us.sqlite3"
ERRORS = (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError, OSError)


def rules(league):
    return [dict(rule_id=LEAGUES[league], checkpoint="halftime",model=league,threshold=.70,
                 min_edge=0,stake_fraction=.02,cost=.02,staking="fixed")]


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db, db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS accounts(id TEXT PRIMARY KEY,cash INTEGER NOT NULL CHECK(cash>=0));
            CREATE TABLE IF NOT EXISTS positions(account TEXT,game_id TEXT,market TEXT,side TEXT,long INTEGER,
                opened_at TEXT,stake INTEGER,shares TEXT,settled_at TEXT,payout INTEGER,PRIMARY KEY(account,game_id));
            CREATE TABLE IF NOT EXISTS decisions(account TEXT,game_id TEXT,checkpoint TEXT,observed_at TEXT,
                reason TEXT,PRIMARY KEY(account,game_id,checkpoint));
            CREATE TABLE IF NOT EXISTS observations(game_id TEXT PRIMARY KEY, league TEXT, observed_at TEXT,snapshot TEXT);
            CREATE TABLE IF NOT EXISTS health(id INTEGER PRIMARY KEY,snapshot TEXT);
        """)
        db.executemany("INSERT OR IGNORE INTO accounts VALUES(?,20000)",[(v,) for v in LEAGUES.values()])


def observe(game, inventory, detected):
    league = game["league"]
    snapshot = dict(scores=game["scores"],model=league,teams={
        side:team.get("displayName") or team.get("abbreviation") for side,team in game["teams"].items()},
        checkpoint_at=detected.isoformat(), home_probability=None, quotes={})
    snapshot["home_probability"] = home_probability(game,detected)
    listing = contract_and_sides({**game,"listed_moneylines":inventory})
    if not listing:
        snapshot["data_gap"] = "No uniquely verified Polymarket US moneyline"
        return snapshot
    _, market, sides = listing
    slug = market["slug"]
    book = public(f"/v1/markets/{slug}/book")["marketData"]
    received = datetime.now(timezone.utc)
    snapshot.update(market=slug,long=sides,quote_checked_at=received.isoformat())
    # Recheck the scoreboard at the point of decision so a delayed or completed
    # third-quarter feed cannot turn a historical halftime state into a fill.
    day = detected.astimezone(ET).date()
    events = scores(league,day)
    matching = [game_state(league,event) for event in events if event.get("id")==game["id"]]
    if (len(matching)!=1 or not matching[0] or matching[0]["checkpoint"]!="Halftime"
            or matching[0]["scores"]!=game["scores"]):
        snapshot["data_gap"] = "Halftime score or period changed before confirmation"
        return snapshot
    confirmed = datetime.now(timezone.utc)
    snapshot["score_confirmed_at"] = confirmed.isoformat()
    if confirmed-received>timedelta(seconds=10):
        snapshot["data_gap"] = "Quote exceeded halftime decision window"
        return snapshot
    snapshot["quotes"] = {side:quote(book,slug,long,confirmed) for side,long in sides.items()}
    if not any(snapshot["quotes"].values()):
        snapshot["data_gap"] = "No fresh ask with visible size"
    return snapshot


def save(path, game_id, league, detected, snapshot):
    recorded = detected.isoformat()
    payload = json.dumps(snapshot)
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        accepted = db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?,?)",
                              (game_id,league,recorded,payload))
        if accepted.rowcount:
            evaluate_paper(db,rules(league),[(game_id,"halftime",recorded,payload)])


def run(path,stop,interval):
    next_market = None
    inventory = {}
    market_status = "Waiting for market catalog"
    while not stop.is_set():
        started = datetime.now(timezone.utc)
        day = started.astimezone(ET).date()
        status = {}
        if next_market is None or started>=next_market:
            delay = 20
            try:
                inventory,_ = live_inventory()
                market_status = "Polymarket US live catalog reachable"
            except ERRORS as exc:
                response = getattr(exc,"response",None)
                retry = response.headers.get("Retry-After","") if response is not None else ""
                delay = max(30,int(retry)) if retry.isdecimal() else 30
                inventory = {}
                market_status = f"Catalog unavailable ({type(exc).__name__})"
            next_market = started+timedelta(seconds=delay)
        for league in LEAGUES:
            state = dict(scoring="waiting",market=market_status,moneylines=len(inventory.get(league,[])),
                         halftime_games=0)
            status[league] = state
            try:
                events = scores(league,day)
                state["scoring"] = f"ESPN reachable · {len(events)} fixtures"
                for event in events:
                    if stop.is_set():
                        break
                    game = game_state(league,event)
                    if game is None or game["checkpoint"]!="Halftime":
                        continue
                    state["halftime_games"] += 1
                    game_id = f"{league}:{game['id']}"
                    with closing(connect(path)) as db:
                        if db.execute("SELECT 1 FROM observations WHERE game_id=?",(game_id,)).fetchone():
                            continue
                    if not inventory.get(league):
                        continue
                    detected = datetime.now(timezone.utc)
                    try:
                        snapshot = observe(game,inventory[league],detected)
                    except ERRORS as exc:
                        state["market"] = f"Checkpoint unavailable ({type(exc).__name__})"
                        continue
                    save(path,game_id,league,detected,snapshot)
            except ERRORS as exc:
                state["scoring"] = f"Score feed unavailable ({type(exc).__name__})"
        settlement = "Watching exchange resolution for open paper positions"
        try:
            settle_positions(path)
        except ERRORS as exc:
            settlement = f"Settlement unavailable ({type(exc).__name__})"
        health = dict(heartbeat=datetime.now(timezone.utc).isoformat(),scoreboards=status,settlement=settlement)
        with closing(connect(path)) as db, db:
            db.execute("INSERT OR REPLACE INTO health VALUES(1,?)",(json.dumps(health),))
        stop.wait(interval)


def make_app(path,interval):
    initialize(path)

    @asynccontextmanager
    async def lifespan(app):
        stop = Event()
        thread = Thread(target=run,args=(path,stop,interval),daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=15)

    app = FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)

    @app.get("/college-halftime-paper")
    def page():
        return FileResponse(ROOT/"static"/"college_halftime_paper.html")

    @app.get("/college-halftime-paper/api/status")
    def status():
        with closing(connect(path)) as db:
            health = db.execute("SELECT snapshot FROM health").fetchone()
            accounts = [dict(row) for row in db.execute("""
                SELECT accounts.id, accounts.cash, COALESCE(SUM(CASE WHEN settled_at IS NULL THEN stake ELSE 0 END),0)
                AS reserved FROM accounts LEFT JOIN positions ON accounts.id=positions.account GROUP BY accounts.id
            """)]
            observations = [dict(row) for row in db.execute("""
                SELECT observations.*,decisions.reason FROM observations LEFT JOIN decisions USING(game_id)
                ORDER BY observations.observed_at DESC LIMIT 100
            """)]
            positions = [dict(row) for row in db.execute("SELECT * FROM positions ORDER BY opened_at DESC LIMIT 100")]
        return dict(health=json.loads(health[0]) if health else {}, accounts=accounts,positions=positions,
                    observations=[{**row,"snapshot":json.loads(row["snapshot"])} for row in observations])

    return app


if __name__ == "__main__":
    import uvicorn

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8768)
    args=parser.parse_args()
    interval=max(10,int(env_value("PG_COLLEGE_HALFTIME_POLL_SECONDS") or "15"))
    uvicorn.run(make_app(DB,interval),host="127.0.0.1",port=args.port,access_log=False)
