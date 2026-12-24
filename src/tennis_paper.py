"""Isolated, paper-only ATP experiment and read-only dashboard."""

import argparse
import csv
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from io import StringIO
from importlib import import_module
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response

from .env_config import env_value
from .tennis_elo import player_key


ROOT = Path(__file__).resolve().parents[1]
GATEWAY = "https://gateway.polymarket.us"
SCORE_API = "https://api.livetennisapi.com/api/public/v1"
MARKET_SLUG = r"aec-atp-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2}"
PRIMARY = ((70, "fixed", 5), (60, "scaled", 5), (70, "fixed", 2),
           (70, "scaled", 5), (70, "scaled", 2), (60, "scaled", 2))
INITIAL = 20_000  # cents
FAVORITE_MODEL_MINIMUM = 85
FAVORITE_ASK_MINIMUM = Decimal("0.80")
LOG = logging.getLogger("tennis_paper")


def now():
    return datetime.now(timezone.utc)


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else None
    except (AttributeError, ValueError):
        return None


def first_break(match):
    """Replay a complete, sequenced third-set point prefix up to its first break."""
    if (match["tour"], match["best_of"], match["draw"]) != ("ATP", 3, "singles"):
        return None
    games = [0, 0]
    points = [0, 0]
    service_points = [0, 0]
    service_points_won = [0, 0]
    server = previous_time = None
    for sequence, point in enumerate(match["third_set_points"], 1):
        observed = timestamp(point["at"])
        if (point["sequence"] != sequence or observed is None
                or previous_time is not None and observed < previous_time
                or point["server"] not in (0, 1) or point["winner"] not in (0, 1)
                or server is not None and point["server"] != server):
            raise ValueError("Incomplete or inconsistent third-set point sequence")
        previous_time = observed
        server, winner = point["server"], point["winner"]
        points[winner] += 1
        service_points[server] += 1
        service_points_won[server] += winner == server
        if points[winner] >= 4 and points[winner] - points[1 - winner] >= 2:
            games[winner] += 1
            if winner != server:
                return dict(at=observed.isoformat(), server=server, winner=winner, games=games,
                            service_points=service_points, service_points_won=service_points_won)
            if games == [6, 6]:
                return None
            server = 1 - server
            points = [0, 0]
    return None


class FeedError(ValueError):
    pass


def read_public(url, **options):
    response = requests.get(url, timeout=(4, 6), allow_redirects=False, **options)
    if response.status_code >= 300:
        error = FeedError(f"HTTP {response.status_code}")
        error.status = response.status_code
        retry = response.headers.get("Retry-After", "")
        error.retry_after = int(retry) if retry.isdecimal() else (300 if error.status == 429 else 0)
        raise error
    return response.json()


def market_read(path, params=None):
    if not re.fullmatch(r"/v1/(events|markets/[a-z0-9-]+/(book|settlement)|market/slug/[a-z0-9-]+)", path):
        raise ValueError("Unsupported public market data path")
    return read_public(GATEWAY + path, params=params)


def atp_markets():
    contracts = {}
    for offset in range(0, 1000, 100):
        events = market_read("/v1/events", dict(seriesId=16, active="true", closed="false",
                                                 limit=100, offset=offset))["events"]
        for event in events:
            for market in event.get("markets", []):
                slug = market.get("slug", "")
                if (re.fullmatch(MARKET_SLUG, slug) and slug == "aec-" + event["slug"]
                        and market.get("marketType") == "moneyline"
                        and market.get("sportsMarketType") == "tennis_match_winner"
                        and market.get("active") is True and market.get("closed") is False):
                    contracts[slug] = (market, event)
        if len(events) < 100:
            return list(contracts.values())
    raise FeedError("Incomplete ATP market catalog")


def match_market(match, contracts, selected):
    players = [player_key(match["players"][side]["name"]) for side in ("p1", "p2")]
    start = timestamp(match.get("scheduled_time"))
    if not start or not all(players) or len(set(players)) != 2:
        return None
    mappings = []
    for market, event in contracts:
        market_start = timestamp(market.get("gameStartTime") or event.get("startTime"))
        if not market_start or abs((market_start - start).total_seconds()) > 3 * 3600:
            continue
        sides = market.get("marketSides", [])
        names = {player_key((row.get("team") or {}).get("name") or ""): row.get("long") for row in sides}
        if len(sides) == 2 and set(names) == set(players) and all(type(v) is bool for v in names.values()):
            if names[players[0]] != names[players[1]]:
                mappings.append((market["slug"], names[players[selected]]))
    return mappings[0] if len(mappings) == 1 else None


def exchange_settlement(slug):
    if not re.fullmatch(MARKET_SLUG, slug):
        raise ValueError("Invalid ATP match slug")
    market = market_read(f"/v1/market/slug/{slug}")["market"]
    if market.get("slug") != slug or market.get("status") != "MARKET_STATUS_RESOLVED":
        return None
    result = market_read(f"/v1/markets/{slug}/settlement")
    payout = Decimal(str(result["settlement"]))
    if result.get("slug") != slug or not payout.is_finite() or not 0 <= payout <= 1:
        raise ValueError("Invalid exchange settlement")
    return payout


def settle_market(ledger, match_id, market):
    long_payout = exchange_settlement(market["slug"])
    if long_payout is not None:
        payout = long_payout if market["long"] else 1 - long_payout
        result = {Decimal(0): "lost", Decimal(1): "won"}.get(payout, "partial")
        ledger.settle(match_id, result, now().isoformat(), fraction=payout)


class LiveTennis:
    def __init__(self, key):
        self.key = key

    def read(self, path, params):
        return read_public(SCORE_API + path, params=params, headers={"X-API-Key": self.key})

    def matches(self):
        matches = {}
        for offset in range(0, 1000, 200):
            page = self.read("/matches", dict(tour="atp", draw="singles", status="live",
                                              limit=200, offset=offset))
            for match in page["data"]:
                if (match.get("tour"), match.get("draw"), match.get("format"), match.get("status")) == (
                        "atp", "singles", "BO3", "live") and not match.get("event_status"):
                    matches[match["id"]] = match
            if page["meta"]["has_more"] is False:
                return list(matches.values())
        raise FeedError("Incomplete ATP score catalog")

    def points(self, match_id):
        points = []
        cursor = 0
        for _ in range(5):
            page = self.read(f"/matches/{int(match_id)}/points", dict(after_seq=cursor, limit=500))
            if (page.get("match_id") != match_id or page.get("basis") != "live"
                    or page.get("pbp_coverage") != "point" or page.get("quality") != "clean"
                    or page.get("covers_from_start") is not True or page.get("duplicates_collapsed")):
                raise FeedError("Incomplete or revised ATP point tape")
            for point in page["points"]:
                if point["seq"] != cursor + 1:
                    raise FeedError("Gap in ATP point tape")
                cursor = point["seq"]
                points.append(point)
            if cursor != page["last_seq"]:
                raise FeedError("Invalid ATP point cursor")
            if page["has_more"] is False:
                return points
        raise FeedError("Incomplete ATP point pagination")


def checkpoint_from_tape(points):
    """Replay the live tape prefix and cross-check every third-set transition."""
    third = sorted((row for row in points if row.get("set") == 3),
                   key=lambda row: (row.get("game") or 0, row["seq"]))
    if not third:
        return None
    opener = third[0]
    if ((opener.get("game"), opener.get("number"), opener.get("sets")) != (1, 0, [1, 1])
            or [side[2] for side in opener["games"]] != [0, 0]
            or opener.get("score") != {"p1": "0", "p2": "0"}):
        raise FeedError("Third-set opener missing")
    previous = opener
    normalized = []
    games = [0, 0]
    raw_points = [0, 0]
    labels = ("0", "15", "30", "40")
    for row in third[1:]:
        server, winner = previous.get("server"), row.get("winner")
        prior_at, observed = timestamp(previous.get("ts")), timestamp(row.get("ts"))
        if (server not in (1, 2) or winner not in (1, 2) or not prior_at or not observed
                or observed < prior_at or row["seq"] <= previous["seq"] or row.get("tiebreak")):
            raise FeedError("Unverifiable ATP service point")
        raw_points[winner - 1] += 1
        complete = (raw_points[winner - 1] >= 4
                    and raw_points[winner - 1] - raw_points[2 - winner] >= 2)
        if complete:
            games[winner - 1] += 1
            raw_points = [0, 0]
        if min(raw_points) >= 3:
            expected = ["AD" if value > other else "40"
                        for value, other in zip(raw_points, reversed(raw_points))]
        else:
            expected = [labels[value] for value in raw_points]
        if ([side[2] for side in row["games"]] != games
                or [row["score"]["p1"], row["score"]["p2"]] != expected
                or row["game"] != sum(games) + 1 or row["number"] != sum(raw_points)):
            raise FeedError("ATP point does not reconcile with the score")
        normalized.append(dict(sequence=len(normalized) + 1, at=row["ts"],
                               server=server - 1, winner=winner - 1))
        if complete and server != winner:
            checkpoint = first_break(dict(tour="ATP", best_of=3, draw="singles",
                                         third_set_points=normalized))
            if checkpoint is None:
                raise FeedError("Inconsistent third-set service order")
            checkpoint["seq"] = row["seq"]
            return checkpoint
        if games == [6, 6]:
            return None
        previous = row
    return None


def quote(book, slug, long, reference):
    observed = timestamp(book.get("transactTime"))
    if (book.get("marketSlug") != slug or book.get("state") != "MARKET_STATE_OPEN"
            or observed is None or not 0 <= (reference - observed).total_seconds() <= 15):
        return None
    levels = []
    for row in book.get("offers" if long else "bids", []):
        if row["px"]["currency"] != "USD":
            continue
        price, quantity = Decimal(row["px"]["value"]), Decimal(row["qty"])
        if not price.is_finite() or not quantity.is_finite() or not 0 < price < 1 or quantity <= 0:
            continue
        levels.append((price if long else 1 - price, quantity))
    if not levels:
        return None
    ask = min(price for price, _ in levels)
    return dict(ask=str(ask), quantity=str(sum(qty for price, qty in levels if price == ask)),
                at=observed.isoformat())


class Ledger:
    def __init__(self, path, extras=(), *, break_only=False, policy_a=False, market_replay=False):
        self.path = path
        with closing(self.connect()) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY, threshold INTEGER, mode TEXT, stake TEXT, cost INTEGER,
                    cash INTEGER NOT NULL CHECK(cash >= 0));
                CREATE TABLE IF NOT EXISTS opportunities (
                    match_id TEXT PRIMARY KEY, at TEXT, snapshot TEXT);
                CREATE TABLE IF NOT EXISTS decisions (
                    match_id TEXT, account TEXT, reason TEXT, stake INTEGER, shares TEXT,
                    settled_at TEXT, payout INTEGER, result TEXT, PRIMARY KEY(match_id, account));
                CREATE TABLE IF NOT EXISTS health (
                    id INTEGER PRIMARY KEY CHECK(id=1), snapshot TEXT);
                CREATE TABLE IF NOT EXISTS policy_a_health (
                    id INTEGER PRIMARY KEY CHECK(id=1), snapshot TEXT);
                CREATE TABLE IF NOT EXISTS replay_grades (
                    match_id TEXT PRIMARY KEY, probability REAL, graded_at TEXT,
                    market_payout TEXT);
                CREATE TABLE IF NOT EXISTS tennis_prematch (
                    slug TEXT PRIMARY KEY, snapshot TEXT NOT NULL);
            """)
            if break_only:
                db.execute("INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?)",
                           ("first_break_2pct", 0, "first_break", "2", 0, INITIAL))
            if policy_a:
                db.executemany("INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?)", [
                    ("policy_a_1cent", 70, "policy_a", "5", 1, INITIAL),
                    ("policy_a_2cent", 70, "policy_a", "5", 2, INITIAL),
                ])
            if market_replay:
                for fraction in ("5", "7.5", "10", "12.5"):
                    for cost in (1, 2):
                        account = f"market_replay_{fraction.replace('.', '_')}pct_{cost}c"
                        db.execute("INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?)",
                                   (account,70,"market_replay",fraction,cost,INITIAL))
                db.executemany("INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?)", [
                    (f"favorite_replay_{fraction}pct_{cost}c", FAVORITE_MODEL_MINIMUM,
                     "favorite_replay", str(fraction), cost, INITIAL)
                    for fraction in (20, 30, 40) for cost in (1, 2)
                ])
            for threshold, mode, stake in (() if break_only else (*PRIMARY, *extras)):
                for cost in (1, 2):
                    name = f"{threshold}_{mode}_{stake:g}pct_{cost}c"
                    db.execute("INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?)",
                               (name, threshold, mode, str(stake), cost, INITIAL))

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def record(self, match_id, snapshot, *, scale=None, strategy=None):
        """Atomically reserve cash once for each qualifying account."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("INSERT OR IGNORE INTO opportunities VALUES (?,?,?)",
                                (match_id, snapshot["checkpoint"]["at"], json.dumps(snapshot)))
            if not cursor.rowcount:
                return
            for account in db.execute("SELECT * FROM accounts").fetchall():
                mode = account["mode"]
                group = {"favorite_replay": "market_replay"}.get(mode, mode)
                if group not in {"first_break", "policy_a", "market_replay"}:
                    group = None
                if group != strategy:
                    continue
                account_id = account["id"]
                probability = snapshot.get("probability")
                market = snapshot.get("quote")
                reason = snapshot.get("blocked")
                stake = 0
                shares = None
                if reason is None:
                    reason, stake, shares = self.evaluate(db, account, probability, market, scale)
                db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,NULL,NULL,NULL)",
                           (match_id, account_id, reason, stake, shares))
                if stake:
                    db.execute("UPDATE accounts SET cash=cash-? WHERE id=?", (stake, account_id))

    @staticmethod
    def evaluate(db, account, probability, market, scale):
        if account["mode"] != "first_break":
            if probability is None or not 0 <= probability <= 1:
                return "model_unavailable", 0, None
            probability = Decimal(str(probability))
            if probability * 100 < account["threshold"]:
                return "below_probability_threshold", 0, None
        if market is None:
            return "quote_missing_or_stale", 0, None
        ask = Decimal(market["ask"])
        if account["mode"] == "favorite_replay" and ask < FAVORITE_ASK_MINIMUM:
            return "ask_below_favorite_threshold", 0, None
        unit_cost = ask + Decimal(account["cost"]) / 100
        if account["mode"] != "first_break" and probability <= unit_cost:
            return "no_positive_edge_after_cost", 0, None
        multiplier = Decimal(1)
        if account["mode"] == "scaled":
            if scale is None:
                return "original_scaling_rule_unavailable", 0, None
            multiplier = Decimal(str(scale(probability, account["threshold"])))
            if not multiplier.is_finite() or multiplier <= 0:
                return "invalid_scale", 0, None
        reserved = db.execute(
            "SELECT COALESCE(SUM(stake),0) FROM decisions WHERE account=? AND settled_at IS NULL",
            (account["id"],)).fetchone()[0]
        stake = int((account["cash"] + reserved) * Decimal(account["stake"]) * multiplier / 100)
        if account["mode"] in {"policy_a", "market_replay", "favorite_replay"}:
            stake = min(stake, account["cash"], int(Decimal(market["quantity"]) * unit_cost * 100))
        if not 0 < stake <= account["cash"]:
            return "insufficient_cash", 0, None
        shares = Decimal(stake) / (100 * unit_cost)
        if shares > Decimal(market["quantity"]):
            return "insufficient_best_ask_liquidity", 0, None
        return "accepted", stake, str(shares)

    def open_markets(self, *, policy_a=False):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT DISTINCT opportunities.match_id, snapshot
                                 FROM opportunities JOIN decisions USING(match_id)
                                 JOIN accounts ON decisions.account=accounts.id
                                 WHERE decisions.stake>0 AND settled_at IS NULL
                                 AND (accounts.mode='policy_a')=?""", (policy_a,)).fetchall()
        for row in rows:
            market = json.loads(row["snapshot"]).get("market")
            if market and type(market["long"]) is bool:
                yield row["match_id"], market

    def recorded(self, match_id):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM opportunities WHERE match_id=?", (match_id,)).fetchone() is not None

    def pending_replays(self):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT DISTINCT o.match_id, o.snapshot FROM opportunities o
                                 JOIN decisions d USING(match_id)
                                 WHERE d.reason='pending_exchange_settlement'
                                 ORDER BY o.at, o.match_id""").fetchall()
        return [(row["match_id"], json.loads(row["snapshot"])) for row in rows]

    def prematch(self, slug):
        with closing(self.connect()) as db:
            row = db.execute("SELECT snapshot FROM tennis_prematch WHERE slug=?", (slug,)).fetchone()
        return json.loads(row["snapshot"]) if row else None

    def save_prematch(self, slug, snapshot):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO tennis_prematch VALUES (?,?)", (slug,json.dumps(snapshot)))

    def grade_replay(self, match_id, snapshot, probability, payout_per_share, graded_at):
        """Evaluate saved inputs and settle atomically using the outcome only for payout."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("INSERT OR IGNORE INTO replay_grades VALUES (?,?,?,?)",
                                (match_id, probability, graded_at, str(payout_per_share)))
            if not cursor.rowcount:
                return
            rows = db.execute("""SELECT accounts.* FROM accounts JOIN decisions ON decisions.account=accounts.id
                                 WHERE decisions.match_id=? AND decisions.reason='pending_exchange_settlement'""",
                              (match_id,)).fetchall()
            for account in rows:
                reason, stake, shares = self.evaluate(db, account, probability, snapshot["quote"], None)
                result = {Decimal(0): "lost", Decimal(1): "won"}.get(payout_per_share, "partial") if stake else None
                payout = int(Decimal(shares) * payout_per_share * 100) if stake else None
                db.execute("""UPDATE decisions SET reason=?, stake=?, shares=?, settled_at=?, payout=?, result=?
                              WHERE match_id=? AND account=?""",
                           (reason, stake, shares, graded_at if stake else None, payout, result,
                            match_id, account["id"]))
                if stake:
                    db.execute("UPDATE accounts SET cash=cash+? WHERE id=?", (payout-stake, account["id"]))

    def settle(self, match_id, result, settled_at, *, fraction=None):
        """Apply a confirmed market result relative to the selected player."""
        if result not in {"won", "lost", "void", "partial"} or timestamp(settled_at) is None:
            raise ValueError("Invalid settlement")
        if result == "partial" and (fraction is None or not 0 < fraction < 1):
            raise ValueError("Invalid partial settlement")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            positions = db.execute("""SELECT * FROM decisions WHERE match_id=?
                                      AND stake>0 AND settled_at IS NULL""", (match_id,)).fetchall()
            for position in positions:
                payout = int(Decimal(position["shares"]) * 100) if result == "won" else 0
                if result == "void":
                    payout = position["stake"]
                elif result == "partial":
                    payout = int(Decimal(position["shares"]) * fraction * 100)
                db.execute("""UPDATE decisions SET settled_at=?, payout=?, result=?
                              WHERE match_id=? AND account=?""",
                           (settled_at, payout, result, match_id, position["account"]))
                db.execute("UPDATE accounts SET cash=cash+? WHERE id=?", (payout, position["account"]))

    def status(self):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT snapshot FROM health").fetchone()
            policy_health = db.execute("SELECT snapshot FROM policy_a_health").fetchone()
            accounts = [dict(row) for row in db.execute("SELECT * FROM accounts ORDER BY id")]
            history = [dict(row) for row in db.execute(
                """SELECT * FROM decisions WHERE stake>0 AND settled_at IS NOT NULL
                   ORDER BY settled_at, match_id""")]
            opportunities = [dict(row) for row in db.execute(
                "SELECT * FROM opportunities ORDER BY at DESC LIMIT 100")]
            decisions = [dict(row) for row in db.execute("""
                SELECT decisions.*, replay_grades.probability AS replay_probability,
                       replay_grades.graded_at AS replay_graded_at
                FROM decisions JOIN opportunities USING(match_id) LEFT JOIN replay_grades USING(match_id)
                WHERE stake>0 OR match_id IN (SELECT match_id FROM opportunities ORDER BY at DESC LIMIT 100)
                ORDER BY at DESC, account
            """)]
        for opportunity in opportunities:
            opportunity["snapshot"] = json.loads(opportunity["snapshot"])
        for account in accounts:
            bankroll = peak = INITIAL
            drawdown = wins = losses = streak = max_streak = 0
            daily = {}
            weekly = {}
            equity = []
            for position in history:
                if position["account"] != account["id"]:
                    continue
                profit = position["payout"] - position["stake"]
                bankroll += profit
                peak = max(peak, bankroll)
                drawdown = max(drawdown, (peak - bankroll) / peak)
                wins += position["result"] == "won"
                losses += position["result"] == "lost"
                if position["result"] in {"won", "lost"}:
                    streak = streak + 1 if position["result"] == "lost" else 0
                max_streak = max(max_streak, streak)
                day = timestamp(position["settled_at"]).astimezone(timezone.utc).date()
                date = day.isoformat()
                week = (day - timedelta(days=day.weekday())).isoformat()
                daily[date] = daily.get(date, 0) + profit
                weekly[week] = weekly.get(week, 0) + profit
                equity.append({"at": position["settled_at"], "bankroll": bankroll})
            weekly_roi = None
            if weekly:
                elapsed = (datetime.fromisoformat(next(reversed(weekly))) -
                           datetime.fromisoformat(next(iter(weekly)))).days // 7 + 1
                weekly_roi = (bankroll / INITIAL) ** (1 / elapsed) - 1
            account.update(bankroll=bankroll, reserved=bankroll-account["cash"],
                           profit=bankroll-INITIAL, roi=(bankroll-INITIAL)/INITIAL,
                           drawdown=drawdown, wins=wins, losses=losses, losing_streak=streak,
                           max_losing_streak=max_streak, daily_pnl=daily, weekly_pnl=weekly,
                           weekly_roi=weekly_roi, equity=equity,
                           win_rate=wins/(wins+losses) if wins+losses else None)
        return dict(health=json.loads(row["snapshot"]) if row else {"status": "starting"},
                    policy_a_health=json.loads(policy_health["snapshot"]) if policy_health else None,
                    accounts=accounts, opportunities=opportunities, decisions=decisions)


def load_frozen_model(*, fixed_only=False):
    module = env_value("PG_TENNIS_PAPER_MODEL_MODULE")
    artifact = env_value("PG_TENNIS_PAPER_MODEL_PATH")
    if not module or not artifact:
        return None, "Original ATP model and adapter are missing"
    try:
        model = import_module(module).load(Path(artifact))
        if (model.name, tuple(model.training_years), tuple(model.calibration_years)) != (
                "surface_serve_return", (2016, 2020), (2021, 2022)):
            raise ValueError("Unexpected model metadata")
        if not callable(model.predict) or (not fixed_only and not callable(getattr(model, "scale", None))):
            raise ValueError("Expected original prediction and scaling functions")
    except Exception as exc:
        return None, f"Frozen ATP model load failed ({type(exc).__name__})"
    return model, "Frozen ATP model loaded"


def process_match(ledger, match, scoring, contracts, model, market_available, interval, *, policy_a=False):
    match_id = f"{'policy-a:' if policy_a else ''}livetennisapi:{match['id']}"
    names = [match["players"][side]["name"] for side in ("p1", "p2")]
    info = dict(id=match_id, players=names, tournament=match["tournament"], status="waiting_for_set_three")
    if policy_a and (match.get("surface") or "").casefold() not in {"hard", "clay", "grass"}:
        return {**info, "status": "surface_missing_or_ineligible"}
    if ledger.recorded(match_id):
        return {**info, "status": "first_break_recorded"}
    score = match.get("score") or {}
    if score.get("sets") != [1, 1]:
        return info
    if score.get("stale") is not False or (score.get("sequence") or 0) <= 1 or score.get("verdict"):
        return {**info, "status": "live_point_score_unverified"}
    points = scoring.points(match["id"])
    checkpoint = checkpoint_from_tape(points)
    if checkpoint is None:
        return {**info, "status": "waiting_for_first_break"}
    snapshot = dict(checkpoint=checkpoint, players=names, tournament=match["tournament"],
                    selected=names[checkpoint["winner"]])
    available_at = timestamp(checkpoint["at"])
    if not 0 <= (now() - available_at).total_seconds() <= max(30, min(90, interval + 10)):
        snapshot["blocked"] = "checkpoint_stale"
    elif model is None:
        snapshot["blocked"] = "model_unavailable"
    elif not market_available:
        snapshot["blocked"] = "market_feed_unavailable"
    mapping = match_market(match, contracts, checkpoint["winner"])
    if mapping:
        slug, long = mapping
        snapshot["market"] = dict(slug=slug, long=long)
        if "blocked" not in snapshot:
            book = market_read(f"/v1/markets/{slug}/book")["marketData"]
            received = now()
            snapshot["quote"] = quote(book, slug, long, received)
            snapshot["quote_received_at"] = received.isoformat()
            if snapshot["quote"] and timestamp(snapshot["quote"]["at"]) < available_at:
                snapshot["quote"] = None
    elif "blocked" not in snapshot:
        snapshot["blocked"] = "market_missing_or_ambiguous"
    if "blocked" not in snapshot:
        # Supply immutable match information and observations available by the checkpoint.
        prefix = [{field: row[field] for field in ("seq", "set", "game", "number", "score",
                   "sets", "games", "server", "winner", "ts", "tiebreak") if field in row}
                  for row in points if row["seq"] <= checkpoint["seq"]
                  and (captured := timestamp(row.get("ts"))) and captured <= available_at]
        metadata = {key: match.get(key) for key in ("id", "tournament", "tournament_id",
                    "scheduled_time", "surface", "tier")}
        metadata["players"] = [{key: match["players"][side].get(key) for key in ("id", "name")}
                               for side in ("p1", "p2")]
        probability = float(model.predict(metadata, prefix, checkpoint))
        snapshot["probability"] = probability if 0 <= probability <= 1 else None
        if (now() - available_at).total_seconds() > max(30, min(90, interval + 10)):
            snapshot["blocked"] = "checkpoint_stale"
        elif not snapshot["quote"] or (now() - timestamp(snapshot["quote"]["at"])).total_seconds() > 15:
            snapshot["blocked"] = "quote_missing_or_stale"
    ledger.record(match_id, snapshot, scale=getattr(model, "scale", None),
                  strategy="policy_a" if policy_a else None)
    return {**info, "status": snapshot.get("blocked", "first_break_evaluated"),
            "checkpoint": checkpoint, "probability": snapshot.get("probability")}


def poll(ledger, stop, interval, book_slug, *, policy_a=False):
    base_interval = interval
    model, model_status = load_frozen_model(fixed_only=policy_a)
    key = env_value("LIVE_TENNIS_API_KEY")
    scoring = LiveTennis(key) if key else None
    probe_index = 0
    while not stop.is_set():
        retry_after = 0
        health = dict(status="disconnected", heartbeat=now().isoformat(), matches=[],
                      model=model_status, scoring="LIVE_TENNIS_API_KEY is missing")
        contracts = []
        try:
            contracts = atp_markets()
            health["market"] = f"Public ATP catalog reachable ({len(contracts)} match moneylines)"
            health["market_live_count"] = sum(event.get("live") is True for _, event in contracts)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
            retry_after = getattr(exc, "retry_after", 0)
            health["market"] = f"Public ATP catalog failed ({exc if isinstance(exc, FeedError) else type(exc).__name__})"
        market_available = "failed" not in health["market"]
        probes = [market["slug"] for market, event in contracts if event.get("live") is True]
        if market_available and (book_slug or probes):
            probe = book_slug or probes[probe_index % len(probes)]
            probe_index += 1
            health["book_probe_slug"] = probe
            try:
                book = market_read(f"/v1/markets/{probe}/book")["marketData"]
                health["book_probe"] = quote(book, probe, True, now())
                health["book_status"] = ("Fresh ask confirmed" if health["book_probe"]
                                         else "No fresh ask on sampled book")
            except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
                retry_after = getattr(exc, "retry_after", 0)
                health["book_status"] = f"Public ATP book probe failed ({exc if isinstance(exc, FeedError) else type(exc).__name__})"
        health["settlement"] = "No open positions"
        if retry_after == 0:
            for match_id, market in ledger.open_markets(policy_a=policy_a):
                health["settlement"] = "Checking exchange resolutions"
                try:
                    settle_market(ledger, match_id, market)
                except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                    health["settlement"] = "One or more exchange resolutions unavailable"
                    retry_after = getattr(exc, "retry_after", 0)
                    if retry_after:
                        break
        if scoring and not stop.is_set() and retry_after == 0:
            try:
                matches = scoring.matches()
                health["scoring"] = f"ATP score catalog reachable ({len(matches)} BO3 singles live)"
                for match in matches:
                    if stop.is_set():
                        break
                    try:
                        info = process_match(ledger, match, scoring, contracts, model,
                                             market_available, base_interval, policy_a=policy_a)
                    except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                        status = str(exc) if isinstance(exc, FeedError) else type(exc).__name__
                        info = dict(id=match["id"], status=f"Checkpoint unavailable ({status})")
                        retry_after = getattr(exc, "retry_after", 0)
                    health["matches"].append(info)
                    if retry_after:
                        break
                if model and any(row.get("status") == "first_break_evaluated"
                                 and row["probability"] is not None for row in health["matches"]):
                    health["status"] = "monitoring"
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                health["scoring"] = f"ATP score catalog unavailable ({exc if isinstance(exc, FeedError) else type(exc).__name__})"
                retry_after = getattr(exc, "retry_after", 0)
        health["heartbeat"] = now().isoformat()
        if retry_after:
            health["retry_after_seconds"] = retry_after
        payload = json.dumps(health)
        with closing(ledger.connect()) as db, db:
            if policy_a:
                db.execute("INSERT OR REPLACE INTO policy_a_health VALUES (1,?)", (payload,))
            else:
                db.execute("INSERT OR REPLACE INTO health VALUES (1,?)", (payload,))
        LOG.info(payload)
        if health["market"].endswith("failed"):
            interval = min(300, max(30, 2 * interval))
        else:
            interval = base_interval
        stop.wait(max(interval, retry_after))


def make_app(path, interval, book_slug, extras, *, break_only=False, policy_a=False, replay=False,
             market_replay=False):
    ledger = Ledger(path, extras, break_only=break_only, policy_a=policy_a, market_replay=market_replay)

    @asynccontextmanager
    async def lifespan(app):
        stop = Event()
        if break_only:
            from .api_tennis_probe import poll_paper
            worker = Thread(target=poll_paper, args=(ledger, stop, min(interval, 30) if policy_a else interval),
                            kwargs={"verify_policy_a": policy_a, "replay": replay,
                                    "market_replay": market_replay}, daemon=True)
        else:
            worker = Thread(target=poll, args=(ledger, stop, interval, book_slug), daemon=True)
        workers = [worker]
        if policy_a and not replay:
            workers.append(Thread(target=poll, args=(ledger, stop, interval, book_slug),
                                  kwargs={"policy_a": True}, daemon=True))
        for worker in workers:
            worker.start()
        try:
            yield
        finally:
            stop.set()
            for worker in workers:
                worker.join(timeout=22)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    direct_lock = Lock()
    direct_cache = {"status": "waiting", "matches": []}
    direct_refresh_at = 0

    @app.get("/")
    @app.get("/tennis-paper")
    def dashboard():
        return FileResponse(ROOT / "static" / "tennis_paper.html", headers={"Cache-Control": "no-store"})

    @app.get("/tennis-paper/api/status")
    def status():
        result = ledger.status()
        for health in (result["health"], result["policy_a_health"]):
            if health is None:
                continue
            heartbeat = timestamp(health.get("heartbeat"))
            wait = health.get("retry_after_seconds", 0)
            if heartbeat and (now()-heartbeat).total_seconds() > max(360, interval*2, wait+60):
                health["status"] = "stale"
        if break_only and policy_a and result["policy_a_health"] is not None:
            score = result["health"]
            result["policy_a_health"]["checkpoint_feed"] = {
                key: score[key] for key in ("status", "scoring", "matches", "heartbeat") if key in score
            }
        return result

    @app.get("/tennis-paper/health")
    def health():
        return status()["health"]

    @app.get("/tennis-paper/api/polymarket-scores")
    def polymarket_scores():
        from research.polymarket_us_method_a import live_events, observe, public
        from .us_feed_limit import USRateLimited

        nonlocal direct_cache, direct_refresh_at
        if monotonic() < direct_refresh_at or not direct_lock.acquire(blocking=False):
            return direct_cache
        try:
            with requests.Session() as session:
                def read(path, params=None):
                    return public(session, path, params)

                matches = []
                for slug, observation in live_events(read).items():
                    if not slug.startswith("atp-"):
                        continue
                    matches.append(observe(read, slug, observation))
            direct_cache = dict(status="connected", checked_at=now().isoformat(), matches=matches)
            direct_refresh_at = monotonic() + 60
        except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as error:
            limited = isinstance(error, USRateLimited)
            direct_cache = dict(status="rate_limited" if limited else "unavailable",
                                checked_at=now().isoformat(), matches=[])
            retry = error.response.headers.get("Retry-After", "") if limited and error.response is not None else ""
            direct_refresh_at = monotonic() + max(120, int(retry) if retry.isdecimal() else 0)
        finally:
            direct_lock.release()
        return direct_cache

    @app.get("/tennis-paper/exports/{dataset}.csv")
    def export(dataset: str):
        tables = {
            "opportunities": "SELECT * FROM opportunities ORDER BY at, match_id",
            "decisions": "SELECT * FROM decisions ORDER BY match_id, account",
            "positions": "SELECT * FROM decisions WHERE stake>0 ORDER BY match_id, account",
            "accounts": "SELECT * FROM accounts ORDER BY id",
            "replay-grades": "SELECT * FROM replay_grades ORDER BY graded_at, match_id",
            "prematch": "SELECT * FROM tennis_prematch ORDER BY slug",
        }
        if dataset not in tables:
            raise HTTPException(404)
        output = StringIO()
        writer = csv.writer(output)
        with closing(ledger.connect()) as db:
            rows = db.execute(tables[dataset])
            writer.writerow([column[0] for column in rows.description])
            writer.writerows(rows)
        return Response(output.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{dataset}.csv"'})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--api-tennis-break", action="store_true")
    parser.add_argument("--policy-a", action="store_true")
    parser.add_argument("--policy-a-replay", action="store_true")
    parser.add_argument("--market-replay", action="store_true")
    args = parser.parse_args()
    if args.market_replay:
        args.policy_a_replay = True
    if args.policy_a_replay:
        args.policy_a = args.api_tennis_break = True
    if args.db is None:
        filename = "tennis-first-break.sqlite3" if args.api_tennis_break else "tennis.sqlite3"
        args.db = ROOT / "data" / "paper_trades" / filename
    interval = max(15, int(env_value("PG_TENNIS_PAPER_POLL_SECONDS") or "60"))
    extras = []
    for token in (env_value("PG_TENNIS_PAPER_EXTRA_STRATEGIES") or "").split():
        match = re.fullmatch(r"(60|70)_(fixed|scaled)_([0-9.]+)pct", token)
        if match is None:
            parser.error(f"Invalid extra strategy: {token}")
        threshold, mode, stake = match.groups()
        try:
            stake = Decimal(stake)
        except InvalidOperation:
            parser.error(f"Invalid extra stake: {stake}")
        if not Decimal("0.5") <= stake <= 5:
            parser.error("Extra stake must be between 0.5% and 5%")
        extras.append((int(threshold), mode, stake.normalize()))
    args.db.parent.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "data" / "server_logs"
    logs.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(logs / "tennis-paper-service.log", maxBytes=2_000_000,
                                  backupCount=4, encoding="utf-8")
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    import uvicorn

    uvicorn_config = uvicorn.config.LOGGING_CONFIG
    uvicorn_config["handlers"]["paper_file"] = {
        "class": "logging.handlers.RotatingFileHandler",
        "filename": str(logs / "tennis-paper-uvicorn.log"),
        "maxBytes": 2_000_000,
        "backupCount": 4,
        "encoding": "utf-8",
    }
    uvicorn_config["loggers"]["uvicorn"]["handlers"].append("paper_file")
    uvicorn.run(make_app(args.db, interval, env_value("PG_TENNIS_PAPER_BOOK_PROBE"), extras,
                         break_only=args.api_tennis_break, policy_a=args.policy_a, replay=args.policy_a_replay,
                         market_replay=args.market_replay),
                host="127.0.0.1", port=args.port, access_log=False, log_config=uvicorn_config)


if __name__ == "__main__":
    main()
