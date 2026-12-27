"""Independent live scanner so slow pregame model refreshes don't block quotes."""

import os
import re
import sqlite3
import logging as log
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from . import adaptive_lab
from .adaptive_api import router as lab_router, warm_overview, private
from .inplay_scan import MAX_AGE, SCORING_MARKETS, scan_catalog, scan_opportunities, utc

from .sports_inventory import scan_sports_events
from .college_ev_scan import scan_college
from .nfl_inplay_scan import scan_nfl
from .college_inplay_scan import scan_college_live
from .game_board_feed import FINAL_SCORE_AGE, MAX_SCORE_AGE, follow_scores, scan_moneylines
from .halftime_paper import LEAGUES as HALFTIME_LEAGUES, screen_halftime
from .tennis_live import ITF_LEAGUES, observe_first_set_break, tennis_projection
from .tennis_wager import SCORE_MAX_AGE as ITF_SCORE_MAX_AGE, fresh as fresh_itf_score
from .us_wager import BOOK_MAX_AGE
from . import cs2_live_ev, pro_live_ev, wcbb_anytime, womens_pregame, paper_ev, paper_strategies, paper_auto_settlement
from .pro_halftime_orders import LIVE_STAKE

router = APIRouter()
router.include_router(lab_router)
ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "static" / "inplay.html"


def pro_snapshot_for_display(snapshot, now):
    scans = []
    for scan in snapshot["scans"]:
        games = []
        for game in scan.get("games", []):
            quotes = {side: quote for side, quote in game.get("quotes", {}).items()
                      if quote and (quoted := utc(quote.get("quote_utc")))
                      and 0 <= (now - quoted).total_seconds() <= pro_live_ev.MAX_BOOK_AGE}
            status = game["pricing_status"]
            if status == "priced" and not quotes:
                status = "quote_expired"
            games.append({**game, "quotes": quotes, "pricing_status": status})
        scans.append({**scan, "games": games} if "games" in scan else scan)
    return {**snapshot, "scans": scans}


def rank_opportunities(rows, games, now):
    """Return fresh candidates and identify the top positive screened EV per fixture."""
    fixtures = {game["event"]: game for game in games}
    ranked = []
    for row in rows:
        game = fixtures.get(row["event"])
        quote = utc(row.get("quote_utc"))
        if (game is None or game.get("phase") != row.get("phase")
                or quote is None or not -5 <= (now - quote).total_seconds() <= MAX_AGE
                or row["screened_ev"] <= 0):
            continue
        if row["phase"] == "pregame":
            tip = utc(game.get("start_utc"))
            if tip is None or tip <= now:
                continue
        ranked.append(row)

    ranked.sort(key=lambda row: (-row["screened_ev"], -row["probability"], row["token_id"]))
    picks = {}
    for row in ranked:
        picks.setdefault(row["event"], row["token_id"])
    return ranked, picks


def agrees_with_board(row, score, model_at):
    if score.get("phase") == "final":
        return False
    if score.get("phase") != "live":
        return True
    if row["phase"] == "pregame":
        return False
    latest = utc(score.get("score_utc"))
    if latest is None or model_at is None or latest < model_at:
        return True
    home_away = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", score.get("score_text", ""))
    return home_away is None or row.get("score") == [int(home_away[2]), int(home_away[1])]


class ScanState:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.workers = []
        self.reader_checks = {}
        self.reader_warnings = {}
        self.reader_started = None
        self.snapshot = {"updated_utc": None, "coverage": {}, "opportunities": [], "warnings": []}
        self.catalog = {"cataloged": 0, "open_order_books": 0, "status": "waiting"}
        self.sports = {"status": "waiting", "games": []}
        self.has_complete_sports_slate = False
        self.moneyline_quotes = {}
        self.scores = {}
        self.live_sports = {}
        self.halftime = {"updated_utc": None, "leagues": list(HALFTIME_LEAGUES), "picks": [], "warnings": []}
        self.pro_halftime = {"updated_utc": None, "leagues": list(pro_live_ev.LEAGUES),
                             "scans": [], "entries": [], "paper_logging": False, "live_ordering": False}
        self.pro_halftime_orders = None
        self.live_pregame = {"updated_utc": None, "scans": []}
        self.womens_pregame = []
        self.wcbb = {"status": "waiting", "updated_utc": None, "games": [], "entries": [],
                     "performance": wcbb_anytime.performance([]), "warnings": []}
        self.wcbb_settlement_error = None
        self.cs2 = {"updated_utc": None, "games": [], "warnings": [], "rating_sources": [], "round_feed": False}
        self.college = {"updated_utc": None, "games": [], "opportunities": [], "warnings": []}

    def start(self):
        self.stop.clear()
        with self.lock:
            self.reader_started = time.monotonic()
            self.reader_checks.clear()
            self.reader_warnings.clear()
        tasks = ((self.overview_loop,), (self.adaptive_settlement_loop,), (self.live_loop,), (self.catalog_loop,), (self.sports_loop,), (self.college_loop,),
                 (self.board_loop,), (self.score_loop,), (self.halftime_loop,), (self.pro_halftime_loop,),
                 (self.wcbb_loop,), (self.wcbb_settlement_loop,), (self.cs2_loop,),
                 (self.league_live_loop, "nfl", scan_nfl),
                 (self.league_live_loop, "mbb", scan_college_live, "mbb"),
                 (self.league_live_loop, "cfb", scan_college_live, "cfb"))
        if os.getenv("PG_AUTO_PAPER_STRATEGIES") == "1":
            tasks += ((self.auto_paper_loop,),)
        if os.getenv("PG_PAPER_AUTO_SETTLE") == "1":
            tasks += ((self.paper_settlement_loop,),)
        if self.pro_halftime_orders is not None:
            tasks += ((self.us_pregame_loop,), (self.womens_pregame_loop,))
        for target, *args in tasks:
            worker = threading.Thread(target=target, args=args, daemon=True)
            worker.start()
            self.workers.append(worker)

    def shutdown(self):
        self.stop.set()
        for worker in self.workers:
            worker.join(timeout=1)
        self.workers.clear()

    def overview_loop(self):
        while not self.stop.is_set():
            warm_overview()
            self.stop.wait(60)

    def adaptive_settlement_loop(self):
        print(f"Adaptive paper database: {adaptive_lab.database_path().absolute()} "
              f"(SQLite {sqlite3.sqlite_version})", flush=True)
        while not self.stop.is_set():
            try:
                adaptive_lab.settle_finals()
            except sqlite3.Error as exc:
                log.getLogger(__name__).exception(
                    "Adaptive paper settlement unavailable [%s]",
                    getattr(exc, "sqlite_errorname", type(exc).__name__),
                )
            except (OSError, ValueError, KeyError) as exc:
                print(f"Adaptive paper settlement unavailable: {type(exc).__name__}", flush=True)
            self.stop.wait(paper_auto_settlement.POLL_SECONDS)

    def auto_paper_loop(self):
        """Capture fresh, qualifying modeled prices to simulated independent wallets."""
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                paper_strategies.tick(self.read(), exclude_reader=True)
            except (sqlite3.Error, OSError, ValueError, KeyError, TypeError) as exc:
                try:
                    paper_strategies.status_error(f"{type(exc).__name__}: {exc}")
                except (sqlite3.Error, OSError):
                    pass
            self.stop.wait(max(3, 12 - (time.monotonic() - started)))

    def paper_settlement_loop(self):
        """Refresh final-score paper results independently of new paper entries."""
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                paper_auto_settlement.run_once()
            except (sqlite3.Error, OSError, ValueError, TypeError, KeyError) as exc:
                # Leave all paper positions open if settlement cannot be verified.
                print(f"Paper result poll unavailable: {type(exc).__name__}: {exc}", flush=True)
            self.stop.wait(max(5, paper_auto_settlement.POLL_SECONDS - (time.monotonic() - started)))

    def record_live_check(self, league, snapshot):
        # Count both sides before ingestion consumes the observations. A completed
        # empty pass is still evidence that the worker is checking for wagers.
        count = len(snapshot.get("adaptive", ()))
        adaptive_lab.record_snapshot(snapshot)
        if league not in ("NBA", "CBB", "WCBB", "NFL"):
            return
        state = "active"
        if snapshot.get("warnings") or snapshot.get("status") == "feed_unavailable":
            state = "limited"
        elif snapshot.get("waiting_for_feed"):
            state = "waiting"
        with self.lock:
            self.reader_checks[league] = (time.monotonic(), state, count)
            self.reader_warnings[league] = list(dict.fromkeys(snapshot.get("warnings", [])))

    def live_activity(self):
        with self.lock:
            now = time.monotonic()
            running = self.reader_started is not None and not self.stop.is_set()
            checks = {}
            for league in ("NBA", "CBB", "WCBB", "NFL"):
                check = self.reader_checks.get(league)
                age = int(now - check[0]) if check else None
                if not running:
                    state = "stopped"
                elif check is None:
                    state = "starting" if now - self.reader_started < 60 else "stale"
                else:
                    state = "stale" if age >= 60 else check[1]
                checks[league] = dict(state=state, age=age, selections=check[2] if check else 0)
                if state == "limited":
                    checks[league]["warnings"] = self.reader_warnings.get(league, [])
            return checks

    def live_loop(self):
        while not self.stop.is_set():
            start = time.monotonic()
            try:
                snapshot = scan_opportunities()
            except Exception as exc:
                snapshot = {"updated_utc": None, "coverage": {}, "opportunities": [],
                            "warnings": [f"Live scan unavailable: {type(exc).__name__}"]}
            self.record_live_check("NBA", snapshot)
            with self.lock:
                self.snapshot = snapshot
            self.stop.wait(max(4, 20 - (time.monotonic() - start)))

    def halftime_loop(self):
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                live_orders = self.pro_halftime_orders
                value = screen_halftime(live_orders) if live_orders is not None else screen_halftime()
            except Exception as exc:
                value = {"updated_utc": None, "leagues": list(HALFTIME_LEAGUES), "picks": [],
                         "warnings": [f"Halftime screen unavailable: {type(exc).__name__}"]}
            adaptive_lab.record_snapshot(value)
            with self.lock:
                self.halftime = value
            self.stop.wait(max(4, 12 - (time.monotonic() - started)))

    def us_pregame_loop(self):
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                scans = womens_pregame.scan_live(self.pro_halftime_orders)
                warning = None
            except Exception as exc:
                scans, warning = [], f"Pregame live scan failed: {type(exc).__name__}"
            with self.lock:
                self.live_pregame = {"updated_utc": datetime.now(timezone.utc).isoformat(),
                                     "scans": scans, "warning": warning}
            self.stop.wait(max(5, 30 - (time.monotonic() - started)))

    def womens_pregame_loop(self):
        while not self.stop.is_set():
            started = time.monotonic()
            rows = womens_pregame.scan()
            checked = datetime.now(timezone.utc).isoformat()
            with self.lock:
                self.womens_pregame = [{**row, "updated_utc": checked} for row in rows]
            self.stop.wait(max(5, 90 - (time.monotonic() - started)))

    def pro_halftime_loop(self):
        live_orders = self.pro_halftime_orders
        logging = live_orders is None and os.getenv("PG_ENABLE_PRO_HALFTIME_PAPER") == "1"
        ledger = ROOT / pro_live_ev.DEFAULT_PAPER_DB
        stake = LIVE_STAKE if live_orders is not None else Decimal("10.00")
        next_result_check = 0.
        result_warning = None
        positions_warning = None
        account_positions = None

        def scan(league):
            try:
                return pro_live_ev.scan(league, stake, Decimal(".01"), paper_db=ledger if logging else None,
                                        halftime_only=True, live_orders=live_orders)
            except (sqlite3.Error, ValueError, OSError) as exc:
                return {"league": league, "status": "halftime_scan_unavailable", "error": type(exc).__name__}

        with ThreadPoolExecutor(max_workers=len(pro_live_ev.LEAGUES)) as pool:
            while not self.stop.is_set():
                started = time.monotonic()
                scans = list(pool.map(scan, pro_live_ev.LEAGUES))
                if live_orders is not None and started >= next_result_check:
                    next_result_check = started + 30
                    try:
                        live_orders.refresh_results()
                        result_warning = None
                    except Exception:
                        result_warning = "Polymarket US settlement refresh failed. Retrying automatically."
                    try:
                        account_positions = live_orders.account_positions()
                        positions_warning = None
                    except Exception:
                        positions_warning = "Account positions could not refresh. Retrying automatically."
                live_bets = None
                try:
                    entries = live_orders.recent() if live_orders is not None else pro_live_ev.recent_paper_entries(ledger)
                    warning = " ".join(filter(None, (result_warning, positions_warning))) or None
                    if live_orders is not None:
                        live_bets = live_orders.dashboard()
                        live_bets["account_positions"] = account_positions
                    if any(entry.get("state") in ("pending", "unknown", "submitted") for entry in entries):
                        warning = " ".join(filter(None, (
                            warning, "An order state is unresolved. Check your Polymarket US activity.")))
                except (sqlite3.Error, ValueError, OSError):
                    entries, warning = [], "Halftime ledger unavailable."
                value = {"updated_utc": datetime.now(timezone.utc).isoformat(),
                         "leagues": list(pro_live_ev.LEAGUES), "scans": scans, "entries": entries,
                         "stake_cap": str(stake), "paper_logging": logging,
                         "live_ordering": live_orders is not None,
                         "strategy": "ev10_kelly" if live_orders is not None else None,
                         "warning": warning, "live_bets": live_bets}
                with self.lock:
                    self.pro_halftime = value
                self.stop.wait(max(1, 5 - (time.monotonic() - started)))

    def wcbb_loop(self):
        ledger = ROOT / wcbb_anytime.DB_PATH
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                value = wcbb_anytime.scan(ledger, adaptive=True)
                self.record_live_check("WCBB", value)
            except Exception as exc:
                with self.lock:
                    value = {**self.wcbb, "status": "feed_unavailable", "updated_utc": None, "games": [],
                             "warnings": [f"WCBB paper scan unavailable ({type(exc).__name__})."]}
                self.record_live_check("WCBB", value)
            with self.lock:
                self.wcbb = value
            self.stop.wait(max(3, 12 - (time.monotonic() - started)))

    def wcbb_settlement_loop(self):
        while not self.stop.is_set():
            try:
                wcbb_anytime.settle(ROOT / wcbb_anytime.DB_PATH)
                error = None
            except (sqlite3.Error, ValueError, OSError) as exc:
                error = f"WCBB settlements unavailable ({type(exc).__name__})."
            with self.lock:
                self.wcbb_settlement_error = error
            self.stop.wait(60)

    def cs2_loop(self):
        reader = cs2_live_ev.Reader()
        with ThreadPoolExecutor(max_workers=8) as pool:
            while not self.stop.is_set():
                started = time.monotonic()
                try:
                    value = reader.snapshot(pool)
                except Exception as exc:
                    value = {"updated_utc": None, "games": [], "rating_sources": [], "round_feed": False,
                             "warnings": [f"CS2 reader unavailable ({type(exc).__name__})."]}
                with self.lock:
                    self.cs2 = value
                self.stop.wait(max(1, cs2_live_ev.PRICE_INTERVAL - (time.monotonic() - started)))

    def update_catalog(self, value):
        with self.lock:
            self.catalog = {**value, "observed_utc": datetime.now(timezone.utc).isoformat()}

    def catalog_loop(self):
        while not self.stop.is_set():
            try:
                scan_catalog(self.stop, self.update_catalog)
            except Exception:
                with self.lock:
                    self.catalog = {**self.catalog, "status": "partial"}
            self.stop.wait(15 * 60)

    def update_sports_progress(self, value):
        with self.lock:
            # Keep the last full slate visible while the new pass is incomplete.
            if not self.has_complete_sports_slate:
                self.sports = value

    def sports_loop(self):
        while not self.stop.is_set():
            try:
                value = scan_sports_events(self.stop, self.update_sports_progress)
                with self.lock:
                    if value["status"] == "complete":
                        self.has_complete_sports_slate = True
                        self.sports = value
                    elif value["games"] and not self.has_complete_sports_slate:
                        self.sports = value
                    else:
                        self.sports = {**self.sports, "status": "partial"}
            except Exception:
                with self.lock:
                    self.sports = {**self.sports, "status": "partial"}
            self.stop.wait(90)

    def board_loop(self):
        while not self.stop.is_set():
            started = time.monotonic()
            with self.lock:
                games = self.sports.get("games", [])
            result = scan_moneylines(games)
            with self.lock:
                self.moneyline_quotes = result
                now = datetime.now(timezone.utc)
                self.scores = {key: row for key, row in self.scores.items()
                               if now - utc(row["score_utc"]) <= FINAL_SCORE_AGE}
            self.stop.wait(max(3, 10 - (time.monotonic() - started)))

    def update_score(self, game_id, update):
        with self.lock:
            previous = self.scores.get(game_id, {})
            if previous.get("phase") != "final":
                first_set_break = observe_first_set_break(previous, update, utc)
                self.scores[game_id] = {**update, "first_set_break_utc": first_set_break} if first_set_break else update

    def score_loop(self):
        follow_scores(self.stop, self.update_score)

    def read(self):
        with self.lock:
            snapshot, catalog, sports = dict(self.snapshot), dict(self.catalog), dict(self.sports)
            college, live_sports = dict(self.college), list(self.live_sports.values())
            quotes, scores = dict(self.moneyline_quotes), dict(self.scores)
            halftime = dict(self.halftime)
            pro_halftime = dict(self.pro_halftime)
            live_pregame = dict(self.live_pregame)
            live_pregame["scans"] = [*live_pregame["scans"], *self.womens_pregame]
            wcbb = dict(self.wcbb)
            wcbb_settlement_error = self.wcbb_settlement_error
            cs2 = self.cs2
        now = datetime.now(timezone.utc)
        fresh, games, observations = [], [], []
        sources = (snapshot, college, *live_sports)
        for source in sources:
            observed = utc(source.get("updated_utc"))
            if observed is None or not -5 <= (now - observed).total_seconds() <= MAX_AGE:
                continue
            observations.append(observed)
            games.extend({**game, "state_observed_utc": observed.isoformat()} for game in source.get("games", []))
            fresh.extend(source["opportunities"])
        board = []
        score_states = {}
        catalog_at = utc(sports.get("observed_utc"))
        catalog_is_fresh = catalog_at is not None and -5 <= (now - catalog_at).total_seconds() <= MAX_SCORE_AGE.total_seconds()
        tennis_states = {}
        for game in sports.get("games", []):
            event = game["event"]
            state = {}
            score = scores.get(game.get("sports_game_id"))
            if score:
                max_age = FINAL_SCORE_AGE if score["phase"] == "final" else MAX_SCORE_AGE
                if now - utc(score["score_utc"]) <= max_age:
                    state = score
                    score_states[event] = state
            prices = [] if state.get("phase") == "final" else [
                row for row in quotes.get(event, []) if -5 <= (now - utc(row["quote_utc"])).total_seconds() <= MAX_AGE
            ]
            current_score = state or (game if catalog_is_fresh else {})
            tennis = tennis_projection(game, current_score, now)
            if tennis:
                tennis_states[game.get("slug") or event] = (current_score, tennis)
            if state or prices or tennis:
                board.append({"event": event, "moneyline_quotes": prices, "tennis_projection": tennis, **state})
        if isinstance(halftime.get("live_games"), list):
            live_games = []
            for game in halftime["live_games"]:
                current_score, tennis = tennis_states.get(game["event"], ({}, None))
                if not tennis or any(current_score.get(key) != game.get(key) for key in ("score_text", "period_text")):
                    # The venue can continue showing a match after its last score update.
                    if game.get("league") not in ITF_LEAGUES or fresh_itf_score(game.get("score_utc"), ITF_SCORE_MAX_AGE):
                        tennis = tennis_projection(game, game, now)
                    else:
                        tennis = None
                live_games.append({**game, "tennis_projection": tennis} if tennis else game)
            halftime["live_games"] = live_games
        # A confirmed live/final transition invalidates stale pregame EV immediately.
        times = {game["event"]: utc(game["state_observed_utc"]) for game in games}
        fresh = [row for row in fresh if agrees_with_board(
            row, score_states.get(row["event"], {}), times.get(row["event"]))]
        ranked, picks = rank_opportunities(fresh, games, now)
        sports["games"] = [{k: v for k, v in game.items() if k not in ("college_markets", "moneyline", "sports_game_id")}
                           for game in sports.get("games", [])]
        coverage = dict(snapshot.get("coverage", {}))
        for key in ("modeled_markets", "priced_sides"):
            coverage[key] = sum(game.get(key, 0) for game in games)
        halftime["picks"] = [pick for pick in halftime["picks"]
                             if -5 <= (now - utc(pick["quote_utc"])).total_seconds() <= BOOK_MAX_AGE]
        if wcbb_settlement_error:
            wcbb["warnings"] = [*wcbb["warnings"], wcbb_settlement_error]
        return {**snapshot, "catalog": catalog, "sports": sports, "stale": not observations,
                "updated_utc": max(observations).isoformat() if observations else snapshot.get("updated_utc"),
                "coverage": coverage, "games": games, "opportunities": ranked, "top_picks": picks,
                "board": board, "halftime_paper": halftime, "pro_halftime": pro_snapshot_for_display(pro_halftime, now),
                "live_pregame": live_pregame,
                "wcbb_anytime": wcbb, "cs2": cs2_live_ev.read_for_display(cs2, now),
                "warnings": sorted({warning for source in sources for warning in source.get("warnings", [])}),
                "venue": "Polymarket CLOB (international)", "supported_markets": sorted(SCORING_MARKETS)}

    def league_live_loop(self, league, scanner, *args):
        while not self.stop.is_set():
            started = time.monotonic()
            with self.lock:
                fixtures = self.sports
            try:
                snapshot = scanner(fixtures, *args)
            except Exception as exc:
                snapshot = {"updated_utc": None, "games": [], "opportunities": [],
                            "warnings": [f"{league.upper()} live scan unavailable: {type(exc).__name__}"]}
            self.record_live_check("CBB" if league == "mbb" else league.upper(), snapshot)
            with self.lock:
                self.live_sports[league] = snapshot
            self.stop.wait(max(4, 15 - (time.monotonic() - started)))

    def college_loop(self):
        while not self.stop.is_set():
            started = time.monotonic()
            with self.lock:
                fixtures = self.sports
            try:
                snapshot = scan_college(fixtures)
            except Exception as exc:
                snapshot = {"updated_utc": None, "games": [], "opportunities": [],
                            "warnings": [f"Pregame scan unavailable: {type(exc).__name__}"]}
            adaptive_lab.record_snapshot(snapshot)
            with self.lock:
                self.college = snapshot
            self.stop.wait(max(4, 20 - (time.monotonic() - started)))


scanner = ScanState()


@router.get("/inplay", include_in_schema=False)
def scanner_page(request: Request):
    if not request.query_params.get("phase") and not request.query_params.get("legacy"):
        return FileResponse(ROOT / "static" / "reader.html", headers={"Cache-Control": "no-store"})
    return FileResponse(PAGE, headers={"Cache-Control": "no-store"})


@router.get("/api/adaptive/reader/activity", dependencies=[Depends(private)])
def reader_activity():
    data = scanner.live_activity()
    data["execution"] = "No active Adaptive executor detected"
    # Local executor owns this ledger. The web application can only read status.
    path = adaptive_lab.database_path().with_name("adaptive_us_orders.sqlite3")
    if path.is_file():
        from contextlib import closing
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
                session = db.execute("SELECT version,beat FROM live_session WHERE id=1").fetchone()
                unresolved = db.execute("SELECT 1 FROM attempts WHERE state IN ('pending','submitted') LIMIT 1").fetchone()
                attempts, filled = db.execute(
                    "SELECT COUNT(*), COUNT(CASE WHEN state='ORDER_STATE_FILLED' THEN 1 END) "
                    "FROM attempts WHERE version=2"
                ).fetchone()
                data["v2_orders"] = {"attempts": attempts, "filled": filled}
                if session:
                    age = time.time() - session[1]
                    data["executor"] = {"version": session[0], "age": int(age) if age >= 0 else None,
                                        "unconfirmed": bool(unresolved)}
                    data["execution"] = ("Live automation active" if 0 <= age < 30
                                         else "Live status unknown") + f" · v{session[0]}"
                if unresolved:
                    data["execution"] += " · Real order unconfirmed · check Polymarket US"
        except sqlite3.Error:
            data["execution"] = "Live status unavailable"
    return JSONResponse(data, headers={"Cache-Control": "private, no-store"})


@router.get("/api/inplay/opportunities")
def scanner_data():
    return JSONResponse(scanner.read(), headers={"Cache-Control": "no-store"})


@router.get("/paper-ev", include_in_schema=False)
def paper_ev_page():
    return FileResponse(ROOT / "static" / "paper_ev.html",
                        headers={"Cache-Control": "no-store"})


def authorize_private_paper(request: Request):
    paper_ev.require_access(
        request.client.host if request.client else "",
        request.headers.get("x-paper-key", ""),
        host=request.headers.get("host", ""),
        origin=request.headers.get("origin", ""),
        fetch_site=request.headers.get("sec-fetch-site", ""),
    )


@router.get("/api/paper-ev")
def paper_ev_dashboard(request: Request):
    view = paper_ev.dashboard(scanner.read())
    try:
        authorize_private_paper(request)
    except paper_ev.PaperError:
        # Public EV quotes are safe to browse, but paper bankroll/history is private.
        view["history"] = []
        view["stats"] = None
        view["history_locked"] = True
    return JSONResponse(view, headers={"Cache-Control": "no-store"})


@router.get("/api/paper-ev/history.csv")
def paper_ev_history_csv(request: Request):
    try:
        authorize_private_paper(request)
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    return Response(
        paper_ev.history_csv(), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="parlay_guard_paper_ev_history.csv"',
                 "Cache-Control": "no-store"},
    )


@router.post("/api/paper-ev/trades")
async def paper_ev_record(request: Request):
    try:
        authorize_private_paper(request)
        if int(request.headers.get("content-length", "0")) > 4096:
            raise paper_ev.PaperError("Request too large.")
        payload = await request.json()
        if not isinstance(payload, dict):
            raise paper_ev.PaperError("Invalid paper order.")
        result = paper_ev.record(scanner.read(), str(payload.get("key", "")),
                                 str(payload.get("cap", "2")), payload.get("min_ev", 0))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid paper order.") from None


@router.post("/api/paper-ev/trades/{trade_id}/settle")
async def paper_ev_settle(trade_id: int, request: Request):
    try:
        authorize_private_paper(request)
        if int(request.headers.get("content-length", "0")) > 4096:
            raise paper_ev.PaperError("Request too large.")
        payload = await request.json()
        if not isinstance(payload, dict):
            raise paper_ev.PaperError("Invalid settlement.")
        result = paper_ev.settle(trade_id, payload.get("outcome"))
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid paper settlement.") from None


@router.get("/api/paper-ev/strategies")
def auto_paper_dashboard(request: Request, strategy: str = "all_kelly"):
    try:
        authorize_private_paper(request)
        return JSONResponse(paper_strategies.dashboard(strategy),
                            headers={"Cache-Control": "no-store"})
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None


@router.post("/api/paper-ev/strategies/settings")
async def auto_paper_settings(request: Request):
    try:
        authorize_private_paper(request)
        if int(request.headers.get("content-length", "0")) > 2048:
            raise paper_ev.PaperError("Request too large.")
        payload = await request.json()
        if not isinstance(payload, dict):
            raise paper_ev.PaperError("Invalid paper strategy settings.")
        return paper_strategies.set_enabled(payload.get("enabled"))
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid strategy settings.") from None


@router.post("/api/paper-ev/strategies/{trade_id}/settle")
async def auto_paper_settle(trade_id: int, request: Request):
    try:
        authorize_private_paper(request)
        if int(request.headers.get("content-length", "0")) > 2048:
            raise paper_ev.PaperError("Request too large.")
        payload = await request.json()
        if not isinstance(payload, dict):
            raise paper_ev.PaperError("Invalid simulated settlement.")
        return paper_strategies.settle(trade_id, payload.get("outcome"))
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    except (ValueError, TypeError):
        raise HTTPException(status_code=400, detail="Invalid simulated settlement.") from None


@router.get("/api/paper-ev/strategies/export.csv")
def auto_paper_export(request: Request):
    try:
        authorize_private_paper(request)
    except paper_ev.PaperError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from None
    return Response(paper_strategies.csv_export(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="parlay_guard_strategy_paper_history.csv"',
                             "Cache-Control": "no-store"})


@router.get("/api/adaptive/reader/timing", dependencies=[Depends(private)])
def reader_timing(version: int, source: str = "real"):
    from .reader_timing import report
    if source not in ("real", "paper"):
        raise HTTPException(400, "Choose real or paper results")
    try:
        return JSONResponse(report(version, source), headers={"Cache-Control": "private, no-store"})
    except sqlite3.Error:
        raise HTTPException(503, "Timing records unavailable") from None
