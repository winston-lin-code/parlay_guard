"""Observe Polymarket US live sports win prices without submitting orders."""

import argparse
from contextlib import asynccontextmanager, closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic, sleep

from fastapi import FastAPI
from fastapi.responses import FileResponse
import requests

from .us_feed_limit import GATEWAY, USRateLimited, paced


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (80, 90, 95)
SCORE_MAX_AGE = 30
BOOK_MAX_AGE = 15
POLL_SECONDS = 15
BOOK_BUDGET = 6
REQUEST_GAP = 1.1
SLUG = re.compile(r"[a-z0-9-]+")


def now():
    return datetime.now(timezone.utc)


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else None
    except (AttributeError, ValueError):
        return None


def fresh(value, reference, seconds):
    stamp = timestamp(value)
    return stamp is not None and 0 <= (reference - stamp).total_seconds() <= seconds


def public(session, path, params=None):
    response = paced(lambda: session.get(GATEWAY + path, params=params, timeout=(3, 5),
                                          allow_redirects=False, headers={"Cache-Control": "no-cache"}))
    if response.status_code != 200:
        raise requests.HTTPError(f"HTTP {response.status_code}", response=response)
    return response.json()


def rate_limit_delay(error):
    retry = error.response.headers.get("Retry-After", "") if error.response is not None else ""
    return max(45, int(retry) if retry.isdecimal() else 0)


def participants(event):
    return {str(team["id"]): team["name"] for team in event.get("teams") or []
            if team.get("id") is not None and team.get("name")}


def outcome_markets(event):
    """Map full-event contracts to competitor IDs, including an explicit draw when offered."""
    slug = event["slug"]
    teams = participants(event)
    if len(teams) != 2:
        return []
    active = [market for market in event.get("markets") or []
              if market.get("active") is True and market.get("closed") is False]
    paired = [market for market in active if market.get("slug") == f"aec-{slug}"
              and market.get("marketType") == "moneyline"]
    if len(paired) == 1:
        sides = paired[0].get("marketSides") or []
        ids = [str((side.get("team") or {}).get("id")) for side in sides]
        if (len(sides) != 2 or set(ids) != set(teams)
                or {side.get("long") for side in sides} != {True, False}
                or any(type(side.get("long")) is not bool or side.get("tradable") is not True for side in sides)):
            return []
        return [dict(id=team, name=teams[team], market=paired[0]["slug"], long=side["long"])
                for team, side in zip(ids, sides)]

    draw_markets = {}
    for market in active:
        name = market.get("slug") or ""
        if (market.get("marketType") != "drawable_outcome" or not name.startswith(f"atc-{slug}-")
                or not SLUG.fullmatch(name)
                or not (market.get("sportsMarketType") or "").endswith("_full_time_winner")):
            continue
        sides = market.get("marketSides") or []
        if (len(sides) != 2 or {side.get("long") for side in sides} != {True, False}
                or any(type(side.get("long")) is not bool or side.get("tradable") is not True for side in sides)):
            continue
        ids = {str((side.get("team") or {}).get("id")) for side in sides}
        team = next(iter(ids)) if len(ids) == 1 else None
        if team == "None" and name == f"atc-{slug}-draw":
            team = "draw"
        if team not in {*teams, "draw"}:
            continue
        if team in draw_markets:
            return []
        draw_markets[team] = dict(id=team, name=teams.get(team, "Draw"), market=name, long=True)
    return list(draw_markets.values()) if set(draw_markets) == {*teams, "draw"} else []


def observed_game(event, received_at):
    slug = event.get("slug") or ""
    state = event.get("eventState") or {}
    if (not SLUG.fullmatch(slug) or event.get("live") is not True or not state.get("type")
            or event.get("ended") is True or state.get("live") is not True or state.get("ended") is True):
        return None
    label = (event.get("primaryTag") or {}).get("league") or {}
    return dict(slug=slug, title=event.get("title") or slug, sport=state["type"],
                league=label.get("name") or slug.split("-", 1)[0].upper(),
                score=state.get("score"), period=state.get("period"), clock=state.get("elapsed"),
                score_at=state.get("updatedAt"), score_received_at=received_at,
                sides=outcome_markets(event))


def catalog(read):
    matches = {}
    for offset in range(0, 2000, 100):
        events = read("/v1/events", dict(active="true", closed="false", live="true", limit=100, offset=offset))["events"]
        received_at = now().isoformat()
        for event in events:
            if game := observed_game(event, received_at):
                matches[game["slug"]] = game
        if len(events) < 100:
            return matches
    raise ValueError("Live event catalog exceeded the page limit")


def book_prices(book, slug, reference):
    if (book.get("marketSlug") != slug or book.get("state") != "MARKET_STATE_OPEN"
            or not fresh(book.get("transactTime"), reference, BOOK_MAX_AGE)):
        return None

    def prices(side):
        for row in book.get(side) or []:
            try:
                px = row["px"]
                value, quantity = Decimal(px["value"]), Decimal(row["qty"])
                if px["currency"] == "USD" and value.is_finite() and quantity.is_finite() and 0 < value < 1 and quantity > 0:
                    yield value
            except (InvalidOperation, KeyError, TypeError):
                continue

    bid, ask = max(prices("bids"), default=None), min(prices("offers"), default=None)
    if bid is None or ask is None or not 0 <= ask - bid <= Decimal("0.10"):
        return None
    return bid, ask


def checkpoint(match, books, reference):
    if not match["score"] or not match["period"] or not fresh(match["score_at"], reference, SCORE_MAX_AGE):
        return "missing_or_stale_score", []
    score_at = timestamp(match["score_at"])
    quotes = []
    for side in match["sides"]:
        book = books[side["market"]]
        prices = book_prices(book, side["market"], reference)
        if prices is None:
            return "missing_stale_or_wide_book", []
        at = timestamp(book["transactTime"])
        if at < score_at:
            return "book_precedes_score", []
        bid, ask = prices if side["long"] else (1 - prices[1], 1 - prices[0])
        quotes.append({**side, "bid": float(bid), "ask": float(ask), "book_at": at.isoformat(),
                       "mid": (bid + ask) / 2})
    total = sum(quote["mid"] for quote in quotes)
    if not Decimal("0.90") <= total <= Decimal("1.10"):
        return "inconsistent_market_prices", []
    for quote in quotes:
        quote["probability"] = float(quote.pop("mid") / total)
    return "observed", quotes


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS crossings (
                    event TEXT, side TEXT, threshold INTEGER, market TEXT, long INTEGER,
                    observed_at TEXT, payload TEXT, result TEXT,
                    PRIMARY KEY(event, side, threshold));
                CREATE INDEX IF NOT EXISTS crossing_market ON crossings(market, result);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def capture(self, match, quotes, observed_at):
        score = {key: match[key] for key in ("slug", "title", "sport", "league", "score", "period", "clock", "score_at")}
        with closing(self.connect()) as db, db:
            db.executemany("INSERT OR IGNORE INTO crossings VALUES (?,?,?,?,?,?,?,NULL)", [
                (match["slug"], quote["id"], level, quote["market"], quote["long"], observed_at,
                 json.dumps({**score, **quote, "threshold": level, "observed_at": observed_at}))
                for quote in quotes for level in THRESHOLDS if quote["probability"] >= level / 100
            ])

    def unresolved(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT market, event FROM crossings WHERE result IS NULL GROUP BY market, event").fetchall()

    def settle(self, market, payout):
        with closing(self.connect()) as db, db:
            db.execute("""UPDATE crossings SET result = CASE WHEN ? THEN 'void or partial'
                          WHEN long=? THEN 'won' ELSE 'lost' END WHERE market=? AND result IS NULL""",
                       (payout not in (0, 1), payout == 1, market))

    def report(self):
        with closing(self.connect()) as db:
            rows = db.execute("SELECT payload, result FROM crossings ORDER BY observed_at DESC LIMIT 250").fetchall()
            stats = db.execute("""SELECT json_extract(payload, '$.sport'), threshold,
                SUM(result='won'), SUM(result='lost') FROM crossings WHERE result IN ('won', 'lost')
                GROUP BY 1, 2 ORDER BY 1, 2""").fetchall()
        return ([dict(json.loads(payload), result=result) for payload, result in rows],
                [dict(sport=sport, threshold=level, wins=wins, losses=losses) for sport, level, wins, losses in stats])


def poll(read, store, attempted, settlement_checked):
    matches = catalog(read)
    attempted = {slug: at for slug, at in attempted.items() if slug in matches}
    reference = now()
    for match in matches.values():
        match.update(quotes=[], status="waiting_for_book" if match["sides"] else "unsupported_moneyline")
        if not match["score"] or not match["period"] or not fresh(match["score_at"], reference, SCORE_MAX_AGE):
            match["status"] = "missing_or_stale_score"

    budget = BOOK_BUDGET
    for slug in sorted(matches, key=lambda key: (matches[key]["status"] != "waiting_for_book",
                                                attempted.get(key, ""))):
        match = matches[slug]
        if not match["sides"] or budget < 1:
            continue
        try:
            if match["status"] == "missing_or_stale_score":
                # The catalog can lag behind the single-event score endpoint.
                if budget < 2 or not fresh(match["score_at"], reference, 180):
                    continue
                budget -= 1
                attempted[slug] = now().isoformat()
                event = read(f"/v1/events/slug/{slug}")["event"]
                detail = observed_game(event, now().isoformat())
                if detail is None or detail["slug"] != slug or detail["sport"] != match["sport"]:
                    continue
                match.update(detail)
                if not match["score"] or not match["period"] or not fresh(match["score_at"], now(), SCORE_MAX_AGE):
                    continue
                match["status"] = "waiting_for_book" if match["sides"] else "unsupported_moneyline"
                if not match["sides"]:
                    continue
            markets = dict.fromkeys(side["market"] for side in match["sides"])
            if len(markets) > budget:
                continue
            budget -= len(markets)
            attempted[slug] = now().isoformat()
            books = {market: read(f"/v1/markets/{market}/book")["marketData"] for market in markets}
            checked = now()
            match["status"], match["quotes"] = checkpoint(match, books, checked)
            if match["quotes"]:
                store.capture(match, match["quotes"], checked.isoformat())
        except USRateLimited as error:
            match["status"] = "rate_limited"
            return list(matches.values()), attempted, settlement_checked, rate_limit_delay(error)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            match["status"] = "book_unavailable"

    pending = dict(store.unresolved())
    settlement_checked = {key: at for key, at in settlement_checked.items() if key in pending}
    for market in sorted(pending, key=lambda key: settlement_checked.get(key, "")):
        if pending[market] in matches or settlement_checked.get(market, "") > (reference - timedelta(minutes=5)).isoformat():
            continue
        settlement_checked[market] = reference.isoformat()
        try:
            contract = read(f"/v1/market/slug/{market}")["market"]
            if contract.get("slug") == market and contract.get("status") == "MARKET_STATUS_RESOLVED":
                result = read(f"/v1/markets/{market}/settlement")
                payout = Decimal(str(result["settlement"]))
                if result.get("slug") == market and payout.is_finite() and 0 <= payout <= 1:
                    store.settle(market, payout)
        except USRateLimited as error:
            return list(matches.values()), attempted, settlement_checked, rate_limit_delay(error)
        except (requests.RequestException, ValueError, KeyError, TypeError, InvalidOperation):
            pass
        break
    return list(matches.values()), attempted, settlement_checked, 0


def make_app(path):
    store = Store(path)
    lock = Lock()
    latest = dict(status="starting", matches=[], checked_at=None)

    def monitor(stop):
        attempted, settlements = {}, {}
        last_request = 0
        with requests.Session() as session:
            def read(path, params=None):
                nonlocal last_request
                remaining = REQUEST_GAP - (monotonic() - last_request)
                if remaining > 0:
                    sleep(remaining)
                last_request = monotonic()
                return public(session, path, params)

            while not stop.is_set():
                delay = POLL_SECONDS
                try:
                    matches, attempted, settlements, retry = poll(read, store, attempted, settlements)
                    delay = max(delay, retry)
                    output = dict(status="rate_limited" if retry else "connected", matches=matches,
                                  checked_at=now().isoformat())
                except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                    limited = isinstance(error, USRateLimited)
                    delay = rate_limit_delay(error) if limited else 30
                    output = dict(status="rate_limited" if limited else "disconnected", matches=[], checked_at=now().isoformat())
                with lock:
                    latest.update(output)
                stop.wait(delay)

    @asynccontextmanager
    async def lifespan(app):
        stop = Event()
        worker = Thread(target=monitor, args=(stop,), daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join(timeout=5)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/win-tracker")
    def dashboard():
        return FileResponse(ROOT / "static" / "sports_win_tracker.html", headers={"Cache-Control": "no-store"})

    @app.get("/win-tracker/api/status")
    def status():
        with lock:
            output = dict(latest)
        reference = now()
        if output["status"] == "connected" and not fresh(output["checked_at"], reference, 90):
            output.update(status="stale", matches=[])
        output["matches"] = [dict(match, quotes=[], status="observation_aged")
                             if match["quotes"] and (not fresh(match["score_at"], reference, SCORE_MAX_AGE)
                             or any(not fresh(quote["book_at"], reference, BOOK_MAX_AGE) for quote in match["quotes"]))
                             else match for match in output["matches"]]
        output["crossings"], output["settled_summary"] = store.report()
        return output

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "sports-win-tracker.sqlite3")
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(make_app(args.db), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
