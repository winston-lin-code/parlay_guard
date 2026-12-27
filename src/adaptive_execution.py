"""Local-only Polymarket US execution session. No web controls or scanner startup."""

import argparse
from contextlib import closing, contextmanager
from secrets import token_hex
from datetime import datetime, timezone
from decimal import ROUND_FLOOR
import json
from pathlib import Path
import sqlite3
import sys
import time

from . import adaptive_lab as lab, halftime_paper as feed, reader, us_wager as us
from .inplay_scan import utc
from .paper_strategies import OPEN_LIMIT
from .run_research import live_client
from .us_wager import decimal as D


LIVE_VERSION = 2


class Skip(Exception):
    """A single observation is ineligible."""


class Halt(Exception):
    """Stop the entire session until reviewed locally."""


def require(condition, reason):
    if not condition:
        raise Skip(reason)


def now():
    return datetime.now(timezone.utc)


def fresh(stamp):
    t = utc(stamp)
    require(
        t and 0 <= (now() - t).total_seconds() <= us.BOOK_MAX_AGE,
        "Expired signal or quote",
    )


def settings(db):
    version, cfg = lab.settings(db)
    lab.config(cfg)
    if cfg["paused"] or not cfg["prevent_conflicts"] or cfg["game_cap"] is None:
        raise Halt(
            "Resume the paper account and enable conflict protection and a game cap first."
        )
    if cfg["stake"] > 0.05 or cfg["game_cap"] > 0.1:
        raise Halt("Session safety ceilings are 5% per wager and 10% per game.")
    return version, cfg


def wallet(exchange, event=None, *, store=None):
    try:
        balances = exchange.account.balances()["balances"]
        rows = [b for b in balances if b["currency"] == "USD"]
    except (ValueError, TypeError, KeyError):
        raise Halt("Could not read the exchange balance response. Check account status.") from None
    if len(rows) != 1:
        raise Halt(f"Expected one USD balance, received {len(rows)}. Check account status.")
    usd = rows[0]
    cash = D(usd["buyingPower"])
    require(
        cash > 0 and D(usd["openOrders"]) == 0, "No cash or outstanding exchange orders"
    )
    exposure = D(0)
    if event or store is not None:
        require(exchange.orders.list()["orders"] == [], "Open exchange orders")
        page = exchange.portfolio.positions({"limit": 100})
        require(
            not page.get("nextCursor") and page.get("eof") is True,
            "Incomplete portfolio",
        )
        tracked = {}
        if store is not None:
            tracked = {
                json.loads(raw)["marketSlug"]: (slug, D(max_cost))
                for raw, slug, max_cost in store.execute(
                    "SELECT payload,event,budget FROM attempts WHERE state='ORDER_STATE_FILLED'"
                )
            }
        for market, pos in page["positions"].items():
            if D(pos.get("netPositionDecimal") or pos["netPosition"]):
                slug = (pos.get("marketMetadata") or {}).get("eventSlug")
                require(
                    slug and slug != event,
                    "Existing game exposure or unidentified position",
                )
                if store is not None:
                    key = pos["marketMetadata"].get("slug") or market
                    if key in tracked:
                        source, maximum = tracked[key]
                        cost = pos["cost"]
                        require(
                            source == slug and cost["currency"] == "USD",
                            "Unverified position cost",
                        )
                        amount = abs(D(cost["value"]))
                        require(
                            0 < amount <= maximum,
                            "Position cost exceeds confirmed order budget",
                        )
                        exposure += amount
                    else:
                        require(
                            not any(source == slug for source, _ in tracked.values()),
                            "Unverified game position",
                        )
    return cash, exposure


def verify_score(r, tip):
    league = r["league"]
    events = feed.scores(league, tip.astimezone(feed.ET).date())
    (game,) = (g for g in events if f"{league}:{g['id']}" == r["game_id"])
    require(utc(game["date"]) == tip, "Start time changed")
    (competition,) = game["competitions"]
    teams = {s["homeAway"]: s for s in competition["competitors"]}
    fixture = dict(
        league=league, tip=tip, teams={k: v["team"] for k, v in teams.items()}
    )
    require(
        r["event"] in set(feed.event_slugs(fixture)), "US fixture identity unverified"
    )
    status = competition.get("status") or game["status"]
    if r["phase"] == "pregame":
        require(
            status["type"]["state"] == "pre" and (tip - now()).total_seconds() > 60,
            "Game about to start",
        )
    else:
        require(
            status["type"].get("name") == "STATUS_IN_PROGRESS"
            and status["type"]["state"] == "in"
            and not status["type"].get("completed")
            and reader.period(league, status["period"]) == r["period"],
            "Period changed",
        )
        minutes, seconds = r["clock"].split(":")
        previous = int(minutes) * 60 + float(seconds)
        require(
            float(status["clock"]) > 0 and 0 <= previous - float(status["clock"]) <= 15,
            "Clock moved",
        )
        expected = r["score"]
        if isinstance(expected, str):
            away, home = expected.replace("–", "-").split("-")
            expected = {"away": int(away), "home": int(home)}
        require(
            {k: int(s["score"]) for k, s in teams.items()} == expected, "Score changed"
        )
    return fixture


def order_for(r, d, cfg, cap):
    tip = utc(r["start_utc"])
    require(
        tip and us.SLUG.fullmatch(r["event"]), "Missing start time or invalid event"
    )
    selected = r["opposite"] if d["action"] == "reverse" else r
    require(
        selected["side"] == d["side"] and selected["probability"] == d["probability"],
        "Inconsistent decision",
    )
    pick = dict(r, side=d["side"], probability=d["probability"])
    event = us.public("/v1/events/slug/" + r["event"])["event"]
    contract, long = us.match_contract(pick, event, tip)
    require(type(long) is bool, "Unknown order direction")
    book = us.public("/v1/markets/" + contract["slug"] + "/book", fresh_book=True)[
        "marketData"
    ]
    # Do not pay above the selected side's original ask even when the paper
    # quote came from the international venue. Use actual executable US depth.
    limit = D(selected["quote"]["ask"])
    require(0 < limit < 1 and cap > 0, "Invalid price or available budget")
    levels = []
    for level in book["offers" if long else "bids"]:
        if level["px"]["currency"] != "USD":
            continue
        raw = D(level["px"]["value"])
        price = raw if long else 1 - raw
        if us.CENT <= price <= limit and D(level["qty"]) > 0:
            levels.append((price, D(level["qty"])))
    require(levels, "No executable US quote within limit")
    best = min(p for p, _ in levels)
    depth = sum(n for p, n in levels if p == best)
    rate = max(us.STANDARD_FEE, D(contract.get("feeCoefficient") or us.STANDARD_FEE))
    peak = min(best, D(".5"))
    qty = int(
        min(depth, cap / (best + rate * peak * (1 - peak)), 10000).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    while qty >= 1:
        body, quote = us.quote_order(pick, contract, long, qty, book, now())
        cost = D(quote["total_estimate"])
        if cost <= cap:
            break
        qty -= 1
    else:
        raise Skip("Below minimum whole-contract cost")
    require(cost > 0 and D(quote["limit"]) <= limit, "Price exceeds signal")
    if d["action"] != "reverse":
        require(quote["screened_ev"] > cfg["min_ev"], "US price fails EV filter")
    body["manualOrderIndicator"] = "MANUAL_ORDER_INDICATOR_AUTOMATIC"
    return body, quote, contract, long


def check_preview(exchange, body):
    order = exchange.orders.preview({"request": dict(body)})["order"]
    require(
        all(
            order.get(k) == body[k]
            for k in ("marketSlug", "quantity", "tif", "intent", "type")
        )
        and order["price"]["currency"] == "USD"
        and D(order["price"]["value"]) == D(body["price"]["value"])
        and order.get("state")
        not in ("ORDER_STATE_REJECTED", "ORDER_STATE_CANCELED", "ORDER_STATE_EXPIRED"),
        "Exchange preview mismatch",
    )


def ledger(path):
    store = sqlite3.connect(path, timeout=3)
    store.execute("""CREATE TABLE IF NOT EXISTS attempts(
        game TEXT PRIMARY KEY, event TEXT UNIQUE, signal INTEGER, version INTEGER,
        day TEXT, budget TEXT, payload TEXT, state TEXT, order_id TEXT)""")
    store.execute(
        "CREATE TABLE IF NOT EXISTS live_session(id INTEGER PRIMARY KEY,owner TEXT,version INTEGER,beat REAL)"
    )
    return store


@contextmanager
def ownership(store, version, live):
    if not live:
        yield lambda: None
        return
    owner = token_hex(16)
    with store:
        store.execute("BEGIN IMMEDIATE")
        if store.execute(
            "SELECT 1 FROM live_session WHERE beat>?", (time.time() - 60,)
        ).fetchone():
            raise Halt("Another live session is active")
        store.execute(
            "INSERT OR REPLACE INTO live_session VALUES(1,?,?,?)",
            (owner, version, time.time()),
        )

    def beat():
        with store:
            if not store.execute(
                "UPDATE live_session SET beat=? WHERE owner=? AND beat>?",
                (time.time(), owner, time.time() - 60),
            ).rowcount:
                raise Halt("Live session expired")

    try:
        yield beat
    finally:
        with store:
            store.execute("DELETE FROM live_session WHERE owner=?", (owner,))


def reconcile(store, exchange):
    for game, oid, raw in store.execute(
        "SELECT game,order_id,payload FROM attempts WHERE state IN ('pending','submitted')"
    ).fetchall():
        if not oid:
            raise Halt(
                "Unconfirmed order attempt. Check the exchange before any further trading."
            )
        body = json.loads(raw)
        order = exchange.orders.retrieve(oid)["order"]
        if (
            order["id"] != oid
            or order["marketSlug"] != body["marketSlug"]
            or order["intent"] != body["intent"]
        ):
            raise Halt("Unexpected exchange order identity")
        state = order["state"]
        filled = D(order["cumQuantity"])
        if not (
            (state == "ORDER_STATE_FILLED" and filled == D(body["quantity"]))
            or (
                state
                in (
                    "ORDER_STATE_EXPIRED",
                    "ORDER_STATE_CANCELED",
                    "ORDER_STATE_REJECTED",
                )
                and filled == 0
            )
        ):
            raise Halt("Unresolved order. Verify exchange activity.")
        with store:
            store.execute("UPDATE attempts SET state=? WHERE game=?", (state, game))
        print(game, state, flush=True)


def budget(store, cfg, funds):
    cash, exposure = funds
    equity = cash + exposure
    cap = min(equity * D(cfg["stake"]), equity * D(cfg["game_cap"]), cash)
    if cfg.get("profile") == "all_percent_5":
        cap = min(cap, max(D(0), equity * D(OPEN_LIMIT) - exposure))
    cap = cap.quantize(us.CENT, rounding=ROUND_FLOOR)
    if cfg["daily_cap"] is not None:
        used = sum(
            D(a)
            for a, in store.execute(
                "SELECT budget FROM attempts WHERE day=?", (now().date().isoformat(),)
            )
        )
        cap = min(cap, cash * D(cfg["daily_cap"]) - used)
    return cap


def check_live_version(approved, live):
    if live and approved[0] != LIVE_VERSION:
        raise Halt(
            f"Real orders require active strategy v{LIVE_VERSION}. "
            f"Reader is on v{approved[0]}. Execution stopped."
        )


def execute(store, exchange, signal, approved, live, check):
    """The caller owns the local session. A durable reservation precedes any submit."""
    check_live_version(approved, live)
    version, cfg = approved
    oid, r, d = signal
    require(
        r.get("clean_pass") is True
        and r.get("reader")
        and not d["reason"]
        and d["stake"] > 0,
        "Unverified paper signal",
    )
    action, reason = reader.policy(cfg, r, lab.action(cfg, r))
    require(
        not reason and action == d["action"] and r["ev"] > cfg["min_ev"],
        "Strategy mismatch",
    )
    fresh(r["detected"])
    fresh(r["quote"]["quote_utc"])
    if action == "reverse":
        fresh(r["opposite"]["quote"]["quote_utc"])
    if store.execute(
        "SELECT 1 FROM attempts WHERE game=? OR event=?", (r["game_id"], r["event"])
    ).fetchone():
        raise Skip("Game already attempted")
    ledger_view = store if cfg.get("profile") == "all_percent_5" else None
    funds = wallet(exchange, r["event"], store=ledger_view)
    body, quote, contract, long = order_for(r, d, cfg, budget(store, cfg, funds))
    check_preview(exchange, body)
    fixture = verify_score(r, utc(r["start_utc"]))
    if r["market_type"] in ("moneyline", "spreads"):
        mapping = feed.side_assignments(fixture, contract["marketSides"])
        require(
            mapping and mapping.get(d["bound"][1]) is long, "Team orientation mismatch"
        )
    cost = D(quote["total_estimate"])
    latest = wallet(exchange, r["event"], store=ledger_view)
    with store:
        store.execute("BEGIN IMMEDIATE")
        if store.execute(
            "SELECT 1 FROM attempts WHERE state IN ('pending','submitted')"
        ).fetchone():
            raise Halt("Unresolved order in live ledger")
        require(cost <= budget(store, cfg, latest), "Available balance changed")
        check(oid, approved)
        fresh(r["detected"])
        fresh(quote["quote_utc"])
        fresh(r["quote"]["quote_utc"])
        if action == "reverse":
            fresh(r["opposite"]["quote"]["quote_utc"])
        if not live:
            return "Preview only", quote
        store.execute(
            "INSERT INTO attempts VALUES(?,?,?,?,?,?,?,'pending',NULL)",
            (
                r["game_id"],
                r["event"],
                oid,
                version,
                now().date().isoformat(),
                str(cost),
                json.dumps(body),
            ),
        )
    try:
        check(oid, approved)
        fresh(r["detected"])
        fresh(quote["quote_utc"])
        result = exchange.orders.create(body)
        order_id = result["id"]
        if not isinstance(order_id, str) or not order_id:
            raise ValueError()
        with store:
            store.execute(
                "UPDATE attempts SET state='submitted',order_id=? WHERE game=?",
                (order_id, r["game_id"]),
            )
    except Exception:
        raise Halt(
            "Unconfirmed order attempt. Check the exchange. No automatic retry."
        ) from None
    return "Submitted, awaiting verification", quote


def read_lab():
    path = lab.database_path()
    if not path.is_file():
        raise Halt("Start the updated paper reader first.")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    db.row_factory = sqlite3.Row
    db.execute("BEGIN")
    return db


def current(oid, approved):
    with closing(read_lab()) as db:
        if settings(db) != approved:
            raise Halt("Strategy changed. Review settings locally before restarting.")
        require(
            db.execute(
                """SELECT 1 FROM positions p JOIN observations o USING(id)
                   JOIN reader_events e USING(id)
                   WHERE p.id=? AND p.grade IS NULL AND e.accepted=1
                   AND o.version=e.version AND e.version=?""",
                (oid, approved[0]),
            ).fetchone(),
            "No longer pending",
        )


def new_signals(after, approved):
    with closing(read_lab()) as db:
        if settings(db) != approved:
            raise Halt("Strategy changed. Restart after reviewing the new version.")
        return [
            (row[0], json.loads(row[1]), json.loads(row[2]))
            for row in db.execute(
                """
          SELECT e.id,o.data,o.decision FROM reader_events e
          JOIN observations o USING(id) JOIN positions p USING(id)
          WHERE e.version=? AND o.version=e.version AND e.accepted=1 AND e.id>? AND p.grade IS NULL
          ORDER BY e.id LIMIT 50""",
                (approved[0], after),
            )
        ]


def run(client, live, required_profile=None):
    with closing(read_lab()) as db:
        approved = settings(db)
    check_live_version(approved, live)
    if required_profile and approved[1]["profile"] != required_profile:
        raise Halt("Wrong strategy. Save the requested profile in Live Reader first.")
    print("Adaptive version", approved[0], json.dumps(approved[1], indent=2))
    path = lab.database_path().with_name("adaptive_us_orders.sqlite3")
    with closing(ledger(path)) as store, client() as exchange:
        if live:
            reconcile(store, exchange)
        funds = wallet(
            exchange,
            store=store if approved[1].get("profile") == "all_percent_5" else None,
        )
        print(
            "Available USD",
            funds[0],
            "· sizing equity",
            sum(funds),
            "· first order budget up to",
            budget(store, approved[1], funds),
        )
        if live:
            print(
                "REAL MONEY. Automatic orders. All available buying power can be lost. One attempt per game. Ctrl+C stops future orders."
            )
            if approved[1]["profile"] == "all_percent_5":
                print(
                    "Legacy All +EV · 5% equity · 20% open cap · NO DAILY LIMIT · original selections only"
                )
            else:
                print("Enabled experimental reversals may have negative selected EV.")
            phrase = f"LIVE USD V{approved[0]}"
            if (
                not sys.stdin.isatty()
                or input(f"Type {phrase} to start this session: ") != phrase
            ):
                raise Halt("Session not authorized")
        else:
            print("PREVIEW ONLY. No orders will be submitted.")
        with closing(read_lab()) as db:
            if settings(db) != approved:
                raise Halt("Strategy changed during startup. Session stopped.")
            cursor = db.execute(
                "SELECT COALESCE(MAX(id),0) FROM observations"
            ).fetchone()[0]
        armed_at = now()
        print("Watching new reader acceptances only. Ctrl+C to stop.", flush=True)
        with ownership(store, approved[0], live) as beat:
            watch(store, exchange, approved, cursor, armed_at, live, beat)


def watch(store, exchange, approved, cursor, armed_at, live, beat):
    next_report = time.monotonic()
    checks = reviewed = 0
    while True:
        beat()
        signals = new_signals(cursor, approved)
        checks += 1
        for signal in signals:
            cursor, r, d = signal
            if utc(r["detected"]) < armed_at:
                continue
            beat()
            reviewed += 1
            try:
                status, q = execute(store, exchange, signal, approved, live, current)
                print(
                    cursor,
                    status,
                    d["side"],
                    "limit",
                    q["limit"],
                    q["quantity"],
                    "max estimated USD",
                    q["total_estimate"],
                    flush=True,
                )
                if live:
                    reconcile(store, exchange)
            except Skip as exc:
                print(cursor, "Skipped", str(exc), flush=True)
            except us.WagerError as exc:
                print(cursor, "US quote skipped", str(exc), flush=True)
        if live and time.monotonic() >= next_report:
            print(
                f"{now():%H:%M:%S %Z} · REAL MONEY v{approved[0]} · Watching for new reader acceptances "
                f"· {checks} checks · {reviewed} signals reviewed this session",
                flush=True,
            )
            next_report = time.monotonic() + 30
        time.sleep(1)


def credential_factory(path):
    # Never print the exception from file parsing or the SDK.
    try:
        if not path.is_file():
            raise Halt("Credential file not found. Check --env-file and the .env extension.")
        return live_client(path)
    except (OSError, UnicodeError):
        raise Halt("Cannot read credential file. Check permissions and UTF-8 encoding.") from None
    except ValueError as exc:
        if str(exc) == "Invalid Polymarket US secret key format.":
            raise Halt("Invalid POLYMARKET_US_SECRET_KEY format. Check the Base64 value locally.") from None
        raise Halt(
            "Invalid credential file. Provide POLYMARKET_US_KEY_ID and POLYMARKET_US_SECRET_KEY "
            "once each with nonempty values and matching quotes."
        ) from None
    except ImportError:
        raise Halt("Cannot import polymarket_us in this Python environment.") from None


def open_exchange(path):
    factory = credential_factory(path)
    try:
        return factory()
    except ValueError:
        raise Halt("Exchange client initialization failed. Check the SDK and credential format.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file",
        type=Path,
        required=True,
        help="Dedicated private Polymarket US credentials file outside the repository",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Require active strategy v2 and local confirmation for real orders",
    )
    parser.add_argument(
        "--require-profile",
        choices=("adaptive", "all_percent_5"),
        help="Refuse to start if the saved reader profile differs",
    )
    parser.add_argument(
        "--check-config", action="store_true",
        help="Check local credential file format only, without opening an exchange session",
    )
    args = parser.parse_args()
    if args.check_config and args.live:
        parser.error("--check-config cannot be combined with --live")
    if args.env_file.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Store credentials outside this project")
    try:
        if args.check_config:
            credential_factory(args.env_file)
            print("Local credential format OK. Exchange authentication was not tested.")
            return
        run(lambda: open_exchange(args.env_file), args.live, args.require_profile)
    except KeyboardInterrupt:
        print("Stopped. Check any submitted or unresolved orders at the exchange.")
    except (Halt, Skip) as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(
            f"Execution stopped ({type(exc).__name__}). Verify account and order state before restart."
        ) from None


if __name__ == "__main__":
    main()
