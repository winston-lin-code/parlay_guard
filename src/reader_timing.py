"""Entry timing reports and optional read-only exchange resolution sync."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import time

from . import adaptive_lab as lab
from .pro_halftime_orders import FILLED, RESOLUTION, exchange_settlement, usd_amount


def read(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    db.row_factory = sqlite3.Row
    return db


def timing(r):
    if r.get("phase") == "pregame":
        try:
            minutes = (datetime.fromisoformat(r["start_utc"]) -
                       datetime.fromisoformat(r["detected"])).total_seconds() / 60
            if minutes >= 0:
                return "Pregame", ("60+ min before" if minutes >= 60 else
                                    "15–60 min before" if minutes >= 15 else "Under 15 min before")
        except (TypeError, ValueError, KeyError):
            pass
        return "Pregame", "Unknown lead"
    period = r.get("period") or "Unknown"
    try:
        m, s = r["clock"].split(":")
        remaining = int(m) * 60 + float(s)
        length = {"NBA": 12, "CBB": 20, "WCBB": 10, "NFL": 15}[r["league"]] * 60
        if (period in {"Q1", "Q2", "Q3", "Q4", "H1", "H2"}
                and 0 <= float(s) < 60 and 0 <= remaining <= length):
            return period, ("Early" if remaining > length * 2/3 else
                            "Middle" if remaining > length/3 else "Late")
    except (TypeError, ValueError, KeyError, AttributeError):
        pass
    return period, "Unsplit"


def fills(path, version):
    ledger = path.with_name("adaptive_us_orders.sqlite3")
    if not ledger.is_file():
        return None
    with closing(read(ledger)) as db:
        return {a["signal"]: dict(a) for a in db.execute(
            "SELECT * FROM attempts WHERE state=? AND version=? AND order_id IS NOT NULL",
            (FILLED, version))}


def entries(path, version, actual=None):
    with closing(read(path)) as db:
        for row in db.execute("""
            SELECT e.id,e.league,e.category,o.data,o.game_id,p.grade,p.stake,p.pnl
            FROM reader_events e JOIN observations o USING(id) JOIN positions p USING(id)
            WHERE e.version=? AND e.accepted=1 AND o.version=e.version
              AND o.game_id=p.game_id ORDER BY e.id DESC""", (version,)):
            if actual is not None and row["id"] not in actual:
                continue
            r = json.loads(row["data"])
            if actual is not None:
                a = actual[row["id"]]
                if a["game"] != row["game_id"] or a["event"] != r.get("event"):
                    continue
            yield row, r


def report(version, source):
    path = lab.database_path()
    real = source == "real"
    actual = fills(path, version) if real else None
    if real and actual is None:
        return dict(groups=[], missing=True)
    results = {}
    synced = None
    cache = path.with_name("adaptive_results.sqlite3")
    if real and cache.is_file():
        with closing(read(cache)) as db:
            results = {a["order_id"]: a for a in db.execute(
                "SELECT * FROM resolutions WHERE version=?", (version,))}
            sync = db.execute("SELECT checked,errors FROM checks WHERE version=?", (version,)).fetchone()
            synced = dict(sync) if sync else None
    groups = {}
    matched = 0
    for row, r in entries(path, version, actual):
        period, window = timing(r)
        key = row["league"], row["category"], period, window
        g = groups.setdefault(key, dict(league=key[0], category=key[1], period=period,
                                        window=window, total=0, settled=0, wins=0,
                                        losses=0, stake=0., profit=0.))
        g["total"] += 1
        matched += 1
        if real:
            result = results.get(actual[row["id"]]["order_id"])
            if result is None:
                continue
        else:
            result = row
        if result["grade"]:
            g["settled"] += 1
            g["wins"] += int(result["grade"] == "win")
            g["losses"] += int(result["grade"] == "loss")
            g["stake"] += float(result["stake"])
            g["profit"] += float(result["pnl"])
    return dict(groups=list(groups.values()), sync=synced,
                unmatched=len(actual)-matched if real else 0)


def resolution(exchange, attempt, r):
    payload = json.loads(attempt["payload"])
    slug = payload["marketSlug"]
    order = exchange.orders.retrieve(attempt["order_id"])["order"]
    intent = payload["intent"]
    sign = {"ORDER_INTENT_BUY_LONG": 1, "ORDER_INTENT_BUY_SHORT": -1}[intent]
    qty = Decimal(str(payload["quantity"]))
    if (order["id"] != attempt["order_id"] or order["marketSlug"] != slug
            or order["intent"] != intent or order["state"] != FILLED
            or qty <= 0 or Decimal(str(order["cumQuantity"])) != qty):
        raise ValueError("Fill mismatch")
    detail = dict(recorded_at=r["detected"], market_slug=slug, filled_position=str(sign * qty))
    page = exchange.portfolio.activities({"marketSlug": slug, "types": [RESOLUTION], "limit": 20})
    matches = []
    for activity in page["activities"]:
        result = exchange_settlement(detail, activity)
        if result:
            cost = abs(usd_amount(activity["positionResolution"]["beforePosition"]["cost"]))
            if not 0 < cost <= Decimal(attempt["budget"]):
                raise ValueError("Unverified position cost")
            matches.append((result["outcome"], str(cost), result["realized_pnl"], result["settled_at"]))
    if len(matches) > 1 or page.get("nextCursor"):
        raise ValueError("Ambiguous settlement")
    return matches[0] if matches else None


def sync(exchange, version=2):
    path = lab.database_path()
    actual = fills(path, version)
    if actual is None:
        print("Waiting for local order ledger.", flush=True)
        return
    with closing(sqlite3.connect(path.with_name("adaptive_results.sqlite3"))) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS resolutions(order_id TEXT PRIMARY KEY,version INTEGER,
                grade TEXT,stake TEXT,pnl TEXT,settled TEXT);
            CREATE TABLE IF NOT EXISTS checks(version INTEGER PRIMARY KEY, checked TEXT, errors INTEGER);
        """)
        errors = added = 0
        # Release the reader snapshot before any exchange requests.
        for row, r in list(entries(path, version, actual)):
            attempt = actual[row["id"]]
            oid = attempt["order_id"]
            if db.execute("SELECT 1 FROM resolutions WHERE order_id=?", (oid,)).fetchone():
                continue
            try:
                result = resolution(exchange, attempt, r)
            except Exception:
                errors += 1
                continue
            if result:
                with db:
                    added += db.execute("INSERT OR IGNORE INTO resolutions VALUES(?,?,?,?,?,?)",
                                        (oid, version, *result)).rowcount
        with db:
            db.execute("INSERT OR REPLACE INTO checks VALUES(?,?,?)",
                       (version, datetime.now(timezone.utc).isoformat(), errors))
        print(f"V{version} · {len(actual)} fills · {added} new resolutions · {errors} check errors", flush=True)


if __name__ == "__main__":
    from .adaptive_execution import open_exchange, Halt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.env_file.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Store credentials outside this project")
    try:
        with open_exchange(args.env_file) as exchange:
            while True:
                sync(exchange)
                if not args.watch:
                    break
                time.sleep(300)
    except KeyboardInterrupt:
        pass
    except Halt as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Result check stopped ({type(exc).__name__})") from None
