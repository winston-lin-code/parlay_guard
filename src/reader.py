"""Live Reader projections in the adaptive transaction. No orders or network I/O."""

from collections import Counter
from datetime import datetime, timezone
import json
import math
from datetime import date
from .paper_ev import EASTERN
import re

LEAGUES = ("NBA", "CBB", "WCBB", "NFL")
KINDS = ("moneyline", "spread", "over", "under")
CATEGORIES = (
    "Moneyline",
    "Spread",
    "Natural Over",
    "Natural Under",
    "Reversed Under to Over",
    "Reversed Over to Under",
    "Reversed spread",
    "Reversed moneyline",
)
DEFAULTS = {
    league: dict(
        enabled=True,
        first_half=True,
        pregame=False,
        moneyline="enable",
        spread="enable",
        over="enable",
        under="reverse" if league in ("NBA", "CBB") else "enable",
    )
    for league in LEAGUES
}


def validate(value):
    if not isinstance(value, dict) or value.keys() != DEFAULTS.keys():
        raise ValueError("Expected all four reader leagues")
    for item in value.values():
        if (
            not isinstance(item, dict)
            or item.keys() != DEFAULTS["NBA"].keys()
            or any(
                type(item[k]) is not bool for k in ("enabled", "first_half", "pregame")
            )
            or any(item[k] not in ("enable", "exclude", "reverse") for k in KINDS)
        ):
            raise ValueError("Invalid reader league policy")


def period(league, raw):
    label = str(raw or "").strip().upper()
    if label in ("HT", "HALFTIME", "HALF TIME"):
        return "HT"
    if label.startswith("OT"):
        return "OT"
    m = re.fullmatch(r"[QH]?([1-9])(?:\.0)?", label)
    if not m:
        return "Unknown"
    n = int(m[1])
    if league == "CBB":
        return f"H{n}" if n <= 2 else "OT"
    return f"Q{n}" if n <= 4 else "OT"


def kind(r):
    market = r["market_type"]
    if market in ("totals", "total"):
        return r["side"].casefold()
    return "spread" if market in ("spread", "spreads") else market


def policy(c, r, base):
    league = r["league"]
    if league not in LEAGUES or kind(r) not in KINDS:
        return "exclude", "unsupported_market"
    cfg = c["reader"][league]
    mode = cfg[kind(r)]
    if not cfg["enabled"]:
        return mode, "league_disabled"
    if r["phase"] == "pregame":
        if not cfg["pregame"]:
            return mode, "pregame_disabled"
    elif r["phase"] == "live":
        clock = str(r.get("clock") or "")
        match = re.fullmatch(r"(\d{1,2}):([0-5]\d(?:\.\d+)?)", clock)
        seconds = int(match[1]) * 60 + float(match[2]) if match else 0
        if (
            not 0
            < seconds
            <= {"NBA": 720, "CBB": 1200, "WCBB": 600, "NFL": 900}[league]
        ):
            return mode, "invalid_clock"
        allowed = ("H1",) if league == "CBB" else ("Q1", "Q2")
        if r.get("period") in (None, "HT", "Unknown") or (
            cfg["first_half"] and r["period"] not in allowed
        ):
            return mode, "period_excluded"
    else:
        return mode, "unknown_phase"
    if mode == "exclude" or base == "exclude":
        return "exclude", "filter"
    return mode, None


SCHEMA = """
CREATE TABLE IF NOT EXISTS reader_events(
 id INTEGER PRIMARY KEY REFERENCES observations(id),
 version INTEGER NOT NULL, league TEXT NOT NULL, category TEXT NOT NULL,
 accepted INTEGER NOT NULL, reason TEXT, settled_seq INTEGER,
 phase TEXT, period TEXT, day TEXT, probability REAL, ev REAL, price REAL);
CREATE INDEX IF NOT EXISTS reader_list ON reader_events(version,accepted,id);
CREATE INDEX IF NOT EXISTS reader_seq ON reader_events(settled_seq);
CREATE TABLE IF NOT EXISTS reader_stats(
 version INTEGER, league TEXT, category TEXT, body TEXT NOT NULL,
 PRIMARY KEY(version,league,category));
CREATE TABLE IF NOT EXISTS reader_state(id INTEGER PRIMARY KEY, updated TEXT, seq INTEGER);
"""


def category(r, d):
    natural = dict(
        moneyline="Moneyline",
        spread="Spread",
        over="Natural Over",
        under="Natural Under",
    )
    reversed_types = dict(
        moneyline="Reversed moneyline",
        spread="Reversed spread",
        over="Reversed Over to Under",
        under="Reversed Under to Over",
    )
    return (reversed_types if d["action"] == "reverse" else natural).get(
        kind(r), "Other"
    )


def add(a, stake, price, grade=None, pnl=None):
    if grade is None:
        a["total"] += 1
        a["staked"] += stake
        a["prices"] += price
        return
    a["settled"] += 1
    a[grade] += 1
    a["closed_stake"] += stake
    a["profit"] += pnl
    if grade in ("win", "loss"):
        a["run"] = a["run"] + 1 if grade == "loss" else 0
        a["streak"] = max(a["streak"], a["run"])
    a["peak"] = max(a["peak"], a["profit"])
    a["drawdown"] = max(a["drawdown"], a["peak"] - a["profit"])


def report(key, a):
    n, decided = a["total"], a["win"] + a["loss"]
    return dict(
        league=key[0],
        category=key[1],
        total=n,
        pending=n - a["settled"],
        settled=a["settled"],
        wins=a["win"],
        losses=a["loss"],
        pushes=a["push"],
        voids=a["void"],
        half=a["half"],
        win_rate=a["win"] / decided if decided else None,
        roi=a["profit"] / a["closed_stake"] if a["closed_stake"] else None,
        profit=a["profit"] if a["settled"] else None,
        staked=a["staked"],
        avg_price=a["prices"] / n if n else None,
        streak=a["streak"] if decided else None,
        drawdown=a["drawdown"] if a["settled"] else None,
    )


def update(db, key, *values):
    old = db.execute(
        "SELECT body FROM reader_stats WHERE version=? AND league=? AND category=?", key
    ).fetchone()
    a = Counter(json.loads(old[0])) if old else Counter()
    add(a, *values)
    db.execute(
        "INSERT OR REPLACE INTO reader_stats VALUES(?,?,?,?)", (*key, json.dumps(a))
    )


def touch(db):
    db.execute(
        """INSERT INTO reader_state VALUES(1,?,0)
                  ON CONFLICT(id) DO UPDATE SET updated=excluded.updated""",
        (datetime.now(timezone.utc).isoformat(),),
    )


def placed(db, oid, version, r, d):
    key = (version, r["league"], category(r, d))
    day = datetime.fromisoformat(r["processed"]).astimezone(EASTERN).date().isoformat()
    db.execute(
        "INSERT INTO reader_events VALUES(?,?,?,?,?,?,NULL,?,?,?,?,?,?)",
        (
            oid,
            *key,
            int(d["stake"] > 0),
            d["reason"],
            r["phase"],
            r.get("period"),
            day,
            r["probability"],
            r["ev"],
            d["price"],
        ),
    )
    if d["stake"]:
        update(db, key, d["stake"], d["price"])


def settled(db, oid):
    row = db.execute(
        """SELECT e.version,e.league,e.category,p.stake,p.price,p.grade,p.pnl
        FROM reader_events e JOIN positions p USING(id)
        WHERE e.id=? AND e.accepted=1 AND e.settled_seq IS NULL AND p.grade IS NOT NULL""",
        (oid,),
    ).fetchone()
    if row:
        touch(db)
        db.execute("UPDATE reader_state SET seq=seq+1 WHERE id=1")
        db.execute(
            "UPDATE reader_events SET settled_seq=(SELECT seq FROM reader_state WHERE id=1) WHERE id=?",
            (oid,),
        )
        update(db, tuple(row[:3]), *row[3:])


def feed_item(row):
    r, d = json.loads(row["data"]), json.loads(row["decision"])
    event = r.get("event") or ""
    link = None
    if re.fullmatch("[a-zA-Z0-9_-]+", event):
        if r["market_id"] == "aec-" + event:
            link = f"https://polymarket.us/sports/{event.split('-')[0]}/{event}?marketSlug=aec-{event}"
        else:
            slug = r.get("market_slug") or ""
            link = "https://polymarket.com/event/" + event
            if slug != event and re.fullmatch("[a-zA-Z0-9_-]+", slug):
                link += "/" + slug
    return dict(
        id=row["id"],
        league=row["league"],
        category=row["category"],
        version=row["version"],
        title=r["title"],
        placed=r["processed"],
        phase=r["phase"],
        period=r.get("period"),
        clock=r.get("clock"),
        market=r["market"],
        original=r["side"],
        selection=d["side"],
        rule=d["signal"],
        probability=r["probability"],
        ev=r["ev"],
        entry=d["price"],
        profile=d.get("profile","adaptive"),
        proposed=d.get("proposed"),
        equity=d.get("bankroll"),
        stake=d["stake"],
        selected_probability=d["probability"],
        selected_ev=d["ev"],
        reason=d["reason"],
        status=row["grade"] or "pending",
        pnl=row["pnl"],
        url=link,
    )


def query(db, args, latest, cfg):
    """Version-scoped summaries, with a bounded feed and optional drill-down."""
    v = int(args.get("version") or latest)
    versions = [
        row[0]
        for row in db.execute("SELECT version FROM settings ORDER BY version DESC")
    ]
    if v not in versions:
        raise ValueError("Unknown strategy version")
    state = db.execute("SELECT updated FROM reader_state WHERE id=1").fetchone()
    updated = state[0] if state else None
    revision = f"{latest}/{updated}"
    if args.get("since") == revision:
        return dict(unchanged=True)
    leagues = [
        l
        for l in LEAGUES
        if (not args.get("league") or l == args["league"])
        and (
            not args.get("sport")
            or args["sport"] == ("Football" if l == "NFL" else "Basketball")
        )
    ]
    cats = [
        cat
        for cat in CATEGORIES
        if (
            not args.get("market")
            or args["market"].lower() in cat.lower().split(" to ")[0]
        )
        and (
            not args.get("source")
            or cat.startswith("Reversed") == (args["source"] == "reversed")
        )
    ]
    groups = {(l, k): Counter() for l in leagues for k in cats}
    where, params = [], []
    for col in ("period", "phase"):
        if args.get(col):
            where.append("e." + col + "=?")
            params.append(args[col])
    for col in ("probability", "ev", "price", "day"):
        for suffix, op in (("_min", ">="), ("_max", "<=")):
            val = args.get(col + suffix)
            if val:
                if col == "day":
                    val = date.fromisoformat(val).isoformat()
                else:
                    val = float(val)
                    if not math.isfinite(val):
                        raise ValueError("Invalid range")
                where.append("e." + col + op + "?")
                params.append(val)
    status = args.get("status")
    if status:
        where.append("COALESCE(p.grade,'pending')=?")
        params.append(status)
    filtered = bool(where)
    where.extend(
        (
            "e.version=?",
            "e.league IN (" + ",".join("?" for _ in leagues) + ")",
            "e.category IN (" + ",".join("?" for _ in cats) + ")",
        )
    )
    params.extend((v, *leagues, *cats))
    predicate = " AND ".join(where)
    if not filtered:
        for row in db.execute("SELECT * FROM reader_stats WHERE version=?", (v,)):
            key = row["league"], row["category"]
            if key in groups:
                groups[key] = Counter(json.loads(row["body"]))
    else:
        for row in db.execute(
            """SELECT e.league,e.category,p.stake,p.price,p.grade,p.pnl
               FROM reader_events e JOIN positions p USING(id)
               WHERE e.accepted=1 AND """ + predicate + " ORDER BY e.settled_seq",
            params,
        ):
            a = groups[row["league"], row["category"]]
            add(a, row["stake"], row["price"])
            if row["grade"]:
                add(a, row["stake"], row["price"], row["grade"], row["pnl"])
    accepted = int(args.get("feed") != "rejected")
    before = int(args.get("before") or 9223372036854775807)
    if not 0 < before <= 9223372036854775807:
        raise ValueError("Invalid page")
    # Settlement status applies to wagers only. Rejected attempts have no positions.
    feed = (
        []
        if not accepted and status
        else list(
            db.execute(
                """
        SELECT e.id,e.league,e.version,e.category,o.data,o.decision,p.grade,p.pnl
        FROM reader_events e JOIN observations o USING(id) LEFT JOIN positions p USING(id)
        WHERE e.accepted=? AND e.id<? AND """
                + predicate
                + " ORDER BY e.id DESC LIMIT 31",
                [accepted, before, *params],
            )
        )
    )
    return dict(
        version=v,
        latest=latest,
        versions=versions,
        updated=updated,
        revision=revision,
        paper_only=True,
        settings=cfg,
        stats=[report(k, a) for k, a in groups.items()],
        feed=[feed_item(row) for row in feed[:30]],
        more=len(feed) > 30,
    )
