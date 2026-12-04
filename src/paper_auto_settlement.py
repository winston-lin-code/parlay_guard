"""Conservative score-based settlement for PAPER-ONLY Parlay Guard ledgers.

Poll ESPN final scoreboards for unique, exact team-pair fixture matches.
Settles both manual and all strategy copies of a selection atomically.
Never accesses order APIs or executes real-money wagers.

Only full-game NBA/CBB/WCBB/WNBA/NFL/CFB spreads and totals, and
full-game moneylines for supported two-way sports, may be automatically graded.
NHL spreads/totals, soccer, CS2, ambiguous markets, cancellations and absent
or conflicting results remain OPEN for manual inspection.

ESPN final scores are not verified Polymarket exchange settlement notices;
results and ESPN event IDs are recorded for later auditing.
"""
from __future__ import annotations

import collections
import json
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from . import paper_ev, paper_strategies

LEAGUES = {
    "NBA": ("basketball/nba", {}),
    "WNBA": ("basketball/wnba", {}),
    "CBB": ("basketball/mens-college-basketball", {"groups": 50}),
    "MBB": ("basketball/mens-college-basketball", {"groups": 50}),
    "College Basketball": ("basketball/mens-college-basketball", {"groups": 50}),
    "WCBB": ("basketball/womens-college-basketball", {"groups": 50}),
    "NFL": ("football/nfl", {}),
    "CFB": ("football/college-football", {"groups": 80}),
    "NHL": ("hockey/nhl", {}),
    "MLB": ("baseball/mlb", {}),
}
NO_SCORES = {"pre", "in"}
BACK_DAYS = 21
POLL_SECONDS = 300
SPREAD_RE = re.compile(r"^\s*spread:\s*(.*?)\s*\(([+-]?\d+(?:\.\d+)?)\)\s*$", re.I)
TOTAL_RE = re.compile(r"\bO/U\s+(\d+(?:\.\d+)?)\s*$", re.I)
DAY_RE = re.compile(r"(20\d\d-\d\d-\d\d)")
FIXTURE_RE = re.compile(r"\s+(?:vs\.?|versus|@|at)\s+", re.I)


def norm(label):
    """Normalize punctuation and common naming variants; never substring-match."""
    v = str(label or "").casefold()
    v = re.sub(r"\bsaint\b", "st", v)
    v = re.sub(r"\bst\.?\b", "st", v)
    v = re.sub(r"\bthe\b", "", v)
    return re.sub(r"[^a-z0-9]", "", v)


def aliases(team):
    t = team.get("team", team)
    values = (t.get("displayName"), t.get("shortDisplayName"),
              t.get("location"), t.get("name"), t.get("abbreviation"))
    n = {norm(v) for v in values if v}
    location = t.get("location") or ""
    name = t.get("name") or ""
    if location and name:
        n.add(norm(location + " " + name))
    return n - {""}


def final_games(payload):
    """Return only verified FINAL scores, never scheduled/in-play/cancelled games."""
    result = []
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise ValueError("Invalid ESPN scoreboard: missing events")
    for item in payload["events"]:
        comps = item.get("competitions") or []
        if len(comps) != 1:
            continue
        comp = comps[0]
        status = comp.get("status") or item.get("status") or {}
        typ = status.get("type") or {}
        state = str(typ.get("state") or "").lower()
        name = str(typ.get("name") or "").upper()
        desc = str(typ.get("description") or "").lower()
        if not (typ.get("completed") is True and state == "post"
                and (name.startswith("STATUS_FINAL") or desc.startswith("final"))):
            continue
        teams = {t.get("homeAway"): t for t in comp.get("competitors") or []
                 if t.get("homeAway") in ("home", "away")}
        if set(teams) != {"home", "away"}:
            continue
        try:
            home_score = float(teams["home"]["score"])
            away_score = float(teams["away"]["score"])
        except (ValueError, TypeError, KeyError):
            continue
        if not (home_score.is_integer() and away_score.is_integer()
                and home_score >= 0 and away_score >= 0):
            continue
        time = paper_ev.timestamp(item.get("date") or comp.get("date"))
        if time is None:
            continue
        game_id = str(item.get("id") or "")
        if not game_id:
            continue
        result.append(dict(
            id=game_id, time=time,
            home=teams["home"], away=teams["away"],
            home_score=int(home_score), away_score=int(away_score),
            home_aliases=aliases(teams["home"]),
            away_aliases=aliases(teams["away"]),
        ))
    return result


def fixture_labels(title):
    """A market selection alone is insufficient to identify a real-world fixture."""
    v = FIXTURE_RE.split(str(title or "").strip(), maxsplit=1)
    if len(v) != 2 or not norm(v[0]) or not norm(v[1]):
        return None
    return norm(v[0]), norm(v[1])


def matching_game(trade, games):
    labels = fixture_labels(trade["title"])
    if labels is None:
        return None, "missing_two_team_fixture"
    a, b = labels
    matches = []
    for g in games:
        if (a in g["home_aliases"] and b in g["away_aliases"]
                or a in g["away_aliases"] and b in g["home_aliases"]):
            matches.append(g)
    unique = {g["id"]: g for g in matches}
    if len(unique) != 1:
        return None, "ambiguous_fixture" if unique else "no_matching_final"
    return next(iter(unique.values())), None


def team_side(label, game):
    n = norm(label)
    matches = []
    if n in game["home_aliases"]:
        matches.append("home")
    if n in game["away_aliases"]:
        matches.append("away")
    return matches[0] if len(matches) == 1 else None


def outcome(trade, game):
    """Return win/loss/void or a reason that requires manual inspection."""
    league = str(trade["league"])
    market = str(trade["market"] or "")
    kind = str(trade["market_type"] or "").casefold()
    side = str(trade["side"] or "").strip()
    h, a = game["home_score"], game["away_score"]
    if kind in ("moneyline", "ml"):
        # Full-game only; skip 3-way markets or regulations-only contracts.
        if re.search(r"\b(?:regulation|60.minute|90.minute|first half|period|set winner)\b", market, re.I):
            return None, "non_full_game_contract"
        selected = team_side(side, game)
        if not selected:
            return None, "unresolved_moneyline_side"
        if h == a:
            return None, "tied_final_requires_exchange_rules"
        won = (h > a) if selected == "home" else (a > h)
        return ("win" if won else "loss"), None
    if kind in ("spreads", "spread"):
        # NHL puck-line rules differ around shootouts; require official market confirmation.
        if league not in ("NBA", "WNBA", "CBB", "MBB", "College Basketball", "WCBB", "NFL", "CFB"):
            return None, "unsupported_spread_rules"
        match = SPREAD_RE.fullmatch(market)
        if not match:
            return None, "unrecognized_spread_line"
        reference = team_side(match.group(1), game)
        selection = team_side(side, game)
        if not reference or not selection:
            return None, "unmatched_spread_side"
        line = float(match.group(2))
        # Selected team can be the OPPOSING team (e.g. Western Illinois +32.5
        # against the listed "Spread: Indiana (-32.5)" contract).
        reference_diff = (h - a if reference == "home" else a - h) + line
        if abs(reference_diff) < 1e-9:
            return "void", None
        reference_covers = reference_diff > 0
        won = reference_covers if selection == reference else not reference_covers
        return ("win" if won else "loss"), None
    if kind in ("totals", "total"):
        if league not in ("NBA", "WNBA", "CBB", "MBB", "College Basketball", "WCBB", "NFL", "CFB"):
            return None, "unsupported_total_rules"
        match = TOTAL_RE.search(market)
        if not match:
            return None, "unrecognized_total_line"
        if side.casefold() not in ("over", "under"):
            return None, "unrecognized_total_side"
        total = h + a
        line = float(match.group(1))
        if abs(total - line) < 1e-9:
            return "void", None
        won = total > line if side.casefold() == "over" else total < line
        return ("win" if won else "loss"), None
    return None, "unsupported_market_type"


def _dates(trade, now):
    # Event slug date is stronger than when a wager was recorded.
    m = DAY_RE.search(str(trade["event"] or ""))
    try:
        first = date.fromisoformat(m.group(1)) if m else None
    except ValueError:
        first = None
    instant = paper_ev.timestamp(trade.get("quote_utc"))
    opened = paper_ev.timestamp(trade.get("opened_utc"))
    if not first:
        instant = instant or opened
        if not instant:
            return []
        first = instant.astimezone(paper_ev.EASTERN).date()
    today = now.astimezone(paper_ev.EASTERN).date()
    # Past dates and day boundaries; cap requests to avoid indefinite lookbacks.
    return [d for d in (first - timedelta(days=1), first, first + timedelta(days=1))
            if 0 <= (today - d).days <= BACK_DAYS]


def fetch_results(league, when, fetcher=None):
    sport, extra = LEAGUES[league]
    url = "https://site.api.espn.com/apis/site/v2/sports/" + sport + "/scoreboard"
    get = fetcher or requests.get
    resp = get(url, params={"dates": when.strftime("%Y%m%d"), "limit": 500, **extra},
               timeout=(5, 12), headers={"User-Agent": "ParlayGuardPaperSettlement/1.0",
                                         "Cache-Control": "no-cache"})
    resp.raise_for_status()
    return final_games(resp.json())


def create_tables(db):
    paper_strategies.init(db)
    db.execute("""CREATE TABLE IF NOT EXISTS paper_auto_result_status (
        id INTEGER PRIMARY KEY CHECK(id=1),
        checked_utc TEXT,
        settled_selections INTEGER NOT NULL DEFAULT 0,
        settled_copies INTEGER NOT NULL DEFAULT 0,
        pending_selections INTEGER NOT NULL DEFAULT 0,
        review_selections INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        review_details TEXT NOT NULL DEFAULT '[]'
    )""")
    db.execute("INSERT OR IGNORE INTO paper_auto_result_status(id) VALUES(1)")
    db.execute("""CREATE TABLE IF NOT EXISTS paper_auto_result_audit (
        opportunity_key TEXT PRIMARY KEY,
        event TEXT NOT NULL,
        league TEXT NOT NULL,
        espn_event_id TEXT NOT NULL,
        home TEXT NOT NULL,
        away TEXT NOT NULL,
        home_score INTEGER NOT NULL,
        away_score INTEGER NOT NULL,
        outcome TEXT NOT NULL,
        settlement_source TEXT NOT NULL,
        settled_utc TEXT NOT NULL,
        copy_count INTEGER NOT NULL
    )""")


def status(path=None):
    with paper_ev.connect(path) as db:
        create_tables(db)
        row = db.execute("SELECT * FROM paper_auto_result_status WHERE id=1").fetchone()
        out = dict(row)
    out["reviews"] = json.loads(out.pop("review_details") or "[]")
    return out


def open_selections(path=None):
    with paper_ev.connect(path) as db:
        create_tables(db)
        manual = [dict(r) for r in db.execute("SELECT * FROM trades WHERE status='open'")]
        auto = [dict(r) for r in db.execute("SELECT * FROM auto_strategy_trades WHERE status='open'")]
    grouped = {}
    for row in manual + auto:
        key = row["opportunity_key"]
        if key in grouped:
            if grouped[key].get("conflict"):
                continue
            fields = ("event", "league", "title", "market", "market_type", "side")
            if any(str(row[f]) != str(grouped[key][f]) for f in fields):
                # Don't grade a source key linked to inconsistent market details.
                grouped[key] = {"opportunity_key": key, "conflict": True}
        else:
            grouped[key] = row
    return list(grouped.values())


def settle_copies(key, result, game, meta, path=None, now=None):
    """Atomic, idempotent, zero-overwrite settlement across strategy wallets."""
    now = now or datetime.now(timezone.utc)
    with paper_ev.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        create_tables(db)
        sources = []
        for table in ("trades", "auto_strategy_trades"):
            sources += [(table, dict(r)) for r in db.execute(
                f"SELECT * FROM {table} WHERE opportunity_key=?", (key,))]
        if not sources:
            return 0
        # Any manually settled conflicting result is a hard stop, not silently overwritten.
        if any(r["status"] != "open" and r["status"] != result for _, r in sources):
            raise ValueError("Existing settlement conflicts with ESPN result")
        open_rows = [(table, row) for table, row in sources if row["status"] == "open"]
        if not open_rows:
            return 0
        for table, row in open_rows:
            payout = row["stake"] if result == "void" else (
                row["stake"] / row["price"] if result == "win" else 0.0)
            db.execute(f"""UPDATE {table} SET status=?, payout=?, realized_pnl=?,
                       settled_utc=? WHERE id=? AND status='open'""",
                       (result, payout, payout - row["stake"], now.isoformat(), row["id"]))
        db.execute("""INSERT OR IGNORE INTO paper_auto_result_audit (
            opportunity_key,event,league,espn_event_id,home,away,home_score,
            away_score,outcome,settlement_source,settled_utc,copy_count)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""", (
            key, meta["event"], meta["league"], game["id"],
            (game["home"].get("team") or {}).get("displayName", ""),
            (game["away"].get("team") or {}).get("displayName", ""),
            game["home_score"], game["away_score"], result,
            "ESPN scoreboard final (score-derived; exchange unverified)",
            now.isoformat(), len(open_rows)))
    return len(open_rows)


def run_once(path=None, now=None, fetcher=None):
    """A single safe polling pass; API outages and ambiguity never cause losses."""
    now = now or datetime.now(timezone.utc)
    trades = open_selections(path)
    cache = {}
    settled = copies = pending = review = 0
    errors = set()
    details = []
    for row in trades:
        if row.get("conflict"):
            review += 1
            details.append({"key": row["opportunity_key"], "reason": "inconsistent_source_metadata"})
            continue
        league = str(row["league"])
        if league not in LEAGUES:
            review += 1
            details.append({"key": row["opportunity_key"], "reason": "unsupported_league"})
            continue
        if not fixture_labels(row["title"]):
            review += 1
            details.append({"key": row["opportunity_key"], "reason": "missing_two_team_fixture"})
            continue
        dates = _dates(row, now)
        if not dates:
            review += 1
            details.append({"key": row["opportunity_key"], "reason": "unknown_or_old_game_date"})
            continue
        games = []
        for when in dates:
            lookup = (league, when.isoformat())
            if lookup not in cache:
                try:
                    cache[lookup] = fetch_results(league, when, fetcher=fetcher)
                except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                    cache[lookup] = None
                    errors.add(f"{league} {when}: {type(exc).__name__}")
            if cache[lookup] is not None:
                games.extend(cache[lookup])
        if any(cache[(league, d.isoformat())] is None for d in dates):
            # Partial feed unavailable: reject unique-match inference as incomplete.
            pending += 1
            continue
        g, reason = matching_game(row, games)
        if g is None:
            if reason in ("missing_two_team_fixture", "ambiguous_fixture"):
                review += 1
                details.append({"key": row["opportunity_key"], "reason": reason})
            else:
                pending += 1
            continue
        grade, reason = outcome(row, g)
        if grade is None:
            review += 1
            details.append({"key": row["opportunity_key"], "reason": reason})
            continue
        try:
            changed = settle_copies(row["opportunity_key"], grade, g, row, path=path, now=now)
        except (ValueError, sqlite3.Error) as exc:
            review += 1
            details.append({"key": row["opportunity_key"], "reason": f"settlement_conflict:{type(exc).__name__}"})
            continue
        if changed:
            settled += 1
            copies += changed
    with paper_ev.connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        create_tables(db)
        db.execute("""UPDATE paper_auto_result_status
                   SET checked_utc=?,settled_selections=?,settled_copies=?,
                   pending_selections=?,review_selections=?,last_error=?,
                   review_details=? WHERE id=1""",
                   (now.isoformat(), settled, copies, pending, review,
                    "; ".join(sorted(errors))[:250] if errors else None,
                    json.dumps(details[:40])))
    return dict(checked_utc=now.isoformat(), settled_selections=settled,
                settled_copies=copies, pending_selections=pending,
                review_selections=review, last_error="; ".join(sorted(errors))[:250] if errors else None,
                reviews=details[:40], paper_only=True)
