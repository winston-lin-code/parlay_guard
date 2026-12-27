"""Independent simulated account. All prices are observations; execution is local arithmetic."""

import json
import math
import logging
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import paper_ev, reader, paper_strategies

DEFAULT = dict(
    profile="adaptive",
    start=100.0,
    stake=0.05,
    game_cap=0.10,
    daily_cap=None,
    one_game=False,
    prevent_conflicts=True,
    pause_drawdown=None,
    pause_losses=None,
    paused=False,
    rules=[dict(action="reverse", side="under")],
    min_ev=0.0,
    reader=reader.DEFAULTS,
)
FIELDS = {"sport", "league", "market_type", "side", "phase"}
RANGES = {"probability", "price", "ev"}
GRADES = {"win", "loss", "void", "push", "half"}


def config(values):
    if set(values) - DEFAULT.keys():
        raise ValueError("Unknown setting")
    c = DEFAULT | values
    reader.validate(c["reader"])
    if c["profile"] not in ("adaptive", "all_percent_5"):
        raise ValueError("Unknown profile")
    if c["profile"] == "all_percent_5" and (
        c["stake"] != paper_strategies.LEGACY_FIVE["fraction"] or c["min_ev"] != 0
        or c["daily_cap"] is not None or c["rules"] or any(policy[k] != "enable" for policy in c["reader"].values() for k in reader.KINDS)
    ):
        raise ValueError("Switch to Adaptive before changing the legacy percentage, daily limit or selection rules.")
    for k in ("start", "stake", "game_cap", "daily_cap", "min_ev", "pause_drawdown"):
        x = c[k]
        if x is None and k in ("game_cap", "daily_cap", "pause_drawdown"):
            continue
        if type(x) not in (int, float) or not math.isfinite(x):
            raise ValueError(k)
        if (
            k == "start"
            and not 0.01 <= x <= 1e9
            or k not in ("start", "min_ev")
            and not 0 < x <= 1
        ):
            raise ValueError(k)
    if c["pause_losses"] is not None and (
        type(c["pause_losses"]) is not int or c["pause_losses"] < 1
    ):
        raise ValueError("pause_losses")
    for k in ("one_game", "prevent_conflicts", "paused"):
        if type(c[k]) is not bool:
            raise ValueError(k)
    if not isinstance(c["rules"], list):
        raise ValueError("Expected ordered rules")
    for rule in c["rules"]:
        if (
            not isinstance(rule, dict)
            or rule.get("action") not in ("enable", "exclude", "reverse")
            or set(rule) - FIELDS - RANGES - {"action"}
        ):
            raise ValueError("Invalid rule")
        for k in rule.keys() & FIELDS:
            if not isinstance(rule[k], str):
                raise ValueError(k)
        for k in rule.keys() & RANGES:
            bounds = rule[k]
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or not all(type(x) in (int, float) and math.isfinite(x) for x in bounds)
                or bounds[0] > bounds[1]
            ):
                raise ValueError(k)
    return c


def action(c, r):
    for rule in c["rules"]:
        if all(
            (
                str(r[k]).casefold() == rule[k].casefold()
                or k == "side"
                and r.get("bound")
                and r["bound"][1] == rule[k].casefold()
            )
            for k in rule.keys() & FIELDS
        ) and all(rule[k][0] <= r[k] <= rule[k][1] for k in rule.keys() & RANGES):
            return rule["action"]
    return "enable"


def capture(
    game, market, sides, fees, books, now, phase, league, title, event, score=None
):
    """Capture modeled, two-outcome CLOB books before the legacy EV filter."""
    rows = []
    if league not in reader.LEAGUES or len(sides) != 2:
        return rows
    quotes = []
    for index, (token, label, p) in enumerate(sides):
        book = books.get(token, {})
        stamp = paper_ev.numeric(book.get("timestamp"))
        minimum = paper_ev.numeric(book.get("min_order_size"))
        levels = [
            (paper_ev.numeric(x.get("price")), paper_ev.numeric(x.get("size")))
            for x in book.get("asks", [])
        ]
        valid = [(px, sz) for px, sz in levels if px and 0 < px < 1 and sz and sz > 0]
        q = None
        if (
            valid
            and minimum
            and minimum > 0
            and stamp
            and -5 <= now.timestamp() - stamp / 1000 <= 35
        ):
            ask = min(px for px, _ in valid)
            size = sum(sz for px, sz in valid if px == ask)
            fee = fees[0] * (ask * (1 - ask)) ** fees[1]
            cost = max(ask + fee, ask / (1 - fee / ask))
            q = dict(
                ask=ask,
                price=cost,
                depth=ask * size,
                minimum=(ask + fee) * minimum,
                fee_per_share=fee,
                quote_utc=datetime.fromtimestamp(
                    stamp / 1000, timezone.utc
                ).isoformat(),
            )
        bound = constraint(market["question"], market["sportsMarketType"], label)
        if bound and bound[0] == "margin" and "home" in game:
            home, away = game["home"], game["away"]
            if league == "NFL":
                from .pro_ev_scan import resolve_pro_team

                selected = resolve_pro_team(label, home, away)
                home, away = home["id"], away["id"]
            elif league in ("CBB", "WCBB"):
                from .college_sources import outcome_team

                selected = outcome_team(label, home, away)
                home, away = home["id"], away["id"]
            else:
                from .auto_live import match_team

                home, away = home.lower(), away.lower()
                selected = match_team(label, away, home)
            if selected in (home, away):
                # The upstream parser verifies that the first outcome is the
                # referenced spread team, even when the question uses an alias.
                threshold = bound[2]
                if market["sportsMarketType"] == "spreads":
                    threshold = float(market["line"]) * (1 if index else -1)
                bound = ("margin", "home" if selected == home else "away", threshold)
        quotes.append(
            dict(side=label, token=token, probability=p, quote=q, bound=bound)
        )
    mid = market.get("conditionId") or "|".join(sorted(str(x[0]) for x in sides))
    for i, side in enumerate(quotes):
        if not side["quote"]:
            continue
        p = side["probability"]
        q = side["quote"]
        rows.append(
            dict(
                game_id=f"{league}:{game['espn_id']}",
                market_id=str(mid),
                event=event,
                market_slug=market.get('slug'),
                line=market.get("line"),
                start_utc=game["tip"].isoformat() if game.get("tip") else game.get("start_utc"),
                title=title,
                sport="Football" if league == "NFL" else "Basketball",
                period=reader.period(league, game.get("period_text") or game.get("period")) if phase == "live" else "Pre",
                clock=game.get("clock_text") or game.get("clock") or "",
                half_payout_tie=league == "NFL" and market["sportsMarketType"] == "moneyline",
                league=league,
                phase=phase,
                score=score,
                market=market["question"],
                market_type=market["sportsMarketType"],
                detected=now.isoformat(),
                side=side["side"],
                token=side["token"],
                bound=side["bound"],
                probability=p,
                screened_probability=max(0, p - paper_ev.HAIRCUT),
                price=q["price"],
                ev=max(0, p - paper_ev.HAIRCUT) / q["price"] - 1,
                quote=q,
                opposite=quotes[1 - i],
            )
        )
    return rows


def database_path():
    legacy = paper_ev.database_path()
    path = legacy.with_name("adaptive_lab.sqlite3")
    if path.resolve() == legacy.resolve():
        path = legacy.with_name("adaptive_strategy_lab.sqlite3")
    return path


@contextmanager
def database(path=None, *, read_only=False):
    path = database_path() if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        if read_only:
            # Existing dashboards need a consistent snapshot, never a reserved write lock.
            db.execute("BEGIN")
            tables = {r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
            if {"settings", "observations", "positions", "reader_stats"} <= tables and db.execute(
                "SELECT 1 FROM settings LIMIT 1"
            ).fetchone():
                db.execute("PRAGMA query_only=ON")
                yield db
                return
            db.rollback()  # First visit still initializes an empty account below.
        db.executescript("""
        CREATE TABLE IF NOT EXISTS settings(version INTEGER PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS observations(id INTEGER PRIMARY KEY, token TEXT, detected TEXT,
        game_id TEXT, market_id TEXT, data TEXT, version INTEGER, decision TEXT, grade TEXT, settled TEXT,
        UNIQUE(token,detected));
        CREATE INDEX IF NOT EXISTS lab_pending ON observations(grade,game_id,market_id);
        CREATE TABLE IF NOT EXISTS market_voids(game_id TEXT, market_id TEXT, evidence TEXT, settled TEXT,
        PRIMARY KEY(game_id,market_id));
        CREATE TABLE IF NOT EXISTS positions(id INTEGER PRIMARY KEY, game_id TEXT, market_id TEXT,
        side TEXT, stake REAL, price REAL, opened TEXT, grade TEXT, settled TEXT, pnl REAL,
        UNIQUE(game_id,market_id,side));
        """)
        db.executescript(reader.SCHEMA)
        db.execute("INSERT OR IGNORE INTO settings VALUES(1,?)", (json.dumps(DEFAULT),))
        db.commit()
        if read_only:
            db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
        yield db
        db.commit()
    finally:
        db.close()


def settings(db):
    row = db.execute("SELECT * FROM settings ORDER BY version DESC LIMIT 1").fetchone()
    return row["version"], DEFAULT | json.loads(row["body"])


def save_settings(values, path=None, expected_version=None):
    with database(path) as db:
        v, old = settings(db)
        if expected_version is not None and v != expected_version:
            raise ValueError(
                "Settings changed in another session. Refresh before saving."
            )
        c = config(values)
        if c == old:
            return
        if (
            c["start"] != old["start"]
            and db.execute("SELECT 1 FROM positions LIMIT 1").fetchone()
        ):
            raise ValueError("Starting capital is fixed after the first paper position")
        db.execute("INSERT INTO settings VALUES(?,?)", (v + 1, json.dumps(c)))


class Account:
    def __init__(self, c, positions=()):
        self.c = c
        self.positions = list(positions)
        self.losses = 0
        self.equity = c["start"]
        self.peak = self.equity
        self.open = 0.0
        self.games = Counter()
        self.days = Counter()
        self.sides = set()
        self.markets = set()
        self.thresholds = {}
        for p in self.positions:
            self.reserve(p)
        for p in sorted(self.positions, key=lambda p: p["settled"] or ""):
            if p["grade"]:
                self.credit(p)

    def reserve(self, p):
        self.games[p["game_id"]] += p["stake"]
        self.days[p["opened"][:10]] += p["stake"]
        self.sides.add((p["game_id"], p["market_id"], p["side"].casefold()))
        self.markets.add((p["game_id"], p["market_id"]))
        self.open += p["stake"]
        bound = p.get("bound") or constraint(p["market"], p["market_type"], p["side"])
        if isinstance(bound, str):
            bound = json.loads(bound)
        if bound:
            bound = tuple(bound)
        self.thresholds.setdefault(p["game_id"], set()).add(bound)

    def credit(self, p):
        if p["pnl"]:
            self.losses = self.losses + 1 if p["pnl"] < 0 else 0
        self.equity += p["pnl"]
        self.peak = max(self.peak, self.equity)
        self.open -= p["stake"]

    def consider(self, r):
        c = self.c
        cash = self.equity - self.open
        legacy = c.get("profile") == "all_percent_5"
        if legacy:
            proposed, _ = paper_strategies.stake_size(
                paper_strategies.LEGACY_FIVE,
                dict(screened_probability=r["screened_probability"], screened_ev=r["ev"], unit_cost=r["price"]),
                self.equity,
            )
        else:
            proposed = self.equity * c["stake"]
        mode = action(c, r)
        restriction = None
        if r.get("reader"):
            mode, restriction = reader.policy(c, r, mode)
        reverse = mode == "reverse"
        selected = (r.get("opposite") or {}) if reverse else r
        q = selected.get("quote") or {}
        prob = selected.get("probability")
        side = selected.get("side")
        price = q.get("price")
        screened = max(0, prob - paper_ev.HAIRCUT) if prob is not None else None
        ev = screened / price - 1 if price and screened is not None else None
        game, market = r["game_id"], r["market_id"]
        key = game, market, str(side).casefold()
        bound = selected.get("bound") or (
            constraint(r["market"], r["market_type"], side) if side else None
        )
        if bound:
            bound = tuple(bound)
        reason = None
        if (
            c["paused"]
            or c.get("pause_losses")
            and self.losses >= c["pause_losses"]
            or c["pause_drawdown"]
            and 1 - self.equity / self.peak >= c["pause_drawdown"]
        ):
            reason = "paused"
        elif restriction:
            reason = restriction
        elif mode == "exclude" or r["ev"] <= c["min_ev"]:
            reason = "filter"
        elif not price or not side:
            reason = "missing_opposite_quote" if reverse else "missing_quote"
        elif key in self.sides or bound and bound in self.thresholds.get(game, ()):
            reason = "duplicate"
        elif c["one_game"] and self.games[game] > 0:
            reason = "one_per_game"
        elif c["prevent_conflicts"] and (
            key[:2] in self.markets
            or any(incompatible(bound, b) for b in self.thresholds.get(game, ()))
        ):
            reason = "opposing_position"
        limit = min(proposed, cash, q.get("depth", proposed))
        if legacy:
            limit = min(limit, self.equity * paper_strategies.OPEN_LIMIT - self.open)
        for cap, used in (
            (c["game_cap"], self.games[game]),
            (c["daily_cap"], self.days[r.get("processed", r["detected"])[:10]]),
        ):
            if cap is not None:
                limit = min(limit, self.equity * cap - used)
        stake = max(0, math.floor(limit * 100 + 1e-8) / 100)
        if reason is None and (stake < 0.01 or stake + 1e-9 < q.get("minimum", 0)):
            reason = "insufficient_cash" if cash < 0.01 else "limit_or_minimum"
            if legacy and self.equity * paper_strategies.OPEN_LIMIT - self.open < .01:
                reason = "open_exposure_limit"
        d = dict(
            action=mode,
            bound=bound,
            signal="experimental reversal" if reverse else "model",
            side=side,
            probability=prob,
            screened_probability=screened,
            price=price,
            ev=ev,
            profile=c.get("profile", "adaptive"),
            proposed=proposed,
            stake=0 if reason else stake,
            reason=reason,
            bankroll=self.equity,
            cash=cash,
        )
        return d


def constraint(market, kind, side):
    """Return a scoring threshold expressed from the selected team's point of view."""
    from .paper_auto_settlement import SPREAD_RE, TOTAL_RE, norm

    if kind in ("totals", "total"):
        m = TOTAL_RE.search(market)
        return ("total", side.casefold(), float(m[1])) if m else None
    if kind == "moneyline":
        return ("margin", norm(side), 0.0)
    m = SPREAD_RE.fullmatch(market)
    if m and kind in ("spread", "spreads"):
        line = float(m[2])
        return ("margin", norm(side), -line if norm(m[1]) == norm(side) else line)
    return None


def incompatible(a, b):
    if not a or not b or a[0] != b[0] or a[1] == b[1]:
        return False
    if a[0] == "margin":
        return a[2] + b[2] >= 0
    over, under = (a, b) if a[1] == "over" else (b, a)
    return over[2] >= under[2]


def position(r, d):
    return dict(
        game_id=r["game_id"],
        market_id=r["market_id"],
        side=d["side"],
        bound=d["bound"],
        stake=d["stake"],
        price=d["price"],
        opened=r.get("processed", r["detected"]),
        market=r["market"],
        market_type=r["market_type"],
        grade=None,
        settled=None,
        pnl=None,
    )


def payout(p, grade):
    if grade not in GRADES:
        raise ValueError("Unknown grade")
    if grade in ("void", "push"):
        return 0.0
    return round(
        p["stake"] * ({"win": 1, "loss": 0, "half": 0.5}[grade] / p["price"] - 1), 8
    )


def ingest(rows, path=None, now=None):
    if not rows:
        return
    with database(path) as db:
        v, c = settings(db)
        # Rebuild exposure without depending on optional SQLite JSON functions.
        positions = []
        for row in db.execute(
            """SELECT p.*, o.decision, o.data FROM positions p
               LEFT JOIN observations o USING(id) ORDER BY p.id"""
        ):
            p = dict(row)
            decision = _metadata(p.pop("decision"))
            data = _metadata(p.pop("data"))
            if not decision or not data:
                raise ValueError("Missing position metadata; cannot verify conflicts")
            p.update(bound=decision.get("bound"), market=data["market"],
                     market_type=data["market_type"])
            positions.append(p)
        account = Account(c, positions)
        for record in rows:
            check = now or datetime.now(timezone.utc)
            r = record | {"processed": check.isoformat()}
            cur = db.execute(
                """INSERT OR IGNORE INTO observations(token,detected,game_id,market_id,data,version)
                    VALUES(?,?,?,?,?,?)""",
                (
                    r["token"],
                    r["detected"],
                    r["game_id"],
                    r["market_id"],
                    json.dumps(r),
                    v,
                ),
            )
            if not cur.rowcount:
                continue
            d = account.consider(r)
            voided = db.execute(
                "SELECT settled FROM market_voids WHERE game_id=? AND market_id=?",
                (r["game_id"], r["market_id"]),
            ).fetchone()
            if voided:
                d.update(reason="void_market", stake=0)
                db.execute(
                    "UPDATE observations SET grade='void',settled=? WHERE id=?",
                    (r["processed"], cur.lastrowid),
                )
            q = (
                (r.get("opposite") or {}).get("quote")
                if d["action"] == "reverse"
                else r["quote"]
            )
            if any(
                not -5
                <= (check - paper_ev.timestamp(quote["quote_utc"])).total_seconds()
                <= quote.get("max_age", 35)
                for quote in (r["quote"], q)
                if quote
            ):
                d.update(reason="stale_quote", stake=0)
            db.execute(
                "UPDATE observations SET decision=? WHERE id=?",
                (json.dumps(d), cur.lastrowid),
            )
            if d["stake"]:
                p = position(r, d)
                db.execute(
                    """INSERT INTO positions(id,game_id,market_id,side,stake,price,opened)
                           VALUES(?,?,?,?,?,?,?)""",
                    (
                        cur.lastrowid,
                        p["game_id"],
                        p["market_id"],
                        p["side"],
                        p["stake"],
                        p["price"],
                        p["opened"],
                    ),
                )
                account.reserve(p)
            if r.get("reader"):
                reader.placed(db, cur.lastrowid, v, r, d)
        if any(row.get("reader") for row in rows):
            reader.touch(db)


def record_snapshot(snapshot):
    clean = not snapshot.get("warnings") and snapshot.get("status") != "feed_unavailable"
    rows = [r | {"reader": True, "clean_pass": clean} for r in snapshot.pop("adaptive", [])]
    try:
        ingest(rows)
    except (sqlite3.Error, OSError, ValueError, KeyError) as exc:
        if isinstance(exc, sqlite3.Error):
            logging.getLogger(__name__).exception(
                "Adaptive ingestion failed [%s]", getattr(exc, "sqlite_errorname", type(exc).__name__)
            )
        snapshot.setdefault("warnings", []).append(
            f"Adaptive opportunity logging failed: {type(exc).__name__}"
        )


def settle_finals(path=None, now=None, fetcher=None):
    from . import paper_auto_settlement as results
    import requests

    now = now or datetime.now(timezone.utc)
    with database(path, read_only=True) as db:
        pending = db.execute(
            "SELECT game_id,data FROM observations WHERE grade IS NULL GROUP BY game_id"
        ).fetchall()
    cache = {}
    for row in pending:
        r = json.loads(row["data"])
        dates = results._dates(dict(event=r["event"], quote_utc=r["detected"]), now)
        if not dates:
            from datetime import timedelta

            day = paper_ev.timestamp(r["detected"]).astimezone(paper_ev.EASTERN).date()
            dates = [day + timedelta(days=n) for n in (-1, 0, 1)]
        for date in dates:
            key = r["league"], date
            if key not in cache:
                try:
                    cache[key] = results.fetch_results(*key, fetcher=fetcher)
                except (requests.RequestException, ValueError, TypeError, KeyError):
                    cache[key] = []
            game = next(
                (g for g in cache[key] if r["game_id"] == f"{r['league']}:{g['id']}"),
                None,
            )
            if game:
                grade_game(path, r["game_id"], game, now.isoformat())
                break


def grade_game(path, game_id, game, when):
    from .paper_auto_settlement import outcome

    with database(path) as db:
        for row in db.execute(
            "SELECT id,data FROM observations WHERE game_id=? AND grade IS NULL",
            (game_id,),
        ).fetchall():
            r = json.loads(row["data"])
            tied = (r.get("half_payout_tie") and r["league"] == "NFL"
                    and r["market_type"] == "moneyline" and game["home_score"] == game["away_score"])
            grade = "half" if tied else outcome(r, game)[0]
            if grade is None:
                continue
            if grade == "void":
                grade = "push"
            r.update(final_home_score=game["home_score"], final_away_score=game["away_score"])
            db.execute(
                "UPDATE observations SET grade=?,settled=?,data=? WHERE id=?",
                (grade, when, json.dumps(r), row["id"]),
            )
            p = db.execute(
                "SELECT * FROM positions WHERE id=?", (row["id"],)
            ).fetchone()
            if p:
                result = "half" if tied else outcome(r | {"side": p["side"]}, game)[0]
                if result == "void":
                    result = "push"
                if result:
                    db.execute(
                        "UPDATE positions SET grade=?,settled=?,pnl=? WHERE id=?",
                        (result, when, payout(p, result), row["id"]),
                    )
                    reader.settled(db, row["id"])


def strategy_start(db, version, current):
    """Only join consecutive identical configurations, ignoring manual pause."""
    first = version
    for row in db.execute(
        "SELECT version, body FROM settings WHERE version < ? ORDER BY version DESC",
        (version,),
    ):
        try:
            body = json.loads(row["body"])
        except (ValueError, TypeError):
            break  # Never merge strategies across an unreadable version.
        if not isinstance(body, dict):
            break
        prior = DEFAULT | body
        if (prior | {"paused": current["paused"]}) != current:
            break
        first = row["version"]
    return first


def _metadata(raw):
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def rows(path=None, *, activity=None, include_counts=True):
    with database(path, read_only=True) as db:
        v, c = settings(db)
        positions = []
        incomplete = 0
        for row in db.execute(
            """SELECT p.*, o.version, o.data AS metadata, o.decision AS decision
               FROM positions p LEFT JOIN observations o USING(id) ORDER BY p.id"""
        ):
            # A bad optional label must not remove a stake from account totals.
            pos = dict(row)
            data = _metadata(pos.pop("metadata"))
            decision = _metadata(pos.pop("decision"))
            if not data or not decision:
                incomplete += 1
            for key in ("market", "league", "event", "market_slug", "market_type", "title"):
                pos[key] = data.get(key)
            pos.update(
                title=data.get("title") or pos["game_id"],
                market=data.get("market") or pos["market_id"],
                original_side=data.get("side"),
                bound=json.dumps(decision["bound"]) if decision.get("bound") else None,
                signal=decision.get("signal"),
                selected_ev=decision.get("ev"),
            )
            positions.append(pos)
        if activity is not None:
            first = strategy_start(db, v, c)
            activity.update(first_version=first)
            if incomplete:
                activity["incomplete_positions"] = incomplete
            if not include_counts:
                activity["through"] = db.execute(
                    "SELECT coalesce(max(id),0) FROM observations"
                ).fetchone()[0]
        if not include_counts:
            return v, c, positions, None
        if activity is not None:
            detected = db.execute(
                "SELECT count(*) FROM observations WHERE version BETWEEN ? AND ?",
                (first, v),
            ).fetchone()[0]
            activity.update(first_version=first, detected=detected)
        # Group in SQLite on the normal path. Keep damaged audit records separate
        # from rejected opportunities, including on SQLite builds without JSON1.
        try:
            counts = dict(db.execute(
                """SELECT CASE WHEN json_valid(decision)
                          THEN json_extract(decision,'$.reason') ELSE ? END AS reason,
                          count(*) FROM observations GROUP BY 1""",
                ("__invalid__",),
            ))
        except sqlite3.OperationalError as exc:
            if "no such function" not in str(exc):
                raise
            counts = Counter()
            for row in db.execute("SELECT decision FROM observations"):
                d = _metadata(row[0])
                reason = d.get("reason") if d else "__invalid__"
                counts[reason if isinstance(reason, str) else None] += 1
        invalid = counts.pop("__invalid__", 0)
        counts.pop(None, None)
        reasons = dict(counts)
        if activity is not None and (incomplete or invalid):
            activity.update(incomplete_positions=incomplete, invalid_decisions=invalid)
    return v, c, positions, reasons


def confirm_void(game_id, market_id, evidence, path=None):
    """Explicit operator verification of an official void/cancellation."""
    from urllib.parse import urlsplit

    if urlsplit(evidence).scheme != "https" or not urlsplit(evidence).hostname:
        raise ValueError("Provide the HTTPS source of the confirmed void")
    now = datetime.now(timezone.utc).isoformat()
    with database(path) as db:
        keys = (game_id, market_id)
        observed = db.execute(
            "SELECT DISTINCT grade FROM observations WHERE game_id=? AND market_id=?",
            keys,
        ).fetchall()
        if not observed or any(x[0] not in (None, "void") for x in observed):
            raise ValueError("Unknown market or conflicting completed settlement")
        db.execute(
            "INSERT OR IGNORE INTO market_voids VALUES(?,?,?,?)", (*keys, evidence, now)
        )
        db.execute(
            "UPDATE observations SET grade='void',settled=? WHERE game_id=? AND market_id=? AND grade IS NULL",
            (now, *keys),
        )
        db.execute(
            "UPDATE positions SET grade='void',settled=?,pnl=0 WHERE game_id=? AND market_id=? AND grade IS NULL",
            (now, *keys),
        )
        for row in db.execute("SELECT id FROM positions WHERE game_id=? AND market_id=? AND grade='void'", keys).fetchall():
            reader.settled(db, row["id"])
