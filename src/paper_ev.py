"""Paper-only, cross-sport positive-EV watchlist and durable simulated bankroll.

Price snapshots are *estimates*, not fills. Settlements are manually confirmed.
There is intentionally no real-money execution API or exchange credential access.
"""
from __future__ import annotations

import csv
import hmac
import math
from io import StringIO
from contextlib import contextmanager
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import urlsplit

DEFAULT_DB = Path("data/paper_trades/all_sports_ev.sqlite3")
STARTING_BANKROLL = 100.0
HAIRCUT = 0.05
DAILY_CAP = 0.05
MAX_AGE = {"International CLOB": 35, "Polymarket US": 15}
ALLOWED_CAPS = {"1": 0.01, "2": 0.02, "5": 0.05, "none": None}
EASTERN = ZoneInfo("America/New_York")


class PaperError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def database_path():
    return Path(os.environ.get("PG_PAPER_EV_DB", str(DEFAULT_DB)))


def require_write(client_host: str, header_key: str):
    """Require a configured secret on remote deployments; allow local development."""
    expected = os.environ.get("PG_PAPER_EV_TOKEN", "")
    if expected:
        if not hmac.compare_digest(header_key, expected):
            raise PaperError("Invalid paper-trading access key.", 403)
    elif not (os.environ.get("PG_PAPER_EV_ALLOW_LOCAL") == "1"
              and client_host in ("127.0.0.1", "::1", "localhost", "testclient")):
        raise PaperError("Set PG_PAPER_EV_TOKEN; or explicitly enable local-only writes.", 403)


def require_access(client_host: str, header_key: str, *, host: str = "",
                   origin: str = "", fetch_site: str = ""):
    """Authorize paper ledger access.

    Password-free mode is explicitly opt-in on the localhost-only Windows
    server. Support the localhost page and its *private* Tailscale Serve URL,
    not arbitrary forwarded/public hosts. Browser cross-origin writes denied.
    """
    if os.getenv("PG_PAPER_EV_NO_AUTH") == "1":
        target = urlsplit("http://" + host).hostname if host else None
        if not target or not (
                target in ("127.0.0.1", "localhost", "::1")
                or target.endswith(".ts.net")):
            raise PaperError("Password-free paper access is only configured for localhost or private Tailscale Serve.", 403)
        if origin:
            parsed = urlsplit(origin)
            if parsed.netloc.lower() != host.lower():
                raise PaperError("Cross-origin paper access denied.", 403)
            if target.endswith(".ts.net") and parsed.scheme != "https":
                raise PaperError("Private Tailscale paper access requires HTTPS.", 403)
        if fetch_site not in ("", "none", "same-origin"):
            raise PaperError("Cross-site paper access denied.", 403)
        return
    require_write(client_host, header_key)


def timestamp(value):
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return result.astimezone(timezone.utc) if result.tzinfo else None
    except (ValueError, TypeError):
        return None


def numeric(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def opportunity(*, key, source, event, sport, league, title, market, side, phase,
                starts, quote_utc, probability, cost, max_cost, market_type,
                url=None, now=None):
    now = now or datetime.now(timezone.utc)
    observed = timestamp(quote_utc)
    p, c, volume = numeric(probability), numeric(cost), numeric(max_cost)
    if (not key or not event or not side or observed is None
            or not (-5 <= (now - observed).total_seconds() <= MAX_AGE[source])
            or p is None or c is None or volume is None
            or not 0 < c < 1 or not 0 <= p <= 1 or volume <= 0):
        return None
    safe_p = max(0.0, p - HAIRCUT)
    ev = safe_p / c - 1
    if ev <= 0:
        return None
    return {
        "key": key, "source": source, "event": str(event), "sport": str(sport),
        "league": str(league), "title": str(title), "market": str(market),
        "side": str(side), "market_type": str(market_type), "phase": str(phase),
        "start_utc": starts, "quote_utc": observed.isoformat(), "probability": p,
        "screened_probability": safe_p, "unit_cost": c, "screened_ev": ev,
        "max_quote_cost": volume, "url": url,
    }


def candidates(snapshot, now=None):
    """Normalize current, already-screened quotes without inventing market liquidity."""
    now = now or datetime.now(timezone.utc)
    result = []
    games = {g.get("event"): g for g in snapshot.get("games", [])}
    for g in snapshot.get("sports", {}).get("games", []):
        games.setdefault(g.get("event"), g)

    for item in snapshot.get("opportunities", []):
        game = games.get(item.get("event"), {})
        token = str(item.get("token_id") or "")
        row = opportunity(
            key="clob:" + token, source="International CLOB", event=item.get("event"),
            sport=game.get("sport") or "Basketball",
            league=game.get("league") or "NBA",
            title=item.get("matchup") or game.get("title") or item.get("event"),
            market=item.get("market") or item.get("market_type"),
            side=item.get("side"), phase=item.get("phase"),
            starts=game.get("start_utc"), quote_utc=item.get("quote_utc"),
            probability=item.get("probability"),
            # The break-even probability already reflects conservative fee accounting.
            cost=item.get("break_even_probability"), max_cost=10.0,
            market_type=item.get("market_type"),
            url=("https://polymarket.com/event/" + str(game["slug"]))
            if game.get("slug") else None, now=now)
        if token and row:
            result.append(row)

    for entry in snapshot.get("halftime_paper", {}).get("picks", []):
        row = opportunity(
            key="us-half:" + str(entry.get("event")) + ":" + str(entry.get("side")),
            source="Polymarket US", event=entry.get("event"),
            sport="Basketball" if entry.get("league") in ("NBA", "CBB", "WCBB", "WNBA") else "Football",
            league=entry.get("league") or "Unknown", title=entry.get("title"),
            market="Full-game moneyline", side=entry.get("side"), phase="live",
            starts=None, quote_utc=entry.get("quote_utc"),
            probability=entry.get("probability"), cost=entry.get("cost"),
            max_cost=2.0, market_type="moneyline", url=entry.get("url"), now=now)
        if row:
            result.append(row)

    for scan in snapshot.get("pro_halftime", {}).get("scans", []):
        for game in scan.get("games", []):
            for side, quote in (game.get("quotes") or {}).items():
                if not isinstance(quote, dict):
                    continue
                qty, total = numeric(quote.get("quantity")), numeric(quote.get("total_estimate"))
                price = total / qty if qty and total else None
                row = opportunity(
                    key="us-pro:" + str(game.get("event")) + ":" + str(side),
                    source="Polymarket US", event=game.get("event"),
                    sport="Baseball" if game.get("league") == "mlb" else "Hockey",
                    league=str(game.get("league") or "").upper(),
                    title=game.get("title") or game.get("event"),
                    market="Full-game moneyline", side=quote.get("side") or side,
                    phase="live", starts=None, quote_utc=quote.get("quote_utc"),
                    probability=quote.get("probability"), cost=price, max_cost=total,
                    market_type="moneyline", now=now)
                if row:
                    result.append(row)

    for game in snapshot.get("cs2", {}).get("games", []):
        for side in game.get("sides", []):
            qty, total = numeric(side.get("shares")), numeric(side.get("total_cost"))
            price = total / qty if qty and total else None
            row = opportunity(
                key="us-cs2:" + str(game.get("event")) + ":" + str(side.get("name")),
                source="Polymarket US", event=game.get("event"),
                sport="Esports", league="CS2", title=game.get("title"),
                market="Series winner moneyline", side=side.get("name"),
                phase="live", starts=None, quote_utc=side.get("quote_utc"),
                probability=side.get("probability_low"), cost=price, max_cost=total,
                market_type="moneyline", now=now)
            if row:
                result.append(row)

    # WCBB Anytime has its own automatic paper ledger; do not count those entries
    # as new trades or silently double-count its published performance.
    return sorted({row["key"]: row for row in result}.values(),
                  key=lambda r: (-r["screened_ev"], r["key"]))


@contextmanager
def connect(path=None):
    file = Path(path or database_path())
    file.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(file, timeout=15)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("""CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            opportunity_key TEXT NOT NULL UNIQUE, source TEXT NOT NULL,
            event TEXT NOT NULL, sport TEXT NOT NULL, league TEXT NOT NULL,
            title TEXT NOT NULL, market TEXT NOT NULL, market_type TEXT NOT NULL,
            side TEXT NOT NULL, phase TEXT NOT NULL,
            quote_utc TEXT NOT NULL, opened_utc TEXT NOT NULL,
            probability REAL NOT NULL, screened_probability REAL NOT NULL,
            price REAL NOT NULL, ev REAL NOT NULL,
            stake REAL NOT NULL, kelly_fraction REAL NOT NULL,
            cap_label TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
            payout REAL, realized_pnl REAL, settled_utc TEXT
        )""")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()

def _rows(db):
    return [dict(r) for r in db.execute("SELECT * FROM trades ORDER BY opened_utc DESC, id DESC")]


def summary(rows, starting=STARTING_BANKROLL):
    open_stake = sum(r["stake"] for r in rows if r["status"] == "open")
    settled = [r for r in rows if r["status"] in ("win", "loss")]
    pnl = sum(r["realized_pnl"] for r in rows if r["realized_pnl"] is not None)
    cash = starting + pnl - open_stake
    peak, dd = starting, 0.0
    equity = starting
    for r in sorted((r for r in rows if r["realized_pnl"] is not None),
                    key=lambda r: (r["settled_utc"], r["id"])):
        equity += r["realized_pnl"]
        peak = max(peak, equity)
        if peak:
            dd = max(dd, (peak - equity) / peak)
    settled_stake = sum(r["stake"] for r in settled)
    return {
        "starting_bankroll": starting, "equity_at_cost": starting + pnl,
        "available_cash": max(0.0, cash), "open_stake": open_stake,
        "realized_pnl": pnl, "bankroll_return": pnl / starting,
        "settled_roi": pnl / settled_stake if settled_stake else None,
        "wins": sum(r["status"] == "win" for r in rows),
        "losses": sum(r["status"] == "loss" for r in rows),
        "voids": sum(r["status"] == "void" for r in rows),
        "open": sum(r["status"] == "open" for r in rows),
        "max_realized_drawdown": dd,
        "total_trades": len(rows),
    }


def dashboard(snapshot, path=None):
    with connect(path) as db:
        history = _rows(db)
    return {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "paper_only": True, "fills": "assumed",
        "opportunities": candidates(snapshot),
        "history": history[:500], "stats": summary(history),
        "wcbb_legacy": snapshot.get("wcbb_anytime", {}).get("performance", {}),
        "security": {"remote_write_requires_token": True},
    }


def record(snapshot, key, cap_label="2", min_ev=0, path=None, now=None):
    if cap_label not in ALLOWED_CAPS or str(min_ev) not in ("0", "5"):
        raise PaperError("Invalid risk settings.")
    now = now or datetime.now(timezone.utc)
    selected = next((r for r in candidates(snapshot, now) if r["key"] == key), None)
    if not selected:
        raise PaperError("Opportunity is missing, expired, or no longer positive EV.", 409)
    if selected["screened_ev"] < float(min_ev) / 100:
        raise PaperError("Opportunity falls below the requested EV floor.", 409)
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM trades WHERE opportunity_key=?", (key,)).fetchone():
            raise PaperError("Already recorded this selection; no duplicate paper orders.", 409)
        rows = _rows(db)
        stats = summary(rows)
        equity = stats["equity_at_cost"]
        if equity <= 0:
            raise PaperError("Paper bankroll is exhausted.", 409)
        used = sum(r["stake"] for r in rows
                   if datetime.fromisoformat(r["opened_utc"]).astimezone(EASTERN).date() == now.astimezone(EASTERN).date())
        daily_remaining = max(0, equity * DAILY_CAP - used)
        full_kelly = max(0.0, (selected["screened_probability"] - selected["unit_cost"])
                         / (1 - selected["unit_cost"]))
        quarter = full_kelly * 0.25
        cap = ALLOWED_CAPS[cap_label]
        fraction = min(quarter, cap) if cap is not None else quarter
        stake = min(equity * fraction, stats["available_cash"],
                    daily_remaining, selected["max_quote_cost"])
        stake = math.floor((stake + 1e-9) * 100) / 100
        if stake < 0.01:
            raise PaperError("No spendable bankroll remains within the quote and daily limits.", 409)
        db.execute("""INSERT INTO trades (
            opportunity_key, source, event, sport, league, title, market, market_type,
            side, phase, quote_utc, opened_utc, probability, screened_probability,
            price, ev, stake, kelly_fraction, cap_label, status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open')""", (
            key, selected["source"], selected["event"], selected["sport"],
            selected["league"], selected["title"], selected["market"],
            selected["market_type"], selected["side"], selected["phase"],
            selected["quote_utc"], now.isoformat(),
            selected["probability"], selected["screened_probability"],
            selected["unit_cost"], selected["screened_ev"], stake, fraction,
            cap_label))
        trade_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
    return {"trade_id": trade_id, "stake": stake, "status": "open", "assumed_fill": True}


def settle(trade_id, outcome, path=None, now=None):
    if outcome not in ("win", "loss", "void"):
        raise PaperError("Outcome must be win, loss, or void.")
    now = now or datetime.now(timezone.utc)
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM trades WHERE id=?", (trade_id,)).fetchone()
        if row is None:
            raise PaperError("Paper trade not found.", 404)
        if row["status"] != "open":
            raise PaperError("This trade has already been settled.", 409)
        payout = row["stake"] / row["price"] if outcome == "win" else row["stake"] if outcome == "void" else 0.0
        pnl = payout - row["stake"]
        db.execute("""UPDATE trades SET status=?, payout=?, realized_pnl=?, settled_utc=?
                      WHERE id=? AND status='open'""", (outcome, payout, pnl, now.isoformat(), trade_id))
    return {"trade_id": trade_id, "status": outcome, "payout": payout, "realized_pnl": pnl}


def history_csv(path=None):
    """Export every paper trade, including status, modeled quote and settlement."""
    with connect(path) as db:
        rows = _rows(db)
    fields = [
        "id", "opened_utc", "settled_utc", "source", "event", "sport", "league",
        "title", "market", "market_type", "side", "phase", "quote_utc",
        "probability", "screened_probability", "price", "ev", "stake",
        "kelly_fraction", "cap_label", "status", "payout", "realized_pnl",
        "opportunity_key",
    ]
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
