"""Automatic PAPER-ONLY parallel strategy experiments on fresh Parlay Guard EV quotes.

Never connects to an exchange or places real orders. Each strategy has a separate
$100 virtual wallet and auditable SQLite history. Final score results may be settled automatically when explicitly enabled.
"""
from __future__ import annotations

import csv
import json
import math
import os
from datetime import datetime, timezone
from io import StringIO

from . import paper_ev

BASE = 100.0
DAILY_LIMIT = 0.05
OPEN_LIMIT = 0.20

STRATEGIES = (
    {"id": "all_flat", "label": "All +EV · fixed $2", "description": "Every positive screened EV, $2 fixed stake; no compounding.", "mode": "flat", "min_ev": 0},
    {"id": "all_percent", "label": "All +EV · 1% bankroll", "description": "Every positive screened EV, staking 1% of current equity.", "mode": "percent", "min_ev": 0},
    {"id": "all_kelly_fixed", "label": "All +EV · Kelly fixed base", "description": "Quarter-Kelly against the initial $100 bankroll (2% current-equity safety cap).", "mode": "kelly_initial", "min_ev": 0},
    {"id": "all_kelly", "label": "All +EV · Kelly compounding", "description": "Quarter-Kelly against current equity with a 2% cap per trade.", "mode": "kelly", "min_ev": 0},
    {"id": "ev5_kelly", "label": "EV ≥ 5% · Kelly", "description": "Only screened EV of at least +5%, Quarter-Kelly compounding.", "mode": "kelly", "min_ev": .05},
    {"id": "ev10_kelly", "label": "EV ≥ 10% · Kelly", "description": "Only screened EV of at least +10%, Quarter-Kelly compounding.", "mode": "kelly", "min_ev": .10},
    {"id": "high_both", "label": "High confidence + EV", "description": "Screened win probability ≥ 85% AND screened EV ≥ 15%, Quarter-Kelly.", "mode": "kelly", "min_ev": .15, "min_conf": .85},
    {"id": "tiers_fixed", "label": "Confidence × EV · fixed", "description": "Both confidence and EV determine $0.50/$1/$2/$3 fixed stakes.", "mode": "tier_fixed", "min_ev": 0},
    {"id": "tiers_compound", "label": "Confidence × EV · compounded", "description": "Both confidence and EV determine 0.5%/1%/2%/3% of current equity.", "mode": "tier_percent", "min_ev": 0},
    {"id": "tiers_kelly", "label": "Confidence × EV · weighted Kelly", "description": "Quarter-Kelly scaled by confidence×EV tier, with 0.5%/1%/2%/3% tier caps.", "mode": "tier_kelly", "min_ev": 0},
)
INDEX = {s["id"]: s for s in STRATEGIES}
# Reader-only variant. Never run a second copy in the parallel legacy wallets.
LEGACY_FIVE = dict(INDEX["all_percent"], id="all_percent_5", fraction=.05,
                   trade_limit=.05, label="All +EV · 5% bankroll",
                   description="Positive screened EV with 5% of current equity at cost.")
COLUMNS = (
    "strategy_id", "opportunity_key", "event", "sport", "league", "title",
    "market", "market_type", "side", "source", "phase", "quote_utc", "opened_utc",
    "probability", "screened_probability", "price", "ev", "stake",
    "sizing", "tier", "status", "payout", "realized_pnl", "settled_utc",
    "stake_breakdown",
)


def connect(path=None):
    """Reuse the manual ledger file, without touching its original trades."""
    return paper_ev.connect(path)


def init(db):
    db.execute("""CREATE TABLE IF NOT EXISTS auto_strategy_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        strategy_id TEXT NOT NULL, opportunity_key TEXT NOT NULL,
        event TEXT NOT NULL, sport TEXT NOT NULL, league TEXT NOT NULL,
        title TEXT NOT NULL, market TEXT NOT NULL, market_type TEXT NOT NULL,
        side TEXT NOT NULL, source TEXT NOT NULL, phase TEXT NOT NULL,
        quote_utc TEXT NOT NULL, opened_utc TEXT NOT NULL,
        probability REAL NOT NULL, screened_probability REAL NOT NULL,
        price REAL NOT NULL, ev REAL NOT NULL, stake REAL NOT NULL,
        sizing TEXT NOT NULL, tier TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
        payout REAL, realized_pnl REAL, settled_utc TEXT, stake_breakdown TEXT,
        UNIQUE(strategy_id, opportunity_key)
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS auto_strategy_by_date ON auto_strategy_trades(strategy_id, opened_utc)")
    db.execute("""CREATE TABLE IF NOT EXISTS auto_strategy_settings (
        id INTEGER PRIMARY KEY CHECK(id=1), enabled INTEGER NOT NULL DEFAULT 1,
        last_scan_utc TEXT, last_candidates INTEGER NOT NULL DEFAULT 0,
        last_inserted INTEGER NOT NULL DEFAULT 0, last_error TEXT
    )""")
    db.execute("INSERT OR IGNORE INTO auto_strategy_settings(id, enabled) VALUES (1,1)")
    # The write above serializes this migration even for callers without BEGIN IMMEDIATE.
    if not any(col["name"] == "stake_breakdown" for col in db.execute(
            "PRAGMA table_info(auto_strategy_trades)")):
        db.execute("ALTER TABLE auto_strategy_trades ADD COLUMN stake_breakdown TEXT")


def tier(row):
    """The two conditions are conjunctive: BOTH model confidence and EV qualify."""
    p, ev = row["screened_probability"], row["screened_ev"]
    if p + 1e-12 >= .90 and ev + 1e-12 >= .25:
        return "elite", 3
    if p + 1e-12 >= .80 and ev + 1e-12 >= .15:
        return "high", 2
    if p + 1e-12 >= .65 and ev + 1e-12 >= .05:
        return "medium", 1
    return "low", 0


def eligible(strategy, row):
    return (row["screened_ev"] > 0
            and row["screened_ev"] + 1e-12 >= strategy["min_ev"]
            and row["screened_probability"] + 1e-12 >= strategy.get("min_conf", 0))


def stake_size(strategy, row, equity):
    """Proposed paper stake before daily/position/quote-depth limits."""
    sizing = proposed_stake(strategy, row, equity)
    return sizing["proposed"], sizing["tier"]


def proposed_stake(strategy, row, equity):
    if not eligible(strategy, row) or equity <= 0:
        return {"proposed": 0.0, "tier": "none"}
    level, index = tier(row)
    mode = strategy["mode"]
    p, cost = row["screened_probability"], row["unit_cost"]
    full = max(0, (p - cost) / (1 - cost))
    quarter = .25 * full
    weight = 1.
    basis = equity
    profile_cap = None
    if mode == "flat":
        raw = 2.0
    elif mode == "percent":
        raw = equity * strategy.get("fraction", .01)
    elif mode == "kelly_initial":
        basis = BASE
        raw = quarter * basis
        profile_cap = .02 * min(BASE, equity)
    elif mode == "kelly":
        raw = quarter * equity
        profile_cap = .02 * equity
    elif mode == "tier_fixed":
        raw = (.50, 1., 2., 3.)[index]
    elif mode == "tier_percent":
        raw = (.005, .01, .02, .03)[index] * equity
    elif mode == "tier_kelly":
        weight = (.10, .25, .50, .75)[index]
        raw = quarter * weight * equity
        profile_cap = (.005, .01, .02, .03)[index] * equity
    else:
        raise ValueError("Unsupported paper strategy")
    trade_cap = equity * strategy.get("trade_limit", .03)
    return {"tier": level, "mode": mode, "kelly_full": full, "kelly_quarter": quarter,
            "kelly_weight": weight, "bankroll_basis": basis, "before_caps": raw,
            "profile_cap": profile_cap, "global_cap": trade_cap,
            "proposed": min(raw, trade_cap, profile_cap if profile_cap is not None else raw)}


def stake_breakdown(strategy, row, equity, cash, used_today, open_cost):
    sizing = proposed_stake(strategy, row, equity)
    limits = {
        "profile sizing": sizing["proposed"],
        "available cash": max(0., cash),
        "daily budget remaining": max(0., DAILY_LIMIT * equity - used_today),
        "open exposure remaining": max(0., OPEN_LIMIT * equity - open_cost),
        "quote cap": row["max_quote_cost"],
    }
    maximum = min(limits.values())
    return {**sizing, "model_probability": row["probability"],
            "screened_probability": row["screened_probability"], "unit_cost": row["unit_cost"],
            "screened_ev": row["screened_ev"], "equity_at_cost": equity,
            "used_today": used_today, "open_cost": open_cost, "limits": limits,
            "binding_limits": [key for key, value in limits.items()
                               if math.isclose(value, maximum, rel_tol=0, abs_tol=1e-9)],
            "before_rounding": maximum, "stake": math.floor((maximum + 1e-9) * 100) / 100}


def _by_strategy(db, strategy_id):
    return [dict(row) for row in db.execute(
        "SELECT * FROM auto_strategy_trades WHERE strategy_id=? ORDER BY opened_utc DESC, id DESC",
        (strategy_id,))]


def _metrics(rows):
    settled = [r for r in rows if r["status"] in ("win", "loss", "half")]
    open_cost = sum(r["stake"] for r in rows if r["status"] == "open")
    realized = sum(r["realized_pnl"] or 0. for r in rows)
    equity = BASE + realized
    invested = sum(r["stake"] for r in settled)
    peak, running, drawdown = BASE, BASE, 0.
    for r in sorted((r for r in rows if r["realized_pnl"] is not None),
                    key=lambda r: (r["settled_utc"], r["id"])):
        running += r["realized_pnl"]
        peak = max(peak, running)
        if peak > 0:
            drawdown = max(drawdown, (peak - running) / peak)
    return {
        "starting_bankroll": BASE, "equity_at_cost": equity,
        "available_cash": max(0., equity - open_cost),
        "open_stake": open_cost, "open_exposure_pct": open_cost / equity if equity > 0 else 0,
        "realized_pnl": realized, "bankroll_return": realized / BASE,
        "settled_roi": realized / invested if invested else None,
        "settled_stake": invested, "max_realized_drawdown": drawdown,
        "wins": sum(r["status"] == "win" for r in rows),
        "losses": sum(r["status"] == "loss" for r in rows),
        "halves": sum(r["status"] == "half" for r in rows),
        "voids": sum(r["status"] == "void" for r in rows),
        "open": sum(r["status"] == "open" for r in rows),
        "total_trades": len(rows),
    }


def _day_stake(rows, now):
    date = now.astimezone(paper_ev.EASTERN).date()
    return sum(r["stake"] for r in rows
               if paper_ev.timestamp(r["opened_utc"]).astimezone(paper_ev.EASTERN).date() == date)


def tick(snapshot, path=None, now=None, *, exclude_reader=False):
    """Record each currently available distinct positive-EV pick once per strategy.

    Independent simulated wallets; one transaction atomically covers all strategies.
    No exchange clients or network calls. Data must already be fresh and modeled.
    """
    now = now or datetime.now(timezone.utc)
    candidates = paper_ev.candidates(snapshot, now)
    if exclude_reader:
        covered = {g["event"] for g in snapshot.get("sports", {}).get("games", [])
                   if g.get("college") == "mbb" or g.get("pro") == "nfl"}
        candidates = [r for r in candidates if r["event"] not in covered and
                      r["league"].upper() not in ("NBA","NFL","WCBB","CBB","MBB","NCAAB","NCAAW","COLLEGE BASKETBALL")]
    opportunities = sorted(candidates,
                           key=lambda r: (r["quote_utc"], r["key"]))
    inserted = 0
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        init(db)
        setting = db.execute("SELECT enabled FROM auto_strategy_settings WHERE id=1").fetchone()
        if setting["enabled"]:
            for s in STRATEGIES:
                rows = _by_strategy(db, s["id"])
                existing = {r["opportunity_key"] for r in rows}
                stats = _metrics(rows)
                equity = stats["equity_at_cost"]
                cash = stats["available_cash"]
                used_today = _day_stake(rows, now)
                open_cost = stats["open_stake"]
                for row in opportunities:
                    if row["key"] in existing or not eligible(s, row):
                        continue
                    breakdown = stake_breakdown(s, row, equity, cash, used_today, open_cost)
                    stake = breakdown["stake"]
                    if stake < .01:
                        continue
                    db.execute("""INSERT INTO auto_strategy_trades (
                        strategy_id, opportunity_key, event, sport, league, title, market,
                        market_type, side, source, phase, quote_utc, opened_utc,
                        probability, screened_probability, price, ev, stake,
                        sizing, tier, stake_breakdown, status
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'open')""",
                        (s["id"], row["key"], row["event"], row["sport"], row["league"],
                         row["title"], row["market"], row["market_type"], row["side"],
                         row["source"], row["phase"], row["quote_utc"], now.isoformat(),
                         row["probability"], row["screened_probability"], row["unit_cost"],
                         row["screened_ev"], stake, s["mode"], breakdown["tier"],
                         json.dumps(breakdown)))
                    inserted += 1
                    existing.add(row["key"])
                    used_today += stake
                    open_cost += stake
                    cash -= stake
        db.execute("""UPDATE auto_strategy_settings SET last_scan_utc=?, last_candidates=?,
                   last_inserted=?, last_error=NULL WHERE id=1""",
                   (now.isoformat(), len(opportunities), inserted))
    return {"paper_only": True, "candidates": len(opportunities), "inserted": inserted,
            "timestamp": now.isoformat()}


def status_error(error, path=None):
    with connect(path) as db:
        init(db)
        db.execute("UPDATE auto_strategy_settings SET last_error=? WHERE id=1",
                   (str(error)[:250],))


def enabled(path=None):
    with connect(path) as db:
        init(db)
        return bool(db.execute("SELECT enabled FROM auto_strategy_settings WHERE id=1").fetchone()[0])


def set_enabled(value, path=None):
    if type(value) is not bool:
        raise paper_ev.PaperError("enabled must be a boolean")
    with connect(path) as db:
        init(db)
        db.execute("UPDATE auto_strategy_settings SET enabled=? WHERE id=1", (int(value),))
    return {"enabled": value, "paper_only": True}


def settle(selection_id, outcome, path=None, now=None):
    """One independently confirmed selection result settles matching strategy copies."""
    if outcome not in ("win", "loss", "void", "half"):
        raise paper_ev.PaperError("Invalid outcome. Use win/loss/void/half.")
    now = now or datetime.now(timezone.utc)
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        init(db)
        picked = db.execute("SELECT opportunity_key FROM auto_strategy_trades WHERE id=?",
                            (selection_id,)).fetchone()
        if not picked:
            raise paper_ev.PaperError("Unknown strategy paper trade.", 404)
        rows = [dict(r) for r in db.execute(
            "SELECT * FROM auto_strategy_trades WHERE opportunity_key=? AND status='open'",
            (picked["opportunity_key"],))]
        if not rows:
            raise paper_ev.PaperError("This selection has already been settled.", 409)
        for row in rows:
            payout = (row["stake"] if outcome == "void" else
                      (row["stake"] / row["price"]) * {"win": 1., "loss": 0., "half": .5}.get(outcome, 0))
            db.execute("""UPDATE auto_strategy_trades SET status=?, payout=?,
                          realized_pnl=?, settled_utc=? WHERE id=? AND status='open'""",
                       (outcome, payout, payout - row["stake"], now.isoformat(), row["id"]))
    return {"paper_only": True, "settled_count": len(rows), "outcome": outcome,
            "total_realized_pnl": sum((r["stake"] if outcome == "void" else
                                     (r["stake"] / r["price"]) * {"win": 1., "loss": 0., "half": .5}.get(outcome, 0))
                                     - r["stake"] for r in rows)}


def dashboard(strategy_id="all_kelly", path=None):
    if strategy_id not in INDEX:
        raise paper_ev.PaperError("Unknown paper strategy.", 404)
    with connect(path) as db:
        init(db)
        setting = dict(db.execute("SELECT * FROM auto_strategy_settings WHERE id=1").fetchone())
        balances = {}
        for s in STRATEGIES:
            balances[s["id"]] = _metrics(_by_strategy(db, s["id"]))
        rows = _by_strategy(db, strategy_id)
    sports = {}
    for league in sorted({r["league"] for r in rows}):
        sample = [r for r in rows if r["league"] == league]
        invested = sum(r["stake"] for r in sample if r["status"] in ("win", "loss", "half"))
        gain = sum(r["realized_pnl"] or 0 for r in sample)
        sports[league] = {
            "trades": len(sample), "settled": sum(r["status"] in ("win", "loss", "half") for r in sample),
            "net_pnl": gain, "settled_roi": gain / invested if invested else None,
        }
    # A separate worker settles qualifying finished scores; independent of
    # whether automatic entry recording has been paused.
    from . import paper_auto_settlement
    auto_results = paper_auto_settlement.status(path)
    for row in rows[:300]:
        if row["stake_breakdown"]:
            row["stake_breakdown"] = json.loads(row["stake_breakdown"])
    return {
        "auto_settlement_configured": os.getenv("PG_PAPER_AUTO_SETTLE") == "1",
        "auto_settlement": auto_results,
        "paper_only": True, "autocapture_configured": os.getenv("PG_AUTO_PAPER_STRATEGIES") == "1",
        "enabled": bool(setting["enabled"]), "last_scan_utc": setting["last_scan_utc"],
        "last_candidates": setting["last_candidates"], "last_inserted": setting["last_inserted"],
        "last_error": setting["last_error"], "strategies": list(STRATEGIES),
        "stats": balances, "selected": strategy_id, "history": rows[:300],
        "by_sport": sports,
    }


def csv_export(path=None):
    with connect(path) as db:
        init(db)
        rows = [dict(r) for r in db.execute(
            "SELECT * FROM auto_strategy_trades ORDER BY opened_utc DESC, id DESC")]
    output = StringIO()
    fields = ("id",) + COLUMNS
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()

