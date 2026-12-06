"""Replay High Confidence + EV paper signals with alternative stake methods.

Uses actual recorded Parlay Guard Polymarket signal entries and settled outcomes.
Does NOT reconstruct unrecorded dates/quotes, historical order-book liquidity,
genuine fills or independent last-month strategy opportunities.
A comparison restricted to existing journaled signals is affected by the
original ten strategies' wallet caps and when the laptop was online.

Source: local data/paper_trades/all_sports_ev.sqlite3 or CSV exported from
/paper-ev -> Export all strategy trades CSV.
Output: per-strategy and per-venue CSVs, unique signals, audit JSON.

Example:
  python -m research.high_conf_staking_replay --from 2026-11-05 --to 2026-12-04
  python -m research.high_conf_staking_replay --csv parlay_guard_strategy_paper_history.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
STARTING = 100.0
MIN_PROB = 0.85
MIN_EV = 0.15
DAILY = 0.05
OPEN = 0.20
SETTLED = {"win", "loss", "void", "half"}
VALID_SOURCE = {"International CLOB": "Polymarket.com",
                "Polymarket US": "Polymarket US"}
METHODS = (
    ("fixed_5", "Fixed $5", "fixed"),
    ("percent_1", "1% current bankroll", "percent_1"),
    ("percent_2", "2% current bankroll", "percent_2"),
    ("percent_5", "5% current bankroll", "percent_5"),
    ("quarter_kelly", "Quarter-Kelly (uncapped fraction)", "kelly"),
    ("quarter_kelly_2pct", "Current High Confidence + EV: Kelly max 2%", "kelly_2"),
)
DEFAULT_START = date(2026,11,5)
DEFAULT_END = date(2026,12,4)


def when(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else None
    try:
        t = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None


def num(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError, OverflowError):
        return None


def read_source(db=None, csv_file=None):
    """Return rows without ever changing the local paper database."""
    if csv_file:
        with open(csv_file, newline="", encoding="utf-8-sig") as fd:
            return list(csv.DictReader(fd)), "auto_strategy_csv"
    path = Path(db or os.environ.get("PG_PAPER_EV_DB", "data/paper_trades/all_sports_ev.sqlite3"))
    if not path.is_file():
        return [], "missing_local_paper_ledger"
    # Read-only URI: never create a database or settle original trades.
    uri = path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='auto_strategy_trades'"
        ).fetchone()
        if not exists:
            return [], "auto_strategy_table_absent"
        return [dict(r) for r in conn.execute("SELECT * FROM auto_strategy_trades")], "local_auto_strategy_ledger"


def prepare_signals(rows, start=DEFAULT_START, end=DEFAULT_END):
    """Select unique recorded eligible contracts; do not double-count wallets."""
    chosen = {}
    reasons = collections.Counter()
    groups = collections.defaultdict(list)
    for row in rows:
        source = str(row.get("source") or "").strip()
        if source not in VALID_SOURCE:
            reasons["other_or_missing_exchange"] += 1
            continue
        opened = when(row.get("opened_utc"))
        if opened is None:
            reasons["missing_opened_timestamp"] += 1
            continue
        dt = opened.astimezone(ET).date()
        if dt < start or dt > end:
            reasons["outside_window"] += 1
            continue
        key = str(row.get("opportunity_key") or "").strip()
        if not key:
            reasons["missing_contract_key"] += 1
            continue
        groups[(source, key)].append((row, opened))
    reasons["rows_within_window"] = sum(len(items) for items in groups.values())
    reasons["distinct_market_sides"] = len(groups)
    for group, entries in groups.items():
        accepted = []
        results = set()
        timestamps = []
        for row, opened in entries:
            outcome = str(row.get("status") or "open").lower()
            if outcome in SETTLED:
                results.add(outcome)
                t = when(row.get("settled_utc"))
                if t:
                    timestamps.append(t)
            p, c, ev = (num(row.get(col)) for col in ("screened_probability", "price", "ev"))
            if p is None or c is None or ev is None or not 0 < c < 1:
                continue
            if p >= MIN_PROB and ev >= MIN_EV and ev > 0:
                accepted.append((opened, row, p, c, ev))
        if len(results) > 1:
            reasons["conflicting_settlements"] += 1
            continue
        if not accepted:
            reasons["did_not_meet_both_high_conf_thresholds"] += 1
            continue
        # The earliest AVAILABLE eligible observation: no future line shopping.
        accepted.sort(key=lambda entry: (entry[0], str(entry[1].get("strategy_id") or "")))
        opened, selected, p, c, ev = accepted[0]
        outcome = next(iter(results)) if results else "open"
        settled_at = min(timestamps) if timestamps else None
        if outcome in SETTLED and (settled_at is None or settled_at < opened):
            reasons["missing_or_invalid_settlement_time"] += 1
            continue
        quote = when(selected.get("quote_utc"))
        if quote and quote > opened:
            if (quote - opened).total_seconds() > 6:
                reasons["quote_after_entry"] += 1
                continue
        chosen[group] = {
            "source": group[0], "venue": VALID_SOURCE[group[0]],
            "opportunity_key": group[1],
            "league": selected.get("league") or "",
            "event": selected.get("event") or "",
            "title": selected.get("title") or "",
            "market": selected.get("market") or "",
            "market_type": selected.get("market_type") or "",
            "side": selected.get("side") or "",
            "opened_utc": opened,
            "quoted_utc": quote,
            "screened_probability": p, "price": c, "screened_ev": ev,
            "outcome": outcome, "settled_utc": settled_at,
            "copies": len(entries),
            "eligible_copies": len(accepted),
        }
    signals = sorted(chosen.values(), key=lambda row: (row["opened_utc"], row["opportunity_key"]))
    reasons["qualifying_unique_signals"] = len(signals)
    reasons["unique_signals_with_known_outcome"] = sum(s["outcome"] in SETTLED for s in signals)
    reasons["unique_signals_still_open"] = sum(s["outcome"] == "open" for s in signals)
    return signals, dict(reasons)


def proposed(method, trade, equity):
    p, c = trade["screened_probability"], trade["price"]
    fraction = 0.25 * max(0.0, (p-c)/(1-c))
    if method == "fixed":
        return 5.0
    if method.startswith("percent_"):
        return equity * float(method.split("_")[1]) / 100.0
    if method == "kelly":
        return fraction * equity
    if method == "kelly_2":
        return min(0.02, fraction) * equity
    raise ValueError("Unknown staking method " + method)


def per_trade_pnl(stake, price, outcome):
    if outcome == "win":
        return stake * (1.0/price - 1.0)
    if outcome == "loss":
        return -stake
    if outcome == "void":
        return 0.0
    if outcome == "half":
        return stake * (0.5/price - 1.0)
    return None


def replay(signals, method, *, bankroll=STARTING, daily_limit=DAILY,
           open_limit=OPEN, venue=None):
    """Replay *entry and recorded settlement times* with one $100 wallet.

    Same five-percent daily and twenty-percent open exposure limits for every
    stake rule. Fixed $5 is not silently clipped to the app's existing 3%
    per-trade ceiling; otherwise the $5 comparison wouldn't actually be $5.
    Quote liquidity is not archived, so the ability to buy larger stakes is
    not verified. No borrowing and all stake amounts round down to cents.
    """
    selected = [s for s in signals if venue in (None, s["venue"])]
    events = []
    for i, s in enumerate(selected):
        events.append((s["opened_utc"], 1, i))
        if s["outcome"] in SETTLED and s["settled_utc"] is not None:
            events.append((s["settled_utc"], 0, i))
    events.sort()
    open_positions = {}
    daily_used = collections.defaultdict(float)
    realized = 0.0
    settled_cost = 0.0
    wins = losses = voids = halves = 0
    skipped = collections.Counter()
    actions = []
    total_invested = 0.0
    highest = bankroll
    max_drawdown = 0.0
    for instant, kind, idx in events:
        s = selected[idx]
        key = s["opportunity_key"]
        equity = bankroll + realized
        open_risk = sum(p["stake"] for p in open_positions.values())
        if kind == 0:
            if idx not in open_positions:
                continue
            position = open_positions.pop(idx)
            gain = per_trade_pnl(position["stake"], s["price"], s["outcome"])
            realized += gain
            settled_cost += position["stake"] if s["outcome"] != "void" else 0.0
            if s["outcome"] == "win":
                wins += 1
            elif s["outcome"] == "loss":
                losses += 1
            elif s["outcome"] == "void":
                voids += 1
            elif s["outcome"] == "half":
                halves += 1
            highest = max(highest, bankroll + realized)
            if highest > 0:
                max_drawdown = max(max_drawdown, (highest-(bankroll+realized))/highest)
            position.update({"realized_pnl":gain, "settled_utc":instant.isoformat(),
                             "outcome":s["outcome"]})
            continue

        day = instant.astimezone(ET).date()
        cash = max(0.0, equity-open_risk)
        remain_daily = max(0.0, daily_limit * equity - daily_used[day])
        remain_open = max(0.0, open_limit * equity - open_risk)
        nominal = proposed(method, s, equity)
        actual = min(nominal, cash, remain_daily, remain_open)
        actual = math.floor(max(0.0, actual) * 100.0 + 1e-9)/100.0
        if actual < 0.01:
            skipped["risk_or_liquidity_limit"] += 1
            continue
        daily_used[day] += actual
        total_invested += actual
        position = {
            "venue":s["venue"], "opportunity_key":key,"league":s["league"],
            "opened_utc":instant.isoformat(),"side":s["side"],
            "market":s["market"],
            "model_probability":round(s["screened_probability"],6),
            "ev":round(s["screened_ev"],6),
            "effective_unit_cost":round(s["price"],6),
            "nominal_stake":round(nominal,4), "stake":actual,
            "outcome":"open","realized_pnl":None,"settled_utc":None,
        }
        open_positions[idx] = position
        actions.append(position)
    net = bankroll + realized
    outstanding = sum(p["stake"] for p in open_positions.values())
    observed_settled = wins+losses+voids+halves
    settled_roi = realized/settled_cost if settled_cost>0 else None
    return dict(
        observed_qualifying_signals=len(selected),
        entered=len(actions), skipped=dict(skipped),
        settled=observed_settled, wins=wins, losses=losses, voids=voids, halves=halves,
        open=len(open_positions), open_risk=round(outstanding,2),
        total_entered_stake=round(total_invested,2),
        settled_nonvoid_stake=round(settled_cost,2),
        realized_pnl=round(realized,2),
        settled_roi_pct=round(100*settled_roi,2) if settled_roi is not None else None,
        initial_bankroll=bankroll,
        equity_at_cost=round(net,2), cash_available=round(max(0.0,net-outstanding),2),
        bankroll_return_pct=round(100*realized/bankroll,2),
        max_settled_drawdown_pct=round(100*max_drawdown,2),
        rows=actions,
    )


def report(rows, *, start=DEFAULT_START,end=DEFAULT_END,bankroll=STARTING):
    signals, audit=prepare_signals(rows,start,end)
    out=[]
    actions=[]
    for venue in (None,"Polymarket US","Polymarket.com"):
        for slug,label,method in METHODS:
            result=replay(signals,method,bankroll=bankroll,venue=venue)
            row={
                "venue":venue or "COMBINED (two separate exchanges, hypothetical)",
                "method":label,"method_slug":slug,
                **{k:v for k,v in result.items() if k!="rows"}
            }
            if result["settled"]==0:
                row["settled_roi_pct"]=None
                row["realized_pnl"]=None if result["entered"]==0 else row["realized_pnl"]
            out.append(row)
            for item in result["rows"]:
                actions.append({**item,"method_slug":slug,
                                "method":label,"report_venue":venue or "COMBINED"})
    return signals,audit,out,actions


def write_csv(path,rows,headers=None):
    if not headers:
        headers=list(rows[0]) if rows else []
    with path.open("w",newline="",encoding="utf-8") as stream:
        w=csv.DictWriter(stream,fieldnames=headers,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def printable_signals(signals):
    return [
        {**{k:(v.isoformat() if isinstance(v,datetime) else v) for k,v in x.items()}}
        for x in signals
    ]


def main(args=None):
    parser=argparse.ArgumentParser(description="Replay Polymarket High Confidence + EV stake sizing from existing Parlay Guard paper records.")
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--db",type=Path,help="Parlay Guard local SQLite ledger")
    source.add_argument("--csv",type=Path,help="All strategy trades CSV export")
    parser.add_argument("--from",dest="start",type=date.fromisoformat,default=DEFAULT_START)
    parser.add_argument("--to",dest="end",type=date.fromisoformat,default=DEFAULT_END)
    parser.add_argument("--bankroll",type=float,default=STARTING)
    parser.add_argument("--out",type=Path,default=Path("data/paper_trades/high_conf_staking_report"))
    options=parser.parse_args(args)
    if options.start>options.end:
        parser.error("--from must not be after --to")
    if not (0<options.bankroll<1_000_000):
        parser.error("starting bankroll must be positive and below $1M")
    rows,source_status=read_source(options.db,options.csv)
    signals,audit,summary,actions=report(rows,start=options.start,
                                          end=options.end,bankroll=options.bankroll)
    options.out.mkdir(parents=True,exist_ok=True)
    write_csv(options.out/"strategies.csv",summary)
    write_csv(options.out/"unique_qualifying_signals.csv",printable_signals(signals),
              ["venue","opportunity_key","league","event","title","market","market_type",
               "side","opened_utc","quoted_utc","screened_probability","price",
               "screened_ev","outcome","settled_utc","copies","eligible_copies"])
    write_csv(options.out/"replayed_orders.csv",actions)
    metadata={
        "window_et":[str(options.start),str(options.end)],
        "starting_bankroll":options.bankroll,
        "signal_source":source_status,
        "input_rows":len(rows),
        "source_coverage":"Real Parlay Guard journal entries only, NOT full Polymarket history",
        "eligibility":"p after 5pp haircut >=85% AND screened EV >=15%",
        "markets":"Both Polymarket.com International CLOB and Polymarket US included; separately reported",
        "wallet_simulation":"Each strategy independent; no borrowing; chronological opens and recorded settlements; 5% daily new stake limit, 20% open exposure limit; cent rounding",
        "fixed_5_specific":"Intentionally does not apply existing 3% max per-wager stake, which would defeat the user's requested fixed $5 example. Other two common caps still apply.",
        "quarter_kelly":"0.25*max(0,(p-price)/(1-price)) of current equity; one method with 2% single-wager cap and one uncapped before common daily/open caps",
        "known_caveats":["Signals missing when laptop offline or original wallet capped are absent",
          "Same market can be recorded in multiple auto portfolios; only one signal counted",
          "Recorded estimated share cost is not a verifiable historical executable ask or fill for a $5 hypothetical order",
          "No archived market depth to enforce quote liquidity at different hypothetical sizes",
          "As-of-file unresolved outcomes not counted as losses",
          "Score-derived outcomes may not match eventual official Polymarket settlement",
          "Market selection and signal entry times depend on original strategy runner"],
        "audit":audit,
        "status":"NO_HISTORICAL_DATA" if not signals
                 else "ZERO_SETTLED_SIGNALS" if not any(s["outcome"] in SETTLED for s in signals)
                 else "RECORDED_SIGNALS_REPLAYED",
    }
    (options.out/"audit.json").write_text(json.dumps(metadata,indent=2,default=str),encoding="utf-8")
    print(json.dumps({"status":metadata["status"],
                      "input_rows":len(rows),
                      "qualifying_signals":len(signals),
                      "settled_signal_outcomes":audit["unique_signals_with_known_outcome"],
                      "window":metadata["window_et"],
                      "output_directory":str(options.out)},indent=2))
    for row in summary:
        if row["venue"].startswith("COMBINED"):
            print(row["method"],"entered",row["entered"],"settled",row["settled"],
                  "P&L",row["realized_pnl"],"ROI",row["settled_roi_pct"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
