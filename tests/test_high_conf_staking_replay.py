"""Tests use synthetic journal rows, not pretend historical Polymarket performance."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import sqlite3

import pytest
from research import high_conf_staking_replay as bt


def trade(key, *, when="2026-11-10T14:00:00+00:00",
          price=.60, p=.90, ev=.50, status="win", resolved="2026-11-11T02:00:00+00:00",
          strategy="high_both", source="Polymarket US"):
    return {
        "opportunity_key":key, "source":source,
        "strategy_id":strategy, "league":"CBB",
        "title":"Team A vs. Team B", "event":"cbb-a-b-2026-11-10",
        "market":"Spread: Team A (-3.5)", "market_type":"spreads",
        "side":"Team A", "opened_utc":when, "quote_utc":when,
        "status":status,"settled_utc":resolved if status!="open" else None,
        "screened_probability":p,"ev":ev,"price":price,
    }


def test_replay_deduplicates_strategy_wallet_copies():
    rows=[trade("market-a",strategy=strategy) for strategy in ("all_flat","high_both","tiers_kelly")]
    selected,audit=bt.prepare_signals(rows)
    assert len(selected)==1
    assert selected[0]["copies"]==3
    assert audit["qualifying_unique_signals"]==1
    assert bt.replay(selected,"fixed")["entered"]==1


def test_five_dollar_vs_percent_vs_two_percent_kelly_cap():
    signals,_=bt.prepare_signals([trade("a")])
    choices = {
        "fixed":5.0,
        "percent_1":1.0,
        "percent_2":2.0,
        "percent_5":5.0,
        "kelly":5.0,       # 18.75% Kelly clipped by shared 5% DAILY cap
        "kelly_2":2.0,     # existing High Confidence + EV cap
    }
    for method,stake in choices.items():
        result=bt.replay(signals,method)
        assert result["entered"]==1
        assert result["settled"]==1
        assert result["rows"][0]["stake"]==pytest.approx(stake)
        assert result["realized_pnl"]==pytest.approx(round(stake*(1/.6-1),2))
    assert bt.replay(signals,"fixed")["settled_roi_pct"]==pytest.approx(66.67,abs=.01)


def test_same_day_daily_limit_blocks_second_five_dollar_stake():
    rows=[trade("a",status="open"),
          trade("b",when="2026-11-10T15:00:00+00:00",status="open")]
    signals,_=bt.prepare_signals(rows)
    flat=bt.replay(signals,"fixed")
    percent=bt.replay(signals,"percent_2")
    assert flat["entered"]==1 and flat["open_risk"]==5
    assert percent["entered"]==2 and percent["open_risk"]==4
    assert flat["settled"]==0 and flat["settled_roi_pct"] is None


def test_settlement_changes_next_day_equity_but_open_positions_do_not():
    rows=[trade("a",when="2026-11-10T14:00:00+00:00",
                resolved="2026-11-11T02:00:00+00:00"),
          trade("b",when="2026-11-11T15:00:00+00:00",status="open")]
    signals,_=bt.prepare_signals(rows)
    result=bt.replay(signals,"percent_5")
    assert result["entered"]==2
    # After first winner: equity=103.3333, next daily allowance 5.16667.
    assert result["rows"][1]["stake"]==5.16
    assert result["open"]==1
    assert result["settled"]==1
    assert result["realized_pnl"]==pytest.approx(3.33)
    assert result["equity_at_cost"]==pytest.approx(103.33)
    assert result["cash_available"]==pytest.approx(98.17)


def test_void_and_half_and_loss_are_graded_correctly():
    assert bt.per_trade_pnl(5,.6,"win")==pytest.approx(3.333333333)
    assert bt.per_trade_pnl(5,.6,"loss")==-5
    assert bt.per_trade_pnl(5,.6,"void")==0
    assert bt.per_trade_pnl(5,.6,"half")==pytest.approx(-.83333333333)
    assert bt.per_trade_pnl(5,.6,"open") is None


def test_low_confidence_and_low_ev_not_included():
    rows=[trade("lowp",p=.84,ev=.50),
          trade("lowev",p=.92,ev=.14),
          trade("ok",p=.86,ev=.18)]
    signals,audit=bt.prepare_signals(rows)
    assert [x["opportunity_key"] for x in signals]==["ok"]
    assert audit["did_not_meet_both_high_conf_thresholds"]==2


def test_outside_window_and_unsettled_do_not_fabricate_returns():
    rows=[trade("old",when="2026-10-31T18:00:00+00:00"),
          trade("pending",when="2026-12-04T18:00:00+00:00",status="open")]
    signals,audit=bt.prepare_signals(rows)
    assert len(signals)==1
    assert signals[0]["outcome"]=="open"
    _,_,summary,_=bt.report(rows)
    fixed=next(x for x in summary if x["venue"].startswith("COMBINED") and x["method_slug"]=="fixed_5")
    assert fixed["entered"]==1 and fixed["settled"]==0
    assert fixed["settled_roi_pct"] is None
    assert fixed["realized_pnl"]==0


def test_conflicting_strategy_results_cause_exclusion():
    signals,audit=bt.prepare_signals([trade("a",status="win"),trade("a",status="loss")])
    assert not signals
    assert audit["conflicting_settlements"]==1


def test_venue_kept_separate_and_no_implicit_currency_conversion():
    rows=[trade("us",source="Polymarket US"),
          trade("intl",source="International CLOB")]
    signals,_=bt.prepare_signals(rows)
    us=bt.replay(signals,"fixed",venue="Polymarket US")
    intl=bt.replay(signals,"fixed",venue="Polymarket.com")
    assert us["observed_qualifying_signals"]==1
    assert intl["observed_qualifying_signals"]==1
    assert bt.replay(signals,"fixed")["observed_qualifying_signals"]==2


def test_missing_db_does_not_create_empty_file_or_fabricated_backtest(tmp_path):
    path=tmp_path/"missing.sqlite"
    rows,source=bt.read_source(db=path)
    assert rows==[] and source=="missing_local_paper_ledger"
    assert not path.exists()
    _,audit,summary,_=bt.report(rows)
    assert audit["qualifying_unique_signals"]==0
    assert all(x["settled_roi_pct"] is None for x in summary)
    assert all(x["entered"]==0 for x in summary)


def test_csv_export_inputs(tmp_path):
    file=tmp_path/"all_strategies.csv"
    with file.open("w",newline="",encoding="utf-8") as fd:
        w=csv.DictWriter(fd,fieldnames=list(trade("abc").keys()))
        w.writeheader();w.writerow(trade("abc"))
    rows,status=bt.read_source(csv_file=file)
    assert status=="auto_strategy_csv"
    signals,_=bt.prepare_signals(rows)
    assert len(signals)==1
    assert signals[0]["screened_ev"]==pytest.approx(.5)


def test_sqlite_readonly_source(tmp_path):
    path=tmp_path/"paper.sqlite3"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE auto_strategy_trades (
            opportunity_key TEXT, strategy_id TEXT, source TEXT,
            opened_utc TEXT,quote_utc TEXT,settled_utc TEXT,
            status TEXT, screened_probability REAL,price REAL,ev REAL,
            league TEXT,title TEXT,event TEXT,market TEXT,market_type TEXT,side TEXT)""")
        x=trade("sql")
        keys=list(x)
        conn.execute("INSERT INTO auto_strategy_trades ("+",".join(keys)+") VALUES ("+",".join("?" for k in keys)+")",
                     [x[k] for k in keys])
    rows,source=bt.read_source(db=path)
    assert source=="local_auto_strategy_ledger" and len(rows)==1
    assert bt.prepare_signals(rows)[1]["qualifying_unique_signals"]==1
