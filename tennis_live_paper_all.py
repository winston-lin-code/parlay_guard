#!/usr/bin/env python3
"""Live-signal PAPER-ONLY tester for previously validated third-set first-break rules.

No exchange API clients, credentials, or order placement code exist here.
Reads provider-normalized, timestamped JSONL events appended by a separate read-only
scoring / market-data adapter. Requires LOCAL frozen surface_serve_return model for
probabilities; never accepts a manually supplied probability as a substitute.

Commands:
    python tennis_live_paper.py train --charting-dir tennis_charting --odds-dir tennis_odds_mirror
    python tennis_live_paper.py schema
    python tennis_live_paper.py watch --events live_tennis.jsonl
    python tennis_live_paper.py once --events live_tennis.jsonl
    python tennis_live_paper.py report
    python tennis_live_paper.py selftest

The live scoring adapter MUST confirm the first completed service break of set 3
and construct model features from *only* point data through that break, along
with pre-match odds and past-date player history. This script verifies its
claims and freshness but cannot reconstruct the point feed without one.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

STARTING_BANKROLL = 200.0
MODEL_NAME = 'surface_serve_return'
# Independent accounts (same match feed, same model, distinct paper cash ledgers).
# Preserve legacy A/B account IDs so an existing SQLite ledger can be resumed.
# A: 70% threshold / fixed 5%; B: 60% threshold / scaled 5%.
# New: 70%-threshold scaled 5%, fixed 2%, scaled 2% at both cost levels.
POLICIES = {
    'A_1c': {'threshold': 0.70, 'stake': 0.05, 'modifier': '000', 'cost': 0.01},
    'A_2c': {'threshold': 0.70, 'stake': 0.05, 'modifier': '000', 'cost': 0.02},
    'B_1c': {'threshold': 0.60, 'stake': 0.05, 'modifier': '001', 'cost': 0.01},
    'B_2c': {'threshold': 0.60, 'stake': 0.05, 'modifier': '001', 'cost': 0.02},
    'SCALED5_1c': {'threshold': 0.70, 'stake': 0.05, 'modifier': '001', 'cost': 0.01},
    'SCALED5_2c': {'threshold': 0.70, 'stake': 0.05, 'modifier': '001', 'cost': 0.02},
    'FIXED2_1c': {'threshold': 0.70, 'stake': 0.02, 'modifier': '000', 'cost': 0.01},
    'FIXED2_2c': {'threshold': 0.70, 'stake': 0.02, 'modifier': '000', 'cost': 0.02},
    'SCALED2_1c': {'threshold': 0.70, 'stake': 0.02, 'modifier': '001', 'cost': 0.01},
    'SCALED2_2c': {'threshold': 0.70, 'stake': 0.02, 'modifier': '001', 'cost': 0.02},
}
SCHEMA = '''{"event_id":"unique-snapshot-1","type":"checkpoint","match_id":"provider-match-id",
  "timestamp":"2026-12-10T16:35:10Z","first_break_at":"2026-12-10T16:35:05Z",
  "third_set_game":4,"third_set_score":[3,1],"set_number":3,"best_of":3,
  "third_set_games":[{"server_id":"provider-player-A","winner_id":"provider-player-A","tiebreak":false},
    {"server_id":"provider-player-B","winner_id":"provider-player-B","tiebreak":false},
    {"server_id":"provider-player-A","winner_id":"provider-player-A","tiebreak":false},
    {"server_id":"provider-player-B","winner_id":"provider-player-A","tiebreak":false}],
  "tour":"ATP","surface":"hard","first_break_confirmed":true,"match_is_live":true,
  "breaker_id":"provider-player-A","other_player_id":"provider-player-B",
  "outcome_player_id":"provider-player-A","market_id":"polymarket-us-market-id",
  "quote":{"source":"orderbook_ask","ask":0.68,"ask_size_shares":50,
           "timestamp":"2026-12-10T16:35:08Z","currency":"USD"},
  "features":{"market":0.62,"...":"include every surface_serve_return feature"}}
{"event_id":"unique-settlement-1","type":"settlement","match_id":"provider-match-id",
  "timestamp":"2026-12-10T17:52:10Z","status":"completed","winner_id":"provider-player-A"}
'''


def utc(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError('timestamp must be an ISO 8601 string')
    d = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if d.tzinfo is None:
        raise ValueError('timestamp must include timezone')
    return d.astimezone(timezone.utc)


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def rate_multiplier(p: float) -> float:
    if p < .70: return .25
    if p < .80: return .50
    if p < .90: return .75
    return 1.0


def require_finite(value: Any, key: str) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f'{key} must be finite')
    return x


@dataclass
class FrozenModel:
    model: Any
    calibrator: Any
    columns: list[str]
    fit_cutoff: str
    calibration_cutoff: str

    def probability(self, raw_features: dict[str, Any]) -> float:
        import pandas as pd
        import tennis_elo_lab as elo
        if not isinstance(raw_features, dict):
            raise ValueError('features object is required; no supplied probability shortcut')
        absent = sorted(set(self.columns) - set(raw_features))
        if absent:
            raise ValueError(f'missing model features: {absent}')
        values = pd.DataFrame([{c: require_finite(raw_features[c], c) for c in self.columns}])
        features = elo.features(values, self.columns)
        raw = self.model.decision_function(features)
        p = float(self.calibrator.predict_proba(raw[:, None])[0, 1])
        if not 0 < p < 1:
            raise ValueError('invalid model probability')
        return p


def train(args: argparse.Namespace) -> None:
    """Replicate 2016-20 fit / 2021-22 hyperparameter choice and calibration."""
    import numpy as np
    import joblib
    import tennis_recent_lab as lab
    import tennis_elo_lab as elo
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    output = Path(args.artifact)
    output.parent.mkdir(parents=True, exist_ok=True)
    build_args = argparse.Namespace(charting_dir=args.charting_dir, odds_dir=args.odds_dir,
                                    end_year=2026)
    prepared = lab.prepare(build_args, output.parent)
    entries = prepared[0]
    data = entries[entries.side.eq('breaker') & entries.date.dt.year.ge(2016)]
    tr = data[data.date.dt.year.between(2016, 2020)]
    va = data[data.date.dt.year.between(2021, 2022)]
    if len(tr) < 50 or len(va) < 20:
        raise RuntimeError(f'insufficient training/validation samples: train={len(tr)}, val={len(va)}')
    assert tr.date.max() < va.date.min()
    columns = lab.MODELS[MODEL_NAME]
    x, xv = elo.features(tr, columns), elo.features(va, columns)
    scored = []
    for c in (0.01, 0.1, 1.0, 10.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
        m.fit(x, tr.won)
        scored.append((float(log_loss(va.won, m.predict_proba(xv)[:, 1])), c, m))
    val_log_loss, c, model = min(scored, key=lambda x: (x[0], x[1]))
    raw = model.decision_function(xv)
    calibration = LogisticRegression(C=1.0)
    calibration.fit(raw[:, None], va.won)
    artifact = {'model': model, 'calibrator': calibration, 'columns': columns,
                'model_name': MODEL_NAME, 'C': c, 'validation_log_loss': val_log_loss,
                'fit_cutoff': str(tr.date.max()), 'calibration_cutoff': str(va.date.max()),
                'train_n': len(tr), 'validation_n': len(va),
                'historical_source_hash': prepared[-1],
                'assumptions': 'live features must use point prefix through first completed third-set break'}
    joblib.dump(artifact, output)
    print(f'Saved local frozen model: {output}\ntrain={len(tr)} val={len(va)} C={c} logloss={val_log_loss:.4f}')
    print('No 2023-2026 evaluation data used for model fitting or calibration.')


def load_model(path: str) -> FrozenModel:
    import joblib
    obj = joblib.load(path)  # IMPORTANT: only load the artifact you generated locally.
    if obj.get('model_name') != MODEL_NAME:
        raise ValueError('wrong model artifact')
    if utc(str(obj['fit_cutoff']).replace(' ', 'T') + '+00:00').year > 2020:
        raise ValueError('training cutoff is too recent')
    if utc(str(obj['calibration_cutoff']).replace(' ', 'T') + '+00:00').year > 2022:
        raise ValueError('calibration cutoff is too recent')
    return FrozenModel(obj['model'], obj['calibrator'], list(obj['columns']),
                       str(obj['fit_cutoff']), str(obj['calibration_cutoff']))


def open_db(db_path: str, initial: float) -> sqlite3.Connection:
    db = sqlite3.connect(db_path, timeout=20, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''
    CREATE TABLE IF NOT EXISTS accounts(
      name TEXT PRIMARY KEY, initial REAL NOT NULL, cash REAL NOT NULL);
    CREATE TABLE IF NOT EXISTS decisions(
      account TEXT NOT NULL, match_id TEXT NOT NULL, timestamp TEXT NOT NULL,
      action TEXT NOT NULL, reason TEXT NOT NULL,
      probability REAL, quote REAL, effective_price REAL, requested_stake REAL,
      actual_stake REAL, source_event_id TEXT NOT NULL,
      PRIMARY KEY(account,match_id));
    CREATE TABLE IF NOT EXISTS positions(
      account TEXT NOT NULL, match_id TEXT NOT NULL, opened_at TEXT NOT NULL,
      candidate_id TEXT NOT NULL, other_player_id TEXT NOT NULL,
      market_id TEXT NOT NULL, probability REAL NOT NULL, ask REAL NOT NULL,
      effective_price REAL NOT NULL, stake REAL NOT NULL, shares REAL NOT NULL,
      settled_at TEXT, won INTEGER, payout REAL, status TEXT DEFAULT 'open',
      PRIMARY KEY(account,match_id));
    CREATE TABLE IF NOT EXISTS events_seen(
      event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, type TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS journal(
      id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT NOT NULL,
      timestamp TEXT NOT NULL, match_id TEXT, event TEXT NOT NULL,
      cash REAL NOT NULL, open_cost REAL NOT NULL, equity REAL NOT NULL);
    ''')
    with db:
        for name in POLICIES:
            db.execute('INSERT OR IGNORE INTO accounts(name,initial,cash) VALUES(?,?,?)',
                       (name, initial, initial))
        # Add an opening journal row for newly introduced accounts even if the
        # database already holds past A/B paper history. Do not reset old accounts.
        for name in POLICIES:
            existed = db.execute('SELECT 1 FROM journal WHERE account=? LIMIT 1', (name,)).fetchone()
            if not existed:
                cash = db.execute('SELECT cash FROM accounts WHERE name=?', (name,)).fetchone()['cash']
                db.execute('INSERT INTO journal(account,timestamp,event,cash,open_cost,equity) VALUES(?,?,?,?,?,?)',
                           (name, stamp(), 'init', cash, 0.0, cash))
    return db


def account_state(db: sqlite3.Connection, name: str) -> tuple[float, float, float]:
    cash = float(db.execute('SELECT cash FROM accounts WHERE name=?', (name,)).fetchone()['cash'])
    exposure = float(db.execute('SELECT COALESCE(SUM(stake),0) AS s FROM positions WHERE account=? AND status=?',
                                (name, 'open')).fetchone()['s'])
    return cash, exposure, cash + exposure


def record_journal(db: sqlite3.Connection, name: str, ts: str, mid: str, what: str):
    cash, cost, equity = account_state(db, name)
    if cash < -1e-8 or cost < -1e-8:
        raise AssertionError('cash/exposure accounting violation')
    db.execute('INSERT INTO journal(account,timestamp,match_id,event,cash,open_cost,equity) '
               'VALUES(?,?,?,?,?,?,?)', (name, ts, mid, what, cash, cost, equity))


def validate_checkpoint(e: dict[str, Any], args: argparse.Namespace, replay: bool):
    if e.get('type') != 'checkpoint':
        raise ValueError('not a checkpoint')
    for k in ('match_id', 'breaker_id', 'other_player_id', 'market_id', 'outcome_player_id'):
        if not isinstance(e.get(k), str) or not e[k].strip():
            raise ValueError(f'missing or invalid {k}')
    if e['breaker_id'] == e['other_player_id'] or e['outcome_player_id'] != e['breaker_id']:
        raise ValueError('market outcome does not correspond to break winner')
    if e.get('tour') != 'ATP' or int(e.get('best_of', -1)) != 3 or int(e.get('set_number', -1)) != 3:
        raise ValueError('only ATP best-of-three third set eligible')
    if not (e.get('first_break_confirmed') is True and e.get('match_is_live') is True):
        raise ValueError('must be confirmed LIVE first completed service break')
    if str(e.get('surface')).lower() not in ('clay', 'hard', 'grass'):
        raise ValueError('invalid surface')
    game = int(e.get('third_set_game', 0))
    score = e.get('third_set_score')
    if game < 1 or not isinstance(score, list) or len(score) != 2 or sum(score) != game:
        raise ValueError('third-set score/game mismatch')
    # Verify the first completed SERVICE break from the observed third-set game tape.
    # The input score must be [breaker_games, other_player_games].
    games = e.get('third_set_games')
    if not isinstance(games, list) or len(games) != game:
        raise ValueError('requires complete third_set_games tape through first break')
    a, b = e['breaker_id'], e['other_player_id']
    tally = [0, 0]
    previous_server = None
    for i, g in enumerate(games):
        if not isinstance(g, dict) or g.get('tiebreak') is not False:
            raise ValueError('ambiguous or tiebreak game')
        server, winner = g.get('server_id'), g.get('winner_id')
        if server not in (a,b) or winner not in (a,b):
            raise ValueError('game has unknown server or winner')
        if previous_server is not None and previous_server == server:
            raise ValueError('nonalternating game server')
        previous_server = server
        tally[int(winner != a)] += 1
        if server != winner:
            if i != game - 1 or winner != a:
                raise ValueError('earlier service break or wrong first-break winner')
    if games[-1]['server_id'] == games[-1]['winner_id']:
        raise ValueError('most recent game was not a service break')
    if tally != score:
        raise ValueError('third-set score disagrees with completed game tape')
    event_at = utc(e['timestamp'])
    break_at = utc(e['first_break_at'])
    if not (event_at >= break_at):
        raise ValueError('observation precedes break')
    if not replay:
        now = datetime.now(timezone.utc)
        if event_at > now + timedelta(seconds=5) or (now-event_at).total_seconds() > args.max_signal_age:
            raise ValueError('stale or future event; paper entry rejected')
    if (event_at-break_at).total_seconds() > args.max_break_delay:
        raise ValueError('signal too delayed after first break')
    quote = e.get('quote')
    if not isinstance(quote, dict) or quote.get('source') != 'orderbook_ask':
        raise ValueError('requires observed orderbook ask, not modeled price')
    if quote.get('currency') != 'USD':
        raise ValueError('quote currency must be USD')
    quote_at = utc(quote['timestamp'])
    if quote_at < break_at or quote_at > event_at + timedelta(seconds=5):
        raise ValueError('quote must be observed at or after first break and before decision')
    if (event_at-quote_at).total_seconds() > args.max_quote_age:
        raise ValueError('quote too stale')
    ask = require_finite(quote['ask'], 'quote.ask')
    depth = require_finite(quote['ask_size_shares'], 'quote.ask_size_shares')
    if not 0 < ask < 1 or depth <= 0:
        raise ValueError('invalid ask or zero quote depth')
    if 'candidate_probability' in e and 'features' not in e:
        raise ValueError('candidate_probability alone is not accepted')
    return event_at.isoformat(), ask, depth


def handle_checkpoint(db: sqlite3.Connection, e: dict[str, Any], model: FrozenModel,
                      args: argparse.Namespace, replay: bool):
    ts, ask, depth = validate_checkpoint(e, args, replay)
    mid = e['match_id']
    probability = model.probability(e['features'])
    outcomes = []
    for account, rule in POLICIES.items():
        prior = db.execute('SELECT action FROM decisions WHERE account=? AND match_id=?',
                           (account, mid)).fetchone()
        if prior:
            outcomes.append(f'{account}:already-reviewed')
            continue
        cash, exposure, bankroll = account_state(db, account)
        modifier = rate_multiplier(probability) if rule['modifier'] == '001' else 1.0
        budget = bankroll * rule['stake'] * modifier
        effective = ask + rule['cost']
        requested_stake = budget
        action, reason, spend, shares = 'skip', '', 0.0, 0.0
        if probability < rule['threshold']:
            reason = 'below_probability_threshold'
        elif effective >= 1:
            reason = 'effective_ask_at_or_above_1'
        elif probability <= effective:
            reason = 'no_positive_quoted_edge'
        elif cash <= 0:
            reason = 'no_available_cash'
        else:
            # Historical fractional-share convention, capped to actual visible ask depth.
            shares = min(budget, cash) / effective
            shares = min(shares, depth)
            spend = shares * effective
            if spend < 0.01:
                reason = 'less_than_one_cent_affordable'
            else:
                action, reason = 'paper_open', 'quoted_positive_edge'
                db.execute('UPDATE accounts SET cash=cash-? WHERE name=?', (spend, account))
                db.execute('''INSERT INTO positions(account,match_id,opened_at,candidate_id,other_player_id,
                    market_id,probability,ask,effective_price,stake,shares)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                    (account,mid,ts,e['breaker_id'],e['other_player_id'],e['market_id'],
                     probability,ask,effective,spend,shares))
        db.execute('''INSERT INTO decisions(account,match_id,timestamp,action,reason,probability,quote,
            effective_price,requested_stake,actual_stake,source_event_id)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
            (account,mid,ts,action,reason,probability,ask,effective,requested_stake,spend,e['event_id']))
        record_journal(db, account, ts, mid, action)
        outcomes.append(f'{account}:{action} p={probability:.3f} ask={ask:.3f} stake=${spend:.2f} ({reason})')
    return '; '.join(outcomes)


def handle_settlement(db: sqlite3.Connection, e: dict[str, Any]):
    mid = e.get('match_id')
    ts = utc(e['timestamp']).isoformat()
    if not mid:
        raise ValueError('missing match_id for settlement')
    status = e.get('status')
    if status not in ('completed', 'void'):
        raise ValueError('settlement status must be completed or void; exclude retirements, unknown')
    winner = e.get('winner_id')
    if status == 'completed' and not winner:
        raise ValueError('completed match requires official winner_id')
    existing = db.execute('SELECT * FROM positions WHERE match_id=? AND status=?',
                          (mid,'open')).fetchall()
    if not existing:
        return 'no open paper positions to settle'
    messages = []
    for pos in existing:
        if utc(pos['opened_at']) > utc(ts):
            raise ValueError('settlement occurred before entry')
        if status == 'completed' and winner not in (pos['candidate_id'], pos['other_player_id']):
            raise ValueError('winner does not match match participants')
        won = int(winner == pos['candidate_id']) if status == 'completed' else None
        payout = pos['shares']*won if status == 'completed' else pos['stake']
        db.execute('UPDATE positions SET settled_at=?, won=?, payout=?, status=? WHERE account=? AND match_id=?',
                   (ts,won,payout,status,pos['account'],mid))
        db.execute('UPDATE accounts SET cash=cash+? WHERE name=?', (payout,pos['account']))
        record_journal(db, pos['account'], ts, mid, status)
        messages.append(f"{pos['account']}: {status} payout=${payout:.2f}")
    return '; '.join(messages)


def handle_event(db: sqlite3.Connection, e: dict[str, Any], model: FrozenModel,
                 args: argparse.Namespace, replay: bool = False) -> bool:
    eid, etype = e.get('event_id'), e.get('type')
    if not isinstance(eid, str) or not eid:
        raise ValueError('each event must have a unique event_id')
    if etype not in ('checkpoint', 'settlement'):
        raise ValueError('event.type must be checkpoint or settlement')
    db.execute('BEGIN IMMEDIATE')
    try:
        if db.execute('SELECT 1 FROM events_seen WHERE event_id=?', (eid,)).fetchone():
            db.execute('COMMIT')
            return False
        if etype == 'checkpoint':
            msg = handle_checkpoint(db,e,model,args,replay)
        else:
            msg = handle_settlement(db,e)
        db.execute('INSERT INTO events_seen(event_id,timestamp,type) VALUES(?,?,?)',
                   (eid,utc(e['timestamp']).isoformat(),etype))
        db.execute('COMMIT')
        print(f"[{e['timestamp']}] {etype}: {e.get('match_id')} | {msg}", flush=True)
        return True
    except Exception:
        db.execute('ROLLBACK')
        raise


def consume_file(db: sqlite3.Connection, model: FrozenModel,
                 args: argparse.Namespace, replay: bool) -> int:
    file = Path(args.events)
    if not file.exists():
        return 0
    total = 0
    for lineno, line in enumerate(file.read_text(encoding='utf-8').splitlines(),1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        try:
            obj = json.loads(line)
            total += int(handle_event(db,obj,model,args,replay))
        except Exception as error:
            print(f'REJECTED {file}:{lineno}: {error}',file=sys.stderr,flush=True)
    return total


def get_rows(db: sqlite3.Connection, sql: str):
    return [dict(row) for row in db.execute(sql).fetchall()]


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text('',encoding='utf-8')
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report(db: sqlite3.Connection, out: str):
    output = Path(out)
    output.mkdir(parents=True,exist_ok=True)
    for file, sql in (
        ('paper_positions.csv','SELECT * FROM positions ORDER BY opened_at,account'),
        ('paper_decisions.csv','SELECT * FROM decisions ORDER BY timestamp,account'),
        ('bankroll_history.csv','SELECT * FROM journal ORDER BY id'),
    ):
        write_csv(output/file,get_rows(db,sql))
    stats = []
    for name in POLICIES:
        cash, exposure, equity = account_state(db,name)
        trades = get_rows(db,"SELECT * FROM positions WHERE account='"+name+"' ORDER BY settled_at,match_id")
        finished = [t for t in trades if t['status']=='completed']
        wins = sum(t['won'] for t in finished)
        roi = sum(t['payout']-t['stake'] for t in finished)
        cost = sum(t['stake'] for t in finished)
        ledger = get_rows(db,'SELECT * FROM journal WHERE account=? ORDER BY id'.replace('?',"'"+name+"'"))
        peak, dd = STARTING_BANKROLL, 0.0
        for row in ledger:
            peak = max(peak, row['equity'])
            dd = max(dd, 1-row['equity']/peak)
        streak, max_streak = 0, 0
        for t in finished:
            streak = 0 if t['won'] else streak+1
            max_streak = max(max_streak,streak)
        row = {'account':name,'cost_per_share':POLICIES[name]['cost'],
               'threshold':POLICIES[name]['threshold'],'stake_fraction':POLICIES[name]['stake'],
               'modifier':POLICIES[name]['modifier'],'paper_only':True,
               'cash':cash,'open_cost':exposure,'conservative_equity':equity,
               'settled_positions':len(finished),'open_positions':len(trades)-len(finished),
               'win_rate':wins/len(finished) if finished else None,
               'realized_profit':roi,'position_roi_per_deployed_dollar':roi/cost if cost else None,
               'equity_roi':equity/STARTING_BANKROLL-1,
               'max_book_cost_drawdown':dd,'longest_settled_losing_streak':max_streak,
               'decisions':len(get_rows(db,"SELECT 1 FROM decisions WHERE account='"+name+"'"))}
        stats.append(row)
    write_csv(output/'paper_summary.csv',stats)
    print(f'\nPaper status ({output}/paper_summary.csv)')
    for s in stats:
        print(f"{s['account']}: cash=${s['cash']:.2f}, reserved=${s['open_cost']:.2f}, "
              f"equity=${s['conservative_equity']:.2f}, settled={s['settled_positions']}, "
              f"open={s['open_positions']}, ROI={100*s['equity_roi']:.2f}%")
    print('Prices are observed asks from the supplied feed; fills are assumed, not verified.')


def selftest():
    """Account engine smoke test. Synthetic inputs; not a performance backtest."""
    import tempfile
    class Fake:
        def probability(self, _: dict) -> float: return 0.78
    now = datetime.now(timezone.utc)
    def fmt(d): return d.isoformat()
    class Args:
        max_signal_age=60
        max_break_delay=60
        max_quote_age=30
    with tempfile.TemporaryDirectory() as tmp:
        db = open_db(f'{tmp}/state.sqlite',STARTING_BANKROLL)
        evt = {'event_id':'test-1','type':'checkpoint','match_id':'test-match',
               'timestamp':fmt(now),'first_break_at':fmt(now-timedelta(seconds=5)),
               'third_set_game':4,'third_set_score':[3,1],'set_number':3,'best_of':3,
               'third_set_games':[
                 {'server_id':'A','winner_id':'A','tiebreak':False},
                 {'server_id':'B','winner_id':'B','tiebreak':False},
                 {'server_id':'A','winner_id':'A','tiebreak':False},
                 {'server_id':'B','winner_id':'A','tiebreak':False}],
               'tour':'ATP','surface':'hard','first_break_confirmed':True,'match_is_live':True,
               'breaker_id':'A','other_player_id':'B','outcome_player_id':'A','market_id':'test',
               'quote':{'source':'orderbook_ask','ask':.6,'ask_size_shares':100,'timestamp':fmt(now),'currency':'USD'},
               'features':{}}
        assert handle_event(db,evt,Fake(),Args())
        assert not handle_event(db,evt,Fake(),Args())
        for name in POLICIES:
            cash, cost, equity = account_state(db,name)
            assert equity == STARTING_BANKROLL and cost > 0 and cash >= 0
        assert abs(account_state(db,'A_2c')[1]-10)<1e-8
        assert abs(account_state(db,'B_2c')[1]-5)<1e-8
        assert abs(account_state(db,'SCALED5_2c')[1]-5)<1e-8
        assert abs(account_state(db,'FIXED2_2c')[1]-4)<1e-8
        assert abs(account_state(db,'SCALED2_2c')[1]-2)<1e-8
        settle = {'event_id':'test-2','type':'settlement','match_id':'test-match',
                  'timestamp':fmt(now+timedelta(minutes=60)),'status':'completed','winner_id':'B'}
        assert handle_event(db,settle,Fake(),Args())
        assert not handle_event(db,settle,Fake(),Args())
        for name in POLICIES:
            cash, cost, _ = account_state(db,name)
            assert cost == 0 and cash >= 0
        report(db,tmp)
        assert len(get_rows(db,'SELECT * FROM positions')) == len(POLICIES)
        db.close()
    print('PASS: all 10 paper-only accounts, compounding basis, independent ledgers, idempotence, settlement and no borrowing')


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action',choices=('train','schema','once','watch','replay','report','selftest'))
    parser.add_argument('--artifact',default='results/tennis_recent_lab/live_surface_serve_return.joblib')
    parser.add_argument('--charting-dir',default='tennis_charting')
    parser.add_argument('--odds-dir',default='tennis_odds_mirror')
    parser.add_argument('--events',default='live_tennis.jsonl')
    parser.add_argument('--db',default='results/tennis_live_paper/paper.sqlite')
    parser.add_argument('--output-dir',default='results/tennis_live_paper')
    parser.add_argument('--poll',type=float,default=2)
    parser.add_argument('--max-signal-age',type=float,default=60)
    parser.add_argument('--max-break-delay',type=float,default=60)
    parser.add_argument('--max-quote-age',type=float,default=15)
    args = parser.parse_args()
    if args.action=='schema':
        print(SCHEMA)
        if Path(args.artifact).exists():
            m=load_model(args.artifact)
            print('Expected surface_serve_return feature names:\n'+', '.join(m.columns))
        return
    if args.action=='train':
        train(args)
        return
    if args.action=='selftest':
        selftest()
        return
    if args.action != 'report':
        model = load_model(args.artifact)
    else:
        model=None
    Path(args.db).parent.mkdir(parents=True,exist_ok=True)
    db=open_db(args.db,STARTING_BANKROLL)
    try:
        if args.action=='report':
            report(db,args.output_dir)
        elif args.action in ('once','replay'):
            n=consume_file(db,model,args,replay=args.action=='replay')
            print(f'Imported {n} new events')
            report(db,args.output_dir)
        elif args.action=='watch':
            print('PAPER ONLY: watching normalized live events; no exchange orders or API writes.')
            print(f'Feed file: {args.events}; outputs: {args.output_dir}')
            while True:
                n=consume_file(db,model,args,replay=False)
                if n: report(db,args.output_dir)
                time.sleep(max(args.poll,.25))
    except KeyboardInterrupt:
        print('Stopped watcher (paper data saved).')
    finally:
        db.close()

if __name__=='__main__': main()
