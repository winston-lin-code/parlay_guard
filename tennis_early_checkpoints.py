"""Paper-only ATP first-break checkpoint comparison for tennis-calibration.

Compare first service break in set 1, set 2, or set 3 using the same
checkpoint-adapted, chronologically frozen model and SAME pre-match odds source.

WARNING: live entry prices are separately *modeled proxies*, NOT observed
executable historical market prices. Proxy ROI is exploratory only.

Example:
  python tennis_early_checkpoints.py --bootstrap-runs 1000
  python tennis_early_checkpoints.py --quick

Requires tennis_recent_lab.py, tennis_elo_lab.py, tennis_combined_lab.py and the
same charting / odds files as tennis_recent_lab.py in the local project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

import tennis_recent_lab as recent
import tennis_combined_lab as legacy
import tennis_elo_lab as elo

STAGES = ('S1_first_break', 'S2_first_break', 'S3_first_break')
POLICIES = (
    ('70_fixed_5pct', .70, .05, '000'),
    ('60_scaled_5pct', .60, .05, '001'),
    ('70_scaled_5pct', .70, .05, '001'),
    ('70_fixed_2pct', .70, .02, '000'),
    ('60_scaled_2pct', .60, .02, '001'),
    ('70_scaled_2pct', .70, .02, '001'),
)
COSTS = (.01, .02)
BASE = ('market', 'first_break_game', 'games_for', 'games_against',
        'game_diff', 'prior_sets_for', 'prior_sets_against',
        'prior_set1_won', 'prior_set2_won', 'point_number')
LIVE = ('serve_rate', 'return_rate', 'first_serve', 'second_serve',
        'bp_conversion', 'bp_defense', 'service_points', 'return_points',
        'set1_point_margin', 'set2_point_margin')
HISTORY = ('historical_serve', 'historical_return',
           'opponent_historical_serve', 'opponent_historical_return',
           'historical_serve_n', 'opponent_historical_serve_n', 'surface_elo_diff')
SURFACE = ('hard', 'clay', 'grass', 'carpet')
FULL_FEATURES = (*BASE, *LIVE, *HISTORY, *SURFACE)


def stage_break(sets, index):
    """Return first *completed service break* of set index or None.

    All set indexes are derived from the final validated chart, but returned
    features reference only the point prefix ending at this break.
    """
    if index >= len(sets):
        return None
    prior_points = sum(len(game[3]) for st in sets[:index] for game in st)
    for number, (server, winner, is_tb, events, score) in enumerate(sets[index], 1):
        prior_points += len(events)
        if not is_tb and server != winner:
            terminal = index == len(sets) - 1 and number == len(sets[index])
            return dict(game=number, server=server, breaker=winner,
                        score=score, point=prior_points, terminal=terminal)
    return None


def safe_num(value, default=0):
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except (ValueError, TypeError):
        return default


def feature_row(common, names, sets, winner, attempts, market1, history, stage, index, br):
    side = br['breaker']
    last_sets = []
    for s in sets[:index]:
        final = s[-1][-1]
        last_sets.append(int(final[0] > final[1]))
    prior_for = sum(w == side for w in last_sets)
    prior_against = len(last_sets) - prior_for
    p1 = (int(last_sets[0] == side) if len(last_sets) >= 1 else 0)
    p2 = (int(last_sets[1] == side) if len(last_sets) >= 2 else 0)
    surface = common['surface']
    order = (names[side], names[1-side])
    snap = history.snapshot(order, surface, common['history_day'])
    point = br['point']
    # Critical: no point later than this checkpoint enters any feature.
    assert point >= 1 and attempts[point-1][0] == point
    live = recent.live_features(attempts, side, point)
    games_for, games_against = br['score'][side], br['score'][1-side]
    data = dict(common, stage=stage, set_number=index + 1,
                candidate_side='first_break_winner',
                player=common[f'player{side+1}'],
                opponent=common[f'player{2-side}'],
                actual_winner=common[f'player{winner+1}'],
                won=int(side == winner), market=market1 if side == 0 else 1-market1,
                checkpoint_point=point, first_break_game=br['game'],
                first_break_server=common[f'player{br["server"]+1}'],
                first_break_winner=common[f'player{side+1}'],
                score_at_checkpoint=str(br['score']),
                games_for=games_for, games_against=games_against,
                game_diff=games_for-games_against,
                prior_sets_for=prior_for, prior_sets_against=prior_against,
                prior_set1_won=p1, prior_set2_won=p2, point_number=point,
                **snap, **live)
    data.update({s: int(surface == s) for s in SURFACE})
    # Must be strictly earlier-day history even if multiple charts share a date.
    assert pd.isna(data['latest_surface_history']) or data['latest_surface_history'] < data['history_day']
    return data


def source_inputs(args):
    chart = Path(args.charting_dir)
    meta_file = chart / 'charting-m-matches.csv'
    points = sorted(chart.glob('charting-m-points-*.csv'))
    odds_file = Path(args.odds_dir) / 'tennis_data_2010_2026_combined.csv'
    need = [meta_file, odds_file, Path(recent.__file__), Path(legacy.__file__), Path(elo.__file__)]
    missing = [str(p) for p in need if not p.exists()]
    if not points:
        missing.append(str(chart / 'charting-m-points-*.csv'))
    if missing:
        raise FileNotFoundError('Missing local inputs:\n' + '\n'.join(missing))
    return meta_file, points, odds_file, [*need, *points]


def load_checkpoints(args, out):
    meta_file, point_files, odds_file, files = source_inputs(args)
    signature = recent.fingerprint(files)
    cache = out / f'.early_checkpoints-{signature[:16]}-{args.end_year}.pkl'
    if cache.exists() and not args.refresh:
        print('Loading cached checkpoint features:', cache, flush=True)
        return pd.read_pickle(cache)
    meta = pd.read_csv(meta_file, encoding='latin1', low_memory=False)
    meta['date'] = pd.to_datetime(meta.Date.astype(str), format='%Y%m%d', errors='coerce')
    meta = meta[meta.date.dt.year.le(args.end_year)].copy()
    odds_index, odds_audit, latest_odds = recent.odds_records(odds_file, args.end_year)
    by_id = {}
    print('Reading point sequences from', len(point_files), 'files', flush=True)
    for path in point_files:
        frame = pd.read_csv(path, usecols=recent.POINT_COLUMNS, encoding='latin1', low_memory=False)
        for match_id, group in frame.groupby('match_id', sort=False):
            by_id[match_id] = None if match_id in by_id else group[recent.POINT_COLUMNS[1:]].copy()

    joins, matched = [], []
    for row in meta.to_dict('records'):
        mid, day = row['match_id'], row['date']
        surface = elo.surface_key(row['Surface'])
        names = tuple(legacy.normalize(row[f'Player {i}']) for i in (1, 2))
        common = dict(match_id=mid, date=day, surface=surface,
                      tournament=legacy.normalize(row['Tournament']),
                      player1=row['Player 1'], player2=row['Player 2'])
        try:
            fmt = str(row['Best of']).strip()
            if fmt not in ('3', '3.0'):
                raise ValueError('best_of_five' if fmt in ('5', '5.0') else 'unknown_match_format')
            if pd.isna(day):
                raise ValueError('missing_date')
            if len(set(names)) != 2 or any(len(n.split()) < 2 for n in names):
                raise ValueError('ambiguous_player')
            if mid not in by_id:
                raise ValueError('missing_points')
            if by_id[mid] is None:
                raise ValueError('duplicate_points')
            sets, winner, attempts = recent.parse_chart(by_id[mid])
            score = legacy.scores(sets, winner)
            keys = [legacy.name_keys(name) for name in names]
            hits = []
            for offset in (0, -1, 1):
                odds_day = day + pd.Timedelta(days=offset)
                hits += [(hit, offset) for hit in odds_index.get((odds_day, surface, score), ())
                         if hit[1] & keys[winner] and hit[2] & keys[1-winner]]
            if len(hits) != 1:
                raise ValueError('ambiguous_join' if hits else 'missing_odds_or_unmatched_event')
            (oid, _, _, (prob, book), event), offset = hits[0]
            common.update(odds_id=oid, odds_date_offset=offset,
                          odds_source=book, odds_tournament=event)
            market1 = prob if winner == 0 else 1-prob
            matched.append((common, names, sets, winner, attempts, market1))
            status = 'joined'
        except (ValueError, KeyError, IndexError) as err:
            status = str(err)
        joins.append(dict(common, status=status))

    reuse = Counter(m[0]['odds_id'] for m in matched)
    for row in joins:
        if reuse[row.get('odds_id')] > 1:
            row['status'] = 'duplicate_or_ambiguous_chart'
    batches = defaultdict(list)
    for m in matched:
        common = m[0]
        oid = common['odds_id']
        odds_audit[oid]['status'] = 'joined' if reuse[oid] == 1 else 'duplicate_or_ambiguous_chart'
        if reuse[oid] == 1:
            safe_day = common['date'] + pd.Timedelta(days=max(0, common['odds_date_offset']))
            common['history_day'] = safe_day
            batches[safe_day].append(m)

    history = recent.History()
    records, checkpoint_audit = [], []
    for day, batch in sorted(batches.items()):
        updates = []
        for common, names, sets, winner, attempts, market1 in batch:
            updates.append((names, common['surface'], winner,
                            [recent.serve_counts(attempts, side) for side in (0, 1)]))
            for index, stage in enumerate(STAGES):
                br = stage_break(sets, index)
                reason = ('no_set' if index >= len(sets) else 'no_service_break') if br is None else (
                         'terminal_break_no_entry_window' if br['terminal'] else 'eligible')
                # A chart/odds date offset +1 cannot safely inform this checkpoint's history.
                if reason == 'eligible' and common['odds_date_offset'] > 0:
                    reason = 'date_uncertain_for_history'
                checkpoint_audit.append(dict(common, stage=stage, status=reason,
                    checkpoint_point=br['point'] if br else np.nan,
                    first_break_game=br['game'] if br else np.nan))
                if reason == 'eligible':
                    records.append(feature_row(common, names, sets, winner, attempts,
                                               market1, history, stage, index, br))
        # Update once ALL matches on a date are processed, never mid-day.
        history.update(updates, day)

    frame = pd.DataFrame(records)
    if not frame.empty:
        assert not frame.duplicated(['match_id', 'stage']).any(), 'Duplicate checkpoint'
        assert (frame.latest_surface_history.isna() |
                frame.latest_surface_history.lt(frame.history_day)).all()
    bundle = (frame, pd.DataFrame(joins), pd.DataFrame(odds_audit.values()),
              pd.DataFrame(checkpoint_audit), latest_odds, signature)
    pd.to_pickle(bundle, cache.with_suffix('.tmp'))
    cache.with_suffix('.tmp').replace(cache)
    return bundle


def matrix(frame, columns):
    values = frame[list(columns)].apply(pd.to_numeric, errors='coerce')
    values = values.replace([np.inf, -np.inf], np.nan).fillna(0.)
    return values.to_numpy(dtype=float)


def train_models(frame):
    train = frame.date.dt.year.between(2016, 2020)
    valid = frame.date.dt.year.between(2021, 2022)
    if int(train.sum()) < 30 or int(valid.sum()) < 15:
        raise ValueError(f'Insufficient samples to freeze this checkpoint model: '
                         f'training={train.sum()} validation={valid.sum()}')
    if frame.loc[train, 'won'].nunique() < 2 or frame.loc[valid, 'won'].nunique() < 2:
        raise ValueError('Training/validation has only one outcome class')
    # Fixed C avoids choosing checkpoint hyperparameters on 2023+ outcomes.
    def fit(cols):
        pipeline = make_pipeline(SimpleImputer(strategy='constant', fill_value=0.),
                                 StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        pipeline.fit(matrix(frame.loc[train], cols), frame.loc[train, 'won'])
        scores = pipeline.decision_function(matrix(frame.loc[valid], cols))
        if len(np.unique(scores)) < 2:
            raise ValueError('Degenerate validation model')
        calib = LogisticRegression(C=1., max_iter=1000)
        calib.fit(scores.reshape(-1, 1), frame.loc[valid, 'won'])
        all_scores = pipeline.decision_function(matrix(frame, cols))
        return calib.predict_proba(all_scores.reshape(-1, 1))[:, 1]
    # Proxy is deliberately a *different, less-informed* score-based estimator.
    # It is NOT historical market data and cannot establish executable edge.
    result = frame.copy()
    result['candidate_probability'] = fit(FULL_FEATURES)
    result['estimated_live_price'] = fit(BASE)
    result['price_source'] = 'checkpoint_specific_market_plus_score_model_proxy'
    result['split'] = np.where(train, 'train', np.where(valid, 'validation', 'evaluation'))
    return result


def metric_summary(frame):
    if frame.empty:
        return recent.calibration(np.array([]), np.array([]))
    return recent.calibration(frame.won.to_numpy(), frame.candidate_probability.to_numpy())


def evaluate(args, out, predictions, last):
    annual, continuous, boot_rows, position_rows, calibration_rows = [], [], [], [], []
    cutoff = min(last, pd.Timestamp(args.end_year, 12, 31))
    start = pd.Timestamp('2023-01-01')
    if cutoff < start:
        raise ValueError('No 2023+ evaluation records')
    periods = [(str(y), pd.Timestamp(y, 1, 1), min(pd.Timestamp(y, 12, 31), cutoff))
               for y in range(2023, args.end_year+1) if pd.Timestamp(y, 1, 1) <= cutoff]
    # Include S1 and S2 in straight-set matches: no future third-set selection.
    periods += [('continuous_2023_onward', start, cutoff)]
    for stage in STAGES:
        candidate = predictions[predictions.stage.eq(stage)].copy()
        for period, first, finish in periods:
            observation = candidate[candidate.date.between(first, finish)].copy()
            day_index = pd.date_range(first, finish)
            evaluation = dict(stage=stage, period=period,
                              checkpoint_rows=len(observation),
                              distinct_matches=observation.match_id.nunique(),
                              calendar_days=len(day_index),
                              observed_opportunities_per_week=len(observation)*7/len(day_index))
            calibration_rows.append(dict(evaluation, **metric_summary(observation)))
            for cost in COSTS:
                for name, threshold, fraction, mask in POLICIES:
                    subset = observation[observation.candidate_probability.ge(threshold)]
                    days = recent.day_batches(subset, day_index, cost)
                    metrics, positions, _ = recent.bankroll(
                        days, args.bankroll, fraction, detail=period.startswith('continuous'),
                        dates=day_index if period.startswith('continuous') else None,
                        modifier_mask=mask)
                    rec = dict(evaluation, cost_per_share=cost, policy=name,
                               threshold=threshold, base_stake=fraction, modifier_mask=mask,
                               qualifying_probability=len(subset),
                               trades_per_calendar_week=metrics['positions']*7/len(day_index),
                               **metrics)
                    if period.startswith('continuous'):
                        continuous.append(rec)
                        for pos in positions:
                            position_rows.append(dict(stage=stage, period=period,
                                                      policy=name, cost_per_share=cost, **pos))
                        for block in (7, 14, 30):
                            result = recent.bootstrap(days, args.bankroll, fraction, block,
                                                      args.bootstrap_runs, args.seed, mask)
                            boot_rows.append(dict(stage=stage, period=period, policy=name,
                                                  cost_per_share=cost, **result))
                    else:
                        annual.append(rec)
    for filename, rows in [('annual.csv', annual), ('continuous.csv', continuous),
                           ('bootstrap.csv', boot_rows), ('positions.csv', position_rows),
                           ('calibration.csv', calibration_rows)]:
        recent.save(out, filename, rows)
    table = pd.DataFrame(continuous)
    if not table.empty:
        show = table[table.policy.isin(['70_fixed_5pct', '60_scaled_5pct'])].copy()
        print('\nCOMPARABLE CHECKPOINT TESTS — HISTORICAL MODEL-PRICE PROXIES ONLY')
        print(show[['stage', 'cost_per_share', 'policy', 'positions',
                    'trades_per_calendar_week', 'win_rate', 'bankroll_roi',
                    'final_bankroll', 'max_realized_equity_drawdown']].to_string(index=False))
        print('\nImportant: different checkpoints have newly trained stage-specific models.')
    print('\nSaved checkpoint comparison to', out.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--charting-dir', default='tennis_charting')
    parser.add_argument('--odds-dir', default='tennis_odds_mirror')
    parser.add_argument('--output-dir', default='results/tennis_early_checkpoints')
    parser.add_argument('--bankroll', type=float, default=200.)
    parser.add_argument('--end-year', type=int, default=2026)
    parser.add_argument('--bootstrap-runs', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    if args.quick:
        args.bootstrap_runs = 20
    if args.bootstrap_runs <= 0 or args.bankroll <= 0:
        parser.error('Positive bootstrap-runs and bankroll required')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries, joins, odds, audit, latest_odds, signature = load_checkpoints(args, out)
    for filename, data in [('join_audit.csv', joins), ('odds_audit.csv', odds),
                           ('checkpoint_audit.csv', audit), ('checkpoint_features.csv', entries)]:
        recent.save(out, filename, data)
    if entries.empty:
        raise RuntimeError('No eligible first-break checkpoints after audits')
    latest = latest_odds  # Match the historical odds observation window, including no-trade days.
    predictions = []
    model_audit = []
    for stage in STAGES:
        stage_data = entries[entries.stage.eq(stage)].copy()
        print(f'{stage}: {len(stage_data)} total charted+matched checkpoints', flush=True)
        try:
            pred = train_models(stage_data)
            predictions.append(pred)
            for label, years in [('train', range(2016, 2021)),
                                 ('validation', range(2021, 2023)),
                                 ('evaluation', range(2023, args.end_year+1))]:
                x = pred[pred.date.dt.year.isin(years)]
                model_audit.append(dict(stage=stage, split=label, sample=len(x),
                                        **metric_summary(x)))
        except ValueError as e:
            print(f'WARNING: {stage} not evaluated: {e}', flush=True)
            model_audit.append(dict(stage=stage, status='insufficient_data', reason=str(e)))
    recent.save(out, 'model_audit.csv', model_audit)
    coverage = (pd.DataFrame(audit).assign(year=lambda t: t.date.dt.year)
                .groupby(['year', 'stage', 'surface', 'status'], dropna=False).size()
                .rename('matches').reset_index())
    recent.save(out, 'coverage.csv', coverage)
    print('Checkpoint coverage:', flush=True)
    print(coverage[coverage.status.eq('eligible')].groupby(['year', 'stage'])['matches'].sum().unstack(fill_value=0).to_string(), flush=True)
    if not predictions:
        raise RuntimeError('No checkpoint-specific models could be trained chronologically')
    pred = pd.concat(predictions, ignore_index=True)
    recent.save(out, 'model_predictions.csv', pred)
    evaluate(args, out, pred, latest)
    recent.save(out, 'run_metadata.csv', [dict(source_fingerprint=signature,
         model_features=json.dumps(FULL_FEATURES), pricing_features=json.dumps(BASE),
         train='2016-2020', calibrate='2021-2022', evaluate='2023-2026',
         latest_odds=latest_odds, latest_observed_candidate=entries.date.max(),
         calendar_cutoff=latest, stake_type='opening settled bankroll compounding',
         daily_cap='none', one_entry_per_match_per_policy=True,
         pricing_warning='MODELED SCORES ONLY, NOT REAL LIVE QUOTES; ROI NOT EXECUTABLE')])


if __name__ == '__main__':
    main()
