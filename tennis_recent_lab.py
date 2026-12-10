"""Third-set first-break research using local charting and odds. Paper proxy only."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tennis_combined_lab as legacy
import tennis_elo_lab as elo


ROOT = Path(__file__).resolve().parent
FROZEN = 'frozen_market_plus_score'
MODIFIER_MASKS = tuple(f'{mask:03b}' for mask in range(8))
MODIFIER_SOURCE = 'https://chatgpt.com/c/6b1975fd-4318-83ea-b154-8d15bb6a7dcd#8b93a800-1d88-40cf-9dd0-1056d4003f62'
SCORE = ['market', *elo.SCORE]
LIVE = elo.PERF + ['first_serve', 'second_serve', 'bp_conversion', 'bp_defense',
                   'serve_rate', 'return_rate', 'set1_point_margin', 'set2_point_margin']
HISTORY = ['historical_serve', 'historical_return', 'opponent_historical_serve',
           'opponent_historical_return', 'historical_serve_n', 'opponent_historical_serve_n']
SURFACES = ('all', 'clay', 'hard', 'grass')
INDICATORS = ['hard', 'clay', 'grass', 'carpet']
INTERACTIONS = [f'{s}_{f}' for s in INDICATORS for f in ('serve_rate', 'return_rate', 'set_point_diff')]
MODELS = {
    'modern_market_plus_score': SCORE,
    'market_live_performance': SCORE + LIVE,
    'surface_calibrated': SCORE + LIVE + INDICATORS,
    'surface_interactions': SCORE + LIVE + INDICATORS + INTERACTIONS,
    'surface_elo': SCORE + elo.STATIC + ['surface_elo_diff'],
    'surface_serve_return': SCORE + LIVE + HISTORY,
    'combined_model': SCORE + LIVE + INDICATORS + INTERACTIONS + elo.STATIC + ['surface_elo_diff'] + HISTORY,
}
POINT_COLUMNS = ['match_id', 'Pt', 'Set1', 'Set2', 'Gm1', 'Gm2', 'Pts', 'Svr', '2nd', 'PtWinner']


def parse_chart(frame):
    """Validate score transitions and build the original game representation."""
    sets, games, events = [], [], []
    won_sets, score, points = [0, 0], [0, 0], [0, 0]
    first_server, attempts = 0, []
    for number, row in enumerate(frame.itertuples(index=False, name=None), 1):
        point, set1, set2, gm1, gm2, pts, svr, second, winner = row
        if pd.isna(svr) or svr not in (1, 2):
            raise ValueError('serve_identification')
        if point != number or [set1, set2] != won_sets or [gm1, gm2] != score or max(won_sets) == 2:
            raise ValueError('invalid_point_sequence')
        server = int(svr) - 1
        if winner not in (1, 2):
            raise ValueError('invalid_point_sequence')
        winner = int(winner) - 1
        tb = score == [6, 6]
        k = len(events)
        expected = first_server if not tb or k == 0 or ((k - 1) // 2) % 2 else 1 - first_server
        if server != expected:
            raise ValueError('serve_identification')
        if not tb:
            labels = ('0', '15', '30', '40')
            a, b = points[server], points[1-server]
            expected_score = (f'{labels[a]}-{labels[b]}' if max(a, b) <= 3 else
                              '40-40' if a == b else 'AD-40' if a > b else '40-AD')
            # Some workbook versions encode advantage as A.
            observed = str(pts).strip().upper().replace('A-', 'AD-').replace('-A', '-AD')
            observed = observed.replace('-ADD', '-AD')
            if observed != expected_score:
                raise ValueError('invalid_point_score')
        bp = not tb and points[1-server] >= 3 and points[1-server] > points[server]
        attempts.append((number, len(sets), server, winner, pd.notna(second) and str(second).strip() != '', bp))
        events.append((server, winner))
        points[winner] += 1
        if legacy.valid_game(*points, 7 if tb else 4):
            score[winner] += 1
            games.append((first_server, winner, tb, events, tuple(score)))
            events, points = [], [0, 0]
            first_server = 1 - first_server
            if legacy.complete_set(*score):
                sets.append(games)
                won_sets[winner] += 1
                games, score = [], [0, 0]
    if max(won_sets) != 2 or games or events:
        raise ValueError('incomplete_or_retired_chart')
    return sets, int(won_sets[1] == 2), attempts


def first_break(sets):
    if len(sets) == 3:
        for number, (server, winner, tb, events, score) in enumerate(sets[2], 1):
            if not tb and server != winner:
                point = sum(len(g[3]) for s in sets[:2] for g in s)
                point += sum(len(g[3]) for g in sets[2][:number])
                return number, server, winner, score, point
    return None


def serve_counts(attempts, side):
    mine = [p for p in attempts if p[2] == side]
    other = [p for p in attempts if p[2] != side]
    return np.array([sum(p[3] == side for p in mine), len(mine),
                     sum(p[3] == side for p in other), len(other)])


def live_features(attempts, side, stop):
    prefix = attempts[:stop]
    assert len(prefix) == stop and prefix[-1][0] == stop
    sw, sn, rw, rn = serve_counts(prefix, side)
    first = [p for p in prefix if p[2] == side and not p[4]]
    second = [p for p in prefix if p[2] == side and p[4]]
    chances = [p for p in prefix if p[2] != side and p[5]]
    faced = [p for p in prefix if p[2] == side and p[5]]

    def rate(rows):
        return (sum(p[3] == side for p in rows) + 2) / (len(rows) + 4)

    return dict(service_points_won=sw, service_points=sn, return_points_won=rw, return_points=rn,
                serve_rate=(sw+2)/(sn+4), return_rate=(rw+2)/(rn+4),
                first_serve=rate(first), second_serve=rate(second), bp_conversion=rate(chances),
                bp_defense=rate(faced), first_serve_points=len(first), second_serve_points=len(second),
                break_points_faced=len(faced), break_points_created=len(chances),
                set1_point_margin=sum(2*(p[3] == side)-1 for p in prefix if p[1] == 0),
                set2_point_margin=sum(2*(p[3] == side)-1 for p in prefix if p[1] == 1))


class History:
    def __init__(self):
        self.ratings = elo.Ratings()
        self.serve = defaultdict(lambda: np.zeros(4, dtype=int))
        self.last = {}

    def snapshot(self, names, surface, day):
        assert all(self.last.get((n, surface), pd.Timestamp.min) < day for n in names)
        a, b = [self.serve[n, surface] for n in names]
        sr = self.ratings.surface
        return self.ratings.snapshot(names, surface, day) | dict(
            surface_elo_diff=sr[names[0], surface]-sr[names[1], surface],
            historical_serve=(a[0]+24)/(a[1]+40), historical_return=(a[2]+16)/(a[3]+40),
            opponent_historical_serve=(b[0]+24)/(b[1]+40), opponent_historical_return=(b[2]+16)/(b[3]+40),
            historical_serve_n=a[1], opponent_historical_serve_n=b[1],
            latest_surface_history=max((self.last.get((n, surface), pd.NaT) for n in names),
                                       key=lambda d: d.value))

    def update(self, batch, day):
        self.ratings.update_day([(n, s, w) for n, s, w, _ in batch], day)
        for names, surface, _, stats in batch:
            for name, stat in zip(names, stats):
                self.serve[name, surface] += stat
                self.last[name, surface] = day


def save(out, filename, data, columns=None):
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=columns)
    target = out / filename
    temporary = target.with_suffix('.tmp')
    frame.to_csv(temporary, index=False, chunksize=10000)
    temporary.replace(target)


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.resolve()).encode())
        with path.open('rb') as file:
            for block in iter(lambda: file.read(1024*1024), b''):
                digest.update(block)
    return digest.hexdigest()


def odds_records(path, end):
    odds = pd.read_csv(path, low_memory=False)
    odds = odds[odds.tour.str.upper().eq('ATP')].copy()
    odds['date'] = pd.to_datetime(odds.Date, errors='coerce')
    odds = odds[odds.date.dt.year.le(end)]
    index, audit = defaultdict(list), {}
    for oid, row in zip(odds.index, odds.to_dict('records')):
        surface = elo.surface_key(row['Surface'])
        status = str(row['Comment']).lower()
        pair = legacy.odds_pair(row)
        score = tuple((int(row[f'W{k}']), int(row[f'L{k}'])) for k in range(1, 4)
                      if pd.notna(row[f'W{k}']) and pd.notna(row[f'L{k}']))
        common = dict(odds_id=oid, date=row['date'], surface=surface,
                      tournament=legacy.normalize(row['Tournament']), winner=row['Winner'], loser=row['Loser'])
        if status != 'completed':
            reason = status.replace('rrtired', 'retired')
        elif row['Best of'] != 3:
            reason = 'best_of_five' if row['Best of'] == 5 else 'unknown_match_format'
        elif not pair:
            reason = 'missing_valid_odds_pair'
        elif len(score) not in (2, 3) or not all(legacy.complete_set(*s) for s in score):
            reason = 'invalid_odds_score'
        else:
            reason = 'missing_chart'
            index[row['date'], surface, score].append((oid, legacy.name_keys(row['Winner']),
                                                       legacy.name_keys(row['Loser']), pair, common['tournament']))
        audit[oid] = common | dict(status=reason)
    return index, audit, odds.date.max()


def prepare(args, out):
    chart = Path(args.charting_dir)
    files = [chart/'charting-m-matches.csv', *sorted(chart.glob('charting-m-points-*.csv'))]
    odds_file = Path(args.odds_dir)/'tennis_data_2010_2026_combined.csv'
    key = fingerprint([*files, odds_file, Path(__file__), ROOT/'tennis_combined_lab.py', ROOT/'tennis_elo_lab.py'])
    cache = out/f'.features-{key[:20]}-{args.end_year}.pkl'
    if cache.exists():
        return pd.read_pickle(cache)
    print('Validating point sequences and matching local ATP odds', flush=True)
    meta = pd.read_csv(files[0], encoding='latin1')
    meta['date'] = pd.to_datetime(meta.Date.astype(str), format='%Y%m%d', errors='coerce')
    meta = meta[meta.date.dt.year.le(args.end_year)].copy()
    index, odds_audit, latest_odds = odds_records(odds_file, args.end_year)
    grouped = {}
    for path in files[1:]:
        data = pd.read_csv(path, usecols=POINT_COLUMNS, encoding='latin1', low_memory=False)
        for mid, frame in data.groupby('match_id', sort=False):
            grouped[mid] = None if mid in grouped else frame.drop(columns='match_id')[POINT_COLUMNS[1:]]
    joins, matched = [], []
    for row in meta.to_dict('records'):
        mid, day = row['match_id'], row['date']
        surface = elo.surface_key(row['Surface'])
        names = tuple(legacy.normalize(row[f'Player {i}']) for i in (1, 2))
        common = dict(match_id=mid, date=day, surface=surface, tournament=legacy.normalize(row['Tournament']),
                      player1=row['Player 1'], player2=row['Player 2'])
        try:
            if str(row['Best of']).strip() != '3':
                raise ValueError('best_of_five' if str(row['Best of']).strip() == '5' else 'unknown_match_format')
            if len(set(names)) != 2 or any(len(n.split()) < 2 for n in names):
                raise ValueError('ambiguous_player')
            if mid not in grouped:
                raise ValueError('missing_points')
            if grouped[mid] is None:
                raise ValueError('duplicate_points')
            sets, winner, attempts = parse_chart(grouped[mid])
            score = legacy.scores(sets, winner)
            name_keys = [legacy.name_keys(n) for n in names]
            hits = []
            for offset in (0, -1, 1):
                odds_day = day + pd.Timedelta(days=offset)
                hits.extend((hit, offset) for hit in index.get((odds_day, surface, score), ())
                            if hit[1] & name_keys[winner] and hit[2] & name_keys[1-winner])
            if len(hits) != 1:
                raise ValueError('ambiguous_join' if hits else 'missing_odds_or_unmatched_event')
            (oid, _, _, (prob, book), event), offset = hits[0]
            common |= dict(odds_id=oid, odds_date_offset=offset, odds_source=book, odds_tournament=event)
            market1 = prob if winner == 0 else 1-prob
            matched.append((common, names, sets, winner, attempts, market1))
            status = 'joined'
        except ValueError as error:
            status = str(error)
        joins.append(common | dict(status=status))
    reused = Counter(m[0]['odds_id'] for m in matched)
    for row in joins:
        if reused[row.get('odds_id')] > 1:
            row['status'] = 'duplicate_or_ambiguous_chart'
    matches = defaultdict(list)
    for match in matched:
        common = match[0]
        oid = common['odds_id']
        odds_audit[oid]['status'] = 'joined' if reused[oid] == 1 else 'duplicate_or_ambiguous_chart'
        if reused[oid] == 1:
            # Use the later plausible date before allowing a result to inform player history.
            safe_day = common['date'] + pd.Timedelta(days=max(0, common['odds_date_offset']))
            matches[safe_day].append(match)
    history, entries, breaks = History(), [], []
    for day, batch in sorted(matches.items()):
        updates = []
        for common, names, sets, winner, attempts, market1 in batch:
            surface = common['surface']
            # For offset joins, defer availability and conservatively omit all history that
            # might have been unavailable on the chart date.
            snapshot_ok = not common['odds_date_offset'] > 0
            updates.append((names, surface, winner, [serve_counts(attempts, side) for side in (0, 1)]))
            br = first_break(sets)
            if br is None or not snapshot_ok:
                breaks.append(common | dict(status='no_third_set_service_break' if br is None else 'date_uncertain_for_history'))
                continue
            game, server, breaker, score, point = br
            base = common | dict(first_break_game=game, server=common[f'player{server+1}'],
                                 returner=common[f'player{breaker+1}'], first_break_winner=common[f'player{breaker+1}'],
                                 player1_market=market1, player2_market=1-market1, checkpoint_point=point,
                                 set1_score=str(sets[0][-1][-1]), set2_score=str(sets[1][-1][-1]),
                                 third_set_score=str(score), final_winner=common[f'player{winner+1}'])
            breaks.append(base | dict(status='eligible', terminal=game == len(sets[2])))
            if game == len(sets[2]):
                breaks[-1]['status'] = 'terminal_break_no_entry_window'
                continue
            dog = int(market1 > .5)
            for model_side, side in [('breaker', breaker), ('underdog', dog)]:
                if model_side == 'underdog' and market1 == .5:
                    continue
                checkpoint = elo.checkpoint_rows(sets, side)['S3_first_break']
                ordered = (names[side], names[1-side])
                snap = history.snapshot(ordered, surface, day)
                features = live_features(attempts, side, point)
                row = base | checkpoint | snap | features | dict(side=model_side, player=common[f'player{side+1}'],
                    market=market1 if side == 0 else 1-market1, won=int(side == winner))
                row |= {s: int(s == surface) for s in INDICATORS}
                row |= {f'{s}_{f}': row[s]*row[f] for s in INDICATORS for f in ('serve_rate', 'return_rate', 'set_point_diff')}
                entries.append(row)
        history.update(updates, day)
    odds_df = pd.DataFrame(odds_audit.values())
    result = (pd.DataFrame(entries), pd.DataFrame(joins), odds_df, pd.DataFrame(breaks),
              meta.date.max(), latest_odds, key)
    temporary = cache.with_suffix('.tmp')
    pd.to_pickle(result, temporary)
    temporary.replace(cache)
    return result




def audit(args, out, prepared):
    entries, joins, odds, breaks, latest_chart, latest_odds, _ = prepared
    reasons = ('joined', 'missing_chart', 'missing_odds_or_unmatched_event', 'ambiguous_join')
    tables = [('charting', joins), ('odds', odds), ('checkpoint', breaks)]
    coverage = []
    for year in range(2016, args.end_year + 1):
        for surface in (*SURFACES, 'carpet', 'unknown'):
            for category, table in tables:
                mask = table.date.dt.year.eq(year)
                if surface != 'all':
                    mask &= table.surface.eq(surface)
                row = dict(year=year, surface=surface, source=category, records=int(mask.sum()))
                row.update({r: 0 for r in reasons})
                row.update(table.loc[mask, 'status'].value_counts().to_dict())
                coverage.append(row)
    save(out, 'data_coverage.csv', pd.DataFrame(coverage).fillna(0))
    save(out, 'match_join_audit.csv', pd.concat([joins.assign(source='charting'), odds.assign(source='odds')]))
    save(out, 'excluded_matches.csv', pd.concat([t[t.status.ne(ok)].assign(source=s) for
         (s, t), ok in zip(tables, ('joined', 'joined', 'eligible'))]))
    if not entries.empty:
        observed_columns = ['service_points_won', 'service_points', 'return_points_won', 'return_points',
                            'first_serve_points', 'second_serve_points', 'break_points_faced',
                            'break_points_created', 'first_serve', 'second_serve', 'bp_conversion',
                            'bp_defense', 'serve_rate', 'return_rate']
        observed = entries.loc[entries.side.eq('breaker'), ['match_id', *observed_columns]]
        breaks = breaks.merge(observed, on='match_id', how='left', validate='one_to_one')
    save(out, 'first_break_audit.csv', breaks)
    if not entries.empty:
        assert not entries.duplicated(['match_id', 'side']).any()
        historical = entries[['match_id', 'date', 'side', 'surface', 'latest_surface_history',
                              'history_a', 'history_b', 'surface_a', 'surface_b', *HISTORY]].copy()
        assert (historical.latest_surface_history.isna() | historical.latest_surface_history.lt(historical.date)).all()
        historical['missing_player_history'] = historical[['history_a', 'history_b']].min(axis=1).eq(0)
        historical['split'] = split_labels(historical.date)
        save(out, 'historical_feature_audit.csv', historical)
        sample = breaks[breaks.status.eq('eligible')].sample(n=min(8, (breaks.status == 'eligible').sum()),
                                                           random_state=args.seed)
        print(sample[['match_id', 'checkpoint_point', 'first_break_game', 'server', 'third_set_score']].to_string(index=False))
        save(out, '.manual_audit_sample.csv', sample)
    print(f'Latest chart: {latest_chart.date()} | latest ATP odds: {latest_odds.date()} | '
          f'latest eligible: {entries.date.max().date() if len(entries) else "none"}', flush=True)
    for category, table in tables:
        print(category, dict(table.status.value_counts()), flush=True)


def split_labels(dates):
    return np.select([dates.dt.year.lt(2016), dates.dt.year.le(2020), dates.dt.year.le(2022)],
                     ['warmup', 'train', 'validation'], default='evaluation')





def original_model():
    folder = ROOT/'tennis_elo_results'
    columns = ['match', 'stage', 'split', 'date', 'won', *SCORE]
    observations = pd.concat([
        chunk[chunk.stage.eq('S3_first_break')]
        for chunk in pd.read_csv(folder/'observations.csv', usecols=columns, chunksize=100000)
    ], ignore_index=True)
    training = observations[observations.split.isin(['train', 'validation'])]
    cutoff = training.date.max()
    tuning = pd.read_csv(folder/'tuning.csv')
    record = tuning[tuning.stage.eq('S3_first_break') & tuning.model.eq('market_plus_score')].iloc[0]
    assert len(training) == record.train_n + record.validation_n
    model = make_pipeline(StandardScaler(), LogisticRegression(C=record.C, max_iter=500))
    model.fit(elo.features(training, SCORE), training.won)
    holdout = observations[observations.split.eq('test')]
    verified = pd.concat([
        chunk[chunk.stage.eq('S3_first_break') & chunk.model.eq('market_plus_score')]
        for chunk in pd.read_csv(folder/'holdout_predictions.csv',
                                 usecols=['match', 'stage', 'model', 'prediction'], chunksize=200000)
    ])
    check = holdout.merge(verified[['match', 'prediction']], on='match', validate='one_to_one')
    assert len(check) == len(holdout) == len(verified) and len(check) > 0
    error = float(np.max(np.abs(model.predict_proba(elo.features(check, SCORE))[:, 1] - check.prediction)))
    assert error < 1e-10, f'Original holdout reproduction difference: {error}'
    # Use the original market-plus-score proxy design. Fit separate parameters on
    # the old holdout, before any modern-model training or evaluation.
    proxy = make_pipeline(StandardScaler(), LogisticRegression(C=record.C, max_iter=500))
    proxy.fit(elo.features(holdout, SCORE), holdout.won)
    return model, proxy, dict(original_cutoff=cutoff, original_C=record.C,
                              original_verification_n=len(check), original_max_abs_error=error,
                              proxy_training_cutoff=holdout.date.max())


def predict(entries, frozen, proxy):
    modern = entries[entries.side.eq('breaker') & entries.date.dt.year.ge(2016)].copy()
    underdog = entries[entries.side.eq('underdog') & entries.date.dt.year.ge(2016)].copy()
    assert set(underdog.match_id).issubset(set(modern.match_id))
    price = proxy.predict_proba(elo.features(underdog, SCORE))[:, 1]
    underdog['estimated_live_price'] = price
    underdog['candidate_probability'] = frozen.predict_proba(elo.features(underdog, SCORE))[:, 1]
    underdog['model'] = FROZEN
    base_price = underdog.set_index('match_id')[['player', 'estimated_live_price']]
    match = modern.join(base_price, on='match_id', rsuffix='_proxy')
    modern['estimated_live_price'] = match.estimated_live_price.where(
        match.player.eq(match.player_proxy), 1-match.estimated_live_price)
    train = modern[modern.date.dt.year.le(2020)]
    val = modern[modern.date.dt.year.between(2021, 2022)]
    evaluation = modern[modern.date.dt.year.ge(2023)]
    assert not set(train.match_id) & set(val.match_id)
    assert not set(pd.concat([train, val]).match_id) & set(evaluation.match_id)
    assert train.date.max() < val.date.min() <= val.date.max() < evaluation.date.min()
    predictions, fits = [underdog], []
    for name, columns in MODELS.items():
        x, xv = elo.features(train, columns), elo.features(val, columns)
        candidates = []
        for c in (.01, .1, 1., 10.):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
            model.fit(x, train.won)
            candidates.append((log_loss(val.won, model.predict_proba(xv)[:, 1]), c, model))
        _, c, fitted = min(candidates, key=lambda t: t[:2])
        data = modern.copy()
        raw = fitted.decision_function(elo.features(data, columns))
        vraw = fitted.decision_function(xv)
        calibrator = LogisticRegression(C=1.0)
        calibrator.fit(vraw[:, None], val.won)
        data['candidate_probability'] = calibrator.predict_proba(raw[:, None])[:, 1]
        chosen_columns = {}
        if name == 'surface_calibrated':
            for surface, group in val.groupby('surface'):
                if len(group) < 30 or group.won.nunique() < 2:
                    continue
                local = LogisticRegression(C=1.0)
                local.fit(fitted.decision_function(elo.features(group, columns))[:, None], group.won)
                mask = data.surface.eq(surface)
                data.loc[mask, 'candidate_probability'] = local.predict_proba(raw[mask, None])[:, 1]
                chosen_columns[surface] = [float(local.intercept_[0]), float(local.coef_[0, 0])]
        data['model'] = name
        fits.append(dict(model=name, C=c, fit_n=len(train), calibration_n=len(val),
                         fit_cutoff=train.date.max(), calibration_cutoff=val.date.max(),
                         features=json.dumps(columns), coefficients=json.dumps(fitted[-1].coef_[0].tolist()),
                         means=json.dumps(fitted[0].mean_.tolist()), scale=json.dumps(fitted[0].scale_.tolist()),
                         intercept=fitted[-1].intercept_[0], calibration_intercept=calibrator.intercept_[0],
                         calibration_slope=calibrator.coef_[0, 0], surface_calibration=json.dumps(chosen_columns)))
        predictions.append(data)
    pred = pd.concat(predictions, ignore_index=True)
    pred['price_source'] = 'separately_fitted_legacy_market_plus_score_proxy_2014_2015'
    pred['split'] = split_labels(pred.date)
    return pred, fits


def calibration(y, prob):
    n = len(y)
    if not n:
        return dict(n=0, accuracy=np.nan, calibration_bias=np.nan, ece=np.nan, brier=np.nan, log_loss=np.nan,
                    mean_probability=np.nan, actual=np.nan)
    prob = np.clip(prob, 1e-12, 1-1e-12)
    residual = prob-y
    return dict(n=n, accuracy=np.mean((prob >= .5) == y), calibration_bias=np.mean(residual),
                ece=np.abs(np.bincount(np.minimum(9, (prob*10).astype(int)), weights=residual)).sum()/n,
                brier=np.mean(residual**2), log_loss=-np.mean(y*np.log(prob)+(1-y)*np.log1p(-prob)),
                mean_probability=np.mean(prob), actual=np.mean(y))


def drawdown_multiplier(opening, peak):
    # Compare balances so equality at 5%, 10% or 15% enters the next band.
    if opening <= peak * .85:
        return .25
    if opening <= peak * .90:
        return .50
    if opening <= peak * .95:
        return .75
    return 1.


def losing_streak_multiplier(settled_losses):
    if settled_losses >= 5:
        return .25
    if settled_losses >= 3:
        return .50
    return 1.


def probability_multiplier(probability):
    # Entry rules only pass probabilities of 60% or higher.
    if probability < .70:
        return .25
    if probability < .80:
        return .50
    if probability < .90:
        return .75
    return 1.


def bankroll(days, initial, fraction, detail=False, dates=None, modifier_mask='000'):
    """Compound stakes from settled opening bankroll; NO artificial daily cap.

    With date-only historical records, every entry for a calendar day is placed
    before any of that day's positions settle. Thus the sizing bankroll is the
    *same opening settled bankroll* for every entry that day; profits only
    become eligible for compounding on the next day. This avoids pretending to
    know intraday settlement order. Open stakes are reserved from available cash.

    When there isn't enough free cash for a full requested stake, a partial
    position uses the remaining cash. Never borrow or reuse reserved capital.
    Fractional shares are retained to match the original proxy backtest.
    """
    if not math.isfinite(initial) or initial <= 0:
        raise ValueError('initial bankroll must be positive and finite')
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('stake fraction must lie between 0 and 1')
    if len(modifier_mask) != 3 or any(bit not in '01' for bit in modifier_mask):
        raise ValueError('modifier_mask must be three binary digits')

    cash = peak = float(initial)
    max_drawdown = exposure = deployed = position_roi = 0.
    predicted_sum = proxy_sum = effective_sum = 0.
    wins = losses = streak = max_streak = skipped = active = cash_limited = 0
    positions, ledger = [], []
    drawdown_on, streak_on, probability_on = (bit == '1' for bit in modifier_mask)
    for day_index, batch in enumerate(days):
        if not batch and not detail:
            continue
        opening = cash
        opening_streak = streak
        dd_factor = drawdown_multiplier(opening, peak) if drawdown_on else 1.
        streak_factor = losing_streak_multiplier(opening_streak) if streak_on else 1.
        adjusted_fraction = fraction * dd_factor * streak_factor
        open_cost = payout = 0.
        day_positions = []
        day_limited = 0
        date = dates[day_index] if dates is not None else day_index
        for match_id, prob, market, proxy_price, effective, won in batch:
            probability_factor = probability_multiplier(prob) if probability_on else 1.
            target_stake = opening * adjusted_fraction * probability_factor
            if not math.isfinite(target_stake) or target_stake <= 0 or cash <= 1e-12:
                skipped += 1
                continue

            # Solvency is the ONLY aggregate exposure limit. Never enforce a
            # daily cap or skip an affordable partial position.
            actual_stake = min(target_stake, cash)
            limited = actual_stake + 1e-10 < target_stake
            cash -= actual_stake
            if cash < 1e-10:
                cash = 0.
            assert cash >= 0, 'paper account must never borrow'
            open_cost += actual_stake
            cash_limited += int(limited)
            day_limited += int(limited)
            shares = actual_stake / effective
            proceeds = shares * won
            payout += proceeds
            wins += won
            losses += 1-won
            streak = 0 if won else streak+1
            max_streak = max(max_streak, streak)
            position_roi += won/effective-1
            predicted_sum += prob
            proxy_sum += proxy_price
            effective_sum += effective
            if detail:
                day_positions.append(dict(match_id=match_id, date=date, market_probability=market,
                    estimated_live_price=proxy_price, candidate_probability=prob, effective_entry_price=effective,
                    transaction_cost=effective-proxy_price, estimated_edge=prob-effective,
                    price_source='separately_fitted_legacy_market_plus_score_proxy_2014_2015',
                    opening_bankroll=opening, target_stake=target_stake, cash_limited=limited,
                    opening_settled_drawdown=1-opening/peak, opening_settled_losing_streak=opening_streak,
                    drawdown_multiplier=dd_factor, losing_streak_multiplier=streak_factor,
                    probability_multiplier=probability_factor,
                    cost_basis=actual_stake, shares=shares, won=won, payout=proceeds,
                    settled_profit=proceeds-actual_stake))
        if detail:
            assert len({p['match_id'] for p in day_positions}) == len(day_positions)
            positions.extend(day_positions)
            ledger.append(dict(date=date, opening_cash=opening, entry_cash=cash,
                               unsettled_cost_basis=open_cost,
                               realized_equity_before_settlement=cash+open_cost,
                               closing_cash=cash+payout, cash_limited_entries=day_limited,
                               daily_settled_profit=payout-open_cost,
                               cumulative_settled_profit=cash+payout-initial))
        if open_cost:
            active += 1
            deployed += open_cost
            exposure = max(exposure, open_cost)
        cash += payout
        peak = max(peak, cash)
        max_drawdown = max(max_drawdown, 1-cash/peak)
    n = wins+losses
    if detail:
        assert len({p['match_id'] for p in positions}) == len(positions)
    return dict(positions=n, wins=wins, losses=losses, win_rate=wins/n if n else np.nan,
                average_position_roi=position_roi/n if n else np.nan,
                average_predicted_probability=predicted_sum/n if n else np.nan,
                average_modeled_entry_price=proxy_sum/n if n else np.nan,
                average_effective_entry_price=effective_sum/n if n else np.nan,
                profit_over_capital_deployed=(cash-initial)/deployed if deployed else np.nan,
                amount_wagered=deployed, net_profit=cash-initial, starting_bankroll=initial,
                final_bankroll=cash, bankroll_roi=cash/initial-1,
                daily_compounded_roi=(cash/initial)**(1/len(days))-1 if days else np.nan,
                max_realized_equity_drawdown=max_drawdown, longest_losing_streak=max_streak,
                active_days=active, calendar_days=len(days), maximum_simultaneous_exposure=exposure,
                cash_skips=skipped, cash_limited_positions=cash_limited), positions, ledger


def day_batches(frame, dates, cost):
    days = [[] for _ in dates]
    if not len(frame):
        return days
    start = dates[0]
    for row in frame.itertuples(index=False):
        price = row.estimated_live_price + cost
        if math.isfinite(price) and 0 < price < 1 and row.candidate_probability > price:
            days[(row.date-start).days].append((row.match_id, row.candidate_probability, row.market,
                                               row.estimated_live_price, price, row.won))
    return days


def bootstrap(days, initial, fraction, block, runs, seed, modifier_mask):
    n = len(days)
    if n < block:
        return dict(block_days=block, replications=0, inference='too_short_for_one_block')
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(runs):
        starts = rng.integers(0, n-block+1, size=math.ceil(n/block))
        sample = [day for i in starts for day in days[i:i+block]][:n]
        metrics, _, _ = bankroll(sample, initial, fraction, modifier_mask=modifier_mask)
        values.append([metrics[k] for k in ('final_bankroll', 'bankroll_roi',
                       'max_realized_equity_drawdown', 'longest_losing_streak')])
    bank, roi, dd, streak = np.array(values).T
    return dict(block_days=block, replications=runs, inference='short_period' if n < 5*block else 'reported',
                median_final_bankroll=np.median(bank), mean_final_bankroll=np.mean(bank),
                p05_final_bankroll=np.quantile(bank, .05), p95_final_bankroll=np.quantile(bank, .95),
                median_roi=np.median(roi), p05_roi=np.quantile(roi, .05), p95_roi=np.quantile(roi, .95),
                probability_below_start=np.mean(bank < initial), probability_positive_roi=np.mean(roi > 0),
                median_max_drawdown=np.median(dd), p95_max_drawdown=np.quantile(dd, .95),
                p95_losing_streak=np.quantile(streak, .95))




def grid(args):
    surfaces = SURFACES if args.surface == 'all' else (args.surface,)
    thresholds = (.60, .70, .80, .85, .90, .95)
    fractions = (.005, .01, .02, .03, .04, .05)
    costs = (.01, .02, .03, .05)
    if args.quick:
        thresholds, fractions, costs = (.60, .85), (.01,), (.02,)
    return list(itertools.product(surfaces, thresholds, fractions, costs, MODIFIER_MASKS))


def periods(args, latest_odds):
    result = [('training', '2016-2020', pd.Timestamp('2016-01-01'), pd.Timestamp('2020-12-31')),
              ('validation', '2021-2022', pd.Timestamp('2021-01-01'), pd.Timestamp('2022-12-31'))]
    for year in range(max(args.start_year, 2023), args.end_year+1):
        first = pd.Timestamp(year, 1, 1)
        last = min(pd.Timestamp(year, 12, 31), latest_odds)
        if first <= last:
            result.append(('annual', str(year), first, last))
    return result


def choices(model, combinations, periods_to_run, data, initial):
    rows, calibration_rows = [], []
    for kind, label, first, last in periods_to_run:
        dates = pd.date_range(first, last)
        period = data[data.date.between(first, last)]
        groups, batches = {}, {}
        for surface, threshold, fraction, cost, modifier_mask in combinations:
            key = surface, threshold
            if key not in groups:
                eligible = period if surface == 'all' else period[period.surface.eq(surface)]
                selected = eligible[eligible.candidate_probability.ge(threshold)]
                groups[key] = (selected, len(eligible), calibration(selected.won.to_numpy(),
                                                                       selected.candidate_probability.to_numpy()))
                if not any(r['period'] == label and r['surface'] == surface and r['population'] == 'eligible'
                           for r in calibration_rows):
                    calibration_rows.append(dict(model=model, period=label, surface=surface, population='eligible',
                                                 **calibration(eligible.won.to_numpy(), eligible.candidate_probability.to_numpy())))
                calibration_rows.append(dict(model=model, period=label, surface=surface, threshold=threshold,
                                             population='threshold_selected', **groups[key][2]))
            selected, eligible_n, cal = groups[key]
            price_key = surface, threshold, cost
            if price_key not in batches:
                batches[price_key] = day_batches(selected, dates, cost)
            days = batches[price_key]
            metrics, _, _ = bankroll(days, initial, fraction, modifier_mask=modifier_mask)
            rows.append(dict(model=model, phase=kind, period=label, surface=surface, threshold=threshold,
                stake_fraction=fraction, transaction_cost=cost, modifier_mask=modifier_mask, status='proxy',
                eligible_matches=eligible_n, threshold_selected=cal['n'],
                calibration_bias=cal['calibration_bias'], ece=cal['ece'], brier=cal['brier'], log_loss=cal['log_loss'],
                threshold_mean_probability=cal['mean_probability'],
                **metrics))
    return pd.DataFrame(rows), pd.DataFrame(calibration_rows)


def freeze(validation):
    # Select a rule per model/cost, retaining a no-action policy when validation
    # has fewer than 20 positions or fails to beat cash.
    frozen = []
    for (model, cost), group in validation.groupby(['model', 'transaction_cost']):
        ranked = group[group.positions.ge(20) & group.net_profit.gt(0)].sort_values(
            ['bankroll_roi', 'max_realized_equity_drawdown', 'stake_fraction', 'threshold', 'surface', 'modifier_mask'],
            ascending=[False, True, True, True, True, True])
        if ranked.empty:
            frozen.append(dict(model=model, transaction_cost=cost, policy='cash',
                               surface='all', threshold=1., stake_fraction=0., validation_positions=0,
                               validation_roi=0., modifier_mask='000', frozen_as_of='2022-12-31'))
        else:
            r = ranked.iloc[0]
            frozen.append(dict(model=model, transaction_cost=cost, policy='positive_validation_proxy_roi',
                               surface=r.surface, threshold=r.threshold, stake_fraction=r.stake_fraction,
                               validation_positions=r.positions, validation_roi=r.bankroll_roi,
                               modifier_mask=r.modifier_mask, frozen_as_of='2022-12-31'))
    return frozen


def replay_frozen(rule, periods_to_run, data, args):
    output, positions, ledgers, uncertainty = [], [], [], []
    for kind, label, first, last in periods_to_run:
        assert pd.Timestamp(rule['frozen_as_of']) < first
        query = data.date.between(first, last) & data.candidate_probability.ge(rule['threshold'])
        if rule['surface'] != 'all':
            query &= data.surface.eq(rule['surface'])
        selected = data[query]
        dates = pd.date_range(first, last)
        days = day_batches(selected, dates, rule['transaction_cost'])
        metrics, pos, ledger = bankroll(days, args.bankroll, rule['stake_fraction'], detail=True, dates=dates,
                                          modifier_mask=rule['modifier_mask'])
        identification = rule | dict(period=label, phase=kind)
        output.append(identification | metrics)
        positions.extend(identification | entry for entry in pos)
        ledgers.extend(identification | day for day in ledger)
        for block in (7, 14, 30):
            uncertainty.append(identification | bootstrap(days, args.bankroll, rule['stake_fraction'],
                                                          block, args.bootstrap_runs, args.seed, rule['modifier_mask']))
    return output, positions, ledgers, uncertainty


def simulate(args, out, pred, latest_odds, key):
    current_periods = periods(args, latest_odds)
    pre_eval = current_periods[:2]
    annual = current_periods[2:]
    assert annual, 'No evaluation period overlaps the local odds'
    continuous = ('continuous', '2023-2026' if args.end_year == 2026 else f'2023-{args.end_year}',
                  pd.Timestamp('2023-01-01'), min(latest_odds, pd.Timestamp(args.end_year, 12, 31)))
    combinations = grid(args)
    groups = {model: group.sort_values(['date', 'match_id']) for model, group in pred.groupby('model')}
    signature = hashlib.sha256(repr((key, combinations, current_periods, args.bankroll)).encode()).hexdigest()[:20]

    def run(model, phase, periods_to_run):
        cache = out/f'.grid-{signature}-{phase}-{model}.pkl'
        if args.resume and cache.exists():
            return pd.read_pickle(cache)
        result = choices(model, combinations, periods_to_run, groups[model], args.bankroll)
        temporary = cache.with_suffix('.tmp')
        pd.to_pickle(result, temporary)
        temporary.replace(cache)
        print(f'{phase}: {model} ({len(result[0]):,} configuration-periods)', flush=True)
        return result

    def replay(rule):
        name = rule['model']
        tag = hashlib.sha256(repr((signature, rule, args.seed, args.bootstrap_runs)).encode()).hexdigest()[:20]
        checkpoint = out/f'.replay-{tag}.pkl'
        if args.resume and checkpoint.exists():
            return pd.read_pickle(checkpoint)
        result = replay_frozen(rule, [*annual, continuous], groups[name], args)
        partial = checkpoint.with_suffix('.tmp')
        pd.to_pickle(result, partial)
        partial.replace(checkpoint)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        train_tables = list(pool.map(lambda m: run(m, 'development', pre_eval), groups))
        development = pd.concat([t[0] for t in train_tables], ignore_index=True)
        validation = development[development.phase.eq('validation')]
        rules = freeze(validation)
        save(out, 'frozen_rules.csv', rules)
        test_tables = list(pool.map(lambda m: run(m, 'exploratory', annual), groups))
        frozen_outputs = list(pool.map(replay, rules))
    explored = pd.concat([t[0] for t in test_tables], ignore_index=True)
    explored['evaluation_status'] = 'exploratory_grid'
    trained = development[development.phase.eq('training')]
    save(out, 'training_results.csv', trained)
    save(out, 'validation_results.csv', validation)
    cal = pd.concat([t[1] for t in train_tables+test_tables], ignore_index=True)
    save(out, 'calibration.csv', cal)
    comparison = cal[cal.population.eq('eligible') & cal.surface.eq('all')].copy()
    comparison['candidate_side'] = np.where(comparison.model.eq(FROZEN), 'prematch_underdog', 'first_break_winner')
    comparison['potential_original_training_overlap'] = False
    comparison['assessment'] = np.where(comparison.period.isin([a[1] for a in annual]), 'holdout', 'development')
    save(out, 'model_comparison.csv', comparison)
    results, positions, ledger, uncertainty = [sum((r[i] for r in frozen_outputs), []) for i in range(4)]
    frozen_results = pd.DataFrame(results)
    frozen_results['evaluation_status'] = 'frozen_2022'
    save(out, 'continuous_results.csv', frozen_results[frozen_results.phase.eq('continuous')])
    all_annual = pd.concat([explored, frozen_results[frozen_results.phase.eq('annual')]], ignore_index=True)
    save(out, 'annual_results.csv', all_annual)
    save(out, 'paper_positions.csv', positions, None if positions else
         ['model', 'period', 'match_id', 'date', 'estimated_live_price', 'effective_entry_price',
          'candidate_probability', 'market_probability', 'transaction_cost', 'estimated_edge', 'price_source'])
    save(out, 'bankroll_history.csv', ledger)
    save(out, 'bootstrap_results.csv', uncertainty)
    # Each comparison retains the other axes so the user can compare like-for-like.
    for axis, name in [('surface', 'surface'), ('threshold', 'threshold'), ('stake_fraction', 'staking'),
                       ('transaction_cost', 'transaction_cost')]:
        table = explored if name != 'staking' else all_annual
        save(out, f'{name}_comparison.csv', table.sort_values([axis, 'period', 'model']))
    print('Holdout accuracy and calibration', comparison[comparison.assessment.eq('holdout')][
        ['period', 'model', 'n', 'accuracy', 'brier', 'ece']].to_string(index=False), sep='\n')
    for axis in ('surface', 'period', 'threshold', 'stake_fraction', 'modifier_mask', 'transaction_cost'):
        summary = explored.groupby(axis).agg(configurations=('model', 'size'),
                   median_proxy_roi=('bankroll_roi', 'median'), mean_positions=('positions', 'mean'))
        print(f'Exploratory proxy performance by {axis}', summary.to_string(), sep='\n')
    print('Modifier mask order: drawdown, losing streak, probability. All eight combinations replayed.')
    print('Frozen rules, continuous proxy performance', frozen_results[frozen_results.phase.eq('continuous')][
          ['model', 'transaction_cost', 'modifier_mask', 'policy', 'positions', 'final_bankroll']].to_string(index=False), sep='\n')
    risk = pd.DataFrame(uncertainty)
    print('Continuous bootstrap downside, 14-day blocks', risk[risk.phase.eq('continuous') & risk.block_days.eq(14)][
          ['model', 'transaction_cost', 'p05_final_bankroll', 'probability_below_start']].to_string(index=False), sep='\n')
    return dict(exploratory_configuration_periods=len(explored), frozen_rule_count=len(rules),
                bootstrap_scope='frozen rules, annual and continuous', bootstrap_rows=len(risk))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--charting-dir', default='tennis_charting')
    parser.add_argument('--odds-dir', default='tennis_odds_mirror')
    parser.add_argument('--output-dir', default='results/tennis_recent_lab')
    parser.add_argument('--start-year', default=2021, type=int)
    parser.add_argument('--end-year', default=2026, type=int)
    parser.add_argument('--bankroll', default=200, type=float)
    parser.add_argument('--bootstrap-runs', default=1000, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--surface', default='all', choices=SURFACES)
    for flag in ('audit-only', 'quick', 'resume'):
        parser.add_argument(f'--{flag}', action='store_true')
    args = parser.parse_args()
    if not 2016 <= args.start_year <= args.end_year or args.end_year < 2023:
        parser.error('Require 2016 <= start year <= end year and end year >= 2023')
    if not math.isfinite(args.bankroll) or args.bankroll <= 0 or min(args.bootstrap_runs, args.workers) <= 0:
        parser.error('Bankroll, bootstrap runs and workers must be positive')
    if args.quick:
        args.bootstrap_runs = min(args.bootstrap_runs, 20)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prepared = prepare(args, out)
    audit(args, out, prepared)
    if args.audit_only:
        return
    entries, _, _, _, latest_chart, latest_odds, key = prepared
    original, proxy, metadata = original_model()
    pred, fits = predict(entries, original, proxy)
    save(out, 'model_predictions.csv', pred[['match_id', 'date', 'surface', 'split', 'model', 'side', 'player', 'won',
                                             'market', 'estimated_live_price', 'candidate_probability', 'price_source']])
    scope = simulate(args, out, pred, latest_odds, key)
    save(out, 'run_metadata.csv', [dict(source_fingerprint=key, latest_chart_date=latest_chart, latest_odds_date=latest_odds,
        latest_eligible_date=entries.date.max(), quick=args.quick, seed=args.seed, bankroll=args.bankroll,
        bootstrap_runs=args.bootstrap_runs, requested_start_year=args.start_year, end_year=args.end_year,
        staking_policy='compounded percentage of opening settled bankroll on each calendar day',
        daily_exposure_cap='none; available cash is the only total exposure constraint',
        same_day_execution='enter all same-day positions before settling any of them',
        insufficient_cash_policy='use partial stake up to available cash; no borrowing',
        share_policy='fractional proxy shares',
        split_policy='fixed 2016-2020 fit, 2021-2022 calibration and selection; start-year limits annual holdouts',
        modifier_status='all eight combinations replayed from verified historical chat specification',
        modifier_source=MODIFIER_SOURCE, modifier_mask_order='drawdown, losing streak, probability',
        modifier_drawdown_bands='[0,5%):1; [5%,10%):.75; [10%,15%):.50; [15%,100%]:.25',
        modifier_streak_bands='0-2:1; 3-4:.50; 5+:.25',
        modifier_probability_bands='[60%,70%):.25; [70%,80%):.50; [80%,90%):.75; [90%,100%]:1',
        modifier_application='multiply enabled factors; opening settled balance, peak and trailing settled losses',
        same_day_streak_order='match ID order for settlements with only dates',
        price_source='separate legacy score model fitted on 2014-2015; modeled proxy only',
        price_limitation='no executable quotes, timestamps, market depth, slippage or fill verification',
        original_holdout_contamination='none for 2023 onward based on verified 2013 training cutoff',
        original_coefficients=json.dumps(original[-1].coef_[0].tolist()), original_intercept=original[-1].intercept_[0],
        original_means=json.dumps(original[0].mean_.tolist()), original_scale=json.dumps(original[0].scale_.tolist()),
        candidate_model_fits=json.dumps(fits, default=str), **metadata, **scope)])
    print('Prices are historical model proxies for hypothetical paper positions. Executable quotes and fills are unavailable.')


if __name__ == '__main__':
    main()



