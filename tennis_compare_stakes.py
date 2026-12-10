"""Paired historical PAPER-only replay of tennis third-set first-break staking rules.

Reads tennis_recent_lab.py's historical model_predictions.csv and uses its *same*
day_batches / bankroll / bootstrap functions for apples-to-apples comparisons.
Does not fetch live markets, connect wallets, or place orders.

From the tennis-calibration directory:
  python tennis_compare_stakes.py --quick
  python tennis_compare_stakes.py --bootstrap-runs 1000
  python tennis_compare_stakes.py --bootstrap-runs 1000 --full-grid

Warning: 'estimated_live_price' is a modeled historical price, NOT an
executable live quote. Observed returns are proxy-only research outcomes.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import tennis_recent_lab as lab


@dataclass(frozen=True)
class Policy:
    name: str
    threshold: float
    fraction: float
    mask: str
    comparison_role: str = 'prespecified'
    match_source: str = ''


def policies(full_grid: bool) -> list[Policy]:
    if full_grid:
        rates = (0.005, 0.01, 0.02, 0.03, 0.04, 0.05)
        ret = []
        for rate in rates:
            name = f'{rate*100:g}pct'
            ret += [Policy(f'70_fixed_{name}', 0.70, rate, '000'),
                    Policy(f'70_scaled_{name}', 0.70, rate, '001'),
                    Policy(f'60_scaled_{name}', 0.60, rate, '001', 'exploratory_different_entry_threshold')]
        return ret
    return [
        Policy('A_70_fixed_5pct', 0.70, 0.05, '000'),
        Policy('B_70_scaled_5pct', 0.70, 0.05, '001'),
        Policy('C_70_fixed_2pct', 0.70, 0.02, '000'),
        Policy('D_70_scaled_2pct', 0.70, 0.02, '001'),
        Policy('E_60_scaled_5pct', 0.60, 0.05, '001', 'exploratory_different_entry_threshold'),
    ]


def load_predictions(path: Path, audit_dir: Path | None = None) -> pd.DataFrame:
    """Load valid breaker predictions; audit missing *proxy prices* explicitly.

    A missing modeled price is not a trade at an assumed price. Reject that
    candidate rather than imputing a quote or silently excluding the record.
    Core match identifiers, dates, outcomes, and model probabilities remain
    mandatory; missing core data is a data-integrity error.
    """
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run tennis_recent_lab.py locally to generate model_predictions.csv.')

    df = pd.read_csv(path, low_memory=False, parse_dates=['date'])
    needed = ['match_id', 'date', 'surface', 'model', 'side', 'won', 'market',
              'estimated_live_price', 'candidate_probability']
    missing_columns = [key for key in needed if key not in df.columns]
    if missing_columns:
        raise ValueError(f'Prediction CSV lacks required columns: {missing_columns}')

    df = df[(df.model == 'surface_serve_return') & (df.side == 'breaker')].copy()
    if df.empty:
        raise ValueError('No surface_serve_return / breaker predictions found.')

    for field in ('won', 'market', 'estimated_live_price', 'candidate_probability'):
        df[field] = pd.to_numeric(df[field], errors='coerce')

    # Print and save a precise audit BEFORE treating any missing values as
    # untradable. This commonly happens when the original lab cannot compute
    # a third-set price proxy for an exactly-even pre-match market.
    null_counts = df[needed].isna().sum()
    print(f'Loaded {len(df)} surface_serve_return / breaker predictions', flush=True)
    if (null_counts > 0).any():
        print('Missing/invalid prediction fields (after numeric conversion):',
              null_counts[null_counts > 0].to_dict(), flush=True)

    if df.duplicated('match_id').any():
        duplicates = df.loc[df.duplicated('match_id', keep=False), 'match_id'].head(8).tolist()
        raise ValueError(f'Duplicate match IDs in model predictions: {duplicates}. Refusing replay.')

    core = ['match_id', 'date', 'surface', 'won', 'market', 'candidate_probability']
    malformed = df[core].isna().any(axis=1)
    if malformed.any():
        sample = df.loc[malformed, needed].head(8).to_string(index=False)
        raise ValueError(f'{malformed.sum()} predictions have missing core fields. '
                         f'Regenerate model_predictions.csv or fix the source rows. Examples:\n{sample}')

    if not df.won.isin([0, 1]).all():
        raise ValueError('Non-binary settlement outcomes in model predictions.')
    if not df.candidate_probability.between(0, 1).all():
        raise ValueError('Invalid model probabilities.')
    if not df.market.between(0, 1).all():
        raise ValueError('Invalid pre-match market probabilities.')
    if (df.date.dt.year < 2016).any():
        raise ValueError('Unexpected earlier-than-2016 model predictions.')

    bad_price = df.estimated_live_price.notna() & ~df.estimated_live_price.between(0, 1)
    if bad_price.any():
        sample = df.loc[bad_price, ['match_id', 'estimated_live_price']].head(8)
        raise ValueError(f'Invalid nonmissing proxy prices:\n{sample.to_string(index=False)}')

    absent = df.estimated_live_price.isna()
    if absent.any():
        excluded = df.loc[absent].copy()
        excluded['exclusion_reason'] = 'missing_historical_live_price_proxy'
        if audit_dir is not None:
            audit_dir.mkdir(parents=True, exist_ok=True)
            excluded.to_csv(audit_dir / 'excluded_prediction_prices.csv', index=False)
            summary = (excluded.assign(year=excluded.date.dt.year)
                       .groupby(['year', 'surface'], dropna=False).size()
                       .rename('missing_proxy_price_rows').reset_index())
            summary.to_csv(audit_dir / 'missing_proxy_price_coverage.csv', index=False)
        print(f'WARNING: Excluding {len(excluded)} / {len(df)} rows with no historical '
              f'live-price proxy. These cannot be evaluated fairly at an invented price.', flush=True)
        print('Examples:', excluded[['match_id', 'date', 'market']].head(5).to_dict('records'), flush=True)
        df = df.loc[~absent].copy()

    if df.empty:
        raise ValueError('No valid predictions remain after excluding missing price proxies.')
    if 'price_source' in df:
        print('Historical price sources:', df.price_source.dropna().unique().tolist(), flush=True)
    return df.sort_values(['date', 'match_id']).reset_index(drop=True)


def get_end_date(root: Path, data: pd.DataFrame, specified: str | None) -> pd.Timestamp:
    if specified:
        return pd.Timestamp(specified).normalize()
    meta = root / 'run_metadata.csv'
    if meta.exists():
        frame = pd.read_csv(meta, low_memory=False)
        if not frame.empty and 'latest_odds_date' in frame and pd.notna(frame.iloc[0].latest_odds_date):
            return pd.Timestamp(frame.iloc[0].latest_odds_date).normalize()
    return data.date.max().normalize()


def make_days(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
              threshold: float, cost: float):
    dates = pd.date_range(start, end, freq='D')
    selected = frame[frame.date.between(start, end) & frame.candidate_probability.ge(threshold)]
    return dates, lab.day_batches(selected, dates, cost)


def solve_matched_fraction(frame: pd.DataFrame, cost: float, rule: Policy,
                           initial: float, seed_start='2021-01-01', seed_end='2022-12-31') -> tuple[float, int]:
    # Match the actual fraction of each validation-opening bankroll invested by
    # the scaled policy, avoiding any post-2022 tuning.
    dates, days = make_days(frame, pd.Timestamp(seed_start), pd.Timestamp(seed_end), rule.threshold, cost)
    _, positions, _ = lab.bankroll(days, initial, rule.fraction, True, dates, rule.mask)
    if not positions:
        raise ValueError(f'Cannot determine matched fixed fraction: no validation positions for {rule.name} at {cost}')
    values = [p['cost_basis'] / p['opening_bankroll'] for p in positions]
    result = float(np.mean(values))
    if not (0 < result <= 1):
        raise AssertionError('Invalid validation-matched fraction')
    return result, len(values)


def add_matched(pols: list[Policy], frame: pd.DataFrame, cost: float,
                initial: float) -> tuple[list[Policy], list[dict]]:
    result, details = list(pols), []
    for p in pols:
        if p.mask != '001':
            continue
        rate, n = solve_matched_fraction(frame, cost, p, initial)
        result.append(Policy(p.name + '_valmatched_fixed', p.threshold, rate, '000',
                             'validation_2021_2022_exposure_matched', p.name))
        details.append(dict(source_policy=p.name, price_cost=cost,
                            matched_fixed_fraction=rate, validation_positions=n))
    return result, details


def replay(dates: pd.DatetimeIndex, days: list, policy: Policy,
           initial: float, detailed: bool):
    # Defer to uploaded historical lab, so stake accounting is identical.
    return lab.bankroll(days, initial, policy.fraction,
                        detail=detailed, dates=dates if detailed else None,
                        modifier_mask=policy.mask)


def period_slices(start: pd.Timestamp, end: pd.Timestamp):
    spans = [('continuous', start, end)]
    for year in range(start.year, end.year + 1):
        s, e = max(start, pd.Timestamp(year, 1, 1)), min(end, pd.Timestamp(year, 12, 31))
        if s <= e:
            spans.append((str(year), s, e))
    return spans


def paired_bootstrap(days_a: list, days_b: list, a: Policy, b: Policy,
                     initial: float, runs: int, block: int, seed: int) -> dict:
    if len(days_a) != len(days_b):
        raise AssertionError('Paired strategies have different calendar windows')
    n = len(days_a)
    if n < block:
        return dict(block_days=block, replications=0, status='too_short')
    rng = np.random.default_rng(seed)
    delta_return, delta_dd, better_growth, lower_dd = [], [], 0, 0
    for _ in range(runs):
        starts = rng.integers(0, n-block+1, size=math.ceil(n/block))
        indices = [index for k in starts for index in range(k, k+block)][:n]
        sim_a = [days_a[index] for index in indices]
        sim_b = [days_b[index] for index in indices]
        va, _, _ = replay(pd.DatetimeIndex([]), sim_a, a, initial, False)
        vb, _, _ = replay(pd.DatetimeIndex([]), sim_b, b, initial, False)
        diff = vb['bankroll_roi'] - va['bankroll_roi']
        dd_diff = vb['max_realized_equity_drawdown'] - va['max_realized_equity_drawdown']
        delta_return.append(diff)
        delta_dd.append(dd_diff)
        better_growth += diff > 0
        lower_dd += dd_diff < 0
    return dict(block_days=block, replications=runs, status='proxy_bootstrap_only',
                median_B_minus_A_roi=float(np.median(delta_return)),
                p05_B_minus_A_roi=float(np.quantile(delta_return, .05)),
                p95_B_minus_A_roi=float(np.quantile(delta_return, .95)),
                bootstrap_probability_B_outperforms_A=better_growth/runs,
                median_B_minus_A_drawdown=float(np.median(delta_dd)),
                bootstrap_probability_B_lower_drawdown=lower_dd/runs)


def write_csv(out: Path, name: str, rows: list[dict]):
    if rows:
        pd.DataFrame(rows).to_csv(out/name, index=False)


def run(args) -> None:
    root = Path(args.results_dir)
    out = Path(args.output_dir) if args.output_dir else root/'stake_comparison'
    out.mkdir(parents=True, exist_ok=True)
    pred = load_predictions(root/'model_predictions.csv', out)
    start = pd.Timestamp(args.start_date).normalize()
    end = get_end_date(root, pred, args.end_date)
    if start >= end or end > pd.Timestamp.today() + pd.Timedelta(days=2):
        raise ValueError(f'Invalid date range: {start} -> {end}')
    holdout = pred[pred.date.between(start, end)]
    if holdout.empty:
        raise ValueError('No matching post-2022 historical predictions in specified period.')
    print(f'Historical proxy replay: {start.date()} to {end.date()}; '
          f'{len(holdout)} unique eligible prediction rows; latest match {holdout.date.max().date()}')
    print('NO LIVE MARKET QUOTES. These are modeled prices; outputs are NOT executable returns.')
    costs = args.costs
    all_results, annual, trades, histories, boot, matched = [], [], [], [], [], []
    paired = []
    for cost in costs:
        rules = policies(args.full_grid)
        if args.with_matched_fixed:
            rules, row = add_matched(rules, pred, cost, args.bankroll)
            matched += row
        for label, s, e in period_slices(start, end):
            day_cache = {}
            rows_by_policy = {}
            pol_by_name = {p.name: p for p in rules}
            for p in rules:
                if p.threshold not in day_cache:
                    day_cache[p.threshold] = make_days(holdout, s, e, p.threshold, cost)
                dates, days = day_cache[p.threshold]
                # Full detail is collected only once per policy/window for transparency.
                stats, pos, hist = replay(dates, days, p, args.bankroll, True)
                record = dict(policy=p.name, period=label, cost_per_share=cost,
                              threshold=p.threshold, base_stake=p.fraction,
                              modifier_mask=p.mask, role=p.comparison_role,
                              starting_date=s.date(), ending_date=e.date(),
                              price_type='historical_model_proxy',
                              model='surface_serve_return', **stats)
                (all_results if label == 'continuous' else annual).append(record)
                rows_by_policy[p.name] = (p, days, stats)
                if label == 'continuous':
                    trades.extend(dict(policy=p.name, scenario_cost_per_share=cost, **r) for r in pos)
                    histories.extend(dict(policy=p.name, transaction_cost=cost, **r) for r in hist)
                    for block in args.blocks:
                        b = lab.bootstrap(days, args.bankroll, p.fraction, block,
                                          args.bootstrap_runs, args.seed, p.mask)
                        boot.append(dict(policy=p.name, transaction_cost=cost,
                                         period=label, **b))
            if label == 'continuous':
                # Paired blocks and exactly matched opportunity set for 70% fixed versus 70% scaled.
                pairs = ([(f'70_fixed_{x:g}pct', f'70_scaled_{x:g}pct')
                          for x in (.5, 1, 2, 3, 4, 5)] if args.full_grid else
                         [('A_70_fixed_5pct', 'B_70_scaled_5pct'),
                          ('C_70_fixed_2pct', 'D_70_scaled_2pct')])
                pairs += ([('70_fixed_5pct', '60_scaled_5pct')] if args.full_grid else
                          [('A_70_fixed_5pct', 'E_60_scaled_5pct')])
                for a, b in pairs:
                    if a not in rows_by_policy or b not in rows_by_policy:
                        continue
                    pa, da, sa = rows_by_policy[a]
                    pb, db, sb = rows_by_policy[b]
                    for block in args.blocks:
                        comp = paired_bootstrap(da, db, pa, pb, args.bankroll,
                                                args.bootstrap_runs, block, args.seed)
                        paired.append(dict(policy_A=a, policy_B=b, transaction_cost=cost,
                                           period=label, entries_A=sa['positions'],
                                           entries_B=sb['positions'],
                                           actual_B_minus_A_roi=sb['bankroll_roi']-sa['bankroll_roi'],
                                           **comp))
        print(f'Completed cost assumption {cost:.2f}; '
              f'{len(rules)} policies, {len(args.blocks)} bootstrap block sizes', flush=True)

    write_csv(out, 'continuous_results.csv', all_results)
    write_csv(out, 'annual_results.csv', annual)
    write_csv(out, 'positions.csv', trades)
    write_csv(out, 'daily_bankroll.csv', histories)
    write_csv(out, 'bootstrap_results.csv', boot)
    write_csv(out, 'paired_bootstrap.csv', paired)
    write_csv(out, 'validation_matched_stakes.csv', matched)
    assumptions = [dict(start_date=start.date(), end_date=end.date(), model='surface_serve_return',
                        model_candidate_side='first_break_winner', date_only_settlement=True,
                        price_source='historical_model_proxy',
                        cost_is_per_share=True,
                        initial=args.bankroll, bootstrap_runs=args.bootstrap_runs,
                        bootstrap_block_days=str(args.blocks),
                        daily_exposure_cap='none', borrowing='disabled',
                        positions_per_match_per_account=1,
                        validation_data_used_for='matched-fixed sizing only; no evaluation-year tuning',
                        model_selection_note='All tested variants reported, not reselected on evaluation outcomes')]
    write_csv(out, 'run_assumptions.csv', assumptions)
    display = pd.DataFrame(all_results)
    cols = ['cost_per_share', 'policy', 'positions', 'win_rate', 'bankroll_roi',
            'final_bankroll', 'max_realized_equity_drawdown', 'longest_losing_streak']
    print('\nCONTINUOUS HISTORICAL PROXY RESULTS')
    print(display[cols].sort_values(['cost_per_share', 'policy']).to_string(index=False,
                float_format=lambda x: f'{x:.4f}'))
    print(f'\nCSV results: {out.resolve()}')


def selftest() -> None:
    start = pd.Timestamp('2023-01-01')
    dates = pd.date_range(start, periods=4)
    frame = pd.DataFrame([
        dict(match_id='m1', date=dates[0], estimated_live_price=.65, candidate_probability=.74,
             market=.59, won=1, surface='hard'),
        dict(match_id='m2', date=dates[0], estimated_live_price=.62, candidate_probability=.73,
             market=.60, won=0, surface='clay'),
        dict(match_id='m3', date=dates[1], estimated_live_price=.58, candidate_probability=.64,
             market=.54, won=1, surface='hard'),
        dict(match_id='m4', date=dates[2], estimated_live_price=.76, candidate_probability=.91,
             market=.72, won=1, surface='grass'),
    ])
    _, day_a = make_days(frame, start, dates[-1], .70, .01)
    _, day_b = make_days(frame, start, dates[-1], .60, .01)
    fixed = Policy('fixed', .70, .05, '000')
    scaled = Policy('scaled', .70, .05, '001')
    exploratory = Policy('expanded', .60, .05, '001')
    a, pa, la = replay(dates, day_a, fixed, 200., True)
    b, pb, lb = replay(dates, day_a, scaled, 200., True)
    e, pe, le = replay(dates, day_b, exploratory, 200., True)
    assert a['positions'] == b['positions'] == 3 and e['positions'] == 4
    assert pa[0]['cost_basis'] == pa[1]['cost_basis'] == 10.
    assert pb[0]['cost_basis'] == pb[1]['cost_basis'] == 5.
    assert abs(pe[2]['cost_basis'] - (200 + pa[0]['payout'] - 20)*.05*.25) < 2.0
    assert all(r['entry_cash'] >= -1e-9 for r in la+lb+le)
    assert len(la) == len(lb) == len(le) == 4
    # A correctly paired path must use the same daily blocks for both policies.
    compare = paired_bootstrap(day_a, day_a, fixed, scaled, 200., 30, 2, 42)
    assert compare['replications'] == 30
    print('PASS: shared checkpoint entries, compounding, same-day cash reserve, '
          'probability scaling, no borrowing, paired bootstrap.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results-dir', default='results/tennis_recent_lab')
    ap.add_argument('--output-dir', default=None)
    ap.add_argument('--start-date', default='2023-01-01')
    ap.add_argument('--end-date', default=None,
                    help='Defaults to latest_odds_date from run_metadata.csv (else last prediction date)')
    ap.add_argument('--bankroll', type=float, default=200.0)
    ap.add_argument('--costs', type=float, nargs='+', default=[0.01, 0.02])
    ap.add_argument('--blocks', type=int, nargs='+', default=[7, 14, 30])
    ap.add_argument('--bootstrap-runs', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--with-matched-fixed', action='store_true',
                    help='Derive extra fixed stake comparators from 2021-2022 validation only')
    ap.add_argument('--full-grid', action='store_true',
                    help='Run 0.5%%, 1%%, 2%%, 3%%, 4%% and 5%% base stakes instead of five core policies')
    ap.add_argument('--quick', action='store_true', help='Use 30 bootstrap runs')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.quick:
        args.bootstrap_runs = min(30, args.bootstrap_runs)
    if not math.isfinite(args.bankroll) or args.bankroll <= 0 or args.bootstrap_runs < 1:
        ap.error('Bankroll and bootstrap runs must be positive')
    if not args.costs or any(not (0 <= x < 1) for x in args.costs):
        ap.error('Costs must lie between 0 and 1 per share')
    if not args.blocks or any(n < 1 for n in args.blocks):
        ap.error('Block lengths must be positive')
    run(args)


if __name__ == '__main__':
    main()
