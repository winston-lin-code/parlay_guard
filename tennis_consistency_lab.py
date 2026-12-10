
"""Paper bankroll consistency: modeled probability proxy, not actual market prices."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load(path):
    cols = [
        'match', 'date', 'stage', 'tour',
        'won', 'model', 'prediction'
    ]

    parts = []

    for c in pd.read_csv(
        path, usecols=cols, chunksize=200000
    ):
        m = (
            ((c.stage == 'prematch') &
             (c.model == 'market_baseline')) |
            ((c.stage != 'prematch') &
             (c.model == 'market_plus_score'))
        )

        parts.append(c.loc[m].copy())

    d = pd.concat(parts, ignore_index=True)

    assert not d.duplicated(['match', 'stage']).any()
    assert d.prediction.between(0, 1).all()
    assert d.won.isin([0, 1]).all()
    assert d.groupby('match').won.nunique().max() == 1

    d.date = pd.to_datetime(d.date)
    d['year'] = d.date.dt.year
    d['day'] = d.date.dt.dayofyear - 1

    return d


def batch(g, cost, fraction):
    i = g.day.to_numpy()
    p = g.p.to_numpy()
    w = g.w.to_numpy()

    r = w / (p + cost) - 1

    n = np.bincount(i, minlength=365)

    loss = np.bincount(
        i, weights=1-w, minlength=365
    )

    # Maximum daily exposure of 5%
    s = np.minimum(
        fraction, .05 / np.maximum(n, 1)
    )

    ret = np.bincount(
        i, weights=r, minlength=365
    )

    return np.stack([
        1 + s * ret,
        1 - s * loss,
        n - loss,
        loss
    ], axis=-1)


def stats(a):
    factor, trough, wins, losses = np.moveaxis(
        a, -1, 0
    )

    end = np.cumprod(factor, axis=-1)

    before = np.concatenate([
        np.ones_like(end[..., :1]),
        end[..., :-1]
    ], axis=-1)

    peak = np.maximum.accumulate(
        before, axis=-1
    )

    dd = np.max(
        1 - before * trough / peak,
        axis=-1
    )

    streak = np.zeros(end.shape[:-1])
    longest = streak.copy()

    for i in range(end.shape[-1]):
        streak += losses[..., i]
        longest = np.maximum(longest, streak)

        streak = np.where(
            wins[..., i] > 0,
            0,
            streak
        )

    return end[..., -1], dd, longest


def bootstrap(a, idx):
    f, dd, st = stats(a[idx])

    return dict(
        median=float(np.median(f) - 1),
        p05=float(np.quantile(f, .05) - 1),
        p95_dd=float(np.quantile(dd, .95)),
        p95_streak=float(np.quantile(st, .95)),
        positive=float(np.mean(f > 1)),
        dd15=float(np.mean(dd > .15))
    )


def indices(paths, seed):
    rng = np.random.default_rng(seed)

    return (
        rng.integers(
            0, 359,
            size=(paths, 53, 1)
        ) + np.arange(7)
    ).reshape(paths, -1)[:, :365]


def rules(d):
    for stage, g in d.groupby('stage', sort=True):

        for side in ('favorite', 'underdog'):

            fav = g.prediction.ge(.5)

            take = (
                fav if side == 'favorite'
                else ~fav
            )

            x = g.assign(
                p=np.where(
                    take,
                    g.prediction,
                    1 - g.prediction
                ),
                w=np.where(
                    take,
                    g.won,
                    1 - g.won
                )
            )

            if side == 'favorite':
                bands = [
                    (i / 100, (i + 5) / 100)
                    for i in range(50, 100, 5)
                ] + [
                    (i / 100, 1.000001)
                    for i in (60, 70, 80, 85, 90)
                ]

                bands[-6] = (0.95, 1.000001)

            else:
                bands = [
                    (i / 100, (i + 5) / 100)
                    for i in range(25, 45, 5)
                ] + [
                    (.35, .500001),
                    (.4, .500001),
                    (.45, .500001)
                ]

            for lo, hi in bands:
                band = x.p.ge(lo) & x.p.lt(hi)

                for tour in ('ALL', 'ATP', 'WTA'):
                    subset = x[
                        band & (
                            (x.tour == tour)
                            if tour != 'ALL'
                            else True
                        )
                    ]

                    yield (
                        stage,
                        side,
                        tour,
                        lo,
                        min(hi, 1)
                    ), subset


def main():

    ap = argparse.ArgumentParser(
        description=__doc__
    )

    ap.add_argument(
        '--input',
        default=(
            'tennis_elo_results/'
            'holdout_predictions.csv'
        )
    )

    ap.add_argument(
        '--out',
        default='tennis_consistency_results'
    )

    ap.add_argument(
        '--min-train',
        type=int,
        default=250
    )

    ap.add_argument(
        '--min-eval',
        type=int,
        default=150
    )

    ap.add_argument(
        '--paths',
        type=int,
        default=1000
    )

    ap.add_argument(
        '--cost',
        type=float,
        default=.02
    )

    args = ap.parse_args()

    assert 0 <= args.cost < .1

    d = load(args.input)

    print(
        f'{len(d):,} checkpoints; '
        f'{d.match.nunique():,} matches; '
        f'{d.stage.nunique()} stages',
        flush=True
    )

    idx = {
        y: indices(args.paths, 120 + y)
        for y in (2014, 2015)
    }

    frozen = []
    screened = 0
    eligible = 0

    # 2014 strategy selection
    for key, g in rules(d):

        screened += 1

        t = g[
            (g.year == 2014) &
            (g.p + args.cost <= 1)
        ]

        if len(t) < args.min_train:
            continue

        eligible += 1

        r = t.w / (t.p + args.cost) - 1

        # Minimum 40% win rate
        # Positive ROI after costs
        if t.w.mean() < .4 or r.mean() <= 0:
            continue

        # Test 0.5% and 1% fractional staking
        for stake in (.005, .01):

            a = batch(t, args.cost, stake)
            f, dd, st = stats(a)

            # Positive compounded return
            # Maximum 15% historical drawdown
            if dd > .15 or f <= 1:
                continue

            b = bootstrap(a, idx[2014])

            # Positive median simulated return
            # Maximum 15% p95 drawdown
            if (
                b['median'] <= 0 or
                b['p95_dd'] > .15
            ):
                continue

            rec = dict(zip(
                ('stage', 'side', 'tour', 'low', 'high'),
                key
            ))

            rec.update(
                stake=stake,
                cost=args.cost,
                n_train=len(t),
                win_train=t.w.mean(),
                roi_train=r.mean(),
                growth_train=float(f - 1),
                dd_train=float(dd),
                streak_train=float(st),
                **{
                    'train_' + k: v
                    for k, v in b.items()
                }
            )

            frozen.append((rec, g))

    print(
        f'{screened:,} entry rules; '
        f'{eligible:,} meet training sample; '
        f'{len(frozen):,} stake-rule combinations '
        'pass training safety screen',
        flush=True
    )

    # Prioritize consistency, not highest ROI
    frozen.sort(
        key=lambda v: (
            v[0]['train_p95_streak'],
            v[0]['train_p95_dd'],
            -v[0]['train_median']
        )
    )

    rows = []

    # Evaluate frozen rules on 2015
    for rank, (rec, g) in enumerate(frozen, 1):

        rec['rank_train'] = rank

        v = g[
            (g.year == 2015) &
            (g.p + args.cost <= 1)
        ]

        rec['n_eval'] = len(v)

        if len(v):

            r = v.w / (v.p + args.cost) - 1

            a = batch(
                v,
                args.cost,
                rec['stake']
            )

            f, dd, st = stats(a)

            b = bootstrap(a, idx[2015])

            rec.update(
                win_eval=v.w.mean(),
                roi_eval=r.mean(),
                growth_eval=float(f - 1),
                dd_eval=float(dd),
                streak_eval=float(st),
                **{
                    'eval_' + k: v
                    for k, v in b.items()
                }
            )

            rec['pass_eval'] = bool(
                len(v) >= args.min_eval
                and v.w.mean() >= .4
                and r.mean() > 0
                and f > 1
                and dd <= .15
                and b['median'] > 0
                and b['p95_dd'] <= .15
            )

        else:
            rec['pass_eval'] = False

        rows.append(rec)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    z = pd.DataFrame(rows)

    z.to_csv(
        out / 'screen.csv',
        index=False
    )

    if not z.empty:

        z[z.pass_eval].to_csv(
            out / 'passing.csv',
            index=False
        )

        cols = [
            'rank_train',
            'stage',
            'side',
            'tour',
            'low',
            'high',
            'stake',
            'n_train',
            'roi_train',
            'n_eval',
            'win_eval',
            'roi_eval',
            'growth_eval',
            'dd_eval',
            'eval_p95_dd',
            'eval_p95_streak',
            'eval_median',
            'pass_eval'
        ]

        print(
            z[cols]
            .head(12)
            .round(4)
            .to_string(index=False)
        )

        print(
            'Retrospective passes:',
            int(z.pass_eval.sum()),
            flush=True
        )

        print(
            z.loc[z.pass_eval, cols]
            .head(15)
            .round(4)
            .to_string(index=False)
        )

    print(
        'Same-day batch proxy; '
        '5% total daily exposure; '
        'losses-first daily streak ordering; '
        '7-day block bootstrap. '
        '2015 previously explored; '
        'no independent validation or actual market ROI.'
    )


if __name__ == '__main__':
    main()
