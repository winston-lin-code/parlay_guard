# Polymarket High Confidence + EV — previous 30 days stake replay

## What is compared

All six staking rules use the **same actually recorded** Parlay Guard
paper-trade signals satisfying BOTH:

- Screened model win probability >= 85% (after the five-point haircut)
- Screened estimated EV >= +15%

Lookback: November 5 through December 4, 2026, Eastern time, and an
independent hypothetical $100 starting paper bankroll per rule.

Profiles: fixed $5; 1%, 2%, or 5% of *current* bankroll; uncapped
Quarter-Kelly; and the current production High Confidence strategy,
Quarter-Kelly with a 2%-bankroll per-wager ceiling.

Each variant keeps a common 5%-of-current-equity new-wager limit per Eastern
day, 20% outstanding-risk limit, and no borrowed funds. The fixed $5
variant intentionally bypasses the app's usual 3% single-wager cap so
$5 really means $5 when the daily, open, and cash budgets permit it.
Uncapped Quarter-Kelly is still subject to the 5% daily and 20% open limits.

## How to run on the actual laptop data

From the Parlay Guard project root on Windows PowerShell:

    git pull --ff-only origin main
    .\.venv_server\Scripts\python.exe -m research.high_conf_staking_replay --from 2026-11-05 --to 2026-12-04

The tool reads the local SQLite paper ledger in **read-only** mode.
It does not change any stored wagers, activate trading, call live APIs,
fetch private keys, or send any real orders. The paper auto-settlement
worker can run separately.

If the laptop is unavailable but you have exported the all-strategy
CSV from the paper dashboard, run:

    python -m research.high_conf_staking_replay --csv parlay_guard_strategy_paper_history.csv --from 2026-11-05 --to 2026-12-04

Output in data/paper_trades/high_conf_staking_report:

- strategies.csv — by-method and by-exchange comparisons
- unique_qualifying_signals.csv — unique historical markets and their
  observed model p, quote and final known outcome
- replayed_orders.csv — actual simulated allocation and independent P&L
- audit.json — coverage, missing historical data and methodology

A missing ledger, zero qualifying signals, or zero settled events produces
NULL settled ROI, not a made-up zero-percent performance figure.

## Crucial limitations

This is an **existing-journal replay**, not a complete last-month
Polymarket historical market backtest. The recording system and private
SQLite journal were recently configured; a day on which the laptop didn't
capture trades has no recoverable model-signal record. The same contract
may appear in up to ten auto strategies: deduplicate by exchange and
opportunity_key to avoid counting ten identical opportunities.

Only the earliest *observed eligible* candidate is replayed. A candidate
not written to the ledger because original strategy wallets hit risk
limits is **missing**, potentially biasing this comparison. Entries are
sequenced by their original timestamp; positions close only at their
recorded settlement timestamp. Still-open results remain reserved at
cost, never counted as lost. Any contradictory recorded result for the
same contract is excluded.

For all profiles, prices are the recorded modeled effective cost per $1
payout (including the scanner's original fee conservatism).
Replay stakes larger than a recorded fill are **not validated against
historical order-book depth**; no actual market fills or realized
exchange balances are implied. Polymarket.com CLOB and Polymarket US
markets are treated as different exchanges with separate breakdowns.

Do not equate the experiment to a positive-EV profitability proof.
It does not tell us what would have happened on the days where no
timestamped model predictions or actual prices were archived.
