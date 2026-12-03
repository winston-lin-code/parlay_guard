# Always-on automatic PAPER strategy experiments

**Paper only.** The feature does not submit wagers or use exchange credentials.
Your existing Windows 24/7 launcher keeps real-money order submission disabled
and now enables PG_AUTO_PAPER_STRATEGIES=1 for this simulated runner.

After pulling the updated main branch into your laptop's checkout, restart the
ParlayGuard24x7 Windows task. Open /paper-ev via Tailscale or localhost,
click Refresh. No paper key is required on the private Windows/Tailscale server.
The tab
"Original · manual" preserves your existing manual-paper workflow and history.
The remaining tabs automatically journal fresh positive-EV simulated trades,
if the always-on server is running.

If enabled in your environment, use the Pause / Resume button in any auto
strategy tab to stop or resume new simulated entries across all strategies.
The preference survives restarts. No entry is made merely by opening the site.

## Separate virtual bankrolls

Every auto strategy starts with its own **$100 simulated bankroll**. They
operate simultaneously on the same live modeled quote stream, but their
cash, settlements, P&L, caps and drawdowns are calculated separately.
Your original manual paper portfolio also remains independent.

| Strategy | Eligibility | Sizing |
|---|---|---|
| All +EV flat | Any screened EV > 0 | Fixed $2 |
| All +EV 1% bankroll | Any screened EV > 0 | 1% of current equity |
| All +EV Kelly fixed base | Any screened EV > 0 | Quarter-Kelly using original $100; 2%-of-current-equity safety cap |
| All +EV Kelly compounding | Any screened EV > 0 | Quarter-Kelly using current equity; max 2% |
| EV >= 5% Kelly | Screened EV >= 5% | Quarter-Kelly current equity; max 2% |
| EV >= 10% Kelly | Screened EV >= 10% | Quarter-Kelly current equity; max 2% |
| High confidence + EV | Screened confidence >= 85% AND EV >= 15% | Quarter-Kelly current equity; max 2% |
| Confidence x EV fixed | Any +EV | Fixed $0.50 / $1 / $2 / $3 by tier |
| Confidence x EV compounded | Any +EV | 0.5% / 1% / 2% / 3% current equity by tier |
| Confidence x EV weighted Kelly | Any +EV | Quarter-Kelly weighted by tier with increasing caps (0.5% / 1% / 2% / 3%) |

Confidence always means the **model estimate after subtracting five
percentage points**, the same conservatism applied to EV. Increasing tiers
require BOTH confidence and EV:
- Low: any remaining positive-EV candidate
- Medium: p >= 65% AND EV >= 5%
- High: p >= 80% AND EV >= 15%
- Elite: p >= 90% AND EV >= 25%

Quarter-Kelly fraction = 0.25 * max(0, (p - effective_price) /
(1 - effective_price)). EV is p/effective_price - 1.

**All strategies independently share identical exposure safety limits:**
no more than 5% of current equity wagered on new entries each Eastern day,
20% of current equity cost tied up in open positions, a 3% per-wager
absolute safety cap, available-cash constraints, and the individual
source quote-depth limit. The all-positive-EV strategy therefore takes
every *affordable and eligible* signal, not an unlimited number of bets.
Fresh opportunities are processed by quote timestamp and outcome key so
any threshold comparisons use consistent selection priority.

## Automatic entries, manual resolution

The server automatically records fresh eligible opportunities while
PG_AUTO_PAPER_STRATEGIES=1. This is a *prospective* experiment, not a two-year
historical backtest. You cannot reconstruct past paper trades from intervals
when the laptop was off or sources unavailable.

The original manual-paper table remains intact. Auto strategies use new
tables called auto_strategy_trades and auto_strategy_settings in the same
SQLite file configured by PG_PAPER_EV_DB.

Settlements are still manually confirmed because moneyline ties, spreads,
totals, and exchange-specific payout rules are not uniformly represented by
the live scanner. The Win / Loss / Void / Half controls apply to the same
exact selection across every auto strategy that bought that selection,
without touching the original manual portfolio. Half means a 50-cent face
payout, and Void refunds the full stake. Use actual resolution details
before choosing an outcome.

Dashboard metrics include separate bankroll balances, cash available,
open risk, settled ROI, bankroll return, trade history, and by-sport
performance. An export downloads every auto strategy trade to CSV.

## Limits of the experiment

- These are hypothetical fills at *screened estimated prices*. No orders
  were sent to an exchange; real bid-ask spread, depth, fees or latency
  could change results.
- Strategies see the same games and are statistically correlated. Never
  add their individual profits as if they were one combined wallet.
- Realized ROI uses only settled costs and does not mark open positions
  to current market value; drawdown is settlement-time, not intraday.
- Low-EV trades often use a tiny share of the bankroll; high-EV quotes
  could be outliers from model or price data errors, not genuine edges.
- Your existing WCBB Anytime ledger remains separate and is not imported
  or double-counted in these new portfolios.
- The private laptop/Tailscale Serve dashboard has no separate paper key;
  anyone allowed into that tailnet endpoint can edit paper history.
  Do not expose the app through Tailscale Funnel or router port forwarding.

## Laptop update

From the checkout run:

    git fetch origin
    git merge origin/main

If you are working on an older branch, inspect git status before merging.
Then restart the server using an Administrator PowerShell session:

    Stop-ScheduledTask -TaskName ParlayGuard24x7
    Start-ScheduledTask -TaskName ParlayGuard24x7

If testing manually, terminate any existing app on port 8000 before starting
run_server.ps1. Check the log files under data/server_logs on failure.

## Tests

    python -m pytest -q tests/test_paper_ev.py tests/test_paper_strategies.py

The CI workflow checks Python compilation and frontend JS syntax as well.
