# Live Reader

Open /inplay or /live-reader. The old scanner is at /inplay?legacy=1, the old WCBB ledger at /inplay?phase=wcbb and the multi-strategy accounts at /paper-ev. The shared Adaptive Strategy Lab remains at /adaptive-lab.

## Upgrade and restart

Stop the existing server and back up the adaptive SQLite database before upgrading. Keep the same working directory and PG_PAPER_EV_DB location. The first access adds reader_events, reader_stats, reader_state and indexes to the existing adaptive database. No manual SQL or backfill is needed. Restart one instance of the paper server with the existing environment and dependencies.

    py -m uvicorn src.api:app --host 127.0.0.1 --port 8000

Do not start a second scanner. Leave legacy live trading options such as --live-halftime off. The reader never submits an order. Existing separate opt-in services have their own behavior. The automatic multi-strategy loop skips the four reader leagues. Existing WCBB ledger entries remain available for settlement.

## Scope and settings

Only new observations sent through the scanner enter reader statistics. Existing adaptive positions still affect balance, cash, conflict checks and exposure. Changing strategy version never resets the account. The reader starts empty on upgrade. Saving changes switches the view to the current version. Select an earlier version to inspect its results. The settings form always edits the current version.

Fresh accounts use $100, 5% of equity per wager, a cumulative 10% cap per game and no daily cap. Existing settings are retained. Starting capital locks at the first position. The adaptive account limits fills by remaining exposure, available cash, depth and minimum order. Paper fills use the fee-adjusted price and can represent fractional shares.

First-half live entries require a running clock in Q1 or Q2 for NBA, WCBB and NFL or H1 for men's CBB. Halftime and unknown clocks are excluded. Each league has independent controls for pregame, first half and each market. The Lab's ordered exclusions, minimum original screened EV, risk controls and pause still apply. The reader league actions determine reversals. Only NBA and CBB start with experimental Under to Over. A missing executable opposite quote prevents a reversal. Reversed EV may be negative.

Coverage depends on the existing models, validated markets and available books. The WCBB feed supplies live moneylines. Enabling a market does not create a model for it. NFL moneylines with explicit 50–50 tie terms use a half-dollar payout on ties. Ambiguous outcomes can stay pending for review.

## Reading performance

Win rate uses wins divided by wins plus losses. Realized ROI uses net realized profit divided by all closed stake, including zero-profit pushes and voids. Total stake includes open wagers. Average entry is the simple mean of all-in prices. Drawdown is the largest drop in cumulative realized dollars from a previous peak starting at zero per group. Streaks follow settlement order and ignore non-decisions. Empty denominators display N/A.

The default request reads stored version totals and one page of up to 30 events. Narrow date, status, phase, period and numeric filters recompute matching wager statistics from SQLite. Dates use Eastern time. Market, probability and EV filters describe the original signal. Entry price describes the executed side. The active page polls every 15 seconds. Last recorded activity reflects the latest reader observation batch or settlement. An API refresh alone does not establish scanner health.

Run the offline reader checks with python -m pytest tests/test_reader.py -q. Fixtures are synthetic and do not establish profitability or out-of-sample performance.
