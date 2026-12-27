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

## Optional local Polymarket US executor

The web server and paper scanner cannot start trading. A separate local process can follow future accepted reader signals. It opens the paper database read-only and keeps a separate adaptive_us_orders.sqlite3 beside it. The dashboard shows a heartbeat and unconfirmed-order alert. The performance table remains paper data. Use the exchange for actual fills, fees, open positions and results.

Only use an eligible account in a supported location. Revoke any credential that was pasted into chat, logs or source control. Use a new private file outside the project with POLYMARKET_US_KEY_ID and POLYMARKET_US_SECRET_KEY on separate KEY=value lines. Restrict the file to your Windows account. Never send the file to anyone. The dashboard's password-free setting does not authorize trading.

Update and restart the existing reader first. Keep the legacy --live-halftime service and any other automated trading on the account off. Use the same Python environment, project directory and paper database location in a second local PowerShell window. The implementation was checked against polymarket-us 2.4.1 using simulated responses.

    py -m pip install "polymarket-us==2.4.1"
    py -m src.adaptive_execution --env-file "$HOME\parlay-us.env"

This defaults to authenticated preview. It checks the available balance and watches only new paper acceptances. It can request a preview from the exchange but cannot submit orders in this mode. Review the quoted side, quantity, price and maximum estimated cost before considering live use. If there are no fresh acceptances, no previews are produced.

Real-money execution is pinned to active Adaptive Strategy Lab version 2 in this database. Preview follows the current version. Selecting an archived version in the dashboard only changes the display. If v2 is inactive the executor refuses real orders. Saving changed settings creates a new version and stops live execution. This guard does not restore old settings or replay historical entries. Restart any older executor to apply the guard.

The optional --live flag requires an interactive local confirmation of the displayed strategy version for each session. Once confirmed, orders are automatic without per-order approval. A change to the strategy version stops the session. No remote arming or automatic restart is provided. Ctrl+C in the executor window stops future submissions. It cannot undo a request already sent. Stopping the dashboard by itself is not a kill switch.

### Limits and residual risks

- The entire available USD buying power can be lost over successive orders. Sizing uses the current buying power, including funds made available during the session. It ignores the paper starting balance for dollar sizing. The session rejects a stake above 5%, game cap above 10%, disabled conflict checks or a paused account. There is no independent daily loss stop. If configured, the daily stake limit counts attempted maximum costs for the UTC date.
- Lab pauses, exclusions, cash limits and stake minimums still affect which paper signals exist. A paper loss pause is not a live P&L stop. Experimental reversals can have negative model EV. Inspect the league settings before confirming.
- Only clean source passes with fresh, accepted, pending paper positions qualify. Orders use whole contracts at a verified US limit, with a fee estimate and fill-or-kill instructions. A price or score can still change between checks and execution. Ambiguous team, game, market or rule mappings are skipped. Some leagues and contracts may have no eligible US equivalent.
- One attempt per game, including rejected attempts. Existing same-event positions, outstanding orders and incomplete position snapshots block orders. Use one account and one database location. Do not run another trading process against the same account. Independent external orders can race a balance check.
- Unknown responses stop execution. Known exchange IDs are checked on restart. A reservation without an exchange ID blocks further sessions pending manual reconciliation with exchange records. Preserve the ledger and do not clear it to retry an uncertain order.
- No live exchange submission was used for development or validation. Run the offline tests with python -m pytest tests/test_adaptive_execution.py -q.

## Legacy All +EV at 5% in Live Reader

Under League settings & stake limits, choose Legacy All +EV · 5% bankroll and save a new version. This preserves the original 1% wallet and earlier reader records. It uses the existing adaptive account. Any pending paper stake on that account consumes open capacity even when the dashboard shows only the new version.

The preset selects original sides with positive screened EV. Saving removes custom exclusions and reversals for this version. Existing league and phase controls, game caps, pause and conflict checks still apply. The profile targets 5% of current equity at cost, rounded down to cents. It has no daily limit. The 20% aggregate open cap, available cash, market liquidity and game cap may reduce or block an entry. Current equity of $105.42 gives a target of $5.27.

For the local executor add --require-profile all_percent_5 to the preview command above. It refuses a mismatched version profile before connecting. For this profile only, the live basis includes current USD buying power plus verified outstanding position costs matched to this executor's filled markets. Other holdings do not increase sizing equity. Actual orders are whole contracts and include estimated fees. The one-attempt-per-game restriction and local version confirmation still apply. Changing profiles never starts real execution.
