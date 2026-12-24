# Adaptive Strategy Lab

Open **Paper accounts → Adaptive Strategy Lab**, or visit `/adaptive-lab` on the existing private Parlay Guard host. The Overview uses realized bankroll. Open stakes remain reserved at cost until settlement. Settled ROI divides net realized profit by settled stake. Win rate counts wins and losses.

## Starting the lab

Update the Windows checkout to the released main branch and restart the existing server. From its repository folder in PowerShell:

```powershell
git switch main
if ($LASTEXITCODE -ne 0) { throw "Unable to switch to main" }
git pull --ff-only
if ($LASTEXITCODE -ne 0) { throw "Unable to update the checkout" }
Stop-ScheduledTask -TaskName ParlayGuard24x7
Start-ScheduledTask -TaskName ParlayGuard24x7
tailscale serve status
```

Append `/adaptive-lab` to the private HTTPS URL printed by Tailscale. The normal Windows launcher already starts the scanners. A local check is `http://127.0.0.1:8000/adaptive-lab`. On a host with automatic refresh disabled the dashboard and CSV replay remain available, but forward observations require the scanners.

The first access creates **adaptive_lab.sqlite3** alongside the existing paper database. No migration, import of old wagers, new credential or new Windows service is required. Back up the new database along with the existing paper database. Opportunity history grows with every scan. The Settings export preserves the filters for each numbered version. Starting capital can be edited until the first accepted position.

## How opportunities become positions

The NBA and men's college pregame and live scanners hand the lab both modeled outcome tokens before their positive-EV test. It sees verified full-game markets in the scanners' supported competitions, game windows and model coverage. The halftime US adapter also reports observations from the public books priced by its existing model. Each detection records the ESPN game ID, market identity, timestamps, phase, available score, both available quotes and the original model probability. A missing opposite book remains missing. The lab records repeated scans and deduplicates accepted positions across restarts.

The default requires positive screened EV on the original selection. The lab models a purchase against the best executable offer up to its displayed size. CLOB prices include the scanner's conservative fee treatment. A US short is priced from the tradable bid on the long contract. US quotes use the existing fee-inclusive two-dollar depth estimate. Every reversed selection uses the opposite model probability and executable book. A five-point haircut is applied to the new probability before computing screened EV. Reversed Unders may therefore buy an Over with **negative** model EV. The history labels the signal as experimental.

Rules match the original side, league, phase, market type, probability, fee-inclusive price and screened EV. The first matching rule controls the selection. Add a final exclude rule to build an allowlist. A terminal exclude rule is `{"action":"exclude"}`. Use the opening bankroll plus realized profit as the stake basis. The game cap counts cumulative dollars staked on that game. Settling a position releases cash, while the game and optional UTC-day counters retain past spend. The account can pause after a configured drawdown or consecutive losing wager count. Pause settings block new entries while settlement and opportunity logging continue. Position sizing rounds down to cents. Quote minimums, displayed depth, cash and configured caps can reduce or reject a stake.

The original observation, settings version and decision are committed with any position in one SQLite transaction. An unresolved game stays open. A separate poll uses verified ESPN final scores and exact game IDs to grade the original selection, including rejected opportunities, and separately grade the purchased side. A tied scoring line returns stake as a push. For an officially void market, record the confirmation URL under Open Positions. The lab retains the reference and refunds all open lab stakes in that market.

## Evaluation

Import the existing strategy wager CSV or a lab opportunity export. The legacy import consolidates identical opportunity keys across strategies and uses the earliest recorded entry and verified recorded grade. Event slugs and market names serve as historical identifiers when exchange or ESPN IDs are absent. Original effective prices already include the source fee estimate. Recorded quote caps are applied when available. Optional fees and slippage in the replay are **additional dollars per share**; the same dollar stake buys fewer shares. Historical prints do not establish available order-book depth.

The split uses the first 70% of games by first observation for training. Training sees only observations and results available before the holdout boundary. Positions still open at that boundary retain their cash reservation. Holdout starts with fresh capital and only games first seen at or after that boundary. Later observations in games that straddle the split are excluded from holdout. Both samples reserve cash and settle at recorded times. Largest-winner exclusion reruns the timeline with those games removed, including the resulting changes to later stakes. All-sample results and repeated searches of the same holdout are exploratory.

Use Strategy Comparison for the original/reversed Under grid, stake and game caps, and one-factor comparisons by daily cap, one-per-game, league, market and probability/EV bands. The settings editor supports custom ranges for replays. Missing reverse quotes appear in the comparison table. A profit from the remaining positions measures those positions alone.

The risk panel reports realized drawdowns, streaks, open exposure, peak recovery and compounded full-stake loss scenarios. Its seeded Monte Carlo resamples historical fractional account returns by individual settlement, by entire game, and by UTC settlement day. It keeps the order inside each block and uses a horizon equal to the observed block count. Percentages and simulation intervals describe that sample, conditional on the assumed return distribution. Settlement-day grouping can split games with settlements on different days. Open positions can change the realized risk. Fewer than two blocks yield no probability estimate.

## Under diagnostics on the supplied wager export

The export had 957 rows. Removing 50 other-league rows and 607 NBA/CBB strategy copies left 300 distinct recorded selections. The table uses only settled Under selections. Alternate lines within a game are correlated.

| League and phase | Under wins / settled | Games | Mean model probability | Mean book age at entry | Model Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| NBA pregame | 3 / 18 | 9 | 60.3% | 33.4 s | 0.334 |
| NBA live | 2 / 8 | 3 | 42.3% | 11.8 s | 0.162 |
| CBB pregame | 1 / 6 | 3 | 65.8% | 25.6 s | 0.341 |
| CBB live | 1 / 16 | 6 | 38.8% | 7.6 s | 0.213 |

In this selected sample, mean predicted Under probability exceeded the realized win rate in each group. NBA pregame Under quotes were close to the 35-second CLOB freshness cutoff. The archive lacks subsequent executable asks, raw score projections and complete pre-filter observations, so it cannot isolate odds movement, model bias, selection bias or settlement feed error as the cause.

Code inspection traced the full-game NBA and CBB total projections to a final-score distribution. Under uses the CDF at the listed line, Over uses its complement, and the scanner verifies the line parsed from the contract. Tests exercise both outcome orders, mismatched lines, and low, high and tied final scores. The production forecasting and legacy settlement formulas remain in place. A fresh paper cohort with paired quotes and original outcomes can test whether reversal improves realized returns.

As a reproduction check, the original-only 5% sizing / 10% game-cap replay on this export had 94 settled training wagers, −15.56% settled ROI and $21.00 open at the training cutoff. Holdout had 54 settled wagers, +19.69% settled ROI and $89.98 still open. This run used the exported fee-inclusive prices and zero extra slippage. No reversed Under could be priced from this export. The observed holdout profit does not validate reversal or establish long-term profitability.
