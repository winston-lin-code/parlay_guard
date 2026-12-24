# Live Tennis Paper Trading on Windows

The tennis dashboard is served by a separate loopback-only application. Its HTTP routes read local paper data. The process probes only the public Polymarket US market-data gateway. It uses no exchange credentials.

## Installed service

On `DESKTOP-QR696I6` the hosted checkout is `C:\Users\Winston\parlay_guard-paper`. Task Scheduler runs `ParlayGuardTennisPaper` at Windows sign-in and retries failures. Windows denied the pre-sign-in registration from the current session. The current power plan disables idle sleep on AC and sleeps after ten minutes on battery.

- Dashboard at `/tennis-paper`
- Status API at `/tennis-paper/api/status`
- Health at `/tennis-paper/health`
- SQLite at `data/paper_trades/tennis.sqlite3`
- Rotating health and service logs under `data/server_logs/tennis-paper-*.log`

Tailscale Serve maps the dashboard and its child paths to `http://127.0.0.1:8766/tennis-paper` and preserves the existing root mapping. [Private dashboard](https://desktop-qr696i6.tail1ba000.ts.net/tennis-paper)

```powershell
Stop-ScheduledTask -TaskName ParlayGuardTennisPaper
Start-ScheduledTask -TaskName ParlayGuardTennisPaper
```

Use `scripts/windows/register_tennis_paper.ps1` from the hosting checkout to install the task. The optional `-AtStartup` requests S4U startup registration and requires Windows permission to register it. The task uses the existing server virtual environment.

## Monitoring status

### Policy A after-match replay

Use `-MarketReplay` on the hosted task to add the frozen market-and-surface experiment alongside the existing accounts. The eight wallets are separate combinations of 5%, 7.5%, 10%, and 12.5% stakes and 1¢ or 2¢ per share. The paper monitor uses fresh two-sided Polymarket US asks captured before the scheduled match as the pre-match probability input. The historical model was fitted with archived Pinnacle odds, so this live input comes from a different source.

The monitor saves the fresh first-break quote and available size independently from the pre-match quote. It skips entries if either quote or the dated surface features are unavailable. After confirmed exchange settlement it evaluates the saved features and applies the selected side's payout, with no calls to order submission. The existing accounts, database and benchmark remain separate. See `research/tennis_market_serve_return.py` for artifact and profile generation.

The hosted task can run with `-PolicyAReplay`. API Tennis supplies the observed point sequence through the first third-set break. The monitor saves that prefix, the selected player, the surface, and the fresh Polymarket US ask and size when available. It discards later games from the snapshot. Missing surfaces, incomplete points, unmatched markets and stale quotes are recorded as rejected observations.

After Polymarket US publishes the final payout, the frozen replacement scores the saved feature vector. The payout is used to settle a qualifying simulated entry. Stake is 5% of the account equity at grading, capped by available cash and saved ask liquidity. Positions are scored and settled together, so this mode compounds in grading order and does not reserve cash between the checkpoint and settlement. The `replay-grades.csv` export includes the modeled probability and grading timestamp.

The replacement uses court surface, the third-set game margin, and the two players' observed service-point win rates through the break, excluding tiebreak points. It does not use prematch odds or player-specific surface priors. The training data is the [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject). The frozen JSON artifact records the 2016–2020 fit, 2021–2022 calibration, and 2023–2025 holdout. The user-supplied historical proxy benchmark on the dashboard belongs to the original model.

Start the hosted dashboard with `scripts/windows/register_tennis_paper.ps1 -ApiTennisBreak -PolicyA` to run both monitors against the existing `data/paper_trades/tennis-first-break.sqlite3` database. Policy A has two independent accounts, `policy_a_1cent` and `policy_a_2cent`. Each starts at $200 and allocates up to 5% of current equity, capped by cash and best-ask size. The selected player's frozen probability must be at least 70% and strictly above the quote plus the account's per-share cost. Policy A has its own checkpoint records and health status.

The dashboard labels the supplied 2023–2026 results a historical proxy benchmark. Weekly realized P&L uses UTC Monday-to-Sunday weeks. Weekly compounded ROI uses the number of weeks from the first through the latest realized settlement, including intervening weeks.

The dashboard reports disconnected while the original frozen ATP `surface_serve_return` artifact and its feature and probability-scaling code are unavailable, or when live inputs cannot be verified. The service polls ATP match-moneyline books and checks exchange settlement for open positions, including positions recovered after a restart. Settlement uses the exchange's final payout. The ledger timestamps when it observes the result.

Live scoring reads the Live Tennis API match catalog and authoritative point stream. Configure `LIVE_TENNIS_API_KEY` in the hosting checkout's local environment with access to the Ultra live point endpoint. Entries require a complete, clean live tape, point-level coverage, and a fresh break checkpoint. The point feed's UTC timestamps represent provider capture times.

Set `PG_TENNIS_PAPER_MODEL_PATH` to the original artifact and `PG_TENNIS_PAPER_MODEL_MODULE` to a trusted local Python adapter. The adapter exposes `load(path)`, returning a model with `name`, `training_years=(2016, 2020)`, `calibration_years=(2021, 2022)`, `predict(metadata, point_prefix, checkpoint)` for the break winner's probability, and `scale(probability, threshold)` for the original stake multiplier. The threshold argument is an integer percentage. The service supplies only observations captured by the checkpoint. Restart the task after adding the settings.

`PG_TENNIS_PAPER_POLL_SECONDS` defaults to 60 with a 15-second minimum. `PG_TENNIS_PAPER_BOOK_PROBE` optionally identifies a public market book for connectivity checks. The quote parser requires a timestamp within 15 seconds. `PG_TENNIS_PAPER_EXTRA_STRATEGIES` accepts space-separated strategies such as `70_fixed_0.5pct`, each with separate 1¢ and 2¢ accounts. All three settings use the repository environment helper.

The ledger uses initial equity of $200 per account. Reserved positions remain at cost in bankroll until settlement. Entry sizes round down to cents. The displayed daily P&L is realized P&L grouped by UTC settlement date. A scaled strategy requires the original scaling function.
