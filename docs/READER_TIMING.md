# Live Reader entry timing

After updating, restart the dashboard server and refresh /live-reader. You can leave the running Adaptive executor alone. The new panel uses the selected strategy version with its own league, period and category filters. Paper wagers come from accepted reader positions. Real fills come from the executor ledger and must match a saved signal by version, ID, game and event. Rejected attempts and expired orders are excluded.

## Exchange results

Run this separate read-only exchange check from the project directory on the same machine and with the same database configuration and Polymarket account as the executor.

```powershell
py -m src.reader_timing --env-file "$HOME\parlay-us.env" --watch
```

Omit --watch for one pass. The watcher checks V2 every five minutes. Ctrl+C stops only this results checker. It never submits or cancels orders. The dashboard polls local records every 30 seconds while the panel is open.

The checker automatically creates adaptive_results.sqlite3 alongside the order ledger. No existing tables need migration. It checks historical confirmed fills as well as new ones. It verifies order identity, intent and quantity, then looks for a matching exchange resolution with the same signed position, closed to zero, and an available USD cost within the order budget. It records the exchange's change in realized P&L and absolute position cost. Manual trades in the same contract can confound attribution. Check discrepancies against your exchange history. Missing, ambiguous or unverified results remain pending. Failures are retried on later passes. No paper P&L or limit budget is substituted.

## Interpretation

Pregame windows use scheduled start minus detection time. Live windows use the signal clock, not the exact exchange fill time. Early, middle and late divide regulation periods into thirds. Overtime and missing clocks remain unsplit. No missing opportunities are reconstructed.

Win rate uses wins divided by wins plus losses. Real wins and losses use the sign of realized profit. Flat outcomes, paper pushes, voids and half payouts do not count toward win rate. ROI divides net realized P&L by total settled stake including refunds. Small samples and multiple paper positions in the same game can be misleading. Compare across future dates before changing rules.
