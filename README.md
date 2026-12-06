# Polymarket US historical combo replay

Use Python 3.10 or newer. Extract this folder, open PowerShell in it, and run these two commands.

```powershell
python -m pip install cryptography
python .\backtest_polymarket_combos.py --candidates .\data\nba_points_threes_candidates.csv --prompt-key --output .\results\polymarket-combos
```

An API key with Polymarket US Retail RFQ access is required. The prompt keeps the key in your local process. With your existing locally stored keys, replace `--prompt-key` with `--env-file .\.env`, or omit the flag when `POLYMARKET_US_KEY_ID` and `POLYMARKET_US_SECRET_KEY` are already set in PowerShell. The script makes only authenticated GET requests. [Retail RFQ history](https://docs.polymarket.us/api-reference/rfqs/get-rfq-trades) · [Combo definitions](https://docs.polymarket.us/api-reference/combos/overview)

## What it tests

The starter file holds 29 NBA candidate tickets from Nov. 6–25, 2026 with exact Polymarket US points and made-threes leg symbols and verified binary leg results. Player and thresholds follow the earlier rolling box-score rule. The 24.36% joint forecast was estimated from earlier seasons. Both contract lines were verified in the Polymarket US event listings. The reported finish times are used for replay settlement accounting.

The script searches fills from 45 minutes to just over five minutes before tipoff and verifies the combo's complete two-leg definition, including each buy/sell side. Each ticket uses the earliest qualifying observed taker buy. A print qualifies if its size would cover the stake cap at the modeled all-in price and its EV is at least 5% after a five-percentage-point probability haircut. The replay compares flat $5, eighth Kelly, quarter Kelly and half Kelly from a $100 starting bankroll. It uses each game in at most one ticket.

Historical RFQ buy prints supply real combo execution prices. The feed covers RFQ-originated fills and can return no print for a candidate. The print records someone else's execution and does not establish that the same amount could have filled for you. The script adds modeled combo taker fees using the publicly documented API schedule as a constant scenario, before fee rounding and rebates. Use `--fee-coefficient` and `--combo-surcharge` to reflect a different historical schedule or tier. `--price-premium 0.01` stress-tests an additional cent per $1 payout. [Fee schedule](https://docs.polymarket.us/fees)

## Outputs

| File | Contents |
|---|---|
| `observed_fills.csv` | Exact pregame buy prints, raw price, size, modeled fees and EV filter result |
| `candidate_coverage.csv` | Exact buy, sell and unspecified-side prints, matched alternate lines, and qualifying buys per candidate |
| `alternate_lines.csv` | Observed combos for the same NBA player and game with different points or threes thresholds |
| `matched_tickets.csv` | Earliest qualifying print per candidate before game deduplication |
| `summary.csv` | Bets, net P&L, ROI and max settled drawdown by sizing method |
| `trades.csv` | Paper fills and stakes by method |

The first counter includes every RFQ print in the selected windows. The console shows how many use a combo symbol, how many combo definitions resolved, and how many match the exact sides and thresholds. Exact sells and alternate lines appear in diagnostics. The ROI replay uses qualifying exact buys. A scan with no qualifying prints has undefined ROI.

Downloaded pages and combo definitions are cached in `rfq_history.sqlite3` in the output folder. An interrupted scan reuses cached pages when you rerun with the same output folder, key and window settings. `--refresh-history` fetches the tape again for delayed fills or an expired cursor. The cache holds API responses and a hash of the key ID. Credentials are kept out of it.

Some windows contain many RFQ prints. Use `--ticket-id nba:401909322` to check the Tyler Herro candidate alone. Use a shorter `--lookback` to scan a smaller pregame window. With known combo symbols, fill the `combo_symbol` column in every candidate row to query just those instruments. The script still cross-checks their legs.

## Other tickets or separate-game combos

Use the same CSV layout with the two exact Polymarket US market symbols and a side of `SIDE_BUY` or `SIDE_SELL` for each. For separate games, give each leg its own game ID and put the earlier tipoff in `start_at`. Supply the joint forecast available before the search window and the historical combo result. Use `settlement_at` when the payout would have been reusable. Timestamps need a UTC offset or `Z`. `result` accepts `win`, `loss`, or `void` for a full stake refund. If an individual leg settled at its last fair market price, use a replay that models the partial payout. [Combo settlement rules](https://docs.polymarket.us/faqs/combos-faqs)
