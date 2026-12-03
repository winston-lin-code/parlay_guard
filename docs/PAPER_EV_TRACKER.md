# All-sports Positive-EV Paper Trader

**Status:** paper trading only. It never submits exchange orders, and it does
not use Polymarket credentials. Recorded "fills" are assumptions using the
latest available screened quote. Outcomes are *manually confirmed*.

## Open the page

Run Parlay Guard as usual and open:

- /paper-ev — EV watchlist, sport/league and market filters, EV/date sorts
- /api/paper-ev — JSON with current candidates, simulated trades and ROI

The normal /inplay and main dashboard both link to this page.

## Supported sources

The board normalizes currently *available* positive-EV signals from:

- International Polymarket CLOB: modeled NBA and eligible NFL / college
  basketball opportunities, including moneylines, spreads and totals
- Polymarket US halftime picks: NBA, NFL, CBB, WCBB, WNBA and other supported
  halftime leagues when the respective models produce verified quotes
- Polymarket US MLB/NHL in-game moneylines when those feeds are active
- CS2 series moneylines with a fresh quote and a conservative EV estimate

It **does not** infer model probabilities for sports without a trained model or
for markets without depth. The separate WCBB Anytime automatic paper database
is **not imported or double-counted** in this new ledger. Its earlier
performance remains visible on the Live Scanner.

## Enable paper recording

Paper writes **and private paper history** are disabled by default on remote deployments. The live positive-EV watchlist remains publicly readable.

Set a private environment variable:

    PG_PAPER_EV_TOKEN=<choose a long random secret>

Enter the value under **Remote paper access key** on /paper-ev. This unlocks bankroll statistics, private history, CSV export, and paper writes. The key is sent only in the X-Paper-Key request header and never stored in the page code.

For **local development only**, with no configured token, you can opt in:

    PG_PAPER_EV_ALLOW_LOCAL=1

The server must observe a loopback address for this mode. Keep it **off**
when exposing the app through a proxy. Never place the paper token inside
public GitHub files, source code, or client-side HTML.

## Make the history persistent

The SQLite ledger defaults to:

    data/paper_trades/all_sports_ev.sqlite3

It creates its directory automatically. To override:

    PG_PAPER_EV_DB=/var/data/parlay_guard/all_sports_ev.sqlite3

If hosting on Render or another ephemeral service, configure a mounted
persistent disk and point PG_PAPER_EV_DB at a path **inside that disk**.
Without persistent storage, paper history may disappear after deploy/restart.
Back up the SQLite file periodically.

## Paper accounting

- The bankroll starts at $100.
- Model probability is reduced by 5 percentage points before EV and Kelly.
- All displayed candidate trades must have screened EV > 0.
- Optionally require screened EV >= 5%.
- Quarter-Kelly fraction = 0.25 * max(0, (p_adjusted - unit_cost) /
  (1 - unit_cost)).
- A 1%, 2%, 5%, or "uncapped" per-trade Kelly maximum is selectable.
- Regardless of per-trade cap, the **daily new-stake limit is 5%** of current
  equity, and stake is also limited by available cash and *quoted depth*.
- Every trade reserves cash immediately. Unsettled trades are held at cost
  in the equity calculation.
- Manual Win returns stake / estimated effective unit cost, Loss returns $0,
  and Void returns the original stake. These are simulated payouts.
- Realized P&L = summed settled payouts minus settled costs.
- Settled ROI = realized P&L / total *nonvoid* settled stake.
- Bankroll return = realized P&L / $100.
- Historical drawdown measures realized-equity declines at settlement times,
  not intraday mark-to-market risk.
- A unique opportunity key prevents duplicate entries for the same selection.

**Important:** International CLOB book depth is sampled for a $10 reference
trade; MLB/NHL/CS2/halftime prices are also subject to the original source
scanner's size assumptions. The paper tracker never fabricates additional
liquidity. Neither source is a guarantee a real order would fill.

Use **Export complete history CSV** to download the entire trade ledger, including
trades older than the 500 entries shown in the browser.

## Settlements

Use the **Win / Loss / Void** buttons under Paper Trade History. Results are
deliberately not automatically inferred from a team's score because spreads,
totals, ties, postponed games, and market-specific resolution terms differ.
Confirm settlement against the actual market's rules. Settlements are final in
this version; an audit-friendly correction workflow can be added later.

## Tests

    python -m pip install pytest
    python -m pytest -q tests/test_paper_ev.py

For the full Parlay Guard suite, install the project's normal dependencies and
run pytest separately.

## Automatic, independent strategy experiments

The optional paper-only auto runner now supports ten strategies in individual
tabs (plus the unchanged Original manual tab). It compares all positive EV,
+5% EV, +10% EV, high-confidence/high-EV, fixed stakes, compounding stakes,
fixed-base Quarter-Kelly, and confidence/EV tier weighting. Each has a
separate $100 simulated account with independent P&L and ROI.

The Windows 24/7 launcher enables PG_AUTO_PAPER_STRATEGIES=1 by default,
but direct real-money orders remain disabled. Settlement is manual.
See docs/AUTO_PAPER_STRATEGIES.md for rules, limits and testing.

## Future improvements

- Exchange-verified paper settlement by exact market identifier and
  resolution contract rules
- Automatic entry capture as a separate explicit opt-in with strict limits
- Editable starting bankroll and reconciliation of existing WCBB ledgers
- Paginated history and CSV export
