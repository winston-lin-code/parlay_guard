# Automatic paper-trade settlement

This feature is **paper-only**. It does not call Polymarket trading APIs,
redeem contracts, or place orders. Once deployed on the private local laptop,
the existing server periodically checks **ESPN final scoreboards** and grades
matching open paper positions.

## Enable on private laptop

The Windows scripts/windows/run_server.ps1 launcher now sets
PG_AUTO_PAPER_STRATEGIES=1 for automatic paper entries and
PG_PAPER_AUTO_SETTLE=1 for independent automatic settlements.

Restart the existing server after pulling/merging the change. Automatic
settlement continues even when new auto-paper entries are paused.

Results are checked on startup and then every five minutes. Unsettled positions
are never assumed to have lost just because a feed is absent. The strategy
dashboard displays the last settlement check, settled selections/copies,
pending results, manual-review count and provider errors. Manual Win/Loss/Void
remains available.

## Settlement conditions

The resolver looks up an exact two-team matchup in the **final** scoreboard.
Both team names must match unambiguously, the ESPN final must include valid
scores, and a single unique ESPN event must be found within the trade's date
window. Fetches are cached per league/day within each poll. Outages and partial
scoreboard failures leave all affected positions OPEN.

Auto-graded full-game markets:

- NBA, WNBA, CBB, WCBB, NFL and CFB: two-team moneylines, spreads and
  over/under totals
- NHL and MLB: two-team full-game moneylines only

For a spread like Spread: Indiana Hoosiers (-32.5), when the selected side is
Western Illinois Leathernecks, the result is graded as the **opposite side**;
Indiana must win by 33+ for Indiana to cover, and the opposite side wins
otherwise. Exact spread/total ties become void (full stake refund).
Overtime is included in the final basketball and football scores.

NHL puck lines and totals, soccer 3-way/regulation markets, ambiguous fixture
names, unsupported market types, cancellations, uncertain rules and results
older than the supported lookup window are flagged for review and **not**
automatically marked as losses. A conflicting manual settlement is never
overwritten.

## Verification and audit

A single matching final result settles the original manual position (if open)
and every open auto-strategy copy with the same opportunity_key, each using
its own stored stake and share cost. Updates are atomic and idempotent. The
new paper_auto_result_audit table preserves the ESPN event ID, actual
scores, calculated outcome, number of copies graded, and a timestamp.
paper_auto_result_status records the most recent poll.

These results are inferred from scores, **not verified final exchange
settlement payouts**. Official exchange sport-specific rules or eventual
corrections can differ. Never interpret ESPN score-derived paper ROI as
executed-trade or settled-contract performance without independent checking.

## Tests

Run locally:

    python -m pytest -q tests/test_paper_ev.py tests/test_paper_strategies.py tests/test_paper_auto_settlement.py

The GitHub CI workflow also runs these tests without network.
