"""Compare 45–55% live moneylines with an unrestricted EV screen.

Input: observations from us_halftime_threshold_replay, collected with
--all-probabilities. This is a fixed-contract, fee-adjusted checkpoint replay.
"""
import argparse
import json
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from src.predict_today import ET

CENT = Decimal("0.01")
ONE = Decimal(1)
CLOSE_MARGIN = {"NBA": 3, "CBB": 3, "WCBB": 3, "WNBA": 3,
                "NFL": 7, "CFB": 7, "MLB": 1, "NHL": 1}


def compare(rows, contracts, haircut, min_ev, band, underdog=False):
    entries = []
    seen = set()
    for row in sorted(rows, key=lambda item: (item["price_at"], item["event"])):
        if row["event"] in seen or row["minimum"] > contracts:
            continue
        prices = {side: Decimal(str(value)) for side, value in row["prices"].items()}
        market_home = prices["home"] / (prices["home"] + prices["away"])
        if band and not Decimal(".45") <= market_home <= Decimal(".55"):
            continue
        if underdog:
            scores = row["scores"]
            if abs(scores["home"] - scores["away"]) > CLOSE_MARGIN[row["league"]]:
                continue
            if prices["home"] == prices["away"]:
                continue
            candidates = [(min(prices, key=prices.__getitem__), None)]
        else:
            home = Decimal(str(row["home_p"]))
            candidates = [("home", home), ("away", ONE - home)]
        tick = Decimal(row["tick"])
        choices = []
        for side, probability in candidates:
            entry = (prices[side] / tick).to_integral_value(rounding=ROUND_CEILING) * tick + CENT
            if entry >= ONE:
                continue
            peak = min(entry, Decimal(".5"))
            fee = (Decimal(row["fee"]) * contracts * peak * (ONE - peak)).quantize(
                CENT, rounding=ROUND_CEILING
            )
            cost = entry * contracts + fee
            ev = None if underdog else max(Decimal(0), probability - haircut) * contracts / cost - ONE
            if underdog or ev >= min_ev:
                choices.append((ev, side, cost))
        if choices:
            ev, side, cost = max(choices)
            won = side == row["winner"]
            pnl = contracts * int(won) - cost
            entries.append((cost, pnl, won))
            seen.add(row["event"])
    cost = sum(entry[0] for entry in entries)
    pnl = sum(entry[1] for entry in entries)
    return {"bets": len(entries), "wins": sum(entry[2] for entry in entries),
            "cost": float(cost), "pnl": float(pnl),
            "roi_pct": round(float(100 * pnl / cost), 2) if cost else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--contracts", type=int, default=4)
    parser.add_argument("--haircut", type=Decimal, default=Decimal(".05"))
    parser.add_argument("--min-ev", type=Decimal, default=Decimal(".10"))
    parser.add_argument("--from-et", help="First evaluation date, YYYY-MM-DD")
    parser.add_argument("--underdog", action="store_true", help="Take the cheaper side at a close-score checkpoint.")
    args = parser.parse_args()
    if args.contracts < 1 or not 0 <= args.haircut < 1 or args.min_ev < 0:
        parser.error("Require positive contracts, a haircut in [0, 1), and nonnegative EV.")
    archive = json.loads(args.archive.read_text(encoding="utf-8"))
    if args.underdog and archive.get("scores_only") is not True:
        parser.error("Collect the archive with --scores-only first.")
    if not args.underdog and archive.get("all_probabilities") is not True:
        parser.error("Collect the archive with --all-probabilities first.")
    groups = {}
    for league, rows in archive["observations"].items():
        groups[league] = [
            row for row in rows if args.from_et is None
            or datetime.fromtimestamp(row["price_at"], ET).date().isoformat() >= args.from_et
        ]
    groups["ALL"] = [row for rows in groups.values() for row in rows]
    if args.underdog:
        print(json.dumps({
            league: {"priced_checkpoints": len(rows),
                     "underdog": compare(rows, args.contracts, args.haircut, args.min_ev, False, underdog=True)}
            for league, rows in groups.items()
        }, indent=2))
        return
    print(json.dumps({
        league: {"priced_checkpoints": len(rows),
                 "ev_only": compare(rows, args.contracts, args.haircut, args.min_ev, False),
                 "close_market": compare(rows, args.contracts, args.haircut, args.min_ev, True)}
        for league, rows in groups.items()
    }, indent=2))


if __name__ == "__main__":
    main()
