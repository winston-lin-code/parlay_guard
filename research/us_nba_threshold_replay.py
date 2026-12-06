"""Replay NBA moneylines on archived Polymarket US display quotes."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_CEILING
from itertools import product
import json
from pathlib import Path

import requests

from src.inplay_scan import game_prior, utc
from src.predict_today import ET, fetch_espn_scoreboard, normalize_schedule_team
from src.us_wager import GATEWAY, STANDARD_FEE, team_names

CENT = Decimal(".01")
ONE = Decimal(1)
CONFIDENCE = (.75, .80, .825, .85)
EV = (.05, .075, .10, .125, .15)


def fixtures(day):
    rows = []
    for event in fetch_espn_scoreboard(day):
        tip = utc(event.get("date"))
        if not tip or tip.astimezone(ET).date() != day:
            continue
        competition, = event["competitions"]
        if (not competition["status"]["type"]["completed"]
                or event["season"]["type"] != 2):
            continue
        teams = {team["homeAway"]: team for team in competition["competitors"]}
        home, away = (normalize_schedule_team(teams[side]["team"]["abbreviation"])
                      for side in ("home", "away"))
        winner = next((side for side in ("home", "away") if teams[side].get("winner")), None)
        if not winner:
            continue
        rows.append({"event": f"nba-{away.lower()}-{home.lower()}-{day}", "day": day,
                     "tip": tip, "home": home, "away": away, "winner": winner})
    return rows


def quote_for(g):
    event_slug = g["event"]
    target = int(g.get("quote_target", g["tip"] - timedelta(minutes=10)).timestamp())
    earliest = int(g.get("earliest_quote", datetime.fromtimestamp(target-120, ET)).timestamp())
    try:
        r = requests.get(f"{GATEWAY}/v1/events/slug/{event_slug}", timeout=8)
        if r.status_code == 404:
            return "no_exact_event", None
        r.raise_for_status()
        event = r.json()["event"]
        contracts = [m for m in event["markets"] if m["slug"] == "aec-" + event_slug
                     and m.get("marketType") == "moneyline"
                     and (str(m.get("sportsMarketType", "")).endswith("_team_full_game_winner")
                          or (event_slug.startswith("wnba-") and m.get("sportsMarketType") == "moneyline"))
                     and (start := utc(m.get("gameStartTime"))) and abs(start-g["tip"]).total_seconds() <= 60]
        if event.get("slug") != event_slug or len(contracts) != 1:
            return "no_exact_moneyline", None
        market, = contracts
        orientation = {}
        for side in ("home", "away"):
            aliases = g.get(side+"_aliases", {g[side].lower()})
            matches = [m for m in market["marketSides"] if aliases & team_names(m)]
            if len(matches) != 1 or type(matches[0].get("long")) is not bool:
                return "unverified_outcome_mapping", None
            orientation[side] = matches[0]["long"]
        if len(set(orientation.values())) != 2:
            return "unverified_outcome_mapping", None
        r = requests.get(f"{GATEWAY}/v1/price-history", timeout=8, params={
            "symbol": market["slug"], "fidelity": 1,
            "timestamp.startTimestamp": earliest, "timestamp.endTimestamp": target,
        })
        r.raise_for_status()
        points = [p for p in r.json()["history"] if earliest <= p["timestamp"] <= target
                  and all(0 < (p.get(k) or 0) < 1 for k in ("longPrice", "shortPrice"))]
        if not points:
            return "no_pregame_price", None
        point = max(points, key=lambda p: p["timestamp"])
        fee = max(STANDARD_FEE, Decimal(str(market.get("feeCoefficient") or STANDARD_FEE)))
        tick = Decimal(str(market["orderPriceMinTickSize"]))
        minimum = max(1, int(Decimal(str(market["minimumTradeQty"])).to_integral_value(rounding=ROUND_CEILING)))
        return "priced", {"prices": {s: point["longPrice" if long else "shortPrice"]
                                      for s, long in orientation.items()},
                          "market": market["slug"], "price_at": point["timestamp"],
                          "fee": str(fee), "tick": str(tick), "minimum": minimum}
    except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError):
        return "archive_request_or_schema_failure", None


def replay(rows, confidence, min_ev):
    realized = Decimal(0)
    pending = []
    entries = []
    entered_events = set()
    settled_risk = Decimal(0)
    for row in sorted(rows, key=lambda r: (r["price_at"], r["event"])):
        realized += sum((gain for until, _, gain in pending if until <= row["price_at"]), Decimal(0))
        pending = [(until, cost, gain) for until, cost, gain in pending if until > row["price_at"]]
        held = sum((cost for _, cost, _ in pending), Decimal(0))
        equity = min(Decimal(50), Decimal(50) + realized)
        budget = min(equity * Decimal(".05"), equity * Decimal(".20") - held,
                     Decimal(50) + realized - held)
        side = "home" if row["home_p"] >= .50 else "away"
        probability = (row["home_p"] if side == "home" else 1-row["home_p"]) - .05
        if row["event"] in entered_events or probability + 1e-12 < confidence or budget <= 0:
            continue
        tick = Decimal(row["tick"])
        display = Decimal(str(row["prices"][side]))
        limit = (display/tick).to_integral_value(rounding=ROUND_CEILING)*tick
        price = limit + CENT
        if price >= ONE:
            continue
        selected = None
        for quantity in range(int(budget / price), row["minimum"]-1, -1):
            peak = min(price, Decimal(".5"))
            fee = (Decimal(row["fee"]) * quantity * peak * (ONE-peak)).quantize(CENT, rounding=ROUND_CEILING)
            cost = quantity*price + fee
            ev = probability*quantity/float(cost)-1
            if cost <= budget and ev + 1e-12 >= min_ev:
                selected = quantity, cost, ev
                break
        if not selected:
            continue
        quantity, cost, ev = selected
        gain = (Decimal(quantity) if side == row["winner"] else Decimal(0)) - cost
        pending.append((row["release_at"], cost, gain))
        entered_events.add(row["event"])
        settled_risk += cost
        entries.append({"event": row["event"], "market": row["market"], "side": side,
                        "price_at": row["price_at"], "screened_probability": probability,
                        "screened_ev": ev, "contracts": quantity, "stake": str(cost),
                        "pnl": str(gain), "win": side == row["winner"]})
    total = realized + sum((gain for _, _, gain in pending), Decimal(0))
    return {"confidence": confidence, "ev": min_ev, "bets": len(entries),
            "wins": sum(r["win"] for r in entries), "stake": str(settled_risk),
            "pnl": str(total) if entries else None,
            "roi": float(total/settled_risk) if settled_risk else None, "entries": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", required=True, type=date.fromisoformat)
    parser.add_argument("--to", dest="end", required=True, type=date.fromisoformat)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    coverage = Counter()
    rows = []
    dates = [args.start+timedelta(days=i) for i in range((args.end-args.start).days+1)]
    with ThreadPoolExecutor(max_workers=6) as worker:
        for day, games in zip(dates, worker.map(fixtures, dates)):
            coverage["completed_fixtures"] += len(games)
            for game, (status, quote) in zip(games, worker.map(quote_for, games)):
                coverage[status] += 1
                if not quote:
                    continue
                try:
                    projection, _ = game_prior(game)
                except (ValueError, OSError, KeyError):
                    coverage["model_unavailable"] += 1
                    continue
                # Release risk next morning as a conservative settlement-time proxy.
                release = datetime.combine(day+timedelta(days=1), time(9), ET)
                rows.append({**quote, "event": game["event"], "winner": game["winner"],
                             "release_at": int(release.timestamp()),
                             "home_p": projection["home_win_probability"]})
            print(day, len(games), "cumulative paired observations", len(rows), flush=True)
    result = {"from_et": str(args.start), "to_et": str(args.end), "coverage": dict(coverage),
              "paired_fixtures": len(rows),
              "methodology": "Reconstructed pregame NBA moneyline only. ESPN winners and history strictly before game date. Polymarket US display quotes at or before ten minutes pregame with a two-minute window. Quote tick, one-cent cost allowance, fee and whole-contract minimum modeled. Fill depth and original international prefilter unavailable. Risk releases at 9 a.m. ET the next day. Five percent staking on a $50 wallet, equity capped at $50, 20% open exposure, no daily budget. No order submitted.",
              "grid": [replay(rows, confidence, ev) for confidence, ev in product(CONFIDENCE, EV)],
              "paired_observations": rows}
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
