"""Reprice modeled pregame selections for the shared Polymarket US order runner."""

from datetime import timedelta
from decimal import Decimal

import requests

from .inplay_scan import MAX_AGE, PROBABILITY_HAIRCUT, utc
from .pro_live_ev import LIVE_CONFIDENCE_FLOOR, LIVE_EV_FLOOR, best_order_quote, now
from .us_wager import SLUG, WagerError, contract_url, match_contract, public

LEAGUES = {"nba": "NBA", "nfl": "NFL", "cbb": "CBB", "cfb": "CFB"}
START_BUFFER = timedelta(minutes=5)


def fresh_selection(snapshot, pick, current):
    slug = pick["event"]
    quoted = utc(pick.get("quote_utc"))
    if (pick.get("phase") != "pregame" or not SLUG.fullmatch(slug)
            or not quoted or not 0 <= (current - quoted).total_seconds() <= MAX_AGE
            or not LIVE_CONFIDENCE_FLOOR + PROBABILITY_HAIRCUT - 1e-12 <= pick["probability"] <= 1):
        return None
    matches = [game for game in snapshot["games"] if game["event"] == slug and game["phase"] == "pregame"]
    starts = {utc(game.get("start_utc")) for game in matches}
    if len(starts) != 1:
        return None
    start = starts.pop()
    if not start or start - current < START_BUFFER:
        return None
    return start


def scan(read_snapshot, orders):
    result = {league: {"league": name, "signals": 0, "quotes": 0, "qualifying": 0, "submitted": 0,
                       "unmatched": 0, "unpriced": 0, "budget_blocked": 0}
              for league, name in LEAGUES.items()}
    snapshot = read_snapshot()
    recorded = {entry["event"] for entry in orders.recent(limit=-1)}
    for pick in snapshot["opportunities"]:
        slug = pick["event"]
        league = slug.split("-", 1)[0]
        if league not in result:
            continue
        start = fresh_selection(snapshot, pick, now())
        if start is None:
            continue
        counts = result[league]
        counts["signals"] += 1
        if slug in recorded:
            continue
        stake = orders.stake_cap()
        if stake is None or stake < Decimal(".01"):
            counts["budget_blocked"] += 1
            continue
        try:
            event = public("/v1/events/slug/" + slug, fresh_score=True)["event"]
            if event.get("live") is True or event.get("ended") is True:
                raise WagerError("US fixture has started or ended")
            contract, long = match_contract(pick, event, start)
        except (requests.RequestException, ValueError, KeyError, TypeError):
            counts["unmatched"] += 1
            continue
        try:
            book = public("/v1/markets/" + contract["slug"] + "/book", fresh_book=True)["marketData"]
            current = read_snapshot()
            matching = [row for row in current["opportunities"]
                        if row["event"] == slug and row["token_id"] == pick["token_id"]]
            if len(matching) != 1:
                counts["unpriced"] += 1
                continue
            latest, = matching
            reference = now()
            keys = ("market_type", "market", "line", "side", "half_payout_tie")
            if (fresh_selection(current, latest, reference) != start
                    or any(latest.get(key) != pick.get(key) for key in keys)):
                counts["unpriced"] += 1
                continue
            side, = (side for side in contract["marketSides"] if side["long"] is long)
            priced = best_order_quote(contract, side, latest["probability"], book, stake,
                                      Decimal(".01"), reference, ev_floor=LIVE_EV_FLOOR)
            if priced is None:
                counts["unpriced"] += 1
                continue
            payload, quote = priced
            counts["quotes"] += 1
            if quote["screened_ev"] + 1e-12 < LIVE_EV_FLOOR:
                continue
            counts["qualifying"] += 1
            try:
                quote["market_url"] = contract_url(event, contract, long)
            except WagerError:
                pass
            entry = {"event": slug, "league": league, "official_game_id": slug,
                     "outcome": pick["side"], "strategy": "high_confidence_ev",
                     "checkpoint": "pregame", "recorded_at": reference.isoformat(),
                     "stake_cap": str(stake), "quote": quote}
            placed = orders.place(entry, payload)
            if placed["status"] in ("live_order_recorded", "live_order_unknown"):
                recorded.add(slug)
                counts["submitted"] += 1
        except (requests.RequestException, ValueError, KeyError, TypeError):
            counts["unpriced"] += 1
            continue
    return list(result.values())
