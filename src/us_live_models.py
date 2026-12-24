"""Send verified native Polymarket US model selections through the shared runner."""

from decimal import Decimal

from . import tennis_wager
from .inplay_scan import PROBABILITY_HAIRCUT, utc
from .pro_live_ev import LIVE_CONFIDENCE_FLOOR, LIVE_EV_FLOOR, best_kelly_quote, best_order_quote, now
from .us_wager import WagerError, contract_url, public


def high_confidence(probability):
    return LIVE_CONFIDENCE_FLOOR + PROBABILITY_HAIRCUT - 1e-12 <= probability <= 1


def candidate(event, contract, side, probability, book, stake, reference):
    if not high_confidence(probability) or side.get("tradable") is not True:
        return None
    priced = best_order_quote(contract, side, probability, book, stake, Decimal(".01"),
                              reference, ev_floor=LIVE_EV_FLOOR)
    if not priced or priced[1]["screened_ev"] + 1e-12 < LIVE_EV_FLOOR:
        return None
    payload, quote = priced
    try:
        quote["market_url"] = contract_url(event, contract, side["long"])
    except WagerError:
        pass
    return payload, quote


def kelly_candidate(event, contract, side, probability, book, wallet, reference):
    if side.get("tradable") is not True:
        return None
    priced = best_kelly_quote(contract, side, probability, book, wallet, reference)
    if priced:
        try:
            priced[1]["market_url"] = contract_url(event, contract, side["long"])
        except WagerError:
            pass
    return priced


def submit(orders, listing, league, checkpoint, ticket):
    payload, quote = ticket
    return orders.place({
        "event": listing, "league": league.lower(), "official_game_id": listing,
        "outcome": quote["side"], "strategy": "ev10_kelly", "checkpoint": checkpoint,
        "recorded_at": now().isoformat(), "quote": quote,
    }, payload)


def tennis_scan(games, orders, seen, previous):
    result = {"league": "ITF tennis", "checked": 0, "qualifying": 0, "submitted": 0}
    current = {}
    for game in games or ():
        if game.get("league") not in tennis_wager.ITF_LEAGUES or game["event"] in seen:
            continue
        result["checked"] += 1
        slug = game["event"]
        break_at = tennis_wager.observe_first_set_break(previous.get(slug, {}), game, utc)
        game = {**game, "first_set_break_utc": break_at}
        current[slug] = game
        if not tennis_wager.first_set_checkpoint(game, now()):
            continue
        try:
            event = public("/v1/events/slug/" + slug, fresh_score=True)["event"]
            if event.get("slug") != slug:
                continue
            score = tennis_wager.us_score(event, now())
            if score:
                score["first_set_break_utc"] = break_at
            if not score or not (selection := tennis_wager.match_selection(event, score)):
                continue
            contract, long, pick = selection
            if not high_confidence(pick["probability"]):
                continue
            stake = orders.stake_cap()
            if stake is None or stake < Decimal(".01"):
                continue
            book = public("/v1/markets/" + contract["slug"] + "/book", fresh_book=True)["marketData"]
            quoted = utc(book.get("transactTime"))
            observed = utc(score["score_utc"])
            if not quoted or not observed or quoted < observed:
                continue
            latest = public("/v1/events/slug/" + slug, fresh_score=True)["event"]
            latest_score = tennis_wager.us_score(latest, now())
            if latest_score:
                latest_score["first_set_break_utc"] = break_at
            rechecked = tennis_wager.match_selection(latest, latest_score) if latest_score else None
            if (not rechecked or latest.get("slug") != slug or rechecked[0]["slug"] != contract["slug"]
                    or rechecked[1] is not long or any(score.get(k) != latest_score.get(k) for k in
                                                      ("score_text", "period_text", "score_columns"))):
                continue
            side, = (side for side in contract["marketSides"] if side["long"] is long)
            ticket = candidate(event, contract, side, min(pick["probability"], rechecked[2]["probability"]),
                               book, stake, now())
            if ticket:
                result["qualifying"] += 1
                response = submit(orders, slug, game["league"], "first set break", ticket)
                if response["status"] in ("live_order_recorded", "live_order_unknown"):
                    result["submitted"] += 1
                    seen.add(slug)
        except tennis_wager.DATA_ERRORS:
            continue
    if games is not None:
        previous.clear()
        previous.update(current)
    return result
