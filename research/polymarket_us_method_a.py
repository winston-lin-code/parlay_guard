"""Audit Polymarket US score coverage for the tennis Method A paper strategy."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import sleep

import requests

from src.tennis_paper import now, quote, timestamp
from src.us_feed_limit import GATEWAY, USRateLimited, paced


MARKET_TYPES = {
    "atp": ("tennis", "tennis_match_winner"),
    "table-tennis": ("table-tennis", "table_tennis_match_winner"),
    "cfb": ("football", "football_team_full_game_winner"),
    "nfl": ("football", "football_team_full_game_winner"),
    "nhl": ("hockey", "hockey_team_full_game_winner"),
}
TABLE_TENNIS = {"wtt", "setkameua", "setkamecz", "setkawoua"}
SCORE_MAX_AGE = 20
SLUG = re.compile(r"[a-z0-9-]+")


def league(slug):
    prefix = slug.partition("-")[0]
    return "table-tennis" if prefix in TABLE_TENNIS else prefix


def public(session, path, params=None):
    response = paced(lambda: session.get(GATEWAY + path, params=params, timeout=(4, 6),
                                          allow_redirects=False, headers={"Cache-Control": "no-cache"}))
    if response.status_code != 200:
        raise requests.HTTPError(f"HTTP {response.status_code}", response=response)
    return response.json()


def live_events(read):
    catalog = {}
    for offset in range(0, 1000, 100):
        events = read("/v1/events", dict(active="true", closed="false", live="true", limit=100, offset=offset))["events"]
        received = now()
        for event in events:
            slug = event.get("slug") or ""
            if league(slug) in MARKET_TYPES and SLUG.fullmatch(slug) and event.get("live") is True:
                catalog[slug] = event, received
        if len(events) < 100:
            return catalog
    raise ValueError("Live event catalog exceeded the page limit")


def moneyline(event, slug, market_type):
    matches = [market for market in event.get("markets", [])
               if market.get("slug") == f"aec-{slug}" and market.get("marketType") == "moneyline"
               and market.get("sportsMarketType") == market_type
               and market.get("active") is True and market.get("closed") is False]
    if len(matches) != 1:
        return None, {}
    market = matches[0]
    sides = market.get("marketSides") or []
    teams = {str(team["id"]): team["name"] for team in event.get("teams") or []
             if team.get("id") is not None and team.get("name")}
    team_ids = [str((side.get("team") or {}).get("id")) for side in sides]
    directions = [side.get("long") for side in sides]
    if (len(teams) != 2 or len(sides) != 2 or set(team_ids) != set(teams)
            or any(type(direction) is not bool for direction in directions) or len(set(directions)) != 2):
        return None, {}
    participants = {team_id: dict(name=teams[team_id], long=side["long"], tradable=side.get("tradable") is True)
                    for team_id, side in zip(team_ids, sides)}
    return market["slug"], participants


def score_state(event):
    state = event.get("eventState") or {}
    tennis = state.get("tennisState") or {}
    return dict(updated_at=state.get("updatedAt"), score=state.get("score"), period=state.get("period"),
                elapsed=state.get("elapsed"), server_id=tennis.get("servingTeamId"),
                tournament=tennis.get("tournamentName"), period_scores=state.get("periodScores") or [])


def method_a_status(sport, score):
    if sport != "atp":
        return "no_frozen_method_a_for_sport"
    if "challenger" in (score["tournament"] or "").casefold():
        return "challenger_outside_main_tour_test"
    if score["period"] in {"S1", "S2", "TB1", "TB2"}:
        return "before_third_set"
    return "no_verified_point_tape_for_first_break_and_model"


def observe(read, slug, observation=None):
    sport = league(slug)
    expected_type, market_type = MARKET_TYPES[sport]
    path = f"/v1/events/slug/{slug}"
    event, received = observation if observation is not None else (read(path)["event"], now())
    state = event.get("eventState") or {}
    row = dict(slug=slug, league=sport, title=event.get("title"), received_at=received.isoformat(),
               participants={str(team["id"]): team.get("name") for team in event.get("teams") or []
                             if team.get("id") is not None})
    if event.get("slug") != slug or state.get("type") != expected_type:
        return {**row, "quote_status": "event_or_score_type_unverified"}
    score = score_state(event)
    scored_at = timestamp(score["updated_at"])
    age = (received - scored_at).total_seconds() if scored_at else None
    row.update(score, score_age_seconds=age, method_a_status=method_a_status(sport, score))
    if not is_live(event):
        return {**row, "method_a_status": "outside_live_window", "quote_status": "outside_live_window"}
    if not score["score"] or not score["period"] or age is None or not 0 <= age <= SCORE_MAX_AGE:
        return {**row, "quote_status": "missing_or_stale_score"}
    market, sides = moneyline(event, slug, market_type)
    if market is None:
        return {**row, "quote_status": "moneyline_or_side_mapping_unverified"}
    book = read(f"/v1/markets/{market}/book")["marketData"]
    checked = now()
    offers = {team_id: quote(book, market, side["long"], checked)
              for team_id, side in sides.items() if side["tradable"]}
    offers = {team_id: ask for team_id, ask in offers.items() if ask is not None}
    row.update(market=market, book_received_at=checked.isoformat(), fresh_asks_by_competitor_id=offers)
    if not offers:
        return {**row, "quote_status": "open_fresh_ask_unavailable"}
    book_at = timestamp(book["transactTime"])
    row["book_delay_from_score_seconds"] = (book_at - scored_at).total_seconds()
    if book_at < scored_at:
        return {**row, "quote_status": "book_timestamp_precedes_score"}
    confirmed = read(path)["event"]
    confirmed_at = now()
    if (confirmed.get("slug") != slug or (confirmed.get("eventState") or {}).get("type") != expected_type
            or not is_live(confirmed) or score_state(confirmed) != score
            or moneyline(confirmed, slug, market_type) != (market, sides)):
        return {**row, "quote_status": "score_or_market_changed_during_capture"}
    if (confirmed_at - scored_at).total_seconds() > SCORE_MAX_AGE:
        return {**row, "quote_status": "score_expired_during_capture"}
    if not any(quote(book, market, side["long"], confirmed_at) is not None
               for side in sides.values() if side["tradable"]):
        return {**row, "quote_status": "book_expired_during_capture"}
    return {**row, "confirmed_at": confirmed_at.isoformat(), "quote_status": "fresh_score_and_ask_confirmed"}


def is_live(event):
    state = event.get("eventState") or {}
    return (event.get("live") is True and event.get("ended") is not True
            and state.get("live") is True and state.get("ended") is not True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--include", nargs="*", default=[], help="Optional slugs to check in addition to live events")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples <= 100 or not 3 <= args.interval <= 60:
        parser.error("use 1 to 100 samples and an interval from 3 to 60 seconds")
    if any(not SLUG.fullmatch(slug) or league(slug) not in MARKET_TYPES for slug in args.include):
        parser.error("invalid event slug or unsupported league")

    counts = Counter()
    live_counts = Counter()
    successful_catalog_polls = 0
    remaining_included = dict.fromkeys(args.include)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, args.output.open("x", encoding="utf-8") as audit:
        def read(path, params=None):
            return public(session, path, params)

        for index in range(args.samples):
            if index:
                sleep(args.interval)
            try:
                live = live_events(read)
                successful_catalog_polls += 1
                live_counts.update(set(league(slug) for slug in live))
                for slug in dict.fromkeys([*sorted(live), *remaining_included]):
                    try:
                        row = observe(read, slug, live.get(slug))
                    except USRateLimited:
                        raise
                    except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as error:
                        row = dict(slug=slug, league=league(slug), quote_status="feed_error", detail=type(error).__name__)
                    remaining_included.pop(slug, None)
                    counts[row["quote_status"]] += 1
                    print(json.dumps(dict(sample=index + 1, **row)), file=audit, flush=True)
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                status = "rate_limited" if isinstance(error, USRateLimited) else "catalog_unavailable"
                counts[status] += 1
                print(json.dumps(dict(sample=index + 1, quote_status=status, detail=type(error).__name__)),
                      file=audit, flush=True)
    print(json.dumps(dict(samples=args.samples, successful_catalog_polls=successful_catalog_polls,
                          live_samples_by_league=live_counts, quote_status=counts), indent=2))


if __name__ == "__main__":
    main()
