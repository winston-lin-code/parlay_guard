"""Reconstruct sports halftime checkpoints and compare archived US moneyline quotes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from itertools import product
import json
from pathlib import Path
import re

import requests

from research.us_nba_threshold_replay import CONFIDENCE, EV, quote_for, replay
from src import halftime_paper, pro_inplay_model
from src.inplay_calibration import apply_calibration, load_calibration
from src.inplay_scan import game_prior, probability_frame, utc
from src.predict_today import ET, normalize_schedule_team
from src.us_wager import name

ESPN = "https://site.api.espn.com/apis/site/v2/sports"
FEEDS = {
    "NBA": ("basketball/nba", 2, None),
    "NFL": ("football/nfl", 2, None),
    "CBB": ("basketball/mens-college-basketball", 1, 50),
    "WCBB": ("basketball/womens-college-basketball", 2, 50),
    "CFB": ("football/college-football", 2, 80),
    "WNBA": ("basketball/wnba", 2, None),
    "MLB": ("baseball/mlb", 5, None),
    "NHL": ("hockey/nhl", 2, None),
}


def fixture_candidates(task):
    league, day = task
    sport, period, groups = FEEDS[league]
    params = {"dates": day.strftime("%Y%m%d"), "limit": 500 if groups else 100}
    if groups:
        params["groups"] = groups
    try:
        response = requests.get(f"{ESPN}/{sport}/scoreboard", params=params, timeout=14)
        response.raise_for_status()
        return league, day, response.json()["events"], None
    except (requests.RequestException, ValueError, KeyError):
        return league, day, [], "scoreboard_unavailable"


def fixture(league, day, event):
    tip = utc(event.get("date"))
    competitions = event.get("competitions", [])
    if (not tip or tip.astimezone(ET).date() != day or len(competitions) != 1
            or (event.get("season") or {}).get("type") != 2):
        return None
    game, = competitions
    if not game["status"]["type"]["completed"]:
        return None
    teams = {t["homeAway"]: t for t in game["competitors"]}
    if set(teams) != {"away", "home"}:
        return None
    winner = next((key for key, team in teams.items() if team.get("winner") is True), None)
    period = FEEDS[league][1]
    if not winner or any(len(t.get("linescores", [])) < period+1 for t in teams.values()):
        return None
    scores = {key: int(sum(float(score["value"]) for score in team["linescores"][:period]))
              for key, team in teams.items()}
    codes = {key: team["team"]["abbreviation"] for key, team in teams.items()}
    aliases = {side: {name(t["team"].get(field)) for field in
                      ("abbreviation", "name", "displayName", "shortDisplayName", "location")} - {""}
               for side, t in teams.items()}
    base = {"league": league, "day": day, "tip": tip, "id": event["id"], "winner": winner,
            "scores": scores, "teams": {k: t["team"] for k, t in teams.items()},
            "home": codes["home"], "away": codes["away"],
            "home_aliases": aliases["home"], "away_aliases": aliases["away"],
            "neutral": bool(game.get("neutralSite")), "remaining": 1800 if league == "NFL" else None}
    base["slugs"] = list(halftime_paper.event_slugs(base))
    if league == "NBA":
        base.update({k: normalize_schedule_team(v) for k, v in codes.items()})
    return base


def forecast(g):
    league = g["league"]
    if league in ("MLB", "NHL"):
        sport = league.lower()
        artifact = pro_inplay_model.load(sport)
        state = pro_inplay_model.model_state(sport, {
            "score_away_home": (g["scores"]["away"], g["scores"]["home"]),
            "phase": "end" if league == "MLB" else "intermission",
            "period": FEEDS[league][1], "scheduled_innings": 9,
            "seconds_remaining": 0, "period_type": "REG",
        })
        return pro_inplay_model.forecast(state, artifact) if state and artifact else None
    if league == "NBA":
        calibration = load_calibration()
        if calibration is None:
            return None
        remaining = 1440
        game = {**g, "remaining": remaining, "phase": "in",
                "home_score": g["scores"]["home"], "away_score": g["scores"]["away"]}
        projection, _ = game_prior(game)
        return apply_calibration(
            probability_frame(game, projection, calibration["reference_errors"]), remaining, calibration)[0]
    return halftime_paper.home_probability(g, g["tip"])


def price_fixture(g):
    league = g["league"]
    sport, half, _ = FEEDS[league]
    try:
        r = requests.get(f"{ESPN}/{sport}/summary", params={"event": g["id"]}, timeout=12)
        r.raise_for_status()
        detail = r.json()
        if league == "MLB":
            competition = detail["header"]["competitions"][0]
            periods = (competition.get("format") or {}).get("regulation", {}).get("periods")
            if periods is not None and periods != 9:
                return "unsupported_scheduled_innings", None
        plays = detail.get("plays") or [p for drive in detail.get("drives", {}).get("previous", [])
                                         for p in drive.get("plays", [])]
        if league in ("NBA", "NFL", "CFB", "WCBB", "WNBA"):
            marker = r"end of (?:the )?(?:half|2nd quarter|second quarter)|halftime|end of 2nd"
        elif league == "CBB":
            marker = r"end of (?:the )?(?:1st half|first half)"
        elif league == "MLB":
            marker = r"end of (?:the )?5th inning"
        else:
            marker = r"end of (?:the )?2nd period"
        boundaries = [utc(p.get("wallclock")) for p in plays
                      if p.get("period", {}).get("number") == half
                      and re.search(marker, " ".join((p.get("text") or "",
                                                      (p.get("type") or {}).get("text") or "")), re.I)]
        boundaries = {t for t in boundaries if t and g["tip"] < t < g["tip"]+timedelta(hours=4)}
        if len(boundaries) != 1:
            return "no_exact_checkpoint_timestamp", None
        at, = boundaries
        later = [utc(p.get("wallclock")) for p in plays if p.get("period", {}).get("number", 0) > half]
        next_play = min((t for t in later if t and t > at), default=None)
        if not next_play:
            return "no_verified_post_checkpoint_play", None
        target = min(at+timedelta(seconds=90), next_play-timedelta(seconds=1))
        if target <= at:
            return "no_verified_halftime_window", None
        status = "no_exact_event"
        for slug in g["slugs"]:
            status, quote = quote_for({**g, "event": slug, "quote_target": target, "earliest_quote": at})
            if quote:
                release = datetime.combine(g["day"]+timedelta(days=1), time(9), ET)
                return "priced", {**quote, "event": slug, "winner": g["winner"], "league": league,
                                  "release_at": int(release.timestamp()), "home_p": g["home_p"], "scores": g["scores"]}
            if status != "no_exact_event":
                break
        return status, None
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return "checkpoint_request_or_schema_failure", None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", type=date.fromisoformat, required=True)
    parser.add_argument("--to", dest="end", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--leagues", nargs="+", choices=tuple(FEEDS), default=list(FEEDS))
    parser.add_argument("--all-probabilities", action="store_true", help="Archive every checkpoint with a model forecast.")
    parser.add_argument("--scores-only", action="store_true", help="Archive scores and prices without requiring model forecasts.")
    args = parser.parse_args()
    dates = [args.start+timedelta(days=i) for i in range((args.end-args.start).days+1)]
    coverage = {league: Counter() for league in args.leagues}
    rows = defaultdict(list)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [(league, day) for league in args.leagues for day in dates]
        for league, day, events, failure in pool.map(fixture_candidates, tasks):
            if failure:
                coverage[league][failure] += 1
                continue
            candidates = []
            coverage[league]["scoreboard_days_read"] += 1
            for event in events:
                g = fixture(league, day, event)
                if g is None:
                    continue
                coverage[league]["completed_fixtures"] += 1
                if args.scores_only:
                    candidates.append({**g, "home_p": None})
                    continue
                try:
                    p = forecast(g)
                except (OSError, KeyError, ValueError, TypeError):
                    p = None
                if p is None:
                    coverage[league]["model_unavailable"] += 1
                elif args.all_probabilities or max(p, 1-p)-.05+1e-12 >= min(CONFIDENCE):
                    candidates.append({**g, "home_p": p})
                    coverage[league]["eligible_for_pricing" if args.all_probabilities else "met_lowest_confidence"] += 1
            for status, row in pool.map(price_fixture, candidates):
                coverage[league][status] += 1
                if row:
                    rows[league].append(row)
            if day == args.end:
                print(league, dict(coverage[league]), flush=True)
    result = {"scores_only": args.scores_only, "all_probabilities": args.all_probabilities, "from_et": str(args.start), "to_et": str(args.end), "methodology":
              "Official ESPN final scores and explicitly timestamped checkpoint plays. US display quotes between checkpoint and the earlier of 90 seconds or the next period's first observed play. Includes the selected sporting breakpoint only, without logged US score rechecks or depth. Independent $50 wallets per coverage group and grid, 5% bankroll, 20% open cap, daily cap off. Includes fees and one cent price allowance. Payout from ESPN winner, with funds released the next day at 9 a.m. ET.",
              "coverage": coverage, "observations": rows,
              "grid": {} if args.scores_only else {league: [replay(rows[league], c, ev) for c, ev in product(CONFIDENCE, EV)]
                       for league in args.leagues}}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
