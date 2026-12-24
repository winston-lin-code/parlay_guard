"""Read-only ESPN pregame forecasts priced against Polymarket US moneylines."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from decimal import Decimal
import math
from threading import Lock

from . import halftime_paper
from .inplay_scan import MAX_AGE, PROBABILITY_HAIRCUT, game_prior, read_json, utc
from .predict_today import ET, normalize_schedule_team
from .pro_live_ev import LIVE_CONFIDENCE_FLOOR, LIVE_EV_FLOOR, best_paper_quote, now
from .us_wager import public
from .us_feed_limit import USRateLimited

LEAGUES = {"WCBB": "womens-college-basketball", "WNBA": "wnba"}
LIVE_LEAGUES = ("NBA", "NFL", "CBB", "CFB")
CORE = "https://sports.core.api.espn.com/v2/sports"
PREDICTOR_LEAGUES = {
    "NBA": "basketball/leagues/nba", "NFL": "football/leagues/nfl",
    "CBB": "basketball/leagues/mens-college-basketball",
    "CFB": "football/leagues/college-football",
    **{k: "basketball/leagues/" + v for k, v in LEAGUES.items()},
}
REFERENCE_STAKE = Decimal("2.50")
START_BUFFER = timedelta(minutes=5)
_nba_model_lock = Lock()


def scheduled_game(league, event, earliest, latest):
    competitions = event.get("competitions") or []
    tip = utc(event.get("date"))
    if (len(competitions) != 1 or not tip or not earliest <= tip < latest
            or not str(event.get("id", "")).isdigit() or (event.get("season") or {}).get("type") not in (2, 3, "2", "3")):
        return None
    competition, = competitions
    status = (competition.get("status") or event.get("status") or {}).get("type") or {}
    if status.get("state") != "pre" or status.get("completed"):
        return None
    teams = {team["homeAway"]: team["team"] for team in competition.get("competitors", [])}
    competition_id = str(competition.get("id") or event["id"])
    if (set(teams) != {"away", "home"} or not competition_id.isdigit()
            or any(not team.get("id") or not team.get("abbreviation") for team in teams.values())):
        return None
    return {"id": str(event["id"]), "competition_id": competition_id,
            "league": league, "tip": tip, "teams": teams, "neutral": bool(competition.get("neutralSite")),
            "title": event.get("name") or event.get("shortName")}


def probability(payload, game, reference):
    updated = utc(payload.get("lastModified"))
    if not updated or not timedelta(0) <= reference - updated < timedelta(days=14):
        return None
    values = {}
    for side in ("home", "away"):
        team = payload.get(side + "Team") or {}
        expected = str(game["teams"][side]["id"])
        if str(team.get("id") or "") != expected and (team.get("team") or {}).get("$ref", "").split("?")[0].rstrip("/").rsplit("/", 1)[-1] != expected:
            return None
        stats = {stat["name"].lower(): stat.get("value") for stat in team.get("statistics", [])}
        value = stats.get("teampredwinpct")
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 100:
            return None
        values[side] = value / 100
    return values if abs(sum(values.values()) - 1) < .005 else None


def game_probabilities(league, game):
    day = game["tip"].astimezone(ET).date()
    if league == "NBA":
        teams = {side: normalize_schedule_team(game["teams"][side]["abbreviation"]) for side in ("home", "away")}
        with _nba_model_lock:
            projection, _ = game_prior({"day": day, **teams})
        p = projection["home_win_probability"]
        return {"home": p, "away": 1-p}
    if league == "NFL":
        from . import pro_score_calibration
        from .college_ev_scan import MAX_MODEL_AGE
        from .pro_ev_scan import NFL_ABBREVIATIONS
        model = pro_score_calibration.load("nfl")
        last = utc(model.get("team_results_through")) if model else None
        if last and timedelta(0) <= now() - last <= MAX_MODEL_AGE:
            metrics = model["holdout"]["moneyline"]
            teams = {side: {"id": NFL_ABBREVIATIONS.get(code, code)} for side in ("home", "away")
                     if (code := game["teams"][side]["abbreviation"].upper())}
            if metrics["brier"] < metrics["baseline_brier"] and metrics["log_loss"] < metrics["baseline_log_loss"]:
                projection = pro_score_calibration.predict(
                    {**teams, "day": day.isoformat(), "neutral": game["neutral"]}, model)
                if projection:
                    p = projection[0] * (1-model["tie_rate"]) + .5*model["tie_rate"]
                    return {"home": p, "away": 1-p}
        return None
    payload = read_json("GET", f"{CORE}/{PREDICTOR_LEAGUES[league]}/events/{game['id']}"
                        f"/competitions/{game['competition_id']}/predictor", max_age=MAX_AGE)
    return probability(payload, game, now())


def inspect_game(league, game, listings, wallet=None):
    matches = [listing for slug, market in listings
               if (listing := halftime_paper.verified_contract(game, slug, market))]
    if len(matches) != 1:
        return "unmatched", None
    event, contract, assignments = matches[0]
    try:
        probabilities = game_probabilities(league, game)
    except halftime_paper.FEED_ERRORS:
        probabilities = None
    if not probabilities:
        return "forecast_unavailable", None
    side = max(probabilities, key=probabilities.get)
    p = probabilities[side]
    screened = max(0., p - PROBABILITY_HAIRCUT)
    details = {"game": game["title"], "side": game["teams"][side].get("shortDisplayName"),
               "confidence": screened, "ev": None}
    try:
        book = public(f"/v1/markets/{contract['slug']}/book", fresh_book=True)["marketData"]
        if game["tip"] - now() < START_BUFFER:
            return "unpriced", details
        if wallet is not None:
            from .us_live_models import kelly_candidate
            tickets = []
            for label, p in probabilities.items():
                selected, = (item for item in contract["marketSides"] if item["long"] is assignments[label])
                if ticket := kelly_candidate(event, contract, selected, p, book, wallet, now()):
                    tickets.append(ticket)
            if tickets:
                ticket = max(tickets, key=lambda item: item[1]["screened_ev"])
                return "quotes", {**details, "event": event["slug"], "_ticket": ticket,
                                  "ev": ticket[1]["screened_ev"]}
            return "unpriced", details
        selected, = (item for item in contract["marketSides"] if item["long"] is assignments[side])
        reference = now()
        if (selected.get("tradable") is not True or game["tip"] - reference < START_BUFFER
                or not (quote := best_paper_quote(contract, selected, p, book, REFERENCE_STAKE, Decimal(".01"), reference))):
            return "unpriced", details
        details.update(ev=quote["screened_ev"], limit=quote["limit"])
        return "quotes", details
    except USRateLimited:
        return "rate_limited", details
    except halftime_paper.FEED_ERRORS:
        return "unpriced", details


def scan_league(league, orders=None, wallet=None, seen=()):
    reference = now()
    earliest, latest = reference + START_BUFFER, reference + timedelta(hours=36)
    day = reference.astimezone(ET).date()
    dates = range((latest.astimezone(ET).date() - day).days + 1)
    result = {"league": league, "read_only": orders is None, "us_native": True,
              "scheduled": 0, "forecast_unavailable": 0, "submitted": 0, "budget_blocked": 0,
              "signals": 0, "quotes": 0, "qualifying": 0, "unmatched": 0, "unpriced": 0, "rate_limited": 0,
              "picks": []}
    with ThreadPoolExecutor(max_workers=4) as pool:
        fixtures = list(pool.map(lambda offset: halftime_paper.scores(league, day+timedelta(days=offset)), dates))
        games = {g["id"]: g for slate in fixtures for event in slate
                 if (g := scheduled_game(league, event, earliest, latest))}
        result["scheduled"] = len(games)
        if not games:
            return result
        if orders is not None and (wallet is None or wallet.cap <= 0):
            result["budget_blocked"] = len(games)
            return result
        listings, _ = halftime_paper.live_inventory(league, start_window=(earliest, latest))
        available = [(slug, market) for slug, market in listings.get(league, []) if slug not in seen]
        for outcome, detail in pool.map(lambda g: inspect_game(league, g, available, wallet), games.values()):
            result[outcome] += 1
            if detail:
                if orders is not None:
                    from .us_live_models import submit
                    result["signals"] += 1
                    if ticket := detail.pop("_ticket", None):
                        result["qualifying"] += 1
                        response = submit(orders, detail["event"], league, "pregame", ticket)
                        if response["status"] in ("live_order_recorded", "live_order_unknown"):
                            result["submitted"] += 1
                    continue
                if detail["confidence"] + 1e-12 >= LIVE_CONFIDENCE_FLOOR:
                    result["signals"] += 1
                    if detail["ev"] is not None and detail["ev"] + 1e-12 >= LIVE_EV_FLOOR:
                        result["qualifying"] += 1
                if detail["ev"] is not None:
                    result["picks"].append(detail)
    result["picks"].sort(key=lambda pick: pick["ev"], reverse=True)
    return result


def scan():
    def read_league(league):
        try:
            return scan_league(league)
        except USRateLimited:
            return {"league": league, "us_native": True, "read_only": True, "status": "rate_limited"}
        except halftime_paper.FEED_ERRORS:
            return {"league": league, "read_only": True, "status": "feed_unavailable"}

    with ThreadPoolExecutor(max_workers=len(LEAGUES)) as pool:
        return list(pool.map(read_league, LEAGUES))


def scan_live(orders):
    wallet = orders.wallet()
    seen = {row["event"] for row in orders.recent(limit=-1)}

    def read_league(league):
        try:
            return scan_league(league, orders, wallet, seen)
        except USRateLimited:
            return {"league": league, "us_native": True, "status": "rate_limited"}
        except halftime_paper.FEED_ERRORS:
            return {"league": league, "us_native": True, "status": "feed_unavailable"}

    with ThreadPoolExecutor(max_workers=len(LIVE_LEAGUES)) as pool:
        return list(pool.map(read_league, LIVE_LEAGUES))
