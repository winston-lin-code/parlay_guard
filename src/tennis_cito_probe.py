"""Observe a Cito third-set service break and check the public exchange book."""

import argparse
import json
import re
from time import sleep

import requests

from .env_config import env_value
from .tennis_paper import FeedError, atp_markets, market_read, match_market, now, quote, read_public, timestamp


BASE = "https://api.citoapi.com/api/v1/tennis/matches/live"


def first_break(games, players):
    """Return the first break in a contiguous third-set game prefix."""
    third = [game for game in games if game.get("set") == 3]
    previous_server = None
    for number, game in enumerate(third, 1):
        if number == 13:
            break
        server, winner = game.get("server_id"), game.get("winner_id")
        points, times = game.get("points"), game.get("points_seen_at")
        if game.get("game") != number or server not in players or server == previous_server:
            raise ValueError("Incomplete or inconsistent third-set game sequence")
        if winner is None and number == len(third):
            break
        if (winner not in players or not points or not times or len(points) != len(times)
                or len(points) < 3):
            raise ValueError("Incomplete third-set point history")
        observed = [timestamp(value) for value in times]
        if None in observed or sorted(observed) != observed:
            raise ValueError("Invalid third-set point timestamps")
        if winner != server:
            return number, players.index(winner), observed[-1]
        previous_server = server
    return None


def emit(**fields):
    print(json.dumps({"at": now().isoformat(), **fields}), flush=True)


def run(key, polls, interval):
    armed = set()
    finished = set()
    for index in range(polls):
        headers = {"X-API-Key": key}
        try:
            board = read_public(BASE, headers=headers, params={"tour": "ATP", "page_size": 100})
            matches = board["matches"]
            emit(status="scoreboard_received", matches=len(matches))
            for row in matches:
                match_id = row.get("id", "")
                if (row.get("tour") != "ATP" or row.get("best_of") != 3 or row.get("current_set") != 3
                        or not re.fullmatch(r"[a-zA-Z0-9_]+", match_id) or match_id in finished):
                    continue
                players = [row[side] for side in ("player1", "player2")]
                ids = [player["id"] for player in players]
                if len(set(ids)) != 2 or any("/" in player["name"] for player in players):
                    continue
                detail = read_public(f"{BASE}/{match_id}", headers=headers)
                received = now()
                if detail.get("id") != match_id or detail.get("current_set") != 3:
                    continue
                history = detail.get("point_history")
                if not history or not any(game.get("set") == 3 for game in history):
                    continue
                try:
                    checkpoint = first_break(history, ids)
                except ValueError as exc:
                    emit(status="unverified_score", match_id=match_id, reason=str(exc))
                    continue
                if checkpoint is None:
                    armed.add(match_id)
                    continue
                finished.add(match_id)
                game, selected, last_point_seen = checkpoint
                if match_id not in armed or last_point_seen > received:
                    emit(status="break_without_prior_baseline", match_id=match_id, game=game)
                    continue
                emit(status="break_observed", match_id=match_id, game=game,
                     player=players[selected]["name"], detected_at=received.isoformat(),
                     last_point_seen_at=last_point_seen.isoformat())
                normalized = dict(players=dict(p1=players[0], p2=players[1]),
                                  scheduled_time=row.get("scheduled_at") or row.get("start_time"))
                mapping = match_market(normalized, atp_markets(), selected)
                if mapping is None:
                    emit(status="unmatched_market", match_id=match_id)
                    continue
                slug, long = mapping
                book = market_read(f"/v1/markets/{slug}/book")["marketData"]
                checked = now()
                ask = quote(book, slug, long, checked)
                emit(status="fresh_ask" if ask else "no_fresh_ask", match_id=match_id, market=slug,
                     seconds_after_detection=(checked - received).total_seconds(), quote=ask)
        except FeedError as exc:
            emit(status="provider_error", http_status=getattr(exc, "status", None),
                 retry_after_seconds=getattr(exc, "retry_after", None))
            return 1
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            emit(status="probe_error", error_type=type(exc).__name__)
            return 1
        if index + 1 < polls:
            sleep(interval)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--polls", type=int, default=1)
    parser.add_argument("--interval", type=int, default=20)
    args = parser.parse_args()
    if args.polls < 1 or args.interval < 15:
        parser.error("Use at least one poll and an interval of at least 15 seconds")
    key = env_value("TENNIS_CITO_API_KEY")
    if not key:
        parser.error("TENNIS_CITO_API_KEY is missing")
    return run(key, args.polls, args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
