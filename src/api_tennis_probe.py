"""Measure first observed third-set breaks against a public Polymarket US book."""

import argparse
from decimal import Decimal
import json
from time import sleep

import requests

from .env_config import env_value
from .tennis_cito_probe import emit
from .tennis_elo import player_key
from .tennis_paper import (FeedError, LOG, ROOT, atp_markets, exchange_settlement, market_read,
                           match_market, now, quote, read_public, settle_market)
from .tennis_serve_return import features, load, predict


URL = "https://api.api-tennis.com/tennis/"
SIDES = ("First Player", "Second Player")


def third_set_break(row):
    """Check completed games from the start of set three for a service break."""
    games = [game for game in row["pointbypoint"] if game.get("set_number") == "Set 3"]
    set_scores = {str(score["score_set"]): (int(score["score_first"]), int(score["score_second"]))
                  for score in row["scores"]}
    if not games or any(key not in set_scores for key in ("1", "2", "3")):
        raise ValueError("Third-set coverage missing")
    a, b = set_scores["1"], set_scores["2"]
    if min(a) == max(a) or min(b) == max(b) or (a[0] > a[1]) == (b[0] > b[1]):
        raise ValueError("First two sets do not reconcile")
    score = [0, 0]
    last_server = None
    first = None
    for number, game in enumerate(games, 1):
        server, winner = game.get("player_served"), game.get("serve_winner")
        if (str(game["number_game"]) != str(number) or server not in SIDES
                or (number < 13 and server == last_server)):
            raise ValueError("Third-set games are incomplete or inconsistent")
        if winner is None and number == len(games):
            break
        points = game.get("points") or []
        if (winner not in SIDES or len(points) < 3 or
                any(str(point["number_point"]) != str(i) for i, point in enumerate(points, 1))):
            raise ValueError("Incomplete completed-game point sequence")
        score[SIDES.index(winner)] += 1
        if game.get("score", "").replace(" ", "") != f"{score[0]}-{score[1]}":
            raise ValueError("Game result disagrees with the third-set score")
        if number < 13 and server != winner and first is None:
            first = number, SIDES.index(winner)
        last_server = server
    if tuple(score) != set_scores["3"]:
        raise ValueError("Point history is behind the third-set scoreboard")
    return first


def same_player(feed, exchange):
    feed, exchange = player_key(feed), player_key(exchange)
    names = exchange.split(maxsplit=1)
    return feed == exchange or (len(names) == 2 and feed == f"{names[0][0]}. {names[1]}")


def mapped_market(row, contracts, selected):
    names = [row["event_first_player"], row["event_second_player"]]
    matches = set()
    for contract, event in contracts:
        market_names = [(side.get("team") or {}).get("name") or ""
                        for side in contract.get("marketSides", [])]
        if len(market_names) != 2 or not all(market_names):
            continue
        for order in (market_names, market_names[::-1]):
            if all(same_player(feed, exchange) for feed, exchange in zip(names, order)):
                match = dict(players=dict(p1={"name": order[0]}, p2={"name": order[1]}),
                             scheduled_time=f"{row['event_date']}T{row['event_time']}+00:00")
                mapped = match_market(match, [(contract, event)], selected)
                if mapped:
                    matches.add(mapped)
    return next(iter(matches)) if len(matches) == 1 else None


def live_atp(key):
    data = read_public(URL, params=dict(method="get_livescore", APIkey=key,
                                       timezone="UTC", event_type_key=265))
    if data.get("success") not in (1, "1"):
        raise ValueError("API Tennis rejected the request")
    rows = data.get("result")
    if rows is None or rows == {}:
        return []
    if not isinstance(rows, list):
        raise ValueError("Unexpected API Tennis response")
    return rows


def checkpoint_features(row, checkpoint, surface):
    """Decode completed API Tennis games and retain only the checkpoint prefix."""
    game_limit, selected = checkpoint
    served, won = [0, 0], [0, 0]
    prefix = []
    third_games = None
    set_games = [[0, 0] for _ in range(3)]
    for game in row["pointbypoint"]:
        label = game.get("set_number")
        if label not in {"Set 1", "Set 2", "Set 3"}:
            continue
        set_number = int(label[-1])
        number = int(game["number_game"])
        if set_number == 3 and number > game_limit:
            continue
        server, winner = (SIDES.index(game[k]) for k in ("player_served", "serve_winner"))
        tally = set_games[set_number - 1]
        if number != sum(tally) + 1:
            raise ValueError("Incomplete game prefix")
        tally[winner] += 1
        if game["score"].replace(" ", "") != f"{tally[0]}-{tally[1]}":
            raise ValueError("Game score does not reconcile")
        raw = [point["score"] for point in game["points"]]
        prefix.append(dict(set=set_number, game=number, server=server, winner=winner, scores=raw))
        if number == 13:
            if tuple(sorted(tally)) != (6, 7):
                raise ValueError("Unsupported tiebreak")
            continue
        counts = [0, 0]
        for score in raw:
            observed = score.replace(" ", "").replace("AD", "A")
            candidates = []
            for side in range(2):
                after = counts.copy()
                after[side] += 1
                high, low = max(after), min(after)
                if high >= 4 and high-low >= 2:
                    continue
                if low >= 3:
                    rendered = ["A" if a > b else "40" for a,b in zip(after,reversed(after))]
                else:
                    rendered = [("0","15","30","40")[v] for v in after]
                if "-".join(rendered) == observed:
                    candidates.append(after)
            if len(candidates) != 1:
                raise ValueError("Point sequence is incomplete or ambiguous")
            counts = candidates[0]
        counts[winner] += 1  # API Tennis supplies the completed game's winner separately.
        if counts[winner] < 4 or counts[winner] - counts[1-winner] < 2:
            raise ValueError("Point sequence cannot reach the confirmed game result")
        served[server] += sum(counts)
        won[server] += counts[server]
        if set_number == 3:
            third_games = tally
    for index in (0, 1):
        high, low = sorted(set_games[index], reverse=True)
        if not ((high == 6 and low <= 4) or (high == 7 and low in (5, 6))):
            raise ValueError("Completed set coverage is missing")
    if third_games is None or sum(third_games) != game_limit:
        raise ValueError("Third-set checkpoint coverage is missing")
    return prefix, features(surface, third_games, served, won, selected)


def tournament_surfaces(key):
    rows = read_public(URL, params={"method": "get_tournaments", "APIkey": key}).get("result") or []
    return {str(row["tournament_key"]): (row.get("tournament_sourface") or "").lower()
            for row in rows if str(row.get("event_type_key")) == "265"}


def paper_checkpoint(ledger, row, checkpoint, previous, detected, interval, *, verify_policy_a=False,
                     replay=False, surface=None, market_profiles=None, market_model=None):
    match_id = f"api-tennis:{row['event_key']}"
    game, selected = checkpoint
    names = [row["event_first_player"], row["event_second_player"]]
    snapshot = dict(checkpoint=dict(at=detected.isoformat(), game=game, winner=selected,
                                   previous_observed_at=previous.isoformat() if previous else None),
                    players=names, selected=names[selected], tournament=row.get("tournament_name"))
    if previous is None or (detected - previous).total_seconds() > interval + 15:
        snapshot["blocked"] = "first_break_without_recent_baseline"
    elif any(game_row.get("set_number") == "Set 3" and game_row.get("serve_winner") in SIDES
             and int(game_row["number_game"]) > game for game_row in row["pointbypoint"]):
        snapshot["blocked"] = "break_observed_after_another_game_completed"
    else:
        try:
            mapping = mapped_market(row, atp_markets(), selected)
            if mapping:
                slug, long = mapping
                snapshot["market"] = dict(slug=slug, long=long)
                book = market_read(f"/v1/markets/{slug}/book")["marketData"]
                checked = now()
                snapshot["quote_checked_at"] = checked.isoformat()
                snapshot["seconds_from_detection_to_book"] = (checked - detected).total_seconds()
                snapshot["quote"] = quote(book, slug, long, checked)
                if snapshot["seconds_from_detection_to_book"] > 15:
                    snapshot["blocked"] = "market_lookup_too_slow"
                elif not snapshot["quote"]:
                    snapshot["blocked"] = "quote_missing_or_stale"
            else:
                snapshot["blocked"] = "market_missing_or_ambiguous"
        except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            snapshot["blocked"] = "market_request_failed"
            snapshot["market_error"] = getattr(exc, "status", None) or type(exc).__name__
            if verify_policy_a:
                record_policy_a_observation(ledger, match_id, snapshot, row=row if replay else None,
                                            checkpoint=checkpoint, surface=surface)
            if market_profiles is not None:
                record_policy_a_observation(ledger, match_id, snapshot, row=row, checkpoint=checkpoint,
                                            surface=surface, market_profiles=market_profiles, market_model=market_model)
            ledger.record(match_id, snapshot, strategy="first_break")
            raise
    if verify_policy_a:
        record_policy_a_observation(ledger, match_id, snapshot, row=row if replay else None,
                                    checkpoint=checkpoint, surface=surface)
    if market_profiles is not None:
        record_policy_a_observation(ledger, match_id, snapshot, row=row, checkpoint=checkpoint,
                                    surface=surface, market_profiles=market_profiles, market_model=market_model)
    ledger.record(match_id, snapshot, strategy="first_break")
    return snapshot


def record_policy_a_observation(ledger, match_id, snapshot, *, row=None, checkpoint=None, surface=None,
                                market_profiles=None, market_model=None):
    decision = {**snapshot, "score_provider": "API Tennis",
                "blocked": snapshot.get("blocked") or "frozen_model_and_live_features_unverified"}
    if row is not None:
        decision["surface"] = surface
        decision["score_prefix"] = [
            game for game in row["pointbypoint"]
            if game.get("set_number") in {"Set 1","Set 2"} or
            (game.get("set_number") == "Set 3" and int(game["number_game"]) <= checkpoint[0])
        ]
        if not snapshot.get("blocked"):
            try:
                _, values = checkpoint_features(row, checkpoint, surface)
                if market_profiles is not None:
                    from .tennis_market_replay import market_inputs
                    values, prior = market_inputs(ledger,snapshot,market_profiles,values,surface)
                    decision["prematch_quote"] = prior
                    if market_model is not None:
                        probability = predict(market_model, values)
                        ask = Decimal(snapshot["quote"]["ask"])
                        fair = Decimal(str(probability))
                        decision["checkpoint_probability"] = probability
                        decision["checkpoint_price_checks"] = []
                        for cost in (1, 2):
                            effective = ask + Decimal(cost) / 100
                            decision["checkpoint_price_checks"].append(dict(
                                cost=cost, effective_price=str(effective), edge=float(fair - effective),
                                clears_price_and_probability=fair >= Decimal("0.70") and fair > effective,
                            ))
                decision.update(replay_features=values, blocked="pending_exchange_settlement")
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                decision["blocked"] = "replacement_model_features_unverified"
                decision["feature_gap"] = str(exc) if isinstance(exc,ValueError) else type(exc).__name__
    if market_profiles is not None:
        ledger.record(f"market-replay:{match_id}", decision, strategy="market_replay")
    else:
        ledger.record(f"policy-a-observation:{match_id}", decision, strategy="policy_a")


def poll_paper(ledger, stop, interval, *, verify_policy_a=False, replay=False, market_replay=False):
    from contextlib import closing

    key = env_value("API_TENNIS_KEY")
    previous = {}
    surfaces = {}
    artifact = None
    market_artifact = market_profiles = None
    prematch_status = "Waiting for pre-match poll"
    next_prematch = None
    if market_replay:
        from .tennis_market_replay import capture_prematch, load_artifacts
        try:
            market_artifact,market_profiles = load_artifacts(ROOT/"models")
        except (ValueError,OSError,KeyError,TypeError):
            LOG.error("Market replay model or surface profiles could not be loaded")
    if replay:
        try:
            artifact = load(ROOT / "models" / "tennis_serve_return_replay.json")
        except (ValueError, OSError, KeyError, TypeError):
            LOG.error("Policy A replacement artifact could not be loaded")
    while not stop.is_set():
        retry = 0
        current = {}
        health = dict(status="disconnected", matches=[], model="First server break · fixed 2%",
                      scoring="API_TENNIS_KEY missing", market="Waiting for an eligible first break",
                      settlement="No open positions")
        if key:
            try:
                rows = live_atp(key)
                detected = now()
                health.update(status="monitoring", scoring=f"API Tennis connected ({len(rows)} ATP singles listed)")
                if replay and rows and not surfaces:
                    surfaces = tournament_surfaces(key)
                for row in rows:
                    if stop.is_set():
                        break
                    if (row.get("event_type_type", "").casefold() != "atp singles"
                            or row.get("event_live") not in ("1", 1)
                            or any(label in (row.get("tournament_name") or "").casefold()
                                   for label in ("next gen", "australian open", "roland garros",
                                                 "french open", "wimbledon", "us open"))):
                        continue
                    match_id = f"api-tennis:{row['event_key']}"
                    info = dict(id=match_id, players=[row["event_first_player"], row["event_second_player"]],
                                tournament=row.get("tournament_name"), status=row.get("event_status"))
                    health["matches"].append(info)
                    if row.get("event_status") != "Set 3" or ledger.recorded(match_id):
                        continue
                    try:
                        checkpoint = third_set_break(row)
                    except (ValueError, KeyError, TypeError):
                        info["status"] = "Point history incomplete"
                        continue
                    if checkpoint is None:
                        current[match_id] = detected
                        continue
                    try:
                        snapshot = paper_checkpoint(ledger, row, checkpoint, previous.get(match_id),
                                                    detected, interval, verify_policy_a=verify_policy_a,
                                                    replay=replay, surface=surfaces.get(str(row.get("tournament_key"))),
                                                    market_profiles=market_profiles, market_model=market_artifact)
                        info["status"] = snapshot.get("blocked", "Paper entry evaluated")
                        info["checkpoint"] = snapshot["checkpoint"]
                        if snapshot.get("quote"):
                            health["book_probe"] = snapshot["quote"]
                            health["book_probe_slug"] = snapshot["market"]["slug"]
                            health["market"] = "Fresh matched Polymarket US ask"
                    except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                        info["status"] = "Market request failed"
                        health["market"] = "Polymarket US market request failed"
                        retry = getattr(exc, "retry_after", 0)
                        if retry:
                            break
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                health.update(status="disconnected", scoring="API Tennis request failed")
                retry = getattr(exc, "retry_after", 0)
        if not retry and not stop.is_set():
            for match_id, market in ledger.open_markets():
                health["settlement"] = "Checking exchange resolutions"
                try:
                    settle_market(ledger, match_id, market)
                except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                    health["settlement"] = "Exchange resolution unavailable"
                    retry = getattr(exc, "retry_after", 0)
                    if retry:
                        break
        previous = current
        if market_artifact and not retry and not stop.is_set() and (next_prematch is None or now()>=next_prematch):
            from datetime import timedelta
            delay = 120
            try:
                catalog_size, captured = capture_prematch(ledger)
                prematch_status = f"Polymarket US catalog: {catalog_size} matches · {captured} new pre-match snapshots"
            except (requests.RequestException,ValueError,KeyError,TypeError,ArithmeticError) as exc:
                delay = max(delay,getattr(exc,"retry_after",0))
                code = getattr(exc,"status",None)
                detail = f"HTTP {code}" if code else type(exc).__name__
                prematch_status = f"Pre-match quotes unavailable ({detail}); retry in {delay}s"
            next_prematch = now()+timedelta(seconds=delay)
        if replay:
            replay_health = dict(status="monitoring" if artifact and health["status"] == "monitoring" else "disconnected",
                                 model="Frozen replacement serve/return model" if artifact else "Replacement model unavailable",
                                 scoring=health["scoring"], market=health["market"], matches=health["matches"],
                                 settlement="Decisions are replayed after exchange settlement")
            if market_replay:
                replay_health["market_model"] = ("Market + surface model loaded · eight experimental paper accounts"
                                                 if market_artifact else "Market + surface model unavailable")
                replay_health["prematch_status"] = prematch_status
            if (artifact or market_artifact) and not retry and not stop.is_set():
                for match_id, snapshot in ledger.pending_replays():
                    try:
                        model = market_artifact if match_id.startswith("market-replay:") else artifact
                        if model is None:
                            continue
                        market = snapshot["market"]
                        long_payout = exchange_settlement(market["slug"])
                        if long_payout is None:
                            continue
                        probability = predict(model, snapshot["replay_features"])
                        payout = long_payout if market["long"] else 1 - long_payout
                        ledger.grade_replay(match_id, snapshot, probability, payout, now().isoformat())
                    except (requests.RequestException, ValueError, KeyError, TypeError, ArithmeticError) as exc:
                        retry = getattr(exc, "retry_after", 0)
                        replay_health["settlement"] = "Exchange settlement or replay inputs unavailable"
                        if retry:
                            break
            replay_health.update(heartbeat=now().isoformat(), pending=len(ledger.pending_replays()),
                                 retry_after_seconds=retry)
            with closing(ledger.connect()) as db, db:
                db.execute("INSERT OR REPLACE INTO policy_a_health VALUES (1,?)", (json.dumps(replay_health),))
        health.update(heartbeat=now().isoformat(), retry_after_seconds=retry)
        payload = json.dumps(health)
        with closing(ledger.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO health VALUES (1,?)", (payload,))
        LOG.info(payload)
        stop.wait(max(interval, retry))


def run(key, polls, interval):
    prior = {}
    completed = set()
    for index in range(polls):
        try:
            rows = live_atp(key)
            received = now()
            emit(status="api_tennis_scoreboard_received", matches=len(rows))
            current = {}
            for row in rows:
                if (row.get("event_type_type", "").casefold() != "atp singles"
                        or row.get("event_status") != "Set 3"
                        or "next gen" in row.get("tournament_name", "").casefold()):
                    continue
                match_id = str(row["event_key"])
                if match_id in completed:
                    continue
                try:
                    checkpoint = third_set_break(row)
                except (ValueError, KeyError, TypeError):
                    emit(status="unverified_score", match_id=match_id)
                    continue
                if checkpoint is None:
                    current[match_id] = received
                    continue
                completed.add(match_id)
                game, selected = checkpoint
                if match_id not in prior:
                    emit(status="break_without_prior_baseline", match_id=match_id, game=game)
                    continue
                emit(status="break_observed", match_id=match_id, game=game,
                     previous_score_at=prior[match_id].isoformat(), detected_at=received.isoformat())
                mapping = mapped_market(row, atp_markets(), selected)
                if mapping is None:
                    emit(status="unmatched_market", match_id=match_id)
                    continue
                slug, long = mapping
                book = market_read(f"/v1/markets/{slug}/book")["marketData"]
                checked = now()
                ask = quote(book, slug, long, checked)
                emit(status="fresh_ask" if ask else "no_fresh_ask", match_id=match_id, market=slug,
                     seconds_after_detection=(checked - received).total_seconds(), quote=ask)
            prior = current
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
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()
    if args.polls < 1 or args.interval < 10:
        parser.error("Use at least one poll and an interval of at least ten seconds")
    key = env_value("API_TENNIS_KEY")
    if not key:
        parser.error("API_TENNIS_KEY is missing")
    return run(key, args.polls, args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
