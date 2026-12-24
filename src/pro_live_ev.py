"""Paper-only MLB and NHL in-game moneyline forecasts and Polymarket US EV."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
import re
import sqlite3
from time import monotonic, sleep

from . import pro_inplay_model as model
from .pro_live_scores import (
    DATA_ERRORS, LEAGUES, MLB, NHL, SPORTS, agreement, assess, league_json, league_listings, market_state, mlb_state,
    nhl_state, now, received_state,
)
from .inplay_scan import PROBABILITY_HAIRCUT, utc
from .live_kelly import MIN_EV, limit_for_quote
from .predict_today import ET
from .us_wager import CENT, WagerError, contract_url, decimal, public, quote_order

MAX_BOOK_AGE = 5
MIN_SCREENED_ROI = .05
IDLE_HEARTBEAT_SECONDS = 60
HALFTIME_CHECKPOINTS = {"mlb": ("end", 5), "nhl": ("intermission", 2)}
HALFTIME_WIN_FLOOR = .60
LIVE_CONFIDENCE_FLOOR = .85
LIVE_EV_FLOOR = float(MIN_EV)
DEFAULT_PAPER_DB = Path("data/paper_trades/pro_halftime.sqlite3")
DEFAULT_ANY_HIGH_EV_DB = Path("data/paper_trades/pro_any_high_ev.sqlite3")
OUTCOME_SCOPE = {
    "mlb": r"extra innings (?:are )?included",
    "nhl": r"overtime and (?:any )?shootout (?:are )?included",
}


def contract_for(league, event):
    slug = f"aec-{event['slug']}"
    matches = [m for m in event.get("markets") or [] if m.get("slug") == slug
               and m.get("active") is True and m.get("closed") is False
               and m.get("marketType") == "moneyline"
               and m.get("sportsMarketType") == f"{SPORTS[league]}_team_full_game_winner"
               and re.search(OUTCOME_SCOPE[league], m.get("description") or "", flags=re.I)]
    if len(matches) != 1:
        return None
    match = matches[0]
    sides = {(side.get("team") or {}).get("ordering"): side for side in match.get("marketSides") or []}
    if set(sides) != {"home", "away"} or {side.get("long") for side in sides.values()} != {True, False}:
        return None
    return match, sides


def current_official(league, game_id):
    if league == "mlb":
        state = mlb_state(league_json(f"{MLB}/v1.1/game/{game_id}/feed/live"))
    else:
        state = nhl_state(league_json(f"{NHL}/gamecenter/{game_id}/landing"))
    return received_state(state, now())


def current_market(league, slug):
    event = public(f"/v1/events/slug/{slug}", fresh_score=True)["event"]
    if event.get("slug") != slug:
        raise WagerError("Polymarket US returned a different event.")
    return event, received_state(market_state(league, event), now())


def verified_for_pricing(official, market):
    if agreement(official, market) != "score_and_phase_agree":
        return False
    if official["phase"] in ("top", "bottom"):
        return all(state.get("bases") is not None and type(state.get("outs")) is int for state in (official, market))
    return True


def best_order_quote(contract, side, p, book, stake, slippage, reference, *, ev_floor=MIN_SCREENED_ROI):
    pick = {"side": (side.get("team") or {}).get("name") or side.get("description"), "probability": p}
    minimum = max(1, int(decimal(contract["minimumTradeQty"]).to_integral_value(rounding=ROUND_CEILING)))
    low, high = minimum, min(int(stake / CENT), 10_000)
    largest = None
    while low <= high:
        quantity = (low + high) // 2
        try:
            order, quote = quote_order(pick, contract, side["long"], quantity, book, reference, slippage=slippage)
        except WagerError:
            high = quantity - 1
            continue
        if decimal(quote["total_estimate"]) <= stake:
            largest = order, quote
            low = quantity + 1
        else:
            high = quantity - 1
    if not largest:
        return None
    best_order, best = largest
    quote = best
    # Smaller quantities can avoid paying through the top of a thin book.
    while quote["screened_ev"] < ev_floor and quote["quantity"] > minimum:
        order, quote = quote_order(pick, contract, side["long"], quote["quantity"] - 1, book, reference,
                                   slippage=slippage)
        if quote["screened_ev"] > best["screened_ev"]:
            best_order, best = order, quote
    cost = float(best["total_estimate"])
    return best_order, {**best, "probability": p, "slippage_per_contract": float(slippage),
                        "estimated_net_roi": p * best["quantity"] / cost - 1,
                        "meets_paper_roi_floor": best["screened_ev"] >= MIN_SCREENED_ROI}


def best_paper_quote(contract, side, p, book, stake, slippage, reference):
    result = best_order_quote(contract, side, p, book, stake, slippage, reference)
    return result[1] if result else None


def best_kelly_quote(contract, side, p, book, wallet, reference):
    pick = {"side": (side.get("team") or {}).get("name") or side.get("description"), "probability": p}
    minimum = max(1, int(decimal(contract["minimumTradeQty"]).to_integral_value(rounding=ROUND_CEILING)))
    for quantity in range(int(wallet.cap / CENT), minimum-1, -1):
        try:
            order, quote = quote_order(pick, contract, side["long"], quantity, book, reference, slippage=Decimal(".01"))
        except WagerError:
            continue
        quote["probability"] = p
        kelly_cap = limit_for_quote(quote, wallet)
        if decimal(quote["total_estimate"]) <= kelly_cap:
            return order, {**quote, "kelly_cap": str(kelly_cap)}
    return None


def evaluate(league, event, verified, artifact, stake, slippage, *, orders=None, wallet=None):
    state = model.model_state(league, verified.get("official", {}))
    row = {**verified, "paper": True}
    if not state:
        return {**row, "pricing_status": "unsupported_game_state"}
    home = model.forecast(state, artifact)
    row["win_probability"] = {"home": home, "away": 1 - home}
    if not verified_for_pricing(verified["official"], verified["polymarket_us"]):
        return {**row, "pricing_status": "score_or_phase_unverified"}
    matched = contract_for(league, event)
    if not matched:
        return {**row, "pricing_status": "unverified_moneyline_terms"}
    contract, original_sides = matched
    try:
        book = public(f"/v1/markets/{contract['slug']}/book", fresh_book=True)["marketData"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            official = pool.submit(current_official, league, verified["official_game_id"])
            latest = pool.submit(current_market, league, event["slug"])
            official, (latest, current) = official.result(), latest.result()
    except DATA_ERRORS as exc:
        return {**row, "pricing_status": "quote_or_recheck_unavailable", "error": str(exc)}
    state = model.model_state(league, official)
    new_contract = contract_for(league, latest)
    if (not state or not new_contract or not verified_for_pricing(official, current)
            or any(current.get(k) != verified["polymarket_us"].get(k)
                   for k in ("score_away_home", "phase", "period", "outs", "bases"))):
        return {**row, "pricing_status": "game_state_changed_during_quote"}
    observed, reference = utc(book.get("transactTime")), now()
    score_received = utc(verified["polymarket_us"].get("received_at"))
    official_received = utc(verified["official"].get("received_at"))
    if (not observed or not 0 <= (reference - observed).total_seconds() <= MAX_BOOK_AGE
            or not score_received or not official_received or observed < max(score_received, official_received)):
        return {**row, "pricing_status": "no_fresh_post_score_book"}
    home = model.forecast(state, artifact)
    row["win_probability"] = {"home": home, "away": 1 - home}
    row["official"] = official
    row["polymarket_us"] = current
    contract, sides = new_contract
    if any(original_sides[side]["long"] != sides[side]["long"] for side in sides):
        return {**row, "pricing_status": "moneyline_outcome_changed"}
    row["quotes"] = {}
    for label, p in row["win_probability"].items():
        side = sides[label]
        if side.get("tradable") is True:
            try:
                result = (best_kelly_quote(contract, side, p, book, wallet, reference) if wallet is not None
                          else best_order_quote(contract, side, p, book, stake, slippage, reference))
                if result:
                    payload, row["quotes"][label] = result
                    if orders is not None:
                        orders[label] = payload
                        try:
                            row["quotes"][label]["market_url"] = contract_url(latest, contract, side["long"])
                        except WagerError:
                            pass
            except WagerError:
                row["quotes"][label] = None
    row["pricing_status"] = "priced" if any(row["quotes"].values()) else "no_executable_quote_at_stake"
    return row


def at_halftime(league, official):
    return (official.get("phase"), official.get("period")) == HALFTIME_CHECKPOINTS[league]


def qualifies_screened_roi(roi, *, high_ev):
    return roi >= MIN_SCREENED_ROI if high_ev else 0 < roi < MIN_SCREENED_ROI


def halftime_entry(game, stake, mode):
    return entry_candidate(game, stake, mode)


def entry_candidate(game, stake, mode, *, any_high_ev=False):
    if game["pricing_status"] != "priced" or (not any_high_ev and not at_halftime(game["league"], game["official"])):
        return {"status": "no_verified_quote" if any_high_ev else "no_verified_halftime_quote"}

    def qualifies_quote(quote):
        if not quote or decimal(quote["total_estimate"]) > stake:
            return False
        if mode == "live":
            return quote["screened_ev"] + 1e-12 >= LIVE_EV_FLOOR
        return (quote["probability"] > HALFTIME_WIN_FLOOR
                and qualifies_screened_roi(quote["screened_ev"], high_ev=any_high_ev))

    qualifies = [(side, quote) for side, quote in game["quotes"].items() if qualifies_quote(quote)]
    if not qualifies:
        return {"status": "outside_probability_or_roi_band"}
    side, quote = max(qualifies, key=lambda pair: pair[1]["screened_ev"])
    quoted, recorded = utc(quote["quote_utc"]), now()
    if not quoted or not 0 <= (recorded - quoted).total_seconds() <= MAX_BOOK_AGE:
        return {"status": "quote_expired_before_paper_entry"}
    entry = {"mode": mode, "event": game["event"], "league": game["league"],
             "official_game_id": game["official_game_id"], "outcome": side,
             "checkpoint": game["official"]["phase"], "period": game["official"]["period"],
             "score_away_home": game["official"]["score_away_home"], "recorded_at": recorded.isoformat(),
             "stake_cap": str(stake), "quote": quote}
    if any_high_ev:
        entry["strategy"] = "any_high_ev"
    elif mode == "live":
        entry["strategy"] = "ev10_kelly"
    return {"status": "qualified", "entry": entry}


def log_paper_entry(path, game, stake, *, any_high_ev=False):
    candidate = entry_candidate(game, stake, "paper", any_high_ev=any_high_ev)
    if "entry" not in candidate:
        return candidate
    entry = candidate["entry"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS pro_halftime_entries (
            league TEXT NOT NULL, official_game_id TEXT NOT NULL, event TEXT NOT NULL UNIQUE,
            recorded_at TEXT NOT NULL, detail TEXT NOT NULL, PRIMARY KEY (league, official_game_id)
        )""")
        inserted = db.execute("INSERT OR IGNORE INTO pro_halftime_entries VALUES (?, ?, ?, ?, ?)",
                              (game["league"], str(game["official_game_id"]), game["event"],
                               entry["recorded_at"], json.dumps(entry))).rowcount
    return {"status": "paper_entry_logged", "entry": entry} if inserted else {"status": "already_logged"}


def recent_paper_entries(path, limit=20):
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pro_halftime_entries'").fetchone():
            return []
        return [json.loads(detail) for detail, in db.execute(
            "SELECT detail FROM pro_halftime_entries ORDER BY recorded_at DESC, event LIMIT ?", (limit,)
        )]


def scan(league, stake, slippage, *, paper_db=None, halftime_only=False, live_orders=None, paper_any_high_ev=False):
    needs_halftime = halftime_only or live_orders is not None or (paper_db is not None and not paper_any_high_ev)
    artifact = model.load(league)
    if not artifact:
        return {"league": league, "status": "model_unavailable"}
    try:
        listings = list(league_listings(league))
        events = {slug: (event, received) for slug, event, received in listings if event.get("live") is True}
        if not events:
            return idle_status(league, listings)
        observed = assess(league, events)
    except DATA_ERRORS as exc:
        return {"league": league, "status": "feed_unavailable", "error": str(exc)}
    results = []
    for verified in observed["games"]:
        event = events[verified["event"]][0]
        title = event.get("title") or verified["event"]
        official = verified.get("official")
        if official is None:
            results.append({**verified, "title": title, "pricing_status": verified["status"]})
            continue
        if needs_halftime and not at_halftime(league, official):
            row = {**verified, "title": title, "pricing_status": "outside_halftime_checkpoint"}
            if state := model.model_state(league, official):
                home = model.forecast(state, artifact)
                row["win_probability"] = {"home": home, "away": 1 - home}
            results.append(row)
            continue
        try:
            orders = {} if live_orders is not None else None
            wallet = live_orders.wallet() if live_orders is not None else None
            quote_stake = stake if live_orders is None else wallet.cap if wallet else None
            if quote_stake is None or quote_stake < CENT:
                results.append({**verified, "title": title, "pricing_status": "no_live_wallet_budget"})
                continue
            row = evaluate(league, event, verified, artifact, quote_stake, slippage, orders=orders, wallet=wallet)
        except DATA_ERRORS as exc:
            row = {**verified, "paper": True, "pricing_status": "quote_or_recheck_unavailable", "error": str(exc)}
        if live_orders is not None:
            candidate = halftime_entry(row, quote_stake, "live")
            if entry := candidate.get("entry"):
                candidate = live_orders.place(entry, orders[entry["outcome"]])
            row["halftime_live"] = candidate
            row["paper"] = False
        elif paper_db is not None:
            key = "any_high_ev_paper" if paper_any_high_ev else "halftime_paper"
            row[key] = log_paper_entry(paper_db, row, stake, any_high_ev=paper_any_high_ev)
        results.append({**row, "title": title})
    return {"league": league, "listings_checked": len(events), "games": results}


def idle_status(league, listings):
    scheduled = []
    for slug, event, received in listings:
        if event.get("ended") is True or event.get("closed") is True or event.get("active") is not True:
            continue
        start = utc(event.get("startTime"))
        if start and start >= received:
            scheduled.append((start, slug, event.get("title")))
    earliest = min((start for start, _, _ in scheduled), default=None)
    return {"league": league, "status": "no_live_listings", "listings_checked": 0,
            "upcoming_listings": len(scheduled), "next_start_et": earliest.astimezone(ET).isoformat() if earliest else None,
            "next_games": [{"event": slug, "title": title} for start, slug, title in sorted(scheduled, key=lambda r: r[1])
                           if start == earliest], "games": []}


def should_report(result, previous, elapsed):
    return result.get("status") != "no_live_listings" or (
        result != previous or elapsed >= IDLE_HEARTBEAT_SECONDS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leagues", nargs="+", choices=LEAGUES, default=LEAGUES)
    parser.add_argument("--stake", help="Maximum all-in paper cost, default $10 for halftime, $5 for any-time high EV, or $2 otherwise")
    parser.add_argument("--slippage", default=".01", help="Adverse price allowance per contract in dollars")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--paper-halftime", action="store_true",
                       help="Log halftime paper entries with win probability above 60%% and positive ROI below 5%%")
    modes.add_argument("--paper-any-high-ev", action="store_true",
                       help="Log the first qualifying paper entry per game with win probability above 60%% and ROI of at least 5%%")
    parser.add_argument("--paper-db", type=Path, help="Override the selected paper mode's SQLite ledger path")
    args = parser.parse_args()
    if args.paper_db and not (args.paper_halftime or args.paper_any_high_ev):
        parser.error("--paper-db requires a paper logging mode")
    paper_db, default_stake = None, "2.00"
    if args.paper_halftime:
        paper_db, default_stake = DEFAULT_PAPER_DB, "10.00"
    elif args.paper_any_high_ev:
        paper_db, default_stake = DEFAULT_ANY_HIGH_EV_DB, "5.00"
    paper_db = args.paper_db or paper_db
    try:
        stake = decimal(args.stake or default_stake)
        slippage = decimal(args.slippage)
        if stake < CENT or not 0 <= slippage < 1 or args.interval < 3:
            raise ValueError("Use a stake of at least one cent, slippage below one dollar, and interval of at least 3 seconds.")
    except ValueError as exc:
        parser.error(str(exc))
    leagues = list(dict.fromkeys(args.leagues))
    last_output = {}

    def scan_league(league):
        result = scan(league, stake, slippage, paper_db=paper_db, paper_any_high_ev=args.paper_any_high_ev)
        if args.paper_any_high_ev:
            return {**result, "paper_strategy": "any_high_ev", "stake_cap": str(stake)}
        return result

    try:
        with ThreadPoolExecutor(max_workers=len(leagues)) as pool:
            while True:
                started = monotonic()
                for result in pool.map(scan_league, leagues):
                    league = result["league"]
                    previous, emitted = last_output.get(league, (None, started))
                    if should_report(result, previous, started - emitted):
                        print(json.dumps(result), flush=True)
                        last_output[league] = result, started
                if not args.watch:
                    break
                sleep(max(0, args.interval - (monotonic() - started)))
    except KeyboardInterrupt:
        pass
    except sqlite3.Error as exc:
        parser.exit(1, f"Paper ledger unavailable: {exc}\n")


if __name__ == "__main__":
    main()
