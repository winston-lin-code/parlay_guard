"""Capture pre-match inputs for the frozen market and surface tennis replay."""

from datetime import timedelta
from decimal import Decimal
import json
import math
import re
import unicodedata

from .tennis_paper import market_read, now, quote, timestamp
from .tennis_serve_return import FEATURES


FEATURE_ORDER = [*FEATURES,"pre_match_market_logit","selected_surface_serve","selected_surface_return",
                 "opponent_surface_serve","opponent_surface_return"]


def load_artifacts(root):
    model = json.loads((root/"tennis_market_replay_model.json").read_text(encoding="utf-8"))
    if (model.get("name")!="surface_serve_return_market_research" or model.get("features")!=FEATURE_ORDER
            or len(model["weights"])!=len(FEATURE_ORDER)
            or not all(math.isfinite(v) for v in [model["intercept"],*model["weights"]])):
        raise ValueError("Invalid market replay model")
    profiles = json.loads((root/"tennis_market_replay_profiles.json").read_text(encoding="utf-8"))
    if not profiles:
        raise ValueError("Missing historical surface profiles")
    return model,profiles


def profile(profiles, name, surface, day):
    letters = unicodedata.normalize("NFKD",name.casefold())
    name = " ".join(re.findall(r"[a-z0-9]+","".join(c for c in letters if not unicodedata.combining(c))))
    start = (day-timedelta(days=730)).isoformat()
    end = (day-timedelta(days=21)).isoformat()
    rows = [row for row in profiles.get(f"{name}|{surface}",[]) if start<=row[0]<=end]
    served,won,received,returned = (sum(row[i] for row in rows) for i in range(1,5))
    if min(served,received)<100:
        raise ValueError("Insufficient prior surface history")
    return [(won+94.5)/(served+150),(returned+55.5)/(received+150)]


def capture_prematch(ledger):
    from .tennis_paper import atp_markets

    contracts = atp_markets()
    checked = now()
    captured = 0
    attempts = 0
    for market,event in contracts:
        if attempts>=3:
            break
        slug = market["slug"]
        tip = timestamp(market.get("gameStartTime") or event.get("startTime"))
        if (not tip or event.get("live") is not False or event.get("ended") is True
                or not 300<=(tip-checked).total_seconds()<=3600 or ledger.prematch(slug)):
            continue
        sides = {side.get("long"):(side.get("team") or {}).get("name") for side in market.get("marketSides",[])}
        if set(sides)!={False,True} or not all(sides.values()):
            continue
        attempts += 1
        book = market_read(f"/v1/markets/{slug}/book")["marketData"]
        received = now()
        long = quote(book,slug,True,received)
        short = quote(book,slug,False,received)
        if not long or not short or received>=tip:
            continue
        long_price,short_price = Decimal(long["ask"]),Decimal(short["ask"])
        if not 1<=long_price+short_price<=Decimal("1.15"):
            continue
        ledger.save_prematch(slug,dict(received_at=received.isoformat(),scheduled_start=tip.isoformat(),
                                     players=[sides[False],sides[True]],long=long,short=short,
                                     long_probability=float(long_price/(long_price+short_price))))
        captured += 1
    return len(contracts),captured


def market_inputs(ledger, snapshot, profiles, values, surface):
    market = snapshot["market"]
    prior = ledger.prematch(market["slug"])
    if prior is None:
        raise ValueError("Missing pre-match quote")
    recorded,scheduled,checkpoint = (timestamp(value) for value in
                                    (prior["received_at"],prior["scheduled_start"],snapshot["checkpoint"]["at"]))
    if not recorded<scheduled<checkpoint:
        raise ValueError("Pre-match quote chronology unverified")
    selected = int(market["long"])
    players = prior["players"]
    p = prior["long_probability"] if selected else 1-prior["long_probability"]
    history = [profile(profiles,name,surface,checkpoint.date()) for name in players]
    return [*values,math.log(p/(1-p)),*history[selected],*history[1-selected]],prior
