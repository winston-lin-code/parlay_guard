"""Chronological replay of recorded quotes. No exchange clients."""

import csv
import heapq
import io
import json
import math
import random
from collections import Counter, defaultdict
from datetime import timezone

from . import adaptive_lab as lab
from .paper_ev import timestamp


def instant(value):
    t = timestamp(value)
    if t is None:
        raise ValueError("A timezone-aware timestamp is required")
    return t.astimezone(timezone.utc).isoformat()


def parse_csv(content):
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
    legacy = "opportunity_key" in (reader.fieldnames or [])
    if not legacy and "data" not in (reader.fieldnames or []):
        raise ValueError("Choose the strategy wager CSV or a lab opportunity export")
    seen = {}
    gaps = Counter()
    for x in reader:
        if len(seen) > 100000:
            raise ValueError("Import exceeds 100,000 opportunities")
        if legacy:
            league = {"College Basketball": "CBB", "MBB": "CBB"}.get(
                x["league"], x["league"]
            )
            if league not in ("CBB", "NBA"):
                gaps["unsupported league"] += 1
                continue
            t = instant(x["opened_utc"])
            key = x["opportunity_key"]
            price = float(x["price"])
            if not key or not 0 < price < 1:
                raise ValueError("Invalid selection or price")
            r = dict(
                game_id=league + ":" + x["event"],
                market_id=x["market"].strip().casefold(),
                event=x["event"],
                market=x["market"],
                title=x["title"],
                league=league,
                sport=x["sport"],
                phase=x["phase"],
                market_type=x["market_type"],
                side=x["side"],
                token=key,
                probability=float(x["probability"]),
                screened_probability=float(x["screened_probability"]),
                price=price,
                ev=float(x["ev"]),
                detected=t,
                quote=dict(price=price, quote_utc=x["quote_utc"]),
                opposite=None,
            )
            audit = json.loads(x.get("stake_breakdown") or "{}")
            quoted = (audit.get("limits") or {}).get("quote cap")
            if (
                isinstance(quoted, (int, float))
                and math.isfinite(quoted)
                and quoted >= 0
            ):
                r["quote"]["depth"] = quoted
            grade = x["status"]
            settled = x["settled_utc"]
        else:
            r = json.loads(x["data"])
            t = r["detected"] = instant(r["detected"])
            key = r["token"], t
            r["sequence"] = int(x["id"])
            r["known_void"] = json.loads(x["decision"]).get("reason") == "void_market"
            r["detected"] = instant(r.get("processed", t))
            grade = x["grade"]
            settled = x["settled"]
        if grade not in lab.GRADES or not settled:
            grade, settled = None, None
        else:
            settled = instant(settled)
        if settled and settled < t:
            raise ValueError("Settlement precedes entry")
        if key in seen:
            gaps["duplicate rows"] += 1
            old = seen[key]
            if grade and old[1] and grade != old[1]:
                raise ValueError("Contradictory grades in duplicate rows")
            if old[0]["detected"] < t:
                r = old[0]
            grade = grade or old[1]
            settled = min(filter(None, (settled, old[2])), default=None)
        seen[key] = (r, grade, settled)
    return sorted(
        seen.values(),
        key=lambda item: (
            item[0]["detected"],
            item[0].get("sequence", 0),
            item[0]["token"],
        ),
    ), dict(gaps)


def replay(entries, c, slippage=0, fee=0):
    account = lab.Account(lab.config(c))
    queue = []
    rejected = Counter()

    def close(until):
        while queue and queue[0][0] <= until:
            settled, _, grade, p = heapq.heappop(queue)
            p.update(grade=grade, settled=settled, pnl=lab.payout(p, grade))
            account.credit(p)

    for i, (r, grade, settled) in enumerate(entries):
        close(r["detected"])
        d = account.consider(r)
        q = (
            (r.get("opposite") or {}).get("quote")
            if d["action"] == "reverse"
            else r["quote"]
        )
        if "processed" in r and any(
            not -5
            <= (timestamp(r["processed"]) - timestamp(x["quote_utc"])).total_seconds()
            <= x.get("max_age", 35)
            for x in (r["quote"], q)
            if x
        ):
            d["reason"] = "stale_quote"
        if r.get("known_void"):
            d["reason"] = "void_market"
        if d["reason"]:
            rejected[d["reason"]] += 1
            continue
        p = lab.position(r, d)
        p.update(league=r["league"], market_type=r["market_type"])
        # Additional costs per purchased share, above the source fee-inclusive price.
        p["price"] += slippage + fee
        account.reserve(p)
        account.positions.append(p)
        if grade and settled:
            if d["action"] == "reverse":
                grade = {"win": "loss", "loss": "win"}.get(grade, grade)
            heapq.heappush(queue, (settled, i, grade, p))
    close("9999")
    return account.positions, dict(rejected)


def streak(values):
    longest = current = 0
    for v in values:
        if v == 0:
            continue
        current = current + 1 if v < 0 else 0
        longest = max(longest, current)
    return longest


def metrics(positions, c):
    start = c["start"]
    closed = sorted((p for p in positions if p["grade"]), key=lambda p: p["settled"])
    days = Counter()
    games = Counter()
    last = {}
    equity = peak = start
    maxdd = 0
    history = []
    exposure = []
    breakdown = defaultdict(Counter)
    for i, p in enumerate(positions):
        exposure.append((p["opened"], 1, i, p["stake"]))
        if p["settled"]:
            exposure.append((p["settled"], 0, i, -p["stake"]))
    for p in closed:
        pnl = p["pnl"]
        equity += pnl
        peak = max(peak, equity)
        maxdd = max(maxdd, 1 - equity / peak)
        history.append([p["settled"], round(equity, 4)])
        games[p["game_id"]] += pnl
        last[p["game_id"]] = p["settled"]
        days[p["settled"][:10]] += pnl
        for key in ("league", "market_type"):
            bucket = breakdown[p.get(key, "unknown")]
            bucket["settled"] += 1
            bucket["profit"] += pnl
            bucket["stake"] += p["stake"]
    open_now = peak_open = 0.0
    for _, _, _, value in sorted(exposure):
        open_now += value
        peak_open = max(peak_open, open_now)
    invested = sum(p["stake"] for p in closed)
    w = sum(p["grade"] == "win" for p in closed)
    l = sum(p["grade"] == "loss" for p in closed)
    incomplete = {p["game_id"] for p in positions if not p["grade"]}
    complete = sorted(games.keys() - incomplete, key=last.get)
    return dict(
        bankroll=equity,
        cash=equity - open_now,
        open_exposure=open_now,
        peak_open=peak_open,
        profit=equity - start,
        roi=(equity - start) / invested if invested else None,
        win_rate=w / (w + l) if w + l else None,
        settled=len(closed),
        games=len(games),
        current_drawdown=1 - equity / peak,
        max_drawdown=maxdd,
        recovery=peak / equity - 1 if equity > 0 else None,
        losing_wagers=streak(p["pnl"] for p in closed),
        losing_games=streak(games[g] for g in complete),
        worst_game=min([0, *games.values()]),
        worst_day=min([0, *days.values()]),
        stress={n: equity * (1 - c["stake"]) ** n for n in (10, 15, 20, 30)},
        history=history,
        breakdown=dict(breakdown),
    )


def bootstrap(positions, start, trials=500, seed=731):
    closed = sorted((p for p in positions if p["grade"]), key=lambda p: p["settled"])
    equity = start
    samples = {k: defaultdict(list) for k in ("wager", "game", "day")}
    for i, p in enumerate(closed):
        ret = p["pnl"] / equity if equity > 0 else -1
        equity += p["pnl"]
        for k, key in (
            ("wager", i),
            ("game", p["game_id"]),
            ("day", p["settled"][:10]),
        ):
            samples[k][key].append(ret)
    output = {}
    for label, blocks in samples.items():
        rng = random.Random(seed)
        blocks = list(blocks.values())
        if len(blocks) < 2:
            output[label] = {"blocks": len(blocks), "trials": 0}
            continue
        depths = []
        for _ in range(trials):
            value = peak = 1.0
            worst = 0
            for block in rng.choices(blocks, k=len(blocks)):
                for ret in block:
                    value *= 1 + ret
                    peak = max(peak, value)
                    worst = max(worst, 1 - value / peak)
            depths.append(worst)
        output[label] = dict(
            blocks=len(blocks),
            trials=trials,
            seed=seed,
            drawdown_probability={
                str(t): sum(d >= t for d in depths) / trials
                for t in (0.25, 0.5, 0.75, 0.9)
            },
            drawdown_95pct_interval=[
                sorted(depths)[int(q * (trials - 1))] for q in (0.025, 0.975)
            ],
        )
    return output


def evaluate(content, options):
    entries, gaps = parse_csv(content)
    c = lab.config(options.get("settings", {}))
    fee = float(options.get("fee", 0))
    slip = float(options.get("slippage", 0))
    if not all(math.isfinite(x) and 0 <= x < 1 for x in (fee, slip)):
        raise ValueError("Invalid execution costs")
    # Split by first game observation and censor training settlements at the cutoff.
    first = {}
    for r, _, _ in entries:
        first.setdefault(r["game_id"], r["detected"])
    ordered = sorted(first, key=first.get)
    cut = first[ordered[int(0.7 * len(ordered))]] if len(ordered) > 1 else None
    train = [
        (r, g if t and t < cut else None, t if t and t < cut else None)
        for r, g, t in entries
        if cut and r["detected"] < cut
    ]
    test = [x for x in entries if cut and first[x[0]["game_id"]] >= cut]
    group = options.get("split", "holdout")
    sample = {"training": train, "holdout": test, "all": entries}[group]
    for field in ("league", "market_type", "phase"):
        if options.get(field):
            sample = [x for x in sample if x[0][field] == options[field]]
    results, rejected = replay(sample, c, slip, fee)
    m = metrics(results, c)
    count = int(options.get("exclude_winners", 1))
    if not 0 <= count <= 100:
        raise ValueError("Invalid winner exclusion")
    winnings = Counter()
    for p in results:
        winnings[p["game_id"]] += p["pnl"] or 0
    omit = {g for g, v in winnings.most_common(count) if v > 0}
    trimmed, _ = replay(
        [x for x in sample if x[0]["game_id"] not in omit], c, slip, fee
    )
    comparisons = []
    if options.get("compare"):

        def compare(label, alt, subset=sample):
            ps, rejections = replay(subset, alt, slip, fee)
            mm = metrics(ps, alt)
            comparisons.append(
                dict(
                    scenario=label,
                    stake=alt["stake"],
                    game_cap=alt["game_cap"],
                    unpriced_reversals=rejections.get("missing_opposite_quote", 0),
                    open_exposure=mm["open_exposure"],
                    **{k: mm[k] for k in ("settled", "profit", "roi", "max_drawdown")}
                )
            )

        # Vary reversal only for selections that pass the same eligibility rules.
        for reverse in (False, True):
            rules = []
            for rule in c["rules"]:
                if rule["action"] != "exclude":
                    rules.append(
                        rule
                        | {
                            "side": rule.get("side", "under"),
                            "action": (
                                ("reverse" if reverse else "enable")
                                if rule.get("side", "under").lower() == "under"
                                else rule["action"]
                            ),
                        }
                    )
                rules.append(rule)
            rules.append(dict(side="under", action="reverse" if reverse else "enable"))
            for stake in (0.005, 0.01, 0.02, 0.03, 0.05):
                for cap in (0.01, 0.02, 0.03, 0.05, 0.10, None):
                    compare(
                        "Reverse Unders" if reverse else "Original Unders",
                        c | dict(profile="adaptive", stake=stake, game_cap=cap, rules=rules),
                    )
        for cap in (None, 0.05):
            compare("Daily cap " + str(cap), c | dict(profile="adaptive", daily_cap=cap))
        for mode in (True, False):
            compare("One wager per game " + str(mode), c | dict(one_game=mode))
        compare(
            "Model probability 65–80%",
            c,
            [x for x in sample if 0.65 <= x[0]["probability"] <= 0.80],
        )
        compare("Screened EV 0–10%", c, [x for x in sample if 0 < x[0]["ev"] <= 0.10])
        compare("Screened EV above 10%", c, [x for x in sample if x[0]["ev"] > 0.10])
        for field, values in (
            ("league", ("NBA", "CBB")),
            ("market_type", ("moneyline", "spreads", "totals")),
            ("side", ("Over", "Under")),
        ):
            for value in values:
                compare(
                    value,
                    c,
                    [x for x in sample if x[0][field].casefold() == value.casefold()],
                )
    return dict(
        metrics=m,
        rejected=rejected,
        comparisons=comparisons,
        duplicates_and_gaps=gaps,
        imported=len(entries),
        sample=len(sample),
        split=group,
        holdout_start=cut,
        excluded_games=sorted(omit),
        profit_excluding_winners=metrics(trimmed, c)["profit"],
    )

