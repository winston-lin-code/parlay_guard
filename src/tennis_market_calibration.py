"""Read-only Polymarket US tennis calibration study. No order submission.

Run from the repository root: python -m src.tennis_market_calibration watch
"""
import argparse
import csv
import math
import sqlite3
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import requests

from .tennis_wager import now, fresh, tennis_contract, us_score
from .tennis_live import SET_SCORE, _completed_set
from .inplay_scan import utc
from .us_wager import public, WagerError, name, team_names

DB = Path("data/research/tennis_market_calibration.sqlite3")
PREMATCH_BOOK_MAX_AGE = 120
LIVE_BOOK_MAX_AGE = 5
BUCKETS = [(0,.1),(.1,.2),(.2,.3),(.3,.35),(.35,.4),(.4,.45),(.45,.5)]
BENCH = {
    "S1:6-6": [.0690,.2092,.2507,.3538,.3626,.4545,.4602],
    "S3:0-0": [.1739,.2559,.3450,.3604,.4375,.4751,.4778],
    "S3:5-5": [0,.3194,.4301,.3464,.4667,.4724,.4530],
    "S3:6-6": [0,.35,.4825,.3763,.5281,.4835,.4394],
}
ERRORS = (requests.RequestException, WagerError, ValueError, TypeError, KeyError)

def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS prior (
      event TEXT PRIMARY KEY, league TEXT, market TEXT, dog_long INTEGER,
      probability REAL, captured TEXT, scheduled TEXT, dog TEXT,
      home_long INTEGER
    );
    CREATE TABLE IF NOT EXISTS checkpoint (
      event TEXT, stage TEXT, captured TEXT, score_utc TEXT, book_utc TEXT,
      score TEXT, period TEXT, bid REAL, ask REAL, mid REAL, depth REAL,
      dog_won_second INTEGER, fee_coefficient REAL,
      PRIMARY KEY(event,stage)
    );
    CREATE TABLE IF NOT EXISTS result (
      event TEXT PRIMARY KEY, payout REAL, source TEXT, recorded TEXT
    );
    """)
    return db

def sides(contract):
    rows = contract.get("marketSides") or []
    if len(rows) != 2 or {r.get("long") for r in rows} != {True, False}:
        raise ValueError("unverified side mapping")
    mapped = {r.get("team",{}).get("ordering"): r for r in rows}
    if set(mapped) != {"home","away"} or not all(team_names(r) for r in rows):
        raise ValueError("unverified score order")
    if team_names(rows[0]) & team_names(rows[1]):
        raise ValueError("ambiguous player names")
    return mapped

def quotes(book, contract, dog_long, *, max_age=LIVE_BOOK_MAX_AGE):
    if book.get("marketSlug") != contract["slug"] or book.get("state") != "MARKET_STATE_OPEN":
        raise ValueError("book unavailable")
    timestamp = utc(book.get("transactTime"))
    if not fresh(book.get("transactTime"), max_age):
        age = (now() - timestamp).total_seconds() if timestamp else None
        detail = f"{age:.1f}s" if age is not None else "missing timestamp"
        raise ValueError(f"stale book ({detail}; maximum {max_age}s)")
    def levels(key):
        result = []
        for item in book[key]:
            if item["px"]["currency"] != "USD":
                continue
            p, q = float(item["px"]["value"]), float(item["qty"])
            if .01 <= p <= .99 and q > 0:
                result.append((p,q))
        return result
    bids, offers = levels("bids"), levels("offers")
    if not bids or not offers:
        raise ValueError("one-sided book")
    bid, _ = max(bids)
    ask, _ = min(offers)
    if bid >= ask:
        raise ValueError("crossed or locked book")
    if dog_long:
        return bid, ask, sum(q for p,q in offers if p == ask)
    return 1-ask, 1-bid, sum(q for p,q in bids if p == bid)

def score_parts(score):
    games, sep, points = score.upper().partition(":")
    sets = []
    for part in games.split(","):
        # Ignore optional completed tiebreak annotation.
        pair = SET_SCORE.fullmatch(part.strip().split("(")[0].strip())
        if pair is None:
            return None
        sets.append(tuple(map(int,pair.groups())))
    return sets, points.strip() if sep else None

def checkpoint(state):
    parsed = score_parts(state["score_text"])
    if parsed is None:
        return None
    sets, points = parsed
    period = state["period_text"].upper().strip()
    if points != "0-0":  # No score-only inference; exact start of next game/tiebreak.
        return None
    if len(sets)==1 and period=="TB1" and sets[0]==(6,6):
        return "S1:6-6"
    if len(sets)!=3 or period not in ("S3","TB3"):
        return None
    a,b,c = sets
    if not _completed_set(*a) or not _completed_set(*b) or (a[0]>a[1])==(b[0]>b[1]):
        return None
    if c[0]!=c[1] or not 0<=c[0]<=6:
        return None
    if (c[0]==6)!=(period=="TB3"):
        return None
    return f"S3:{c[0]}-{c[0]}"

def catalog(leagues):
    for league in leagues:
        for offset in range(0,1000,50):
            page = public(f"/v2/leagues/{league.lower()}/events?limit=50&offset={offset}",
                          fresh_score=True)["events"]
            for event in page:
                if str(event.get("slug","")).startswith(league.lower()+"-"):
                    yield league,event
            if len(page)<50:
                break

def fetch_event(slug):
    return public("/v1/events/slug/"+slug, fresh_score=True)["event"]

def capture(db, league, event):
    slug = event["slug"]
    contract = tennis_contract(event)
    if not contract:
        return
    mapped = sides(contract)
    prior = db.execute("SELECT * FROM prior WHERE event=?", (slug,)).fetchone()
    start = utc(event.get("startTime"))
    if event.get("live") is not True:
        if (not start or not timedelta(minutes=2)<=start-now()<=timedelta(minutes=15)
                or event.get("live") is not False or event.get("ended") is True):
            return
        state = event.get("eventState") or {}
        if state.get("live") is True or state.get("ended") is True:
            return
        book = public("/v1/markets/"+contract["slug"]+"/book", fresh_book=True)["marketData"]
        bid,ask,_ = quotes(book,contract,True,max_age=PREMATCH_BOOK_MAX_AGE)
        # Recheck event after book so a delayed score feed cannot silently become our prior.
        check = fetch_event(slug)
        if check.get("live") is not False or (check.get("eventState") or {}).get("live") is True:
            return
        if now()>=start-timedelta(minutes=2) or ask-bid>.10:
            return
        midpoint=(bid+ask)/2
        if abs(midpoint-.5)<1e-9:
            return
        dog_long=midpoint<.5
        dog_side=next(r for r in mapped.values() if r["long"]==dog_long)
        dog=(dog_side["team"].get("name") or dog_side["team"].get("abbreviation"))
        if not dog:
            return
        with db:
            db.execute("""INSERT INTO prior VALUES (?,?,?,?,?,?,?,?,?)
              ON CONFLICT(event) DO UPDATE SET probability=excluded.probability,
              captured=excluded.captured, dog_long=excluded.dog_long,
              dog=excluded.dog, scheduled=excluded.scheduled
              WHERE NOT EXISTS (SELECT 1 FROM checkpoint WHERE checkpoint.event=prior.event)
              AND prior.market=excluded.market AND prior.home_long=excluded.home_long""",
              (slug,league,contract["slug"],int(dog_long),min(midpoint,1-midpoint),
               now().isoformat(),start.isoformat(),dog,int(mapped["home"]["long"])))
        if prior is None:
            print(f"Saved pre-match {league} {slug}: {dog} prior={min(midpoint,1-midpoint):.3f}",flush=True)
        return
    if prior is None or prior["market"]!=contract["slug"] or prior["home_long"]!=int(mapped["home"]["long"]):
        return
    state=us_score(event,now())
    if not state or not fresh(state["score_utc"],15):
        return
    stage=checkpoint(state)
    if not stage or db.execute("SELECT 1 FROM checkpoint WHERE event=? AND stage=?",(slug,stage)).fetchone():
        return
    book=public("/v1/markets/"+contract["slug"]+"/book",fresh_book=True)["marketData"]
    book_time=utc(book["transactTime"])
    if not book_time or book_time<utc(state["score_utc"]):
        return
    bid,ask,depth=quotes(book,contract,bool(prior["dog_long"]))
    check=fetch_event(slug)
    verified=us_score(check,now())
    if (not verified or verified["score_text"]!=state["score_text"]
            or verified["period_text"]!=state["period_text"]
            or not fresh(verified["score_utc"],15)
            or not fresh(book["transactTime"],10)):
        return
    # Skip if the exchange minimum cannot be filled at the recorded ask.
    minimum=float(contract["minimumTradeQty"])
    if depth<minimum:
        return
    sets,_=score_parts(state["score_text"])
    second=None if len(sets)==1 else int((sets[1][0]>sets[1][1])==(prior["dog_long"]==prior["home_long"]))
    coeff=float(contract.get("feeCoefficient") or 0)
    with db:
        cur=db.execute("INSERT OR IGNORE INTO checkpoint VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (slug,stage,now().isoformat(),state["score_utc"],book["transactTime"],
             state["score_text"],state["period_text"],bid,ask,(bid+ask)/2,depth,second,coeff))
    if cur.rowcount:
        print(f"{league} {slug} {stage}: prior={prior['probability']:.3f} bid={bid:.3f} ask={ask:.3f}",flush=True)

def bucket(p):
    return next((i for i,(lo,hi) in enumerate(BUCKETS) if lo<=p<hi),None)

def wilson(w,n):
    if not n:
        return None,None
    p=w/n
    z=1.96
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-rad,center+rad

def report(db, path, fee, slippage):
    groups=defaultdict(list)
    for row in db.execute("""SELECT p.*,c.*,r.payout FROM checkpoint c JOIN prior p USING(event)
                              LEFT JOIN result r USING(event)"""):
        i=bucket(row["probability"])
        if i is not None:
            for league in (row["league"],"ALL"):
                groups[(league,row["stage"],i)].append(row)
    fields=["league","stage","prior_bucket","captured","settled_binary","unresolved","void_or_half",
            "historical_benchmark","mean_mid_all","mean_mid_settled","mean_ask_settled",
            "actual_win_rate","ci_low","ci_high","actual_minus_market_mid","gross_roi",
            "estimated_cost_roi","brier_market","brier_historical"]
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for (league,stage,i),rows in sorted(groups.items()):
            settled=[r for r in rows if r["payout"] in (0,1)]
            n=len(settled)
            wins=sum(r["payout"] for r in settled)
            lo,hi=wilson(wins,n)
            prior=BENCH.get(stage,[None]*7)[i]
            mid=sum(r["mid"] for r in settled)/n if n else None
            cost=sum(r["ask"] for r in settled)
            netcost=sum(min(1,r["ask"]+slippage)+max(fee,r["fee_coefficient"])*.25+.01 for r in settled)
            writer.writerow(dict(league=league,stage=stage,prior_bucket=f"{BUCKETS[i][0]:.0%}-{BUCKETS[i][1]:.0%}",
                captured=len(rows),settled_binary=n,unresolved=sum(r["payout"] is None for r in rows),
                void_or_half=sum(r["payout"]==.5 for r in rows),historical_benchmark=prior,
                mean_mid_all=sum(r["mid"] for r in rows)/len(rows),mean_mid_settled=mid,
                mean_ask_settled=cost/n if n else None,actual_win_rate=wins/n if n else None,
                ci_low=lo,ci_high=hi,actual_minus_market_mid=wins/n-mid if n else None,
                gross_roi=wins/cost-1 if cost else None,estimated_cost_roi=wins/netcost-1 if netcost else None,
                brier_market=sum((r["payout"]-r["mid"])**2 for r in settled)/n if n else None,
                brier_historical=sum((r["payout"]-prior)**2 for r in settled)/n if n and prior is not None else None))
    print(f"Wrote {len(groups)} groups to {path}")

def status_text(db):
    counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
              for table in ("prior", "checkpoint", "result")}
    return (f"{counts['prior']} pre-match priors | {counts['checkpoint']} score checkpoints | "
            f"{counts['result']} graded matches")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",default=str(DB))
    sub=parser.add_subparsers(dest="command",required=True)
    watch=sub.add_parser("watch")
    watch.add_argument("--leagues",nargs="+",default=["ATP","WTA","ITFME","ITFWO"])
    watch.add_argument("--interval",type=float,default=5)
    sub.add_parser("pending")
    sub.add_parser("status")
    grade=sub.add_parser("grade")
    grade.add_argument("event")
    grade.add_argument("payout",choices=["0","1","0.5","void"])
    grade.add_argument("--source",required=True)
    rep=sub.add_parser("report")
    rep.add_argument("--output",default="data/research/tennis_market_calibration.csv")
    rep.add_argument("--fee-coefficient",type=float,default=.05)
    rep.add_argument("--slippage",type=float,default=.01)
    args=parser.parse_args()
    db=connect(args.db)
    if args.command=="watch":
        if args.interval<2:
            parser.error("interval must be >=2 seconds")
        last_status = float("-inf")
        print("Paper-only recorder started; Ctrl+C to stop.", flush=True)
        while True:
            scanned = 0
            for league in args.leagues:
                try:
                    for league,event in catalog([league]):
                        scanned += 1
                        try:
                            capture(db,league,event)
                        except ERRORS as exc:
                            print(f"Skipped {event.get('slug')}: {type(exc).__name__}: {exc}",flush=True)
                except ERRORS as exc:
                    print(f"Catalog {league}: {type(exc).__name__}: {exc}",flush=True)
            if time.monotonic() - last_status >= 60:
                print(f"Scan: {scanned} listings | {status_text(db)}", flush=True)
                last_status = time.monotonic()
            time.sleep(args.interval)
    elif args.command=="status":
        print(status_text(db))
    elif args.command=="pending":
        for r in db.execute("""SELECT DISTINCT p.event,p.dog,p.market FROM prior p JOIN checkpoint c USING(event)
                               LEFT JOIN result r USING(event) WHERE r.event IS NULL"""):
            print(dict(r))
    elif args.command=="grade":
        if not db.execute("SELECT 1 FROM checkpoint WHERE event=?",(args.event,)).fetchone():
            parser.error("unknown captured event")
        if not args.source.strip():
            parser.error("provide a settlement source")
        # Void/half excluded from binary calibration and ROI; never guess settlement.
        payout=.5 if args.payout=="void" else float(args.payout)
        with db:
            db.execute("INSERT INTO result VALUES (?,?,?,?)",(args.event,payout,args.source,now().isoformat()))
    elif args.command=="report":
        if args.fee_coefficient<0 or args.slippage<0:
            parser.error("cost inputs must be nonnegative")
        report(db,args.output,args.fee_coefficient,args.slippage)

if __name__=="__main__":
    main()
