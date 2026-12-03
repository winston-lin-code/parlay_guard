"""Five-season independent NBA MONEYLINE exploratory simulation (non-Polymarket).

Real historical game winner outcomes and archived odds, *not* verifiable
point-in-time executable sportsbook offers; the odds source has no quote
timestamp or unique book identifier.

Only descriptive research; not proof of positive-EV profitability.
Props-only/mixed are NOT estimated when real matched prop odds are unavailable.
"""
from __future__ import annotations
import csv,io,collections,datetime as dt,urllib.request,json,math,pathlib

ODDS="https://raw.githubusercontent.com/aaryanshah607/nba-line-sheet/main/nba_odds_clean.csv"
PROP="https://owlsinsight.com/api/historical-data/sample/player_props_closing?format=csv"
PROP_RESULTS="https://owlsinsight.com/api/historical-data/sample/prop_results?format=csv"
YEARS=("2021-22","2022-23","2023-24","2024-25","2025-26")
THRESHOLDS=(0.,.05,.10,.15)
MODES=("flat_2","percent_1","quarter_kelly")
START=100.
K=20.
HOME_ELO=65.

def fetch(url):
 req=urllib.request.Request(url,headers={"User-Agent":"ParlayGuard-Research/1.0"})
 with urllib.request.urlopen(req,timeout=45) as resp:
  raw=resp.read(15_000_000)
 return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))

def season(d):
 y=d.year if d.month>=10 else d.year-1
 return f"{y}-{(y+1)%100:02d}"

def decimal(american):
 try:v=float(american)
 except (ValueError,TypeError):return None
 if not math.isfinite(v) or v==0:return None
 return 1+v/100 if v>0 else 1+100/-v

def extract(rows):
 games=[];drop=collections.Counter();seen=set()
 for r in rows:
  try:
   date=dt.date.fromisoformat(r["Date"])
   h,a=r["Home"].strip(),r["Away"].strip()
   w=int(float(r["home_win"]))
   margin=float(r["Win_Margin"])
   if w not in (0,1) or not h or not a or (margin>0)!=(w==1):
    drop["invalid_outcome"]+=1;continue
   key=(date,h,a)
   if key in seen:drop["duplicate_game"]+=1;continue
   seen.add(key)
   if date>dt.date(2026,7,1):continue
   oh,oa=decimal(r["ML_Home"]),decimal(r["ML_Away"])
   if oh is None or oa is None or not (1.01<oh<51 and 1.01<oa<51):
    drop["missing_or_bad_odds"]+=1;oh=oa=None
   games.append(dict(date=date,home=h,away=a,home_win=w,ml_home=oh,ml_away=oa,season=season(date)))
  except (KeyError,ValueError,TypeError) as e:drop["invalid_row"]+=1
 return sorted(games,key=lambda r:(r["date"],r["home"],r["away"])),drop

def make_signals(games):
 ratings=collections.defaultdict(lambda:1500.)
 signal_by_day=collections.defaultdict(list)
 coverage=collections.Counter()
 by_date=collections.defaultdict(list)
 for r in games:by_date[r["date"]].append(r)
 for date, slate in sorted(by_date.items()):
  pre=[]
  for r in slate:
   home,away=r["home"],r["away"]
   ph=1/(1+10**(-(ratings[home]+HOME_ELO-ratings[away])/400))
   pre.append((r,ph))
   if r["season"] in YEARS:
    coverage[(r["season"],"all_games")]+=1
    if r["ml_home"] and r["ml_away"]:
     coverage[(r["season"],"priced_games")]+=1
     # All bets chosen with p and source odds before today's outcomes.
     choices=[]
     for selection,p,price,win in (
       (home,ph,r["ml_home"],r["home_win"]),
       (away,1-ph,r["ml_away"],1-r["home_win"])):
      padj=max(0.,p-.05)
      ev=padj*price-1
      if ev>0:
       choices.append(dict(date=date,season=r["season"],game=home+" @ "+away,
                           selection=selection,p=p,p_adjusted=padj,price=price,
                           ev=ev,win=win))
     if choices:
      signal_by_day[date].append(max(choices,key=lambda s:(s["ev"],s["selection"])))
  # Crucially, avoid same-calendar-day result leakage into that day's picks.
  for r,p in pre:
   delta=K*(r["home_win"]-p)
   ratings[r["home"]]+=delta
   ratings[r["away"]]-=delta
 return signal_by_day,coverage

def run(signals, threshold, mode):
 bankroll=START;net=0.;wagered=0.;won=0;total=0;peak=START;drawdown=0.;out=[]
 for day,bets in sorted(signals.items()):
  selected=sorted((b for b in bets if b["ev"]+1e-12>=threshold),
                  key=lambda b:(-b["ev"],b["game"]))
  desired=[]
  for b in selected:
   if mode=="flat_2":size=2.
   elif mode=="percent_1":size=.01*bankroll
   else:size=.25*max(0.,b["ev"]/(b["price"]-1))*bankroll
   desired.append(min(size,.02*bankroll))
  total_stake=sum(desired)
  # Same-day budget is frozen before any result is revealed.
  factor=min(1.,.05*bankroll/total_stake) if total_stake>0 else 1.
  for b,d in zip(selected,desired):
   stake=d*factor
   if stake<.01:continue
   pnl=stake*(b["price"]-1) if b["win"] else -stake
   bankroll+=pnl;net+=pnl;wagered+=stake
   total+=1;won+=int(b["win"])
   out.append({**b,"stake":round(stake,5),"pnl":round(pnl,5),"mode":mode,"min_ev":threshold})
  peak=max(peak,bankroll)
  if peak>0:drawdown=max(drawdown,(peak-bankroll)/peak)
 return dict(bets=total,wins=won,win_pct=round(100*won/total,2) if total else None,
             total_staked=round(wagered,2),pnl=round(net,2),
             roi_pct=round(100*net/wagered,2) if wagered else None,
             ending_bankroll=round(bankroll,2),
             bankroll_return_pct=round(100*(bankroll/START-1),2),
             max_end_of_day_drawdown_pct=round(100*drawdown,2),
             trades=out)

def safe_prop_sample_audit():
 try:
  prices=fetch(PROP);results=fetch(PROP_RESULTS)
  counts=collections.Counter(r["actual_status"] for r in prices)
  years=collections.Counter(r.get("game_date","")[:7] for r in prices)
  k1={(r.get("event_id"),r.get("player_name","").casefold(),r.get("prop_type"))
       for r in prices if r.get("sport","").lower()=="nba"}
  k2={(r.get("event_id"),r.get("player_name","").casefold(),r.get("category"))
       for r in results if r.get("sport","").lower()=="nba" and r.get("final","").lower()=="true"}
  actual=sum(bool(r.get("actual_value")) for r in prices)
  valid=sum(bool(r.get("line") and (r.get("over_price") or r.get("under_price"))) for r in prices)
  return dict(sample_prop_rows=len(prices),sample_result_rows=len(results),
              prop_date_months=dict(years),grade_status=dict(counts),
              prop_rows_with_actual=actual,prop_rows_with_price=valid,
              matched_result_selections=len(k1&k2),
              five_year_verified_prop_available=False)
 except Exception as exc:
  return dict(error=f"{type(exc).__name__}: {exc}",five_year_verified_prop_available=False)

def writecsv(path,records):
 if not records:return
 with open(path,"w",encoding="utf-8",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]),extrasaction="ignore")
  w.writeheader();w.writerows(records)

def main():
 print("Downloading public odds file",ODDS,flush=True)
 raw=fetch(ODDS)
 games,excluded=extract(raw)
 signals,counts=make_signals(games)
 print("RAW_RECORDS",len(raw),"VALID_GAMES",len(games),"EXCLUDED",dict(excluded),flush=True)
 coverage=[{"season":yr,"games":counts[yr,"all_games"],
            "earliest_game":str(min((r["date"] for r in games if r["season"]==yr),default="")),
            "latest_game":str(max((r["date"] for r in games if r["season"]==yr),default="")),
            "priced":counts[yr,"priced_games"],
            "distinct_positive_ev_ml":sum(1 for date,slate in signals.items()
                    for r in slate if r["season"]==yr)} for yr in YEARS]
 print("SEASON_COVERAGE",json.dumps(coverage),flush=True)
 summaries=[]; ledgers={}
 for mode in MODES:
  for threshold in THRESHOLDS:
   x=run(signals,threshold,mode)
   summaries.append(dict(period="all_5_seasons",season="ALL",mode=mode,ev_floor_pct=int(threshold*100),
                         **{k:v for k,v in x.items() if k!="trades"}))
   ledgers[(mode,threshold)]=x["trades"]
   for year in YEARS:
    year_slate={d:[r for r in rs if r["season"]==year] for d,rs in signals.items()}
    year_slate={d:r for d,r in year_slate.items() if r}
    y=run(year_slate,threshold,mode)
    summaries.append(dict(period="single_season",season=year,mode=mode,ev_floor_pct=int(threshold*100),
                         **{k:v for k,v in y.items() if k!="trades"}))
 prop_audit=safe_prop_sample_audit()
 audit=dict(source_odds=ODDS,source_type="community archived sportsbook odds, no timestamp/book verification",
            years=list(YEARS),n_raw=len(raw),n_games=len(games),rejected=dict(excluded),
            season_coverage=coverage,model="Elo K=20, home advantage 65, initial 1500, from 2007 onward, update after each date",
            model_fitted_on_2021_2026=False,selection="highest positive screened EV side per game",
            haircut_percentage_points=5,stakings=list(MODES),
            controls="daily max 5% of equity, per-bet max 2%; simultaneous same-day stakes scaled",
            verified_5y_moneyline_roi=False,
            verified_5y_moneyline_vs_props_roi=False,
            notes="Historical sportsbook odds not accompanied by as-of timestamps or verified executable book prices; exploratory ROI only. No full prop odds file accessible.",
            prop_sample=prop_audit)
 out=pathlib.Path("research/out/nba5");out.mkdir(parents=True,exist_ok=True)
 writecsv(out/"ml_5_season_comparison.csv",summaries)
 writecsv(out/"ml_5_season_coverage.csv",coverage)
 writecsv(out/"ml_5_season_trades_flat_ev5.csv",ledgers["flat_2",.05])
 (out/"audit.json").write_text(json.dumps(audit,indent=2))
 print("PROP_SAMPLE_AUDIT",json.dumps(prop_audit),flush=True)
 print("RESULT_TABLE",json.dumps([r for r in summaries if r["season"]=="ALL"]),flush=True)
 print("EV5_FLAT_YEAR_TABLE",json.dumps([r for r in summaries if r["mode"]=="flat_2" and r["ev_floor_pct"]==5 and r["season"]!="ALL"]),flush=True)
 print("AUDIT_OUTPUT_DIR",out,flush=True)

if __name__=="__main__":main()
