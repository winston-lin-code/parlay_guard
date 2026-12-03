"""Test whether unusually high positive expected values are unreliable.

Historical *sportsbook* moneyline odds from nba-line-sheet; no Polymarket.
2021-22 ... partial 2025-26. Original quote timestamps/books unverified.

One wager per game. For every game evaluate both moneyline sides then apply
candidate EV floor, optional EV ceiling, screened win probability minimum,
and choose the eligible highest-EV side. Screened probability is pre-game
Elo minus 5 percentage points; optionally blend with bookmaker no-vig
probabilities as a conservative counterfactual.

IMPORTANT: The blend toward market estimates is not independently calibrated
and may simply force apparent edge to zero. EV ceilings and blend values are
tested *after* looking at the historical sample; no in-sample winner is
evidence of a tradable advantage. Later-season test is explicitly reported.
"""
from __future__ import annotations
import csv, json, math, collections
from pathlib import Path
import nba_five_season_sportsbook_ml as base
from nba_confidence_ev_grid import replay, writetable

EV_MIN=(0.,.05,.10,.15)
EV_MAX=(.15,.20,.25,.30,.40,.50,.75,1.,2.,float("inf"))
P_MIN=(0.,.55,.60,.65)
MODES=("flat_2","percent_1","quarter_kelly")
ALPHAS=(0.,.25,.50)
TRAIN=frozenset(base.YEARS[:3])
TEST=frozenset(base.YEARS[3:])

def build_game_candidate_sides(games):
 """Generate both sides with prior-date Elo, not just highest apparent EV."""
 elo=collections.defaultdict(lambda:1500.)
 by_date=collections.defaultdict(list)
 for r in games:by_date[r["date"]].append(r)
 candidates=[]
 for date,slate in sorted(by_date.items()):
  pre=[]
  for g in slate:
   h,a=g["home"],g["away"]
   ph=1/(1+10**(-(elo[h]+base.HOME_ELO-elo[a])/400))
   pre.append((g,ph))
   if g["season"] not in base.YEARS or not g["ml_home"] or not g["ml_away"]:
    continue
   oh,oa=g["ml_home"],g["ml_away"]
   h_implied=1/oh;a_implied=1/oa
   h_market=h_implied/(h_implied+a_implied)
   record=dict(date=date,season=g["season"],game=h+" @ "+a)
   sides=[]
   for name,p,price,win,market in (
     (h,ph,oh,g["home_win"],h_market),
     (a,1-ph,oa,1-g["home_win"],1-h_market)
   ):
    adj=max(0.,p-.05)
    sides.append(dict(**record,selection=name,p=p,p_adjusted=adj,
      market_no_vig=market,price=price,win=win))
   candidates.append((date,g["season"],sides))
  # Frozen entire day's Elo before processing any results, even same-date games.
  for g,ph in pre:
   delta=base.K*(g["home_win"]-ph)
   elo[g["home"]]+=delta;elo[g["away"]]-=delta
 return candidates

def choose(candidates,prob_min,ev_min,ev_cap,alpha):
 out=collections.defaultdict(list)
 for date,season,sides in candidates:
  accepted=[]
  for b in sides:
   pblend=(1-alpha)*b["p_adjusted"]+alpha*b["market_no_vig"]
   ev=pblend*b["price"]-1
   if ev>0 and pblend+1e-12>=prob_min and ev+1e-12>=ev_min and ev<=ev_cap+1e-12:
    accepted.append({**b,
                         "p_adjusted":pblend,
                         "ev":ev,
                         "model_adjusted_p":b["p_adjusted"]})
  if accepted:
   out[date].append(max(accepted,key=lambda q:(q["ev"],q["selection"])))
 return out

def summary(signals,mode,season_subset=None):
 result=replay(signals,0,0,mode,season_subset)
 result.pop("pnl_season",None)
 result.pop("bets_season",None)
 return result

def basic_diagnostics(candidates):
 buckets=[
   ("0_5",0,.05),("5_10",.05,.10),("10_15",.10,.15),
   ("15_20",.15,.20),("20_25",.20,.25),
   ("25_40",.25,.40),("40_50",.40,.50),
   ("50_75",.50,.75),("75_100",.75,1.0),
   ("100_plus",1.,float("inf"))
 ]
 # For diagnosis, bucket the highest unconstrained positive EV per game.
 d=[]
 for date,season,sides in candidates:
  rec=max(sides,key=lambda b:(b["p_adjusted"]*b["price"]-1,b["selection"]))
  ev=rec["p_adjusted"]*rec["price"]-1
  if ev>0:d.append(dict(**rec,ev=ev))
 diag=[]
 for name,low,high in buckets:
  subset=[x for x in d if low<=x["ev"]<high]
  n=len(subset)
  mean=lambda key:round(sum(x[key] for x in subset)/n,4) if n else None
  # Flat-$1 ROI (sum payouts divided by sum stakes); no bankroll caps.
  roi=sum((x["price"]-1) if x["win"] else -1 for x in subset)/n if n else None
  diag.append(dict(ev_bucket=name,signals=n,
     mean_estimated_ev_pct=round(100*mean("ev"),2) if n else None,
     mean_screened_win_probability_pct=round(100*mean("p_adjusted"),2) if n else None,
     actual_win_rate_pct=round(100*sum(x["win"] for x in subset)/n,2) if n else None,
     mean_decimal_price=round(mean("price"),3) if n else None,
     realized_equal_stake_roi_pct=round(100*roi,2) if n else None))
 return diag

def main():
 data=base.fetch(base.ODDS)
 games,bad=base.extract(data)
 candidates=build_game_candidate_sides(games)
 print("CANDIDATE_GAMES",len(candidates),flush=True)
 diag=basic_diagnostics(candidates)
 allrows=[]
 holdout=[]
 for alpha in ALPHAS:
  for minp in P_MIN:
   for minev in EV_MIN:
    for maxev in EV_MAX:
     if minev>maxev:continue
     slate=choose(candidates,minp,minev,maxev,alpha)
     for mode in MODES if alpha==0 else ("flat_2",):
      res=summary(slate,mode)
      allrows.append(dict(
        ev_min_pct=round(100*minev),ev_max_pct=None if math.isinf(maxev) else round(100*maxev),
        ev_max_label="unlimited" if math.isinf(maxev) else f"{100*maxev:.0f}%",
        min_screened_win_prob_pct=round(100*minp),
        model_market_blend_pct=round(100*alpha),staking=mode,
        **res))
      if mode=="flat_2":
       early=summary(slate,mode,TRAIN)
       late=summary(slate,mode,TEST)
       holdout.append(dict(model_market_blend_pct=round(100*alpha),ev_min_pct=round(100*minev),
         ev_max_label="unlimited" if math.isinf(maxev) else f"{100*maxev:.0f}%",
         min_screened_win_prob_pct=round(100*minp),
         early_bets=early["bets"],early_roi_pct=early["roi_pct"],
         late_bets=late["bets"],late_roi_pct=late["roi_pct"],
         full_bets=res["bets"],full_roi_pct=res["roi_pct"]))
 # Baseline for previous 793-bet run, using prior script's per-game
 # highest EV selection, for apples-to-apples sanity check.
 signals,_=base.make_signals(games)
 previous_baseline=summary({day:[s for s in slate if s["p_adjusted"]>=.55 and s["ev"]>=.05]
       for day,slate in signals.items() if any(s["p_adjusted"]>=.55 and s["ev"]>=.05 for s in slate)}
       ,"flat_2")
 out=Path("research/out/nba_ev_ceiling")
 out.mkdir(parents=True,exist_ok=True)
 writetable(out/"ev_ceiling_probability_staking_grid.csv",allrows)
 writetable(out/"earlier_later_seasons.csv",holdout)
 writetable(out/"extreme_ev_diagnostics.csv",diag)
 (out/"audit.json").write_text(json.dumps(dict(
     source=base.ODDS,raw_game_rows=len(data),
     priced_games=len(candidates),seasons=list(base.YEARS),
     coverage_note="2025-26 stops Jan 7 2026; 2023-24 stops Apr 28 2024",
     headline="Unverified historical odds timing and sportsbook identity, results only indicative",
     quote_verification=False,
     method="Both moneyline sides eligible, choose highest screened EV after probability and upper/lower EV filters",
     p_adjusted="Pregame Elo p minus 5 percentage points; for blend alpha, average with no-vig sportsbook implied p",
     ceiling="Upper bound is on after-haircut and after-blend EV; excluding high EV does not imply truly negative edge",
     staking="Nominal flat $2 with 2%-of-bankroll per wager and 5%-of-bankroll same-day total; 1% equity and quarter Kelly alternatives",
     training_years=sorted(TRAIN),holdout_years=sorted(TEST),
     no_real_orders=True),indent=2))
 focus=[r for r in allrows if r["model_market_blend_pct"]==0 and r["staking"]=="flat_2"
    and r["min_screened_win_prob_pct"]==55 and r["ev_min_pct"]==5]
 high=[r for r in allrows if r["model_market_blend_pct"]==0 and r["staking"]=="flat_2"
    and r["min_screened_win_prob_pct"]==55 and r["ev_min_pct"]==15]
 sorted_winners=sorted(
    [r for r in allrows if r["bets"]>=100 and r["roi_pct"] is not None],
    key=lambda r:r["roi_pct"],reverse=True)
 early_ranked=sorted([r for r in holdout if r["early_bets"]>=100 and r["early_roi_pct"] is not None],
                     key=lambda r:r["early_roi_pct"],reverse=True)
 blended=[r for r in allrows if r["ev_max_label"]=="unlimited"
    and r["min_screened_win_prob_pct"]==55 and r["ev_min_pct"]==5
    and r["staking"]=="flat_2"]
 print("PREVIOUS_BASELINE_P55_EV5",json.dumps(previous_baseline),flush=True)
 print("EV_BUCKET_DIAGNOSTICS",json.dumps(diag),flush=True)
 print("P55_EV5_CAP_CURVE",json.dumps(focus),flush=True)
 print("P55_EV15_CAP_CURVE",json.dumps(high),flush=True)
 print("MODEL_MARKET_BLEND_P55_EV5",json.dumps(blended),flush=True)
 print("BLEND_TOP_EARLY_LATER",json.dumps([r for r in holdout if r["model_market_blend_pct"] in (25,50)
   and r["ev_min_pct"]==15 and r["min_screened_win_prob_pct"]==0
   and r["ev_max_label"] in ("20%","25%","unlimited")]),flush=True)
 print("TOP10_MIN100",json.dumps(sorted_winners[:10]),flush=True)
 print("TOP10_EARLY_HOLDOUT",json.dumps(early_ranked[:10]),flush=True)
 print("GRID_ROWS",len(allrows),"FILES",out,flush=True)

if __name__=="__main__":main()
