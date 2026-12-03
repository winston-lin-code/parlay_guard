"""Compare offseason Elo regression and early-season placement-game calibration.

Independent historical sportsbook NBA game outcomes and moneylines (not Polymarket).
Trains Elo chronologically from 2007, evaluates 2021-22 .. early 2025-26.
No wagering in placement games (for both teams); all variants are scored on
the SAME eligible games (each club completed at least 15 games in season).
The later 2024-25/partial 2025-26 seasons are held out when ranking methods.
Quotes have no verified timestamp, so betting ROI is exploratory only.
"""
from __future__ import annotations
import csv,collections,json,math,sys
from pathlib import Path
import nba_five_season_sportsbook_ml as base

RETENTIONS=(1.0,.75,.50,0.)
WINDOWS=(0,5,10,15)
MULTIPLIERS=(1.,2.,3.)
COMPARE_AFTER_N=15
MIN_EV=.05
MIN_P=.55
START=100.
TRAIN=set(base.YEARS[:3])
TEST=set(base.YEARS[3:])

def run_model(games, retention, placement_n, multiplier):
 ratings=collections.defaultdict(lambda:1500.)
 games_played=collections.Counter()
 prev_season=None
 current_season=None
 byday=collections.defaultdict(list)
 for g in games:byday[g["date"]].append(g)
 predictions=[]
 transitions=[]
 for day,slate in sorted(byday.items()):
  season=slate[0]["season"]
  if season!=prev_season:
   if prev_season is not None:
    for team in list(ratings):
     before=ratings[team]
     ratings[team]=1500.+retention*(before-1500.)
   games_played=collections.Counter()
   prev_season=season
  pending=[]
  for g in slate:
   h,a=g["home"],g["away"]
   ph=1/(1+10**(-(ratings[h]+base.HOME_ELO-ratings[a])/400))
   hc=games_played[h];ac=games_played[a]
   pending.append((g,ph,hc,ac))
   if season in base.YEARS:
    predictions.append(dict(day=day,season=season,game=h+" vs "+a,
       home=h,away=a,ph=ph,actual=g["home_win"],
       h_games=hc,a_games=ac,after_common_placement=hc>=COMPARE_AFTER_N and ac>=COMPARE_AFTER_N,
       home_odds=g["ml_home"],away_odds=g["ml_away"],
       h_elo_before=ratings[h],a_elo_before=ratings[a]))
   if hc==0:transitions.append(dict(season=season,team=h,stage="start",elo=ratings[h]))
   if ac==0:transitions.append(dict(season=season,team=a,stage="start",elo=ratings[a]))
  for g,ph,hc,ac in pending:
   h,a=g["home"],g["away"]
   k=base.K*(multiplier if min(hc,ac)<placement_n else 1.)
   delta=k*(g["home_win"]-ph)
   ratings[h]+=delta
   ratings[a]-=delta
   games_played[h]+=1
   games_played[a]+=1
   if games_played[h]==10:transitions.append(dict(season=season,team=h,stage="after10",elo=ratings[h]))
   if games_played[a]==10:transitions.append(dict(season=season,team=a,stage="after10",elo=ratings[a]))
 return predictions,transitions

def evaluate(preds, seasons, min_team_games=COMPARE_AFTER_N):
 rows=[r for r in preds if r["season"] in seasons and
         r["h_games"]>=min_team_games and r["a_games"]>=min_team_games]
 if not rows:return dict(games=0,brier=None,logloss=None,accuracy=None,
                         bets=0,roi_pct=None,profit=None,bankroll_end=100.)
 n=len(rows)
 eps=1e-12
 brier=sum((x["ph"]-x["actual"])**2 for x in rows)/n
 ll=-sum(x["actual"]*math.log(max(eps,min(1-eps,x["ph"])))+
          (1-x["actual"])*math.log(max(eps,min(1-eps,1-x["ph"])))
        for x in rows)/n
 acc=sum((x["ph"]>=.5)==bool(x["actual"]) for x in rows)/n
 byday=collections.defaultdict(list)
 # Replicate earlier wagering logic: only one of two sides per game,
 # if adjusted (5pp haircut) probability >=55%, screened EV>=5%.
 for x in rows:
  if x["home_odds"] is None or x["away_odds"] is None:continue
  best=[]
  for selection,p,odds,win in ((x["home"],x["ph"],x["home_odds"],x["actual"]),
                                (x["away"],1-x["ph"],x["away_odds"],1-x["actual"])):
   adjusted=max(0.,p-.05)
   ev=adjusted*odds-1.
   if adjusted>=MIN_P and ev>=MIN_EV:
    best.append(dict(name=selection,odds=odds,ev=ev,win=win,season=x["season"]))
  if best:byday[x["day"]].append(max(best,key=lambda z:z["ev"]))
 bankroll=START;stakes=0.;pnl=0.;bets=0;wins=0
 for day,slate in sorted(byday.items()):
  sizes=[min(2.,.02*bankroll)]*len(slate)
  factor=min(1.,.05*bankroll/sum(sizes)) if sum(sizes)>0 else 1.
  day_pnl=0.
  for r,sz in zip(slate,sizes):
   stake=sz*factor
   if stake<.01:continue
   gain=stake*((r["odds"]-1) if r["win"] else -1)
   day_pnl+=gain;stakes+=stake;pnl+=gain;bets+=1;wins+=int(r["win"])
  bankroll+=day_pnl
 return dict(games=n,brier=round(brier,5),logloss=round(ll,5),
   accuracy=round(100*acc,2),bets=bets,wins=wins,win_rate_pct=round(100*wins/bets,2) if bets else None,
   roi_pct=round(100*pnl/stakes,2) if stakes else None,
   profit=round(pnl,2),bankroll_end=round(bankroll,2),total_staked=round(stakes,2))

def writecsv(path,rows):
 if not rows:return
 with open(path,"w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader();w.writerows(rows)

def main():
 data=base.fetch(base.ODDS)
 games,excluded=base.extract(data)
 grid=[];snapshots=[];prediction_cache={}
 for retention in RETENTIONS:
  for n in WINDOWS:
   for mult in MULTIPLIERS:
    if n==0 and mult!=1.:continue
    if mult==1. and n!=0:continue
    preds,changes=run_model(games,retention,n,mult)
    row=dict(retention_pct=round(100*retention),placement_games=n,
       placement_k_multiplier=mult,
       intervention=("baseline_unmodified" if retention==1. and n==0
         else "offseason_regression" if n==0 else "regression_and_placement"))
    for key,seasons in (("train",TRAIN),("holdout",TEST),("full",set(base.YEARS)),
                        ("holdout_2024_25",{"2024-25"}),
                        ("holdout_2025_26_partial",{"2025-26"})):
     metrics=evaluate(preds,seasons)
     for name,val in metrics.items():row[f"{key}_{name}"]=val
    grid.append(row)
    if retention in (.75,1.) and (n==0 or (n in (5,10,15) and mult==2.)):
     prediction_cache[(retention,n,mult)]=preds
    if retention==.75 and n==10 and mult==2.:
     t=collections.defaultdict(dict)
     for ch in changes:
      if ch["season"] in ("2024-25","2025-26"):
       t[(ch["season"],ch["team"])][ch["stage"]]=ch["elo"]
     for (season,team),v in sorted(t.items()):
      if "start" in v and "after10" in v:
       snapshots.append(dict(season=season,team=team,
          preseason_elo=round(v["start"],1),elo_after_10=round(v["after10"],1),
          change=round(v["after10"]-v["start"],1),
          absolute_change=round(abs(v["after10"]-v["start"]),1)))
    print("DONE",row["retention_pct"],n,mult,flush=True)
 # Compare strategies only on scored data after first 15 games for both teams.
 grid.sort(key=lambda r:(r["train_brier"],r["train_logloss"],r["retention_pct"]))
 baseline=next(r for r in grid if r["retention_pct"]==100 and r["placement_games"]==0)
 # Chosen by smallest Brier score on early seasons (no ROI selection).
 best=grid[0]
 snapshots.sort(key=lambda x:(x["season"],-x["absolute_change"]))
 out=Path("research/out/nba_elo_placements");out.mkdir(parents=True,exist_ok=True)
 writecsv(out/"all_elo_variants.csv",grid)
 writecsv(out/"team_first_10_rating_changes.csv",snapshots)
 # Score early-season forecast for N0 variants to see if "placement"
 # assumption improves those particular early games, not a betting backtest.
 early=[]
 for (ret,n,m),preds in prediction_cache.items():
  for games_n in ((0,5),(5,10),(10,15),(15,25)):
   a,b=games_n
   games_of_interest=[x for x in preds if x["season"] in TEST and
                       a<=min(x["h_games"],x["a_games"])<b]
   if not games_of_interest:continue
   score=sum((x["ph"]-x["actual"])**2 for x in games_of_interest)/len(games_of_interest)
   early.append(dict(retention_pct=int(100*ret),placement_games=n,
      multiplier=m,phase=f"both_teams_{a}_to_{b}_games",
      games=len(games_of_interest),brier=round(score,5)))
 writecsv(out/"early_season_brier.csv",early)
 (out/"readme.json").write_text(json.dumps({
  "data":base.ODDS,"date_coverage":"2023-24 ends Apr 28, 2024; 2025-26 ends Jan 7, 2026",
  "regular_home_elo_bonus":base.HOME_ELO,"regular_k":base.K,
  "offseason":"rating = 1500 + retention*(previous rating-1500), at first game of new NBA season",
  "placement":"For first N completed games per team, a game involving a placement team updates both Elo ratings with K*multiplier; other games use K20",
  "placement_wagers_excluded":"All forecasts evaluated after both teams already finished 15 games; same dates/games across variants",
  "pre_game_only":"All Elo predictions for the date frozen before any games that date are updated",
  "early_seasons_for_choice":sorted(TRAIN),"later_seasons_for_check":sorted(TEST),
  "primary_metric":"Brier loss (lower better), secondary log loss and win accuracy",
  "betting_metrics":"Historical sportsbook moneyline ROI, 5pp haircut, 55% screened p, 5% screened EV, $100 starting, nominal $2 wagers with 2% per wager and 5% per day caps",
  "major_cautions":["Not complete seasons 2023-24/2025-26","Source lacks verifiable pre-tipoff odds timestamps","No bookmaker quote provenance", "Variants were experimented with after previous results inspected", "Do not infer team roster similarity from game outcomes alone"]},indent=2))
 print("CONFIGURATIONS",len(grid),flush=True)
 print("BASELINE",json.dumps(baseline),flush=True)
 print("BEST_EARLY_SEASONS",json.dumps(best),flush=True)
 print("TOP10_BRIER_EARLY",json.dumps(grid[:10]),flush=True)
 print("SEASON_TEAM_LARGEST_SHIFTS",json.dumps(snapshots[:10]),flush=True)
 print("FILES",str(out),flush=True)

if __name__=="__main__": main()
