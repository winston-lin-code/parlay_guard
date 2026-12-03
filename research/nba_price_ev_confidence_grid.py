"""Test historical sportsbook *price* alongside screened win probability and EV.

Independent NBA archived game lines; no Polymarket, no fabricated props.

Every qualifying wager is a historical sportsbook-moneyline bet selected by a
fixed pregame Elo model (5-percentage-point confidence haircut). Not an
executable-quote or independently timestamped backtest.

The price bands are in decimal payout odds (equivalent to 1/odds break-even
price per share) so the analysis answers the user request about varying price.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

import nba_five_season_sportsbook_ml as base
from nba_confidence_ev_grid import replay, writetable

# decimal payout odds, low inclusive and high exclusive (American odds approx.)
BANDS=(
 ("favorite_very_short_under_minus300",1.000001,4/3),
 ("favorite_minus300_to_minus200",4/3,1.5),
 ("favorite_minus200_to_minus120",1.5,11/6),
 ("near_even_minus120_to_plus120",11/6,2.2),
 ("underdog_plus120_to_plus200",2.2,3.0),
 ("underdog_plus200_to_plus400",3.0,5.0),
 ("longshot_plus400_or_longer",5.0,51.0),
)
CAPS=(
 ("all_prices",1.0,51.0),
 ("price_<=1.50_break_even_>=66.7pct",1.0,1.5000001),
 ("price_<=1.83_break_even_>=54.5pct",1.0,11/6),
 ("price_<=2.20_break_even_>=45.5pct",1.0,2.200001),
 ("price_<=3.00_break_even_>=33.3pct",1.0,3.000001),
 ("price_<=5.00_break_even_>=20pct",1.0,5.000001),
)
P_MIN=(0.,.55,.60,.65,.70)
EV_MIN=(0.,.05,.10,.15)
MODES=("flat_2","percent_1","quarter_kelly")
YEARS=base.YEARS

def filtered(signals,lo,hi,pmin,evmin):
 return {date:sub for date,slate in signals.items()
         if (sub:=[x for x in slate
                   if lo<=x["price"]<hi
                   and x["p_adjusted"]+1e-12>=pmin
                   and x["ev"]+1e-12>=evmin])}

def summarize(signals,grp,lo,hi,pmin,evmin,mode,scope=None):
 rows=filtered(signals,lo,hi,pmin,evmin)
 if scope is not None:
  rows={dt:[b for b in slate if b["season"] in scope] for dt,slate in rows.items()}
  rows={dt:slate for dt,slate in rows.items() if slate}
 x=replay(rows,0.,0.,mode)
 x.pop("pnl_season",None);x.pop("bets_season",None)
 return dict(price_group=grp,min_decimal=round(lo,5),max_decimal=round(hi,5),
             min_screened_win_prob_pct=round(pmin*100),
             min_screened_ev_pct=round(evmin*100),
             staking=mode,**x)

def price_sensitivity(signals, factor, pmin, evmin, mode, scope=None):
 # Hypothetical quote movement: gross decimal payout changes by factor.
 # Re-evaluate screened EV for every preselected baseline positive-EV wager,
 # then rerun wager selection/staking at that adjusted payout. This is not
 # historical evidence that a book actually offered the changed price.
 shifted={}
 for date,slate in signals.items():
  batch=[]
  for b in slate:
   if scope is not None and b["season"] not in scope:continue
   new_price=max(1.001,b["price"]*factor)
   new_ev=b["p_adjusted"]*new_price-1.
   if b["p_adjusted"]+1e-12<pmin or new_ev+1e-12<evmin:continue
   batch.append({**b,"price":new_price,"ev":new_ev})
  if batch:shifted[date]=batch
 x=replay(shifted,0.,0.,mode)
 x.pop("pnl_season",None);x.pop("bets_season",None)
 return dict(gross_decimal_price_factor=round(factor,3),
             percent_payout_change=round((factor-1)*100,1),
             min_screened_win_prob_pct=round(pmin*100),
             min_screened_ev_pct=round(evmin*100),staking=mode,**x)

def main():
 games,_=base.extract(base.fetch(base.ODDS))
 signals,coverage=base.make_signals(games)
 bands=[]
 caps=[]
 for label,lo,hi in BANDS:
  for p in P_MIN:
   for ev in EV_MIN:
    for mode in MODES:
     bands.append(summarize(signals,label,lo,hi,p,ev,mode))
 for label,lo,hi in CAPS:
  for p in P_MIN:
   for ev in EV_MIN:
    for mode in MODES:
     caps.append(summarize(signals,label,lo,hi,p,ev,mode))
 # Conservative holdout: rank on 2021–22 through 2023–24 then
 # evaluate on 2024–25 & partial 2025–26; only rank 100+ development bets.
 train={YEARS[0],YEARS[1],YEARS[2]}
 holdout={YEARS[3],YEARS[4]}
 ranked=[]
 for label,lo,hi in BANDS+CAPS:
  for p in P_MIN:
   for ev in EV_MIN:
    dev=summarize(signals,label,lo,hi,p,ev,"flat_2",train)
    if dev["bets"]<100:continue
    test=summarize(signals,label,lo,hi,p,ev,"flat_2",holdout)
    ranked.append(dict(price_group=label,
                       min_screened_win_prob_pct=round(p*100),
                       min_screened_ev_pct=round(ev*100),
                       train_bets=dev["bets"],train_roi_pct=dev["roi_pct"],
                       holdout_bets=test["bets"],holdout_roi_pct=test["roi_pct"],
                       full_bets=next(x["bets"] for x in bands+caps
                           if x["price_group"]==label and x["staking"]=="flat_2"
                           and x["min_screened_win_prob_pct"]==round(p*100)
                           and x["min_screened_ev_pct"]==round(ev*100)),
                       full_roi_pct=next(x["roi_pct"] for x in bands+caps
                           if x["price_group"]==label and x["staking"]=="flat_2"
                           and x["min_screened_win_prob_pct"]==round(p*100)
                           and x["min_screened_ev_pct"]==round(ev*100))))
 ranked.sort(key=lambda x:(x["train_roi_pct"],x["train_bets"]),reverse=True)

 # Hypothetical price variation while recomputing threshold EV.
 sensitivity=[]
 for factor in (.95,.98,.99,1.,1.01,1.02,1.05):
  for ev in (0.,.05,.10):
   for p in (0.,.55,.65):
    sensitivity.append(price_sensitivity(signals,factor,p,ev,"flat_2"))
 out=Path("research/out/nba_price_ev_confidence")
 out.mkdir(parents=True,exist_ok=True)
 writetable(out/"price_bands_grid.csv",bands)
 writetable(out/"price_caps_grid.csv",caps)
 writetable(out/"ranked_training_holdout.csv",ranked)
 writetable(out/"price_sensitivity_hypothetical.csv",sensitivity)
 details=dict(source=base.ODDS,
              coverage="2021-22 through partial 2025-26. 2023-24 lacks late postseason; 2025-26 only through Jan 7.",
              pricing="Decimal price is total payout for $1 staked, e.g. 2.0 for even odds; break-even share-price equivalent 1/decimal.",
              modeling="Pre-dated Elo, 5pp haircut, fixed home advantage, K20; highest EV positive screened moneyline side per game",
              price_variation="Hypothetical gross payout factors applied to originally positive EV signals, then EV recomputed; not real line shopping or alternate historical quotes",
              caution="No independently verifiable quote timestamps, bookmaker identities, or prop settlements. All ROI exploratory, not proof of tradable EV. Filters searched retrospectively; only holdout is closer to an unseen test.",
              decisions="Same-day 5% bankroll risk cap; per stake cap 2%; $2 nominal flat.")
 (out/"methodology.json").write_text(json.dumps(details,indent=2))
 focal=[x for x in bands if x["staking"]=="flat_2" and x["min_screened_win_prob_pct"]==55 and x["min_screened_ev_pct"]==5]
 focal_e0=[x for x in bands if x["staking"]=="flat_2" and x["min_screened_win_prob_pct"]==55 and x["min_screened_ev_pct"]==0]
 caps_focal=[x for x in caps if x["staking"]=="flat_2" and x["min_screened_win_prob_pct"]==55 and x["min_screened_ev_pct"]==5]
 big=[x for x in bands+caps if x["bets"]>=100 and x["roi_pct"] is not None]
 big.sort(key=lambda x:x["roi_pct"],reverse=True)
 print("GAMES",sum(coverage[y,"all_games"] for y in YEARS))
 print("COMBINATIONS",len(bands)+len(caps),"BANDS",len(bands),"CAPS",len(caps))
 print("PRICE_BAND_FLAT_P55_EV5",json.dumps(focal),flush=True)
 print("PRICE_BAND_FLAT_P55_EV0",json.dumps(focal_e0),flush=True)
 print("PRICE_CAP_FLAT_P55_EV5",json.dumps(caps_focal),flush=True)
 print("TOP_15_MIN_100_BETS",json.dumps(big[:15]),flush=True)
 print("TRAINING_WINNER_HOLDOUT_TOP_10",json.dumps(ranked[:10]),flush=True)
 print("PAYOUT_SENSITIVITY_P55_EV5",json.dumps([x for x in sensitivity if x["min_screened_win_prob_pct"]==55 and x["min_screened_ev_pct"]==5]),flush=True)
 print("PAYOUT_SENSITIVITY_P0_EV5",json.dumps([x for x in sensitivity if x["min_screened_win_prob_pct"]==0 and x["min_screened_ev_pct"]==5]),flush=True)
 print("RESULT_DIR",str(out),flush=True)

if __name__=="__main__":main()
