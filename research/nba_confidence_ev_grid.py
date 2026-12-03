"""Joint screened win-probability and EV backtest, using independent sportsbook odds.

This reuses the existing five-season odds and point-in-time Elo signal builder.
Probability thresholds apply to p_adjusted (raw Elo p minus 5 percentage points).
No bet uses results from its own game date to generate a signal.
No player props are simulated because prices/settlements not available across seasons.
"""
import collections
import csv
import json
from pathlib import Path

import nba_five_season_sportsbook_ml as model

P_THRESHOLDS=(0.0,.50,.55,.60,.65,.70,.75,.80,.85,.90)
EV_THRESHOLDS=(0.0,.05,.10,.15)
MODES=("flat_2","percent_1","quarter_kelly")
YEARS=model.YEARS

def replay(signals,min_p,min_ev,mode,include=None):
    bankroll=100.;net=0.;wagered=0.;wins=0;total=0
    peak=100.;mdd=0.;p_sum=0.;ev_sum=0.;odds_sum=0.
    pnl_per_season=collections.defaultdict(float)
    bets_per_season=collections.Counter()
    for day,slate in sorted(signals.items()):
        selected=sorted((x for x in slate
            if (include is None or x["season"] in include)
            and x["p_adjusted"]+1e-12>=min_p and x["ev"]+1e-12>=min_ev),
            key=lambda x:(-x["ev"],x["game"]))
        desired=[]
        for x in selected:
            if mode=="flat_2": size=2.
            elif mode=="percent_1":size=.01*bankroll
            else:size=.25*max(0.,x["ev"]/(x["price"]-1))*bankroll
            desired.append(min(size,.02*bankroll))
        factor=min(1.,.05*bankroll/sum(desired)) if sum(desired)>0 else 1.
        daily_pnl=0.
        for x,d in zip(selected,desired):
            size=d*factor
            if size<.01:continue
            pnl=size*(x["price"]-1) if x["win"] else -size
            net+=pnl;wagered+=size;total+=1;wins+=int(x["win"])
            p_sum+=x["p_adjusted"];ev_sum+=x["ev"];odds_sum+=x["price"]
            daily_pnl+=pnl
            pnl_per_season[x["season"]]+=pnl
            bets_per_season[x["season"]]+=1
        bankroll+=daily_pnl
        peak=max(peak,bankroll)
        if peak>0:mdd=max(mdd,(peak-bankroll)/peak)
    return dict(bets=total,wins=wins,win_pct=round(100*wins/total,2) if total else None,
        total_staked=round(wagered,2),net_profit=round(net,2),
        roi_pct=round(100*net/wagered,2) if wagered else None,
        ending_bankroll=round(bankroll,2),
        bankroll_return_pct=round(100*(bankroll/100-1),2),
        max_drawdown_pct=round(100*mdd,2),
        avg_screened_win_prob_pct=round(100*p_sum/total,2) if total else None,
        avg_screened_ev_pct=round(100*ev_sum/total,2) if total else None,
        avg_decimal_price=round(odds_sum/total,3) if total else None,
        pnl_season={y:round(pnl_per_season[y],2) for y in YEARS},
        bets_season={y:bets_per_season[y] for y in YEARS})

def writetable(path,records):
    if not records:return
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)

def main():
    raw=model.fetch(model.ODDS)
    games,_=model.extract(raw)
    signals,coverage=model.make_signals(games)
    grid=[];annual=[]
    for mode in MODES:
        for ev in EV_THRESHOLDS:
            for p in P_THRESHOLDS:
                res=replay(signals,p,ev,mode)
                seas=res.pop("pnl_season");cnts=res.pop("bets_season")
                rec=dict(staking=mode,min_screened_ev_pct=int(ev*100),
                    min_screened_win_prob_pct=int(p*100),**res)
                grid.append(rec)
                for season in YEARS:
                    sr=replay(signals,p,ev,mode,{season})
                    annual.append(dict(staking=mode,season=season,min_screened_ev_pct=int(ev*100),
                        min_screened_win_prob_pct=int(p*100),
                        bets=sr["bets"],wins=sr["wins"],
                        win_pct=sr["win_pct"],total_staked=sr["total_staked"],
                        net_profit=sr["net_profit"],roi_pct=sr["roi_pct"],
                        max_drawdown_pct=sr["max_drawdown_pct"]))
    # Select on earlier seasons only; then assess later seasons, not used for ranking.
    training=set(YEARS[:3]);holdout=set(YEARS[3:])
    selection=[]
    for item in grid:
        # Single fixed-stake choice, with adequate development signal volume.
        if item["staking"]!="flat_2":continue
        p=item["min_screened_win_prob_pct"]/100
        ev=item["min_screened_ev_pct"]/100
        dev=replay(signals,p,ev,"flat_2",training)
        if dev["bets"]<100:continue
        test=replay(signals,p,ev,"flat_2",holdout)
        selection.append(dict(min_screened_ev_pct=int(ev*100),
            min_screened_win_prob_pct=int(p*100),
            training_bets=dev["bets"],training_roi_pct=dev["roi_pct"],
            holdout_bets=test["bets"],holdout_roi_pct=test["roi_pct"],
            holdout_pnl=test["net_profit"],
            full_sample_roi_pct=item["roi_pct"]))
    selection.sort(key=lambda x:(x["training_roi_pct"],x["training_bets"]),reverse=True)
    # Calibration: same model p and one-per-game screened-EV signals.
    calibration=[]
    for low in range(0,100,10):
        sub=[x for day in signals.values() for x in day
             if low<=100*x["p_adjusted"]<low+10]
        if sub:
            calibration.append(dict(bucket=f"{low}-{low+10}%",
                bets=len(sub),mean_screened_p=round(100*sum(x["p_adjusted"] for x in sub)/len(sub),2),
                realized_wins_pct=round(100*sum(x["win"] for x in sub)/len(sub),2),
                avg_price=round(sum(x["price"] for x in sub)/len(sub),3)))
    out=Path("research/out/nba_conf_ev_grid")
    out.mkdir(parents=True,exist_ok=True)
    writetable(out/"full_grid_120_combinations.csv",grid)
    writetable(out/"annual_results.csv",annual)
    writetable(out/"early_period_selection_later_holdout.csv",selection)
    writetable(out/"confidence_calibration.csv",calibration)
    top=[x for x in grid if x["bets"]>=100 and x["roi_pct"] is not None]
    top=sorted(top,key=lambda x:x["roi_pct"],reverse=True)
    print("SAMPLE_GAMES",sum(coverage[y,"all_games"] for y in YEARS))
    print("GRID_ROWS",len(grid),"GRID_ALL_NEGATIVE",all(x["roi_pct"]<0 for x in grid if x["bets"]>0))
    print("TOP_12_MIN_100_BETS",json.dumps(top[:12]))
    print("FLAT_EV5_CURVE",json.dumps([x for x in grid if x["staking"]=="flat_2" and x["min_screened_ev_pct"]==5]))
    print("FLAT_EV10_CURVE",json.dumps([x for x in grid if x["staking"]=="flat_2" and x["min_screened_ev_pct"]==10]))
    print("EARLY_TOP_AND_HOLDOUT",json.dumps(selection[:10]))
    print("CONFIDENCE_CALIBRATION",json.dumps(calibration))
    print("REPORT_FILES",str(out))

if __name__=="__main__":main()
