"""Limit Elo *net gains* during a team's first 10 placement games.

Compare against previous uncapped settings: 75% offseason rating retention,
K40 early-season games and K20 normal. Cap applies to Elo above the team's
post-offseason *starting* Elo, not to each-game increments; losses remain
uncapped in gain-only mode. When a winner's Elo gain would cross its bound,
the same transfer is reduced on the opponent side, preserving Elo zero sum.

Also test symmetric net +/- cap and stricter/looser caps.
Predictions for every date are frozen before any updates. All variants scored
on identical games after both teams have completed at least 15 games.
Historical moneyline odds have no independent quote timestamps/provenance.
"""
from __future__ import annotations
import collections, json
from pathlib import Path
import nba_five_season_sportsbook_ml as base
import nba_elo_season_placements as previous

RETENTION=.75
PLACEMENTS=10
K_PLACEMENT=40.
CAPS=(25,40,50,60,75,100,125,150,200,None)
MODES=("gain_only","symmetric")
TRAIN=previous.TRAIN
TEST=previous.TEST

def run_cap(games, cap, mode):
    """Pre-game predictions and transitions for each Elo variant."""
    rating=collections.defaultdict(lambda:1500.)
    starts={}
    played=collections.Counter()
    byday=collections.defaultdict(list)
    for g in games:byday[g["date"]].append(g)
    old=None
    predictions=[]
    snapshots={}
    capped_count=0
    total_checks=0
    per_season=collections.Counter()
    for date,slate in sorted(byday.items()):
        season=slate[0]["season"]
        if season!=old:
            if old is not None:
                for team in list(rating):
                    rating[team]=1500.+RETENTION*(rating[team]-1500.)
            starts={team:rating[team] for team in rating}
            played=collections.Counter()
            old=season
        frozen=[]
        for g in slate:
            h,a=g["home"],g["away"]
            if h not in starts:starts[h]=rating[h]
            if a not in starts:starts[a]=rating[a]
            ph=1/(1+10**(-(rating[h]+base.HOME_ELO-rating[a])/400))
            hc=played[h];ac=played[a]
            frozen.append((g,ph,hc,ac))
            if season in base.YEARS:
                predictions.append(dict(day=date,season=season,game=h+" vs "+a,
                    home=h,away=a,ph=ph,actual=g["home_win"],
                    h_games=hc,a_games=ac,
                    home_odds=g["ml_home"],away_odds=g["ml_away"]))
            if hc==0:
                snapshots[(season,h)]=dict(season=season,team=h,preseason_elo=starts[h])
            if ac==0:
                snapshots[(season,a)]=dict(season=season,team=a,preseason_elo=starts[a])
        for g,ph,hc,ac in frozen:
            h,a=g["home"],g["away"]
            k=K_PLACEMENT if min(hc,ac)<PLACEMENTS else base.K
            delta=k*(g["home_win"]-ph)
            # delta>0: home wins Elo, delta<0: away wins Elo
            winner=h if delta>=0 else a
            loser=a if delta>=0 else h
            winner_count=hc if winner==h else ac
            loser_count=ac if winner==h else hc
            proposed=abs(delta)
            transfer=proposed
            if cap is not None:
                bounds=[]
                if winner_count<PLACEMENTS:
                    # Limit winner's *net* growth during their own placement.
                    bounds.append(max(0.,starts[winner]+cap-rating[winner]))
                if mode=="symmetric" and loser_count<PLACEMENTS:
                    # Optional two-sided limit on placement net decline.
                    bounds.append(max(0.,rating[loser]-(starts[loser]-cap)))
                if bounds:
                    transfer=min(proposed,*bounds)
                    total_checks+=1
                    if transfer+1e-12<proposed:
                        capped_count+=1
                        if season in base.YEARS:per_season[season]+=1
            sign=1. if delta>=0 else -1.
            rating[h]+=sign*transfer
            rating[a]-=sign*transfer
            played[h]+=1;played[a]+=1
            if played[h]==PLACEMENTS:
                snapshots[(season,h)]["postplacement_elo"]=rating[h]
            if played[a]==PLACEMENTS:
                snapshots[(season,a)]["postplacement_elo"]=rating[a]
    return predictions,snapshots,dict(
        cap_triggers=capped_count,checks=total_checks,
        cap_triggers_by_season=dict(per_season))

def identical_predictions(a,b):
    # Verify the uncapped implementation matches the previous test exactly.
    if len(a)!=len(b):return False,"length"
    for aa,bb in zip(a,b):
        if aa["day"]!=bb["day"] or aa["game"]!=bb["game"] or abs(aa["ph"]-bb["ph"])>1e-11:
            return False,str((aa,bb))
    return True,"ok"

def main():
    games,_=base.extract(base.fetch(base.ODDS))
    prev_pred,_=previous.run_model(games,RETENTION,PLACEMENTS,2.)
    grid=[]
    samples=[]
    reference=None
    for mode in MODES:
        for cap in CAPS:
            if cap is None and mode=="symmetric":continue
            preds,transitions,meta=run_cap(games,cap,mode)
            if cap is None:
                match,detail=identical_predictions(prev_pred,preds)
                if not match:raise ValueError("Uncapped model mismatch: "+detail[:500])
                reference=preds
            row=dict(
                cap_mode=mode,maximum_elo_gain_during_placement=cap,
                maximum_elo_loss_during_placement=cap if mode=="symmetric" else None,
                placement_games=PLACEMENTS,preseason_retention_pct=75,
                placement_k=K_PLACEMENT,capped_game_updates=meta["cap_triggers"])
            for label,seasons in (("training",TRAIN),("later",TEST),("full",set(base.YEARS)),
                ("2024_25",{"2024-25"}),("2025_26_partial",{"2025-26"})):
                res=previous.evaluate(preds,seasons)
                for name,val in res.items():row[f"{label}_{name}"]=val
            grid.append(row)
            if cap in (50,75,100,None) and mode=="gain_only":
                for (season,team),v in sorted(transitions.items()):
                    if season not in ("2024-25","2025-26") or "postplacement_elo" not in v:continue
                    change=v["postplacement_elo"]-v["preseason_elo"]
                    samples.append(dict(cap_label="uncapped" if cap is None else str(cap),
                        season=season,team=team,starting_elo=round(v["preseason_elo"],1),
                        after_ten_games=round(v["postplacement_elo"],1),
                        net_change=round(change,1)))
            print("COMPLETED",mode,cap,meta,flush=True)
    if reference is None:raise RuntimeError("Missing baseline")
    samples.sort(key=lambda r:(r["season"],r["team"],r["cap_label"]))
    # Rank caps ONLY by earlier Brier, without choosing on the later seasons.
    ranked=sorted((r for r in grid if r["cap_mode"]=="gain_only"),
                  key=lambda r:(r["training_brier"],r["maximum_elo_gain_during_placement"] or 10000))
    best=ranked[0]
    baseline=next(r for r in ranked if r["maximum_elo_gain_during_placement"] is None)
    out=Path("research/out/nba_placement_elo_caps")
    out.mkdir(parents=True,exist_ok=True)
    previous.writecsv(out/"placement_cap_comparison.csv",grid)
    previous.writecsv(out/"sample_team_ratings_by_cap.csv",samples)
    (out/"methodology.json").write_text(json.dumps({
        "data":base.ODDS,
        "preseason":"75% of previous Elo distance from 1500 retained",
        "placement":"First 10 games/team; K40 whenever either participant in placement; otherwise K20",
        "cap_definition":"Cap on net increase vs preseason Elo before the team's 10th game; after that no cap. Applied by limiting zero-sum Elo transfer. Negative changes uncapped in gain_only.",
        "symmetric_definition":"Optionally cap net decline as well, during first 10 games.",
        "comparison":"Evaluate ONLY common set of games after both teams have completed at least 15 games, with no in-sample placement wagers.",
        "selection":"Choose smallest Brier on 2021-22 through 2023-24; test on 2024-25 and partial 2025-26",
        "model":"Fixed K20, early K40, home 65, preseason retained 75%; no recalibration, no timestamped odds",
        "data_limits":"Incomplete 2023-24 (through April 2024) and 2025-26 (through Jan 2026), unverified sportsbook quotes",
        "sample_only":True},indent=2))
    print("ROW_COUNT",len(grid),flush=True)
    print("UNCAPPED_REFERENCE",json.dumps(baseline),flush=True)
    print("BEST_EARLIER_BRIER",json.dumps(best),flush=True)
    print("GAIN_ONLY_RANKED",json.dumps(ranked),flush=True)
    print("SYMMETRIC_CAPS",json.dumps([r for r in grid if r["cap_mode"]=="symmetric"]),flush=True)
    print("LARGEST_TEAM_CHANGE",json.dumps(sorted([r for r in samples if r["season"]=="2024-25" and r["cap_label"] in ("50","75","uncapped")],key=lambda z:-z["net_change"])[:18]),flush=True)
    print("OUTPUT_DIR",out,flush=True)

if __name__=="__main__": main()
