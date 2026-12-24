"""Chronological NBA checkpoint validation and paper bankroll simulation."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler

from .elo import HOME_ADVANTAGE, add_elo_features


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "processed" / "nba-strategy-lab"
TRAIN = range(2017, 2023)
VALIDATE = (2023, 2024)
EVALUATE = (2025, 2026, 2027)
CLOCKS = {"q1_end": (1, 720), "halftime": (2, 1440), "q3_end": (3, 2160),
          "q4_6m": (4, 2520), "q4_3m": (4, 2700), "early_second_half": (3, 1500)}
PRIMARY = ("q1_end", "halftime", "q3_end", "q4_6m", "q4_3m", "first_10_point_lead")
EXPLORATORY = ("q1_first_lead_change", "early_second_half")
FEATURES = {
    "pregame_market_score": ["pre_market_logit", "margin", "remaining", "margin_scaled"],
    "pregame_elo_score": ["ELO_DIFF", "margin", "remaining", "margin_scaled"],
    "market_live_performance": ["pre_market_logit", "margin_scaled", "off_home", "off_away", "pace"],
    "team_efficiency": ["history_home_off", "history_away_off", "history_home_def", "history_away_def",
                        "off_home", "off_away", "margin_scaled", "remaining"],
    "pace_adjusted": ["ELO_DIFF", "pace_margin", "pace", "remaining"],
    "combined_calibrated": ["ELO_DIFF", "margin_scaled", "remaining", "off_home", "off_away", "pace",
                            "history_home_off", "history_away_off", "history_home_def", "history_away_def"],
}
GRID = pd.DataFrame(list(product((.60,.70,.80,.85,.90,.95), (0,.02,.05,.10),
                                (.005,.01,.02,.03,.04,.05), ("fixed","probability_scaled"),
                                (.01,.02,.03,.05))),
                    columns=["threshold","min_edge","stake_fraction","staking","cost"])
COLS = ("game_id", "game_date", "team_home", "team_away", "number_event", "period", "secs_game",
        "msg_type", "hs", "vs", "poss_home", "poss_away")


def checkpoint_frames(path, season):
    plays = pd.read_parquet(path, columns=list(COLS)).sort_values(["game_id", "number_event"])
    plays = plays.dropna(subset=["game_id", "period", "secs_game", "hs", "vs"])
    plays["home_poss"] = plays.groupby("game_id")["poss_home"].cumsum()
    plays["away_poss"] = plays.groupby("game_id")["poss_away"].cumsum()
    plays["margin"] = plays.hs - plays.vs
    finals = plays[plays.msg_type.eq(13) & plays.period.ge(4)].groupby("game_id").tail(1)
    finals = finals[finals.margin.ne(0)].copy()
    finals["HOME_WIN"] = finals.margin.gt(0).astype(int)
    finals["SEASON"] = season
    finals = finals.rename(columns={"game_id":"GAME_ID","game_date":"GAME_DATE",
                                     "team_home":"HOME_TEAM","team_away":"AWAY_TEAM"})
    selections = []
    for name,(period, target) in CLOCKS.items():
        rows = plays[plays.period.eq(period) & plays.secs_game.le(target)]
        if name.endswith("_end") or name == "halftime":
            rows = rows[rows.msg_type.eq(13) & rows.secs_game.eq(target)]
        rows = rows.groupby("game_id").tail(1)
        rows = rows[rows.secs_game.ge(target-45)]
        selections.append(rows.assign(checkpoint=name, elapsed=target))
    rows = plays[plays.period.le(4) & plays.margin.abs().ge(10)].groupby("game_id").head(1)
    selections.append(rows.assign(checkpoint="first_10_point_lead", elapsed=rows.secs_game))
    q1 = plays[plays.period.eq(1) & plays.margin.ne(0)].copy()
    sign = np.sign(q1.margin)
    prior = sign.groupby(q1.game_id).shift()
    rows = q1[prior.notna() & sign.ne(prior)].groupby("game_id").head(1)
    selections.append(rows.assign(checkpoint="q1_first_lead_change", elapsed=rows.secs_game))
    states = pd.concat(selections, ignore_index=True).rename(columns={"game_id":"GAME_ID"})
    return finals, states


def pregame_features(finals):
    games = add_elo_features(finals[["GAME_ID","GAME_DATE","HOME_TEAM","AWAY_TEAM","HOME_WIN","SEASON"]])
    as_home = finals.assign(team=finals.HOME_TEAM, side="home", scored=finals.hs,
                            conceded=finals.vs, poss=finals.home_poss, opp_poss=finals.away_poss)
    as_away = finals.assign(team=finals.AWAY_TEAM, side="away", scored=finals.vs,
                            conceded=finals.hs, poss=finals.away_poss, opp_poss=finals.home_poss)
    team = pd.concat([as_home,as_away], ignore_index=True)
    columns = ["scored","conceded","poss","opp_poss"]
    daily = team.groupby(["team","GAME_DATE"])[columns].sum()
    rolling = daily.groupby(level=0).transform(lambda values: values.rolling(25,min_periods=5).sum().shift())
    rolling["off"] = 100*rolling.scored/rolling.poss
    rolling["def"] = 100*rolling.conceded/rolling.opp_poss
    team = team.join(rolling[["off","def"]], on=["team","GAME_DATE"])
    for side in ("home","away"):
        rows = team[team.side.eq(side)].set_index("GAME_ID")
        games[f"history_{side}_off"] = games.GAME_ID.map(rows.off)
        games[f"history_{side}_def"] = games.GAME_ID.map(rows["def"])
    return games


def derive(states):
    states = states.copy()
    states["remaining"] = 2880 - states.elapsed
    states["margin_scaled"] = states.margin / np.sqrt(states.remaining.clip(lower=60)/720)
    states["off_home"] = 100*states.hs/states.home_poss.where(states.home_poss.ge(3))
    states["off_away"] = 100*states.vs/states.away_poss.where(states.away_poss.ge(3))
    states["pace"] = (states.home_poss+states.away_poss)*1440/states.elapsed.where(states.elapsed.ge(20))
    states["pace_margin"] = states.margin_scaled / np.sqrt(states.pace.clip(40,160)/100)
    return states.replace([np.inf,-np.inf],np.nan)


def fit_model(train, validation, fields):
    scaler = StandardScaler().fit(train[fields])
    base = LogisticRegression(max_iter=500).fit(scaler.transform(train[fields]),train.HOME_WIN)
    scores = base.decision_function(scaler.transform(validation[fields]))
    calibrator = LogisticRegression().fit(scores.reshape(-1,1),validation.HOME_WIN)
    weight = (base.coef_[0] / scaler.scale_) * calibrator.coef_[0,0]
    intercept = ((base.intercept_[0] - np.dot(base.coef_[0],scaler.mean_/scaler.scale_))
                 * calibrator.coef_[0,0] + calibrator.intercept_[0])
    return {"features":fields, "weights":weight.tolist(), "intercept":float(intercept),
            "train_games":len(train), "calibration_games":len(validation)}


def probabilities(frame, model):
    return 1/(1+np.exp(-np.clip(frame[model["features"]].to_numpy() @ model["weights"] +
                                model["intercept"], -30, 30)))


def calibration_error(actual, prob):
    groups = np.minimum((np.asarray(prob)*10).astype(int),9)
    return sum(mask.mean()*abs(np.asarray(actual)[mask].mean()-np.asarray(prob)[mask].mean())
               for group in np.unique(groups) if (mask := groups == group).any())


def simulate(rows, rules, trace=False):
    """Reserve throughout a game date and credit the previous slate before the next one."""
    n = len(rules)
    equity, cash, peak = [np.full(n,200.) for _ in range(3)]
    trades,wins,streak,max_streak = [np.zeros(n,dtype=int) for _ in range(4)]
    drawdown,risk,unit,day_pnl = [np.zeros(n) for _ in range(4)]
    threshold,edge,fraction,cost = (rules[k].to_numpy() for k in ("threshold","min_edge","stake_fraction","cost"))
    scaling = rules.staking.eq("probability_scaled").to_numpy()
    days, positions = [], []
    for date, day in rows.groupby("GAME_DATE",sort=True):
        entered = {}
        pending = []
        for r in day.itertuples(index=False):
            p = np.array([r.home_probability, 1-r.home_probability])[:, None]
            asks = np.array([r.proxy_home, 1-r.proxy_home])[:, None] + cost
            advantages = np.where((p>=threshold) & (p>asks) & (p-asks>=edge), p-asks, -1)
            home = advantages[0]>=advantages[1]
            prob = np.where(home,p[0],p[1])
            price = np.where(home,asks[0],asks[1])
            used = entered.get(r.GAME_ID,np.zeros(n,dtype=bool))
            valid = (advantages.max(axis=0)>0) & ~used & (price<=1)
            amount = np.where(valid,np.floor(np.minimum(cash,equity*fraction*
                              np.where(scaling,prob,1))*100)/100,0)
            accepted = amount>0
            if not accepted.any():
                continue
            entered[r.GAME_ID] = used | accepted
            cash -= amount
            won = home == bool(r.HOME_WIN)
            pnl = amount*(won/price-1)
            trades += accepted
            wins += accepted & won
            risk += amount
            unit += np.where(accepted,won/price-1,0)
            pending.append((accepted,won,pnl))
            if trace:
                if n != 1:
                    raise ValueError("Trace expects one rule")
                positions.append(dict(game_id=r.GAME_ID, date=date, checkpoint=r.checkpoint,
                                      side="home" if home[0] else "away", probability=prob[0],
                                      price=price[0], stake=amount[0], pnl=pnl[0], win=won[0],
                                      pricing="modeled_proxy"))
        for accepted,won,pnl in pending:
            streak = np.where(accepted,np.where(won,0,streak+1),streak)
            max_streak = np.maximum(max_streak,streak)
            day_pnl += pnl
        equity += day_pnl
        peak = np.maximum(peak,equity)
        drawdown = np.maximum(drawdown,(peak-equity)/peak)
        cash = equity.copy()
        if trace:
            days.append(dict(date=date, bankroll=equity[0], profit=day_pnl[0]))
        day_pnl.fill(0)
    lifetime = max(1,(rows.GAME_DATE.max()-rows.GAME_DATE.min()).days+1) if len(rows) else 1
    result = rules.copy()
    result["trades"],result["wins"] = trades,wins
    result["trades_per_day"],result["trades_per_week"] = trades/lifetime, trades/lifetime*7
    result["win_rate"] = np.divide(wins,trades,out=np.full(n,np.nan),where=trades>0)
    result["average_position_roi"] = np.divide(unit,trades,out=np.full(n,np.nan),where=trades>0)
    result["stake_weighted_roi"] = np.divide(equity-200,risk,out=np.full(n,np.nan),where=risk>0)
    result["compounded_roi"],result["final_bankroll"] = equity/200-1,equity
    result["max_drawdown"],result["longest_losing_streak"] = drawdown,max_streak
    return result, days,positions


def bootstrap(annual_series, reps):
    rng = np.random.default_rng(712)
    output = []
    for season, series in annual_series.items():
        daily = pd.concat(series,axis=1).sort_index().fillna(0)
        if daily.empty:
            continue
        daily = daily.reindex(pd.date_range(daily.index.min(),daily.index.max()),fill_value=0)
        values = daily.to_numpy()
        for block in (7,14,30):
            if len(values)<block:
                continue
            starts = rng.integers(0,len(values)-block+1,(reps,int(np.ceil(len(values)/block))))
            indices = (starts[:,:,None]+np.arange(block)).reshape(reps,-1)[:,:len(values)]
            totals = values[indices].sum(axis=1)
            for i,name in enumerate(daily.columns):
                paired = totals[:,i]-totals[:,0]
                output.append(dict(season=season,rule=name,block_days=block,replicates=reps,
                                   pnl_p025=np.percentile(totals[:,i],2.5),
                                   pnl_p975=np.percentile(totals[:,i],97.5),
                                   paired_reference=daily.columns[0],
                                   paired_difference_p025=np.percentile(paired,2.5),
                                   paired_difference_p975=np.percentile(paired,97.5),
                                   pricing="modeled_proxy"))
    return output


def run(source, output, market_file=None, reps=500):
    output.mkdir(parents=True,exist_ok=True)
    audit, finals, frames = [], [], []
    for season in range(2016,2028):
        path = source / f"pbp_regular_{season}.parquet"
        if not path.exists() or not path.stat().st_size:
            audit.append(dict(season=season, item="play_by_play", status="missing"))
            continue
        games, states = checkpoint_frames(path,season)
        finals.append(games)
        frames.append(states)
        audit.append(dict(season=season,item="play_by_play",status="loaded",games=len(games),source=path.name,
                          through=str(games.GAME_DATE.max()),
                          detail="Regular season, completed games with an explicit final period marker"))
    priors = pregame_features(pd.concat(finals,ignore_index=True))
    priors[["GAME_ID","GAME_DATE","HOME_TEAM","AWAY_TEAM","HOME_WIN","SEASON"]].to_csv(
        output/"pregame_seed.csv",index=False)
    data = derive(pd.concat(frames,ignore_index=True).merge(priors,on="GAME_ID",validate="many_to_one"))
    if market_file:
        market = pd.read_csv(market_file,dtype={"GAME_ID":str})
        tip = pd.to_datetime(market.tip_at,utc=True)
        observed = pd.to_datetime(market.observed_at,utc=True)
        market = market[observed.lt(tip) & market.home_probability.between(.01,.99)].copy()
        market["pre_market_logit"] = np.log(market.home_probability/(1-market.home_probability))
        data = data.merge(market[["GAME_ID","pre_market_logit"]],on="GAME_ID",how="left",validate="many_to_one")
    else:
        data["pre_market_logit"] = np.nan
        audit.append(dict(item="pregame_market",status="unavailable",
                          detail="Verified pre-tip opening moneyline observations were not available"))
    audit.extend([
        dict(item="historical_execution",status="unavailable",
             detail="No verified timestamped ask and size archive. All strategy returns are modeled-price proxy results."),
        dict(item="staking_modifiers",status="unavailable",
             detail="No definitions found for the eight requested modifier combinations. Fixed and probability-scaled results use no modifier."),
        dict(item="early_halftime",status="exploratory",
             detail="First minute of Q3, because halftime wall-clock observations are unavailable."),
        dict(item="settlement_clock",status="date_proxy",
             detail="Reserve through game date. Concurrent games ordered by checkpoint elapsed time and game ID."),
    ])
    models, predictions, calibration = {}, [], []
    coverage = data.groupby(["SEASON","checkpoint"]).size().rename("observed_games").reset_index()
    coverage["completed_games"] = coverage.SEASON.map(priors.groupby("SEASON").size())
    coverage["coverage_fraction"] = coverage.observed_games / coverage.completed_games
    coverage.to_csv(output/"checkpoint_coverage.csv",index=False)
    print("Reconstructed",len(data),"checkpoints",flush=True)
    base_fields = ["ELO_DIFF","margin_scaled","remaining"]
    for checkpoint, group in data.groupby("checkpoint"):
        proxy = group.dropna(subset=base_fields)
        proxy_model = fit_model(proxy[proxy.SEASON.isin(TRAIN)],proxy[proxy.SEASON.eq(2023)],base_fields)
        group = group.copy()
        group["proxy_home"] = np.clip(probabilities(group,proxy_model),.02,.98)
        for model,fields in FEATURES.items():
            if model == "combined_calibrated" and market_file:
                fields = [*fields,"pre_market_logit"]
            clean = group.dropna(subset=fields)
            train, valid = clean[clean.SEASON.isin(TRAIN)],clean[clean.SEASON.eq(2023)]
            if min(len(train),len(valid))<10 or min(train.HOME_WIN.nunique(),valid.HOME_WIN.nunique())<2:
                audit.append(dict(item=model,checkpoint=checkpoint,status="insufficient_inputs"))
                continue
            fitted = fit_model(train,valid,fields)
            models[f"{checkpoint}/{model}"] = fitted
            pred = clean[clean.SEASON.ge(2023)].copy()
            pred["home_probability"] = probabilities(pred,fitted)
            pred["away_probability"] = 1-pred.home_probability
            pred["model"] = model
            pred["price_basis"] = "modeled_proxy"
            predictions.append(pred)
            for season, season_rows in pred.groupby("SEASON"):
                p,y = season_rows.home_probability,season_rows.HOME_WIN
                base = dict(season=season,checkpoint=checkpoint,model=model,games=len(y),
                            brier=brier_score_loss(y,p),calibration_error=calibration_error(y,p))
                bins = (p*10).astype(int).clip(upper=9)
                for bucket, sample in season_rows.groupby(bins):
                    calibration.append({**base,"bucket":bucket,"bucket_games":len(sample),
                                        "mean_predicted":sample.home_probability.mean(),
                                        "observed_frequency":sample.HOME_WIN.mean()})
    all_predictions = pd.concat(predictions,ignore_index=True)
    all_predictions.to_csv(output/"checkpoint_predictions.csv",index=False)
    pd.DataFrame(calibration).to_csv(output/"model_calibration.csv",index=False)
    (output/"models.json").write_text(json.dumps(models,indent=2),encoding="utf-8")

    # Select only on 2023–24 and persist the rules before running any holdout trades.
    validation = all_predictions[all_predictions.SEASON.eq(2024)]
    grids = []
    for (checkpoint,model), frame in validation.groupby(["checkpoint","model"]):
        grids.append(simulate(frame.sort_values(["GAME_DATE","elapsed","GAME_ID"]),GRID)[0]
                     .assign(checkpoint=checkpoint,model=model))
    for model,frame in validation[validation.checkpoint.isin(PRIMARY)].groupby("model"):
        grids.append(simulate(frame.sort_values(["GAME_DATE","elapsed","GAME_ID"]),GRID)[0]
                     .assign(checkpoint="earliest_qualifying",model=model))
    grid = pd.concat(grids,ignore_index=True).assign(season=2024,pricing="modeled_proxy",modifier="000")
    grid.to_csv(output/"historical_strategy_grid.csv",index=False)
    candidates = grid[grid.trades.ge(50)].copy()
    candidates["selection_score"] = candidates.compounded_roi - candidates.max_drawdown
    selected = (candidates.sort_values(["selection_score","trades"],ascending=False,kind="stable")
                .groupby("checkpoint",sort=True).head(1).copy())
    selected["rule_id"] = selected.checkpoint + "/" + selected.model
    selected["live_paper_enabled"] = False
    selected.to_csv(output/"frozen_rules.csv",index=False)

    annual, bankroll, positions, paired = [], [], [], {}
    for season in EVALUATE:
        season_rows = all_predictions[all_predictions.SEASON.eq(season)]
        if season_rows.empty:
            audit.append(dict(season=season,item="holdout",status="missing"))
            continue
        series = {}
        for rule in selected.itertuples(index=False):
            frame = season_rows[season_rows.model.eq(rule.model)]
            frame = frame[frame.checkpoint.isin(PRIMARY)] if rule.checkpoint=="earliest_qualifying" else frame[frame.checkpoint.eq(rule.checkpoint)]
            frame = frame.sort_values(["GAME_DATE","elapsed","GAME_ID"])
            result, days, bets = simulate(frame,pd.DataFrame([rule._asdict()])[GRID.columns],trace=True)
            metrics = {"season":season,"rule_id":rule.rule_id,"checkpoint":rule.checkpoint,
                       "model":rule.model,"pricing":"modeled_proxy",
                       "brier":brier_score_loss(frame.HOME_WIN,frame.home_probability) if len(frame) else None,
                       "calibration_error":calibration_error(frame.HOME_WIN,frame.home_probability) if len(frame) else None}
            annual.append({**result.iloc[0].to_dict(),**metrics})
            if days:
                daily_frame = pd.DataFrame(days)
                series[rule.rule_id] = daily_frame.set_index(pd.to_datetime(daily_frame.date)).profit
        if series:
            time_index = pd.date_range(season_rows.GAME_DATE.min(),season_rows.GAME_DATE.max())
            paired[season] = {"no_positions":pd.Series(0.,index=time_index),**series}
        print("Evaluated season",season,flush=True)
    evaluation = all_predictions[all_predictions.SEASON.isin(EVALUATE)]
    for rule in selected.itertuples(index=False):
        frame = evaluation[evaluation.model.eq(rule.model)]
        frame = frame[frame.checkpoint.isin(PRIMARY)] if rule.checkpoint=="earliest_qualifying" else frame[frame.checkpoint.eq(rule.checkpoint)]
        frame = frame.sort_values(["GAME_DATE","elapsed","GAME_ID"])
        _, days, bets = simulate(frame,pd.DataFrame([rule._asdict()])[GRID.columns],trace=True)
        for rows, target in ((days,bankroll),(bets,positions)):
            target.extend({**row,"rule_id":rule.rule_id,"model":rule.model,
                           "pricing":"modeled_proxy"} for row in rows)
    for name,rows in (("annual_results",annual),("continuous_bankroll",bankroll),("paper_positions",positions),
                      ("bootstrap_results",bootstrap(paired,reps)),("data_quality_audit",audit)):
        pd.DataFrame(rows).to_csv(output/f"{name}.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=OUTPUT/"source")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--pregame-market",type=Path)
    parser.add_argument("--bootstrap-reps",type=int,default=500)
    args = parser.parse_args()
    run(args.source,args.output,args.pregame_market,args.bootstrap_reps)
