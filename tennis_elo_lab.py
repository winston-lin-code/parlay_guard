"""Historical tennis Elo and live-score research (no orders, no live odds).
Requires tennis_combined_lab.py beside this file. PBP data by Jeff Sackmann /
Tennis Abstract, CC BY-NC-SA 4.0; odds from Tennis-Data via user's local mirror.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import io
import math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import tennis_combined_lab as source

EPS = 1e-6
STATIC = ['elo','surface_elo','blended_elo','recent_elo']
SCORE = ['sets_diff','games_diff','games_played','prev_margin1','prev_margin2',
         'next_server','net_break','tb','tb_diff','tb_points']
PERF = ['match_point_diff','set_point_diff','serve_edge','set_serve_edge',
        'dog_serve_n','opp_serve_n','set_dog_serve_n','set_opp_serve_n',
        'first_break','first_break_held','recovered_break','return_streak']

def prob(a,b):
    return 1/(1+10**(max(-2000,min(2000,b-a))/400))

def logit(p):
    p=np.clip(p,EPS,1-EPS);return np.log(p/(1-p))

def surface_key(x):
    s=str(x).lower().strip(); return s if s in ('hard','clay','grass','carpet') else 'unknown'

class Ratings:
    """All ratings for a calendar day are read before any results that day update them."""
    def __init__(self):
        self.overall=defaultdict(lambda:1500.); self.surface=defaultdict(lambda:1500.)
        self.recent={};self.count=Counter();self.sc=Counter()
    def recent_at(self,k,date):
        r,last=self.recent.get(k,(1500.,date));days=max(0,(date-last).days)
        return 1500+(r-1500)*2**(-days/365)
    def snapshot(self,keys,surface,date):
        a,b=keys;sa=(a,surface);sb=(b,surface)
        overall=[self.overall[a],self.overall[b]]
        sr=[self.surface[sa],self.surface[sb]] if surface!='unknown' else overall[:]
        # Blend shrinks surface gaps toward overall when surface history is sparse.
        weight=.45*min(1,min(self.sc[sa],self.sc[sb])/20) if surface!='unknown' else 0.
        blended=[(1-weight)*o+weight*s for o,s in zip(overall,sr)]
        recent=[self.recent_at(a,date),self.recent_at(b,date)]
        return dict(elo=prob(*overall),surface_elo=prob(*sr),blended_elo=prob(*blended),recent_elo=prob(*recent),
                    history_a=self.count[a],history_b=self.count[b],surface_a=self.sc[sa],surface_b=self.sc[sb])
    def update_day(self,matches,date):
        d=Counter();ds=Counter();dr=Counter();counts=Counter();sc=Counter()
        for keys,s,w in matches:
            a,b=keys; y=float(w==0);sa=(a,s);sb=(b,s)
            delta=32*(y-prob(self.overall[a],self.overall[b]));d[a]+=delta;d[b]-=delta
            if s!='unknown':
                delta=32*(y-prob(self.surface[sa],self.surface[sb]));ds[sa]+=delta;ds[sb]-=delta;sc[sa]+=1;sc[sb]+=1
            delta=48*(y-prob(self.recent_at(a,date),self.recent_at(b,date)));dr[a]+=delta;dr[b]-=delta
            counts[a]+=1;counts[b]+=1
        for k,v in d.items():self.overall[k]+=v
        for k,v in ds.items():self.surface[k]+=v
        for k,v in dr.items():self.recent[k]=(self.recent_at(k,date)+v,date)
        self.count.update(counts);self.sc.update(sc)

def checkpoint_rows(sets,dog):
    """Prefix-only features. Set-ending games are represented by next set start.
    Each emitted checkpoint is one per match; TB point checkpoints count points played.
    No use of the final match score in a feature.
    """
    opp=1-dog; won_sets=[0,0]; prev=[]; total=[0,0]; sn=[0,0];sw=[0,0]
    out={}; set_total=[0,0]; ssn=[0,0]; ssw=[0,0]
    def edge(w,n):return (w[dog]+2)/(n[dog]+4)-(w[opp]+2)/(n[opp]+4)
    def emit(label,games,server,net,fb,held,recovered,streak,tb=False,pts=(0,0)):
        assert label not in out,label
        out[label]=dict(sets_diff=won_sets[dog]-won_sets[opp],games_diff=games[dog]-games[opp],
          games_played=sum(games),prev_margin1=prev[0] if prev else 0,prev_margin2=prev[1] if len(prev)>1 else 0,
          next_server=int(server==dog),net_break=net,tb=int(tb),tb_diff=pts[dog]-pts[opp],tb_points=sum(pts),
          match_point_diff=total[dog]-total[opp],set_point_diff=set_total[dog]-set_total[opp],
          serve_edge=edge(sw,sn),set_serve_edge=edge(ssw,ssn),dog_serve_n=sn[dog],opp_serve_n=sn[opp],
          set_dog_serve_n=ssn[dog],set_opp_serve_n=ssn[opp],first_break=fb,first_break_held=held,
          recovered_break=int(recovered),return_streak=streak)
    for i,set_games in enumerate(sets,1):
        net=0;fb=0;held=0;wait=None;seen_down=False;recovered=False;streak=0
        set_total=[0,0];ssn=[0,0];ssw=[0,0];games=(0,0)
        emit('prematch' if i==1 else f'S{i}_start',games,set_games[0][0],net,fb,held,recovered,streak)
        for j,(server,w,tb,points,after) in enumerate(set_games,1):
            if tb:
                emit(f'S{i}_TB_0',games,server,net,fb,held,recovered,streak,True)
            pts=[0,0]
            for k,(s,p) in enumerate(points,1):
                total[p]+=1;set_total[p]+=1;sn[s]+=1;ssn[s]+=1;sw[s]+=int(s==p);ssw[s]+=int(s==p);pts[p]+=1
                if tb and k<len(points):
                    # Serving sequence is deterministic from initial server and points played.
                    next_s=server if ((k-1)//2)%2==1 else 1-server
                    emit(f'S{i}_TB_{k}',games,next_s,net,fb,held,recovered,streak,True,tuple(pts))
            first_now=False;follow_now=False;recovery_now=False
            if not tb:
                if wait is not None and server==wait:
                    held=1 if w==wait else -1;wait=None;follow_now=True
                if w!=server:
                    if fb==0:
                        fb=1 if w==dog else -1;wait=w;first_now=True
                    net+=1 if w==dog else -1
                    if net<0:seen_down=True
                    if seen_down and net==0 and not recovered:recovered=True;recovery_now=True
                if server==opp:streak=streak+1 if w==dog else 0
            games=after
            if j==len(set_games):continue
            def mark(label):emit(f'S{i}_{label}',games,1-server,net,fb,held,recovered,streak)
            if first_now:mark('first_break')
            if follow_now:mark('first_break_followup')
            if recovery_now:mark('dog_recovers_break')
            if j in (4,6,8):mark(f'after_{j}_games')
            if i==3 and games[0]==games[1] and games[0] in (3,4,5,6):mark(f'tied_{games[0]}_{games[1]}')
            if i==1 and tuple(sorted(games)) in ((1,3),(2,4),(3,5)):mark(f'lead_or_trail_{max(games)}_{min(games)}')
        winner=int(games[1]>games[0]);won_sets[winner]+=1;prev.append(games[dog]-games[opp])
    return out

def load_inputs(args):
    cache=Path(args.cache);cache.mkdir(parents=True,exist_ok=True)
    frames=[]
    for file in args.pbp or []:
        df=pd.read_csv(file,low_memory=False)
        if 'tour' not in df:
            name=Path(file).name.lower();df['tour']='WTA' if 'wta' in name else 'ATP' if 'atp' in name else 'UNKNOWN'
        frames.append(df)
    if not frames:
        for tour in ('atp','wta'):
            for era in ('archive','current'):
                f=f'pbp_matches_{tour}_main_{era}.csv'
                df=pd.read_csv(io.BytesIO(source.get(source.ROOT+f,cache/f)),low_memory=False)
                if 'tour' not in df:df['tour']=tour.upper()
                frames.append(df)
    raw=pd.concat(frames,ignore_index=True)
    odds=defaultdict(list)
    for file in args.odds:
        path=Path(file);df=pd.read_csv(path,low_memory=False) if path.suffix.lower()=='.csv' else pd.read_excel(path)
        if 'tour' not in df:
            name=path.name.lower();df['tour']='WTA' if 'wta' in name else 'ATP' if 'atp' in name else 'UNKNOWN'
        for tour,g in df.groupby(df['tour'].astype(str).str.upper()):odds[tour].append(g)
    indexes={t:source.odds_index(pd.concat(fs,ignore_index=True)) for t,fs in odds.items()}
    return raw,indexes

def build(raw,indexes,start,val,test,end):
    audit=Counter();matches=defaultdict(list);seen=set();rows=[];ratings=Ratings()
    for row in raw.to_dict('records'):
        date=source.parse_date(row.get('date'));tour=str(row.get('tour','')).upper()
        if pd.isna(date) or date.year>end or tour not in ('ATP','WTA','ITFME','ITFWO'):continue
        audit['eligible_records_including_warmup']+=1
        try:
            sets,w=source.parse_pbp(row['pbp'])
            if int(row['winner'])-1!=w:raise ValueError('winner mismatch')
            names=[source.normalize(row[k]) for k in ('server1','server2')]
            if any(not x or x=='nan' for x in names) or names[0]==names[1]:raise ValueError('name')
        except (ValueError,KeyError,TypeError):audit['invalid_or_non_bo3']+=1;continue
        date=date.normalize();key=(tour,date.date(),tuple(sorted(names)))
        if key in seen:audit['duplicate']+=1;continue
        seen.add(key)
        matched=source.match_odds(row,sets,w,indexes.get(tour,{}))
        surface=surface_key(matched[2] if matched else row.get('surface',row.get('Surface','unknown')))
        matches[date].append((key,tuple((tour,x) for x in names),sets,w,matched,surface))
    for date,day in sorted(matches.items()):
        updates=[]
        for key,keys,sets,w,matched,surface in day:
            updates.append((keys,surface,w));audit['rating_matches']+=1
            if date.year<start:audit['warmup_matches']+=1;continue
            if not matched:audit['no_unique_market_match']+=1;continue
            p1,odds_source,_=matched
            if not 0<p1<1 or abs(p1-.5)<1e-10:audit['equal_or_invalid_market']+=1;continue
            dog=int(p1>.5);p=min(p1,1-p1);snap=ratings.snapshot(keys,surface,date)
            for name in STATIC:
                if dog:snap[name]=1-snap[name]
            if dog:
                snap['history_a'],snap['history_b']=snap['history_b'],snap['history_a']
                snap['surface_a'],snap['surface_b']=snap['surface_b'],snap['surface_a']
            base=dict(match=str(key),date=date.date().isoformat(),tour=key[0],surface=surface,market=p,odds_source=odds_source,
                split='train' if date.year<val else 'validation' if date.year<test else 'test',bucket=source.bucket(p),won=int(w==dog),**snap)
            audit['matched_evaluation_matches']+=1
            if min(snap['history_a'],snap['history_b'])<10:audit['evaluation_low_elo_history']+=1
            for stage,feat in checkpoint_rows(sets,dog).items():rows.append(base|dict(stage=stage)|feat)
        ratings.update_day(updates,date)
    return pd.DataFrame(rows),audit

def metric(y,p):
    p=np.clip(np.asarray(p,float),EPS,1-EPS);y=np.asarray(y,int)
    return dict(n=len(y),actual=y.mean(),mean_prediction=p.mean(),brier=brier_score_loss(y,p),
                log_loss=log_loss(y,p,labels=[0,1]),auc=roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,
                accuracy=np.mean((p>=.5)==y))

def features(df,cols):
    return np.column_stack([logit(df[c]) if c in STATIC+['market'] else df[c].astype(float) for c in cols])

def fit_model(tr,va,te,cols):
    if min(len(tr),len(va))<30 or tr.won.nunique()<2 or va.won.nunique()<2:return None,None
    best=None
    for c in (.01,.1,1.,10.):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500))
        model.fit(features(tr,cols),tr.won);p=model.predict_proba(features(va,cols))[:,1]
        loss=log_loss(va.won,p,labels=[0,1])
        if best is None or loss<best[0]:best=(loss,c)
    fit=pd.concat([tr,va]);model=make_pipeline(StandardScaler(),LogisticRegression(C=best[1],max_iter=500))
    model.fit(features(fit,cols),fit.won)
    return model.predict_proba(features(te,cols))[:,1],best[1]

def evaluate(df,out,min_n=50):
    metrics=[];predictions=[];tuning=[]
    for stage,g in df.groupby('stage'):
        tr=g[g.split=='train'];va=g[g.split=='validation'];te=g[g.split=='test']
        if len(te)<min_n or min(len(tr),len(va))<30:continue
        prior=float(pd.concat([tr,va]).won.mean())
        pred={'constant_checkpoint':np.full(len(te),prior),'standard_elo':te.elo.values,
              'surface_elo':te.surface_elo.values,'blended_elo':te.blended_elo.values,'recent_form_elo':te.recent_elo.values,
              'market_baseline':te.market.values}
        fitted={'elo_plus_market':STATIC+['market'],'recalibrated_market':['market'],
                'recalibrated_elo':STATIC}
        if stage!='prematch':
            fitted.update({'live_elo_score':STATIC+SCORE,'live_elo_performance':STATIC+SCORE+PERF,
                           'market_plus_score':['market']+SCORE,'market_plus_performance':['market']+SCORE+PERF,
                           'elo_market_live_all':STATIC+['market']+SCORE+PERF})
        else:fitted={k:v for k,v in fitted.items()}
        for name,cols in fitted.items():
            p,c=fit_model(tr,va,te,cols)
            if p is not None:pred[name]=p;tuning.append(dict(stage=stage,model=name,C=c,train_n=len(tr),validation_n=len(va)))
        for model,p in pred.items():
            block=te[['match','date','stage','tour','surface','bucket','won','market','history_a','history_b','sets_diff','games_diff','tb_diff','first_break','first_break_held']].copy()
            block['model']=model;block['prediction']=p
            predictions.append(block)
            for tour,mask in [('ALL',np.ones(len(te),bool))]+[(t,(te.tour==t).values) for t in sorted(te.tour.unique())]:
                if mask.sum():metrics.append(dict(stage=stage,tour=tour,model=model,**metric(te.won.values[mask],p[mask])))
    if not predictions:raise SystemExit('No checkpoints meet minimum split sizes; check coverage or lower --min-test.')
    pred=pd.concat(predictions,ignore_index=True)
    pd.DataFrame(metrics).sort_values(['stage','tour','brier']).to_csv(out/'model_comparison.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False)
    pred.to_csv(out/'holdout_predictions.csv',index=False)
    pred['prob_bucket']=pd.cut(pred.prediction,bins=np.linspace(0,1,11),include_lowest=True).astype(str)
    cal=pred.groupby(['stage','model','prob_bucket'],observed=True).agg(n=('won','size'),actual=('won','mean'),mean_prediction=('prediction','mean')).reset_index()
    cal['calibration_error']=cal.actual-cal.mean_prediction;cal.to_csv(out/'calibration.csv',index=False)
    by=pred.groupby(['stage','model','bucket'],observed=True).agg(n=('won','size'),actual=('won','mean'),mean_prediction=('prediction','mean'),mean_market=('market','mean')).reset_index()
    by.to_csv(out/'underdog_buckets.csv',index=False)
    # No live market prices: classify model-implied reversals, never call them live market underdogs.
    pred['model_favored_original_dog']=pred.prediction>=.5
    pred.groupby(['stage','model','model_favored_original_dog'],observed=True).agg(n=('won','size'),actual=('won','mean'),mean_prediction=('prediction','mean')).reset_index().to_csv(out/'model_implied_reversals.csv',index=False)
    # Conditional evaluations (same stage, same observations within each subgroup).
    sub=[]
    for (stage,model),g in pred.groupby(['stage','model']):
        conditions={'original_dog_won_set1':(g.sets_diff==1) if stage.startswith('S2') else np.zeros(len(g),bool),
                    'original_dog_lost_set1':(g.sets_diff==-1) if stage.startswith('S2') else np.zeros(len(g),bool),
                    'original_dog_first_break':g.first_break==1,'original_dog_first_break_and_hold':(g.first_break==1)&(g.first_break_held==1),
                    'both_players_10_prior_matches':(g.history_a>=10)&(g.history_b>=10),
                    'original_dog_leads_games':g.games_diff>0,'original_dog_trails_games':g.games_diff<0}
        for label,mask in conditions.items():
            if mask.sum()>=20:sub.append(dict(stage=stage,model=model,condition=label,**metric(g.won[mask],g.prediction[mask])))
    pd.DataFrame(sub).to_csv(out/'conditional_metrics.csv',index=False)
    best=pd.DataFrame(metrics);best=best[best.tour=='ALL'].sort_values(['stage','brier']).groupby('stage').head(3)
    print(best[['stage','model','n','brier','log_loss','auc']].to_string(index=False))

def self_test():
    # Player 0 wins two love sets; alternating servers. No future set data at prematch.
    token='SSSS;RRRR;SSSS;RRRR;SSSS;RRRR';sets,w=source.parse_pbp(token+'.'+token)
    assert w==0
    a=checkpoint_rows(sets,0);b=checkpoint_rows(sets,1)
    assert a['prematch']['match_point_diff']==0 and a['S2_start']['sets_diff']==1 and b['S2_start']['sets_diff']==-1
    assert a['S1_first_break']['games_played']==2 and a['S1_first_break_followup']['first_break_held']==1
    date=pd.Timestamp('2012-01-01');r=Ratings();keys=(('ATP','a'),('ATP','b'))
    assert r.snapshot(keys,'hard',date)['elo']==.5
    r.update_day([(keys,'hard',0),(keys,'hard',0)],date)
    assert r.overall[keys[0]]==1532 and r.snapshot(keys,'hard',date)['elo']>.5
    # Prefix feature orientation, including serving statistics.
    assert a['S1_after_4_games']['match_point_diff']==-b['S1_after_4_games']['match_point_diff']
    print('Synthetic parsing, prefix orientation and same-day Elo checks passed.')
    # Smoke-test all model fits and output writers on small synthetic observations.
    import tempfile
    rng=np.random.default_rng(9); rows=[]
    for split in ('train','validation','test'):
        for i in range(64):
            dog=i%2
            base=dict(match=f'{split}-{i}',date='2014-01-01',tour='ATP' if i%3 else 'WTA',surface='hard',
                      bucket='20-30%',won=int(dog==w),market=.25,history_a=10,history_b=10,split=split,
                      **{k:float(rng.uniform(.1,.7)) for k in STATIC})
            for stage in ('prematch','S2_start','S1_after_4_games'):
                rows.append(base|dict(stage=stage)|checkpoint_rows(sets,dog)[stage])
    with tempfile.TemporaryDirectory() as d:
        evaluate(pd.DataFrame(rows),Path(d),50)
        report=pd.read_csv(Path(d)/'model_comparison.csv')
        assert report.model.nunique()==14
        assert len(pd.read_csv(Path(d)/'holdout_predictions.csv'))>0
    print('Synthetic model fitting and report writing passed (not historical results).')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--odds',nargs='+',default=['tennis_odds_mirror/tennis_data_2010_2026_combined.csv'])
    ap.add_argument('--pbp',nargs='+');ap.add_argument('--cache',default='tennis_break_cache');ap.add_argument('--out',default='tennis_elo_results')
    ap.add_argument('--start',type=int,default=2012);ap.add_argument('--validation',type=int,default=2013);ap.add_argument('--holdout',type=int,default=2014);ap.add_argument('--end',type=int,default=2015)
    ap.add_argument('--min-test',type=int,default=50);ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:self_test();return
    if not args.start<args.validation<args.holdout<=args.end:ap.error('Require start < validation < holdout <= end')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    print('Loading historical odds and point-by-point cache...',flush=True)
    raw,indexes=load_inputs(args);print('Building day-batched ratings and chronological observations...',flush=True)
    df,audit=build(raw,indexes,args.start,args.validation,args.holdout,args.end)
    print('Audit:',dict(audit),flush=True);pd.DataFrame([audit]).to_csv(out/'audit.csv',index=False)
    if df.empty:raise SystemExit('No matched observations; inspect dates and source files.')
    df.groupby(['split','tour','stage']).size().rename('n').reset_index().to_csv(out/'coverage.csv',index=False)
    df.to_csv(out/'observations.csv',index=False)
    print('Fitting models using train/validation only...',flush=True);evaluate(df,out,args.min_test)
    print(f'Reports: {out}. No historical live market odds, no realized ROI or verified market mispricing.')
if __name__=='__main__':main()
