"""Historical modeled probabilities only; one equal-stake position per match and rule."""
import argparse,re
from pathlib import Path
import numpy as np
import pandas as pd
from tennis_range_lab import features,STAGES
COSTS=(0,.01,.02)
def order(s):
    if s=='prematch':return 0
    m=re.fullmatch(r'S([123])_(start|after_([468])_games|TB_(\d+))',s)
    return (int(m[1])-1)*100+(int(m[3]) if m[3] else 20+int(m[4]) if m[4] else 0) if m else np.nan

def load(path):
    cols=['match','date','stage','tour','market','won','model','prediction','sets_diff']
    d=pd.concat([c.loc[(c.model=='market_plus_score')|((c.stage=='prematch')&(c.model=='market_baseline'))] for c in pd.read_csv(path,usecols=cols,chunksize=200000)],ignore_index=True)
    assert not d.duplicated(['match','stage']).any() and d.prediction.between(0,1).all() and d.won.isin([0,1]).all()
    assert d.groupby('match').won.nunique().max()==1
    d['date']=pd.to_datetime(d.date);d['year']=d.date.dt.year;d['order']=d.stage.map(order)
    d['first']=d.match.map(d[d.stage=='S2_start'].set_index('match').sets_diff)
    d.loc[d.stage.str.startswith('S1')|d.stage.eq('prematch'),'first']=np.nan
    future={}; vals={w:[] for w in (4,5,6,8)}
    for _,g in d[d.order.notna()].sort_values(['match','order']).groupby('match',sort=False):
        p=g.prediction.to_numpy()
        for i,k in enumerate(g.index):future[k]=p[i+1:]
        f=g[g.stage.isin(STAGES)];p=f.prediction.to_numpy()
        for w in vals:
            for i in range(w-1,len(f)):
                v=p[i-w+1:i+1];vals[w].append((f.index[i],*features(v),max(v),min(v)))
    for w,rows in vals.items():
        cols=[f'{k}{w}' for k in ('width','er','rev','pos','cross','high','low')]
        d=d.join(pd.DataFrame(rows,columns=['id']+cols).set_index('id'))
    return d,future

def rules(g):
    p=g.prediction.to_numpy();m=g.market.to_numpy()
    yield 'baseline','all',np.ones(len(g),bool)
    for var,x,n in [('live',p,20),('original',m,10)]:
        for i in range(n):yield var,f'{var}_{i*5}-{(i+1)*5}',(x>=i/20)&(x<(i+1)/20)
    for t in ('ATP','WTA'):yield 'tour',t,g.tour.eq(t).to_numpy()
    for v,n in [(-1,'lost'),(1,'won')]:yield 'first_set',n,g['first'].eq(v).to_numpy()
    for a,b in ((0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5),(.5,.7),(.7,.9)):
        band=(p>=a)&(p<b)
        for v,n in [(-1,'lost'),(1,'won')]:yield 'live_first',f'{a}-{b}_{n}',band&g['first'].eq(v).to_numpy()
        for t in ('ATP','WTA'):yield 'live_tour',f'{a}-{b}_{t}',band&g.tour.eq(t).to_numpy()
    for w in (4,5,6,8):
        width,er,pos,cross=[g[f'{k}{w}'].to_numpy() for k in ('width','er','pos','cross')];valid=np.isfinite(width)
        if not valid.any():continue
        yield 'window',f'w{w}',valid
        for a in range(5,31,5):yield 'range',f'w{w}_range{a}',valid&(width>=a/100-1e-9)
        for a in range(5):yield 'cross',f'w{w}_cross{a}',valid&(cross>=a)
        for a in range(1,7):yield 'er',f'w{w}_er{a/10}',valid&(er<=a/10+1e-9)
        for a in (10,20,30,40,50):yield 'position',f'w{w}_bottom{a}',valid&(pos<=a/100+1e-9)
        for a,b in ((.1,.2),(.2,.3),(.3,.4),(.4,.5),(.1,.5)):
            band=(p>=a)&(p<b);label=f'w{w}_live{a}-{b}'
            yield 'vol_band',label,valid&band
            for c in (1,2,3,4):yield 'vol_band',label+f'_cross{c}',valid&band&(cross>=c)
            for r in (10,15,20,25,30):
                base=valid&band&(width>=r/100-1e-9)&(cross>=2)
                for e in (.3,.5):
                    yield 'combined',label+f'_range{r}_cross2_er{e}',base&(er<=e+1e-9)
                    for z in (.2,.3,.5):yield 'combined',label+f'_range{r}_cross2_er{e}_bottom{z}',base&(er<=e+1e-9)&(pos<=z+1e-9)

def stats(row,r,g,hold=None,hit=None):
    year=g.year.to_numpy();won=g.won.to_numpy();p=g.prediction.to_numpy()
    for y in (2014,2015):
        j=year==y;n=j.sum();a=r[j]
        for k,v in dict(n=n,roi=a.mean() if n else np.nan,win=won[j].mean() if n else np.nan,entry=p[j].mean() if n else np.nan,se=a.std(ddof=1)/np.sqrt(n) if n>1 else np.nan).items():row[f'{k}_{y}']=v
        if hold is not None:row[f'hold_{y}']=hold[j].mean() if n else np.nan;row[f'delta_{y}']=(r-hold)[j].mean() if n else np.nan;row[f'hit_{y}']=hit[j].mean() if n else np.nan
    return row

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',default='tennis_elo_results/holdout_predictions.csv');ap.add_argument('--out',default='tennis_hold_results');ap.add_argument('--min-train',type=int,default=100);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    d,future=load(a.input);print(f'{len(d):,} checkpoints, {d.match.nunique():,} matches, {d.stage.nunique()} stages',flush=True)
    rows=[];groups={}
    for stage,g in d.groupby('stage'):
        g=g[g.prediction.gt(0)&g.prediction.lt(.98)];train=g.year.to_numpy()==2014
        for fam,label,mask in rules(g):
            if (mask&train).sum()<a.min_train:continue
            s=g.iloc[np.flatnonzero(mask)];groups[stage,label]=s.index.to_numpy();p=s.prediction.to_numpy();w=s.won.to_numpy()
            for c in COSTS:rows.append(stats(dict(stage=stage,family=fam,rule=label,cost=c),w/(p+c)-1,s))
    h=pd.DataFrame(rows);h.to_csv(out/'hold_grid.csv',index=False)
    pick=h[h.cost.eq(.01)].sort_values('roi_2014',ascending=False).drop_duplicates('family').copy()
    for i,r in pick.iterrows():
        g=d.loc[groups[r.stage,r.rule]];g=g[g.year.eq(2015)].sort_values(['date','match']);rr=g.won.to_numpy()/(g.prediction.to_numpy()+.01)-1
        if len(g):
            daily=pd.Series(rr,index=g.date).groupby(level=0).sum().to_numpy();cum=np.r_[0,np.cumsum(daily)];streak=mx=0
            for v in rr:streak=streak+1 if v<0 else 0;mx=max(mx,streak)
            pick.loc[i,'daily_drawdown_units']=max(np.maximum.accumulate(cum)-cum);pick.loc[i,'date_sorted_loss_streak']=mx
    pick.to_csv(out/'hold_selected_2014.csv',index=False)
    print(f'{len(h)//3:,} hold rules',flush=True);print(pick[['stage','family','rule','n_2014','roi_2014','n_2015','roi_2015','win_2015','entry_2015']].to_string(index=False),flush=True)
    hp=h[h.cost.eq(.01)&h.stage.map(order).notna()];sel=hp.sort_values('roi_2014',ascending=False).drop_duplicates(['stage','family']);sel=pd.concat([sel,hp[(hp.stage=='S2_after_6_games')&hp.rule.isin(['w4_live0.1-0.2','w4_live0.1-0.2_cross2'])]]).drop_duplicates(['stage','rule'])
    partial=[]
    for stage,sg in sel.groupby('stage'):
        g=d.loc[np.unique(np.concatenate([groups[stage,r] for r in sg.rule]))];base=g.prediction.to_numpy()
        for target in (.05,.10,.15,.20,.25,.30,'mid','high'):
            upper=g.high4.to_numpy() if target=='high' else (g.high4+g.low4).to_numpy()/2 if target=='mid' else base+target
            valid=np.isfinite(upper)&(upper>base+1e-10)&(upper<=1+1e-10);obs=np.full(len(g),np.nan)
            for j in np.flatnonzero(valid):
                f=future[g.index[j]];hit=f[f>=upper[j]-1e-10]
                if len(hit):obs[j]=hit[0]
            cache=pd.DataFrame({'upper':upper,'obs':obs,'valid':valid},index=g.index)
            for r in sg.itertuples(index=False):
                z=cache.loc[groups[stage,r.rule]];z=z[z.valid];s=d.loc[z.index]
                if s.year.eq(2014).sum()<a.min_train:continue
                p=s.prediction.to_numpy();w=s.won.to_numpy();hit=z.obs.notna().to_numpy()
                for c in COSTS:
                    paid=p+c;hold=w/paid-1
                    for mode in ('capped','observed'):
                        q=np.maximum(0,np.where(hit,z.upper if mode=='capped' else z.obs,0)-c)
                        for frac in ('hold','25%','50%','principal','100%'):
                            f=np.zeros(len(s)) if frac=='hold' else np.where(hit,np.minimum(1,paid/np.maximum(q,1e-12)),0) if frac=='principal' else np.where(hit,int(frac[:-1])/100,0)
                            ret=(f*q+(1-f)*w)/paid-1
                            partial.append(stats(dict(stage=stage,rule=r.rule,family=r.family,target=target,cost=c,mode=mode,fraction=frac),ret,s,hold,hit))
    x=pd.DataFrame(partial);x.to_csv(out/'partial_grid.csv',index=False)
    xp=x[x.cost.eq(.01)&x.fraction.ne('hold')].sort_values('delta_2014',ascending=False).drop_duplicates(['mode','fraction']);xp.to_csv(out/'partial_selected_2014.csv',index=False)
    print(f'{len(x):,} partial scenarios',flush=True);print(xp[['stage','rule','target','mode','fraction','n_2014','roi_2014','delta_2014','n_2015','roi_2015','hold_2015','delta_2015']].to_string(index=False),flush=True)
    print('Proxy only. 2015 previously explored. Daily fixed-stake drawdown and arbitrary same-day match ordering, not bankroll risk.')
if __name__=='__main__':main()

