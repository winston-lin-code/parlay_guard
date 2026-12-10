"""Paper research on sparse model probabilities; requires tennis_range_lab.py."""
import argparse
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from tennis_range_lab import load, features, ENTRIES


def build(d):
    rows=[]
    for match,g in d.groupby('match',sort=False):
        p=g.prediction.to_numpy(); st=g.stage.tolist(); won=int(g.won.iloc[0]); year=int(g.year.iloc[0])
        if year not in (2014,2015): continue
        for w in (4,5):
            for i in range(w-1,len(p)):
                if st[i] not in ENTRIES or not .10<=p[i]<.50:continue
                a=p[i-w+1:i+1]; width,er,rev,pos,cross=features(a); low=float(a.min());high=float(a.max())
                prev=p[i-w:i] if i>=w else None
                drift=max(abs(low-prev.min()),abs(high-prev.max())) if prev is not None else np.inf
                rows.append(dict(match=match,year=year,stage=st[i],window=w,entry=p[i],low=low,high=high,width=width,er=er,rev=rev,cross=cross,pos=pos,drift=drift,won=won,future=p[i+1:]))
    return pd.DataFrame(rows)


def trade(p,future,won,low,high,target,stop,cost,mode):
    upper=high if target=='high' else (low+high)/2 if target=='mid' else p+float(target)
    lower=low-.05 if stop=='range' else p-float(stop) if stop else -1
    if not (0<p+cost<1 and p<upper<=1 and lower<p):return np.nan
    if stop and lower<=0:return np.nan
    for q in future:
        if q>=upper-1e-10:return max(0,(upper if mode=='capped' else q)-cost)/(p+cost)-1
        if stop and q<=lower+1e-10:return max(0,q-cost)/(p+cost)-1
    return won/(p+cost)-1


def confirm(r,delta,wait):
    lo=r.entry
    for j,q in enumerate(r.future[:wait]):
        if q<r.low-.05-1e-9 or q>=(r.low+r.high)/2:break
        lo=min(lo,q)
        if q-lo>=delta-1e-9 and .10<=q<.50:return j
    return None


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',default='tennis_elo_results/holdout_predictions.csv');ap.add_argument('--out',default='tennis_recovery_results');ap.add_argument('--cost',type=float,default=.01);a=ap.parse_args()
    if not 0<=a.cost<.1:ap.error('invalid cost')
    d=load(a.input,'market_plus_score');c=build(d);print(f'{d.match.nunique():,} matches; {len(c):,} candidate setups',flush=True)
    rows=[];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for (window,stage),g in c.groupby(['window','stage']):
        for width,stable,band in product((.10,.15,.20),(False,True),('10-20%','10-50%')):
            s=g[(g.width>=width-1e-9)&(g.pos<=.30)&(g.cross>=2)&(g.er<=.5)]
            if stable:s=s[s.drift<=.05+1e-9]
            if band=='10-20%':s=s[s.entry<.20]
            if (s.year==2014).sum()<30:continue
            rr=list(s.itertuples(index=False));ys=s.year.to_numpy(); win=s.won.to_numpy();p=s.entry.to_numpy()
            for delta,wait in product((.02,.03,.05),(1,2)):
                ii=[confirm(r,delta,wait) for r in rr]
                for target,stop,mode in product((.10,.20,.25,'mid','high'),(.05,.10,'range',0),('capped','observed')):
                    base=np.array([trade(r.entry,r.future,r.won,r.low,r.high,target,stop,a.cost,mode) for r in rr]);delay=np.full(len(rr),np.nan);dh=delay.copy()
                    for k,(r,j) in enumerate(zip(rr,ii)):
                        if j is None or not np.isfinite(base[k]):continue
                        q=r.future[j];delay[k]=trade(q,r.future[j+1:],r.won,r.low,r.high,target,stop,a.cost,mode);dh[k]=r.won/(q+a.cost)-1
                    rec=dict(window=window,stage=stage,width=width,stable=stable,band=band,target=target,stop=stop,recovery=delta,wait=wait,mode=mode,cost=a.cost)
                    for y in (2014,2015):
                        m=(ys==y)&np.isfinite(base);t=m&np.isfinite(delay);n=m.sum();k=t.sum()
                        rec.update({f'n_{y}':n,f'confirmed_{y}':k,f'base_roi_{y}':base[m].mean() if n else np.nan,f'wait_roi_{y}':delay[t].mean() if k else np.nan,f'wait_per_setup_{y}':delay[t].sum()/n if n else np.nan,f'paired_base_{y}':base[t].mean() if k else np.nan,f'wait_hold_{y}':dh[t].mean() if k else np.nan,f'base_hold_{y}':(win[m]/(p[m]+a.cost)-1).mean() if n else np.nan})
                    if rec['confirmed_2014']>=10:rows.append(rec)
    r=pd.DataFrame(rows);r.to_csv(out/'strategies.csv',index=False)
    if r.empty:print('No strategies meet training sample threshold.');return
    eligible=r[r.confirmed_2014>=30].copy();best=eligible.sort_values('wait_per_setup_2014',ascending=False).drop_duplicates('mode');best.to_csv(out/'selected_2014.csv',index=False)
    cols=['stage','window','width','stable','band','target','stop','recovery','wait','mode','n_2014','confirmed_2014','n_2015','confirmed_2015','base_roi_2015','wait_roi_2015','wait_per_setup_2015','paired_base_2015','wait_hold_2015']
    print(f'{len(r):,} scenarios with >=10 training confirmations; {len(eligible):,} with >=30')
    print(best[cols].to_string(index=False));print('Model probability proxy only, not actual executable prices. 2015 was previously explored.')
if __name__=='__main__':main()
