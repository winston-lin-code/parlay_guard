"""Paper research on sparse modeled probabilities, NOT actual market quotes."""
import argparse
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

STAGES=['prematch','S1_after_4_games','S1_after_6_games','S1_after_8_games','S2_start','S2_after_4_games','S2_after_6_games','S2_after_8_games','S3_start','S3_after_4_games','S3_after_6_games','S3_after_8_games']
ENTRIES=['S2_after_4_games','S2_after_6_games','S3_after_4_games','S3_after_6_games']

def load(path, model):
    cols=['match','date','stage','won','market','model','prediction','sets_diff','tour']
    parts=[]
    for chunk in pd.read_csv(path,usecols=cols,chunksize=200000):
        parts.append(chunk.loc[(chunk.model==model)&chunk.stage.isin(STAGES)].copy())
    d=pd.concat(parts,ignore_index=True)
    if d.duplicated(['match','stage']).any():raise ValueError('duplicate match/stage')
    if not d.prediction.between(0,1).all():raise ValueError('invalid prediction')
    if not d.won.isin([0,1]).all():raise ValueError('invalid outcome')
    d['year']=pd.to_datetime(d.date).dt.year
    d['order']=d.stage.map(dict(zip(STAGES,range(len(STAGES)))))
    return d.sort_values(['match','order'])

def features(p):
    d=np.diff(p); total=np.abs(d).sum(); width=max(p)-min(p)
    # Count reversals of consecutive meaningful observed moves, ignoring <3pp changes.
    signs=np.sign(d[np.abs(d)>=.03-1e-9]); reversals=int(np.sum(signs[1:]!=signs[:-1]))
    mid=(max(p)+min(p))/2; side=np.sign(p-mid); side=side[side!=0]
    return width, abs(p[-1]-p[0])/total if total else 1., reversals, (p[-1]-min(p))/width if width else 1.,int(np.sum(side[1:]!=side[:-1]))

def build(d, window):
    records=[]
    for match,g in d.groupby('match',sort=False):
        p=g.prediction.to_numpy(); stages=g.stage.tolist(); won=int(g.won.iloc[0]);
        for i,stage in enumerate(stages):
            if stage not in ENTRIES or i+1<window or not .10<=p[i]<.50:continue
            a=g.iloc[i]; past=p[i-window+1:i+1]; width,er,rev,pos,cross=features(past)
            nextstage=stage.replace('_4_','_6_') if '_4_' in stage else stage.replace('_6_','_8_')
            delta=abs(p[stages.index(nextstage)]-p[i]) if nextstage in stages else np.nan
            records.append(dict(match=match,year=a.year,stage=stage,tour=a.tour,sets_diff=a.sets_diff,entry=p[i],width=width,er=er,rev=rev,pos=pos,cross=cross,high=max(past),low=min(past),future=p[i+1:],won=won,next2=delta))
    return pd.DataFrame(records)

def simulate(r,tp,sl,cost,mode):
    p=r.entry; upper=(r.high if tp=='high' else (r.high+r.low)/2 if tp=='mid' else p+float(tp)); lower=p-sl if sl else -1
    if upper<=p or upper>1 or (sl and lower<=0):return None
    paid=p+cost
    if paid>=1:return None
    for q in r.future:
        if q>=upper:
            proceeds=max(0,(upper if mode=='capped' else q)-cost);return proceeds/paid-1,'tp'
        if sl and q<=lower:
            return max(0,q-cost)/paid-1,'sl'
    return r.won/paid-1,'settle'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',default='tennis_elo_results/holdout_predictions.csv');ap.add_argument('--out',default='tennis_range_results');ap.add_argument('--model',default='market_plus_score');ap.add_argument('--cost',type=float,default=.01);ap.add_argument('--min-train',type=int,default=100);args=ap.parse_args()
    if not 0<=args.cost<.1:ap.error('cost must be in dollars, >=0 and <.1')
    d=load(args.input,args.model); print(f'{len(d):,} selected observations; {d.match.nunique():,} matches',flush=True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True); summary=[]; movement=[]
    for window in (4,5):
        df=build(d,window);print(f'Window {window}: {len(df):,} candidate entries',flush=True)
        for stage,g in df.groupby('stage'):
            # Restrict comparisons to same stage, history length and entry price band.
            for band,subset in [('10-20%',g[g.entry<.2]),('20-50%',g[g.entry>=.2]),('10-50%',g)]:
                if subset.empty:continue
                filters={'baseline':np.ones(len(subset),bool)}
                for w in (.10,.15,.20):filters[f'range_{w:.2f}']=subset.width>=w
                filters['reversals_2']=subset.rev>=2
                filters['crossings_2']=subset.cross>=2
                for w,er in product((.10,.15,.20),(.3,.5)):
                    label=f'combined_{w:.2f}_er{er}'
                    filters[label]=(subset.width>=w)&(subset.rev>=2)&(subset.er<=er)
                    filters[label+'_near_low']=filters[label]&(subset.pos<=.35)
                # Precompute all outcomes once per group; adaptive targets only for filtered ranges.
                for filt,mask in filters.items():
                    s=subset.loc[mask]
                    for year,y in s.groupby('year'):
                        valid=y.next2.notna();movement.append(dict(window=window,stage=stage,band=band,filter=filt,year=year,n=len(y),next2_n=valid.sum(),next2_swing_10=(y.loc[valid,'next2']>=.10).mean(),next2_swing_20=(y.loc[valid,'next2']>=.20).mean()))
                    if (s.year==2014).sum()<args.min_train or (s.year==2015).sum()<30:continue
                    for tp,sl,mode in product((.10,.15,.20,.25,'high','mid'),(0,.05,.10),('capped','observed')):
                        result=[]
                        for r in s.itertuples(index=False):
                            z=simulate(r,tp,sl,args.cost,mode)
                            if z is not None:result.append((r.year,z[0],z[1],r.won/(r.entry+args.cost)-1))
                        if not result:continue
                        arr=pd.DataFrame(result,columns=['year','roi','exit','hold'])
                        rec=dict(window=window,stage=stage,band=band,filter=filt,tp=tp,sl=sl,mode=mode)
                        for year in (2014,2015):
                            a=arr[arr.year==year]; suffix=str(year); rec.update({f'n_{suffix}':len(a),f'roi_{suffix}':a.roi.mean(),f'hold_{suffix}':a.hold.mean(),f'tp_rate_{suffix}':(a.exit=='tp').mean(),f'sl_rate_{suffix}':(a.exit=='sl').mean()})
                        if rec['n_2014']>=args.min_train and rec['n_2015']>=30:summary.append(rec)
    s=pd.DataFrame(summary);s.to_csv(out/'strategies.csv',index=False);pd.DataFrame(movement).to_csv(out/'future_swings.csv',index=False)
    if s.empty:print('No eligible strategies');return
    keys=['window','stage','band','filter','mode'];best=s.sort_values('roi_2014',ascending=False).drop_duplicates(keys);best.to_csv(out/'selected_2014.csv',index=False)
    # Overall single best filtered and baseline rule picked on 2014, separately per execution model.
    selected=best.assign(filtered=best['filter']!='baseline').sort_values('roi_2014',ascending=False).drop_duplicates(['mode','filtered'])
    print(selected[['window','stage','band','filter','tp','sl','mode','n_2014','roi_2014','n_2015','roi_2015','hold_2015']].to_string(index=False));print('Proxy probabilities only; no actual market ROI. Each entry is a separate scenario, not a combined portfolio.')
if __name__=='__main__':main()
