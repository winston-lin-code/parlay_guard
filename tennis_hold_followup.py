"""Frozen-rule follow-up on modeled probabilities, not market quotes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tennis_range_lab import STAGES, features


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default='tennis_elo_results/holdout_predictions.csv')
    ap.add_argument('--out',default='tennis_hold_followup_results')
    args=ap.parse_args()
    cols=['match','date','stage','tour','won','model','prediction','sets_diff','games_diff']
    pieces=[]
    for c in pd.read_csv(args.input,usecols=cols,chunksize=200000):
        m=((c.model=='market_plus_score')&(c.stage!='prematch'))|((c.stage=='prematch')&(c.model=='market_baseline'))
        pieces.append(c.loc[m].copy())
    d=pd.concat(pieces,ignore_index=True)
    assert not d.duplicated(['match','stage']).any()
    assert d.prediction.between(0,1).all() and d.won.isin([0,1]).all()
    assert d.groupby('match').won.nunique().max()==1
    d['date']=pd.to_datetime(d.date);d['year']=d.date.dt.year
    d['first']=d.match.map(d[d.stage=='S2_start'].set_index('match').sets_diff)
    h=d[d.stage.isin(STAGES)].copy();h['order']=h.stage.map(dict(zip(STAGES,range(len(STAGES)))))
    h=h.sort_values(['match','order']);p=h.prediction.to_numpy();ids=h.match.to_numpy();cross={};combined={}
    for i in np.flatnonzero(h.stage.eq('S2_after_6_games').to_numpy()):
        if i>=3 and ids[i-3]==ids[i]:cross[h.index[i]]=features(p[i-3:i+1])[-1]
        if i>=4 and ids[i-4]==ids[i]:
            width,er,rev,pos,cr=features(p[i-4:i+1]);combined[h.index[i]]=width>=.10-1e-9 and cr>=2 and er<=.5+1e-9 and pos<=.5+1e-9
    d['cross4']=pd.Series(cross);d['combined5']=pd.Series(combined,dtype=bool).reindex(d.index,fill_value=False)
    pr=d.prediction;s2=d.stage.eq('S2_after_6_games');wta=d.tour.eq('WTA');s1=d.stage.eq('S1_lead_or_trail_3_1');lost=d['first'].eq(-1);wide=pr.ge(.1)&pr.lt(.5);narrow=pr.ge(.1)&pr.lt(.2);cr=d.cross4.ge(2)
    rules={'WTA_S1_3-1_or_1-3':wta&s1,'WTA_S1_dog_3-1':wta&s1&d.games_diff.eq(2),'WTA_S1_dog_1-3':wta&s1&d.games_diff.eq(-2),'WTA_S1_3-1_or_1-3_p10-20':wta&s1&narrow,'S2_6_lost_S1_p10-20':s2&lost&narrow,'S2_6_p10-50_cross2':s2&wide&cr,'S2_6_p10-20_cross2':s2&narrow&cr,'S2_6_lost_S1_p10-50_cross2':s2&lost&wide&cr,'S2_6_lost_S1_p10-20_cross2':s2&lost&narrow&cr,'S2_6_p10-50_cross2_combined':s2&wide&d.combined5}
    for k in (4,5,6):
        for tour in ('ALL','WTA','ATP'):
            rules[f'{tour}_S3_{k}-{k}']=d.stage.eq(f'S3_tied_{k}_{k}') & (True if tour=='ALL' else d.tour.eq(tour))
    annual=[];monthly=[]
    for name,mask in rules.items():
        g=d.loc[mask & pr.gt(0)&pr.lt(.98)].sort_values(['date','match']).copy()
        assert not g.match.duplicated().any(),name
        for cost in (0,.01,.02,.03):
            for year,z in g.groupby('year'):
                r=z.won.to_numpy()/(z.prediction.to_numpy()+cost)-1
                # Do not change the sample across costs; flag impossible modeled prices.
                if (z.prediction+cost>=1).any():continue
                daily=pd.Series(r,index=z.date).groupby(level=0).sum();cum=np.r_[0,daily.cumsum().to_numpy()]
                streak=mx=0
                for ret in r:streak=streak+1 if ret<0 else 0;mx=max(mx,streak)
                se=r.std(ddof=1)/np.sqrt(len(r)) if len(r)>1 else np.nan
                month=pd.DataFrame({'ret':r,'month':z.date.dt.to_period('M').astype(str).to_numpy()}).groupby('month').ret.agg(['size','mean','sum'])
                annual.append(dict(rule=name,cost=cost,year=year,n=len(r),wins=int(z.won.sum()),win_rate=z.won.mean(),entry=z.prediction.mean(),roi=r.mean(),ci_low=r.mean()-1.96*se,ci_high=r.mean()+1.96*se,daily_drawdown=max(np.maximum.accumulate(cum)-cum),loss_streak=mx,positive_months=int((month['mean']>0).sum()),months=len(month)))
                for m,v in month.iterrows():monthly.append(dict(rule=name,cost=cost,month=m,n=int(v['size']),roi=v['mean'],pnl_units=v['sum']))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    a=pd.DataFrame(annual);a.to_csv(out/'annual.csv',index=False);pd.DataFrame(monthly).to_csv(out/'monthly.csv',index=False)
    print(f'{d.match.nunique():,} matches; {len(rules)} fixed rules; modeled-price proxy only.')
    print(a[a.cost.eq(.01)].to_string(index=False))
    print('2015 cost sensitivity:');print(a[a.year.eq(2015)].pivot(index='rule',columns='cost',values='roi').to_string())
    print('2015 is repeatedly explored, not untouched validation. Daily settlement P&L drawdown and arbitrary same-day losing streak; no portfolio or actual quote ROI.')

if __name__=='__main__':main()
