"""Noncommercial historical tennis research, no order APIs.
Point data: Jeff Sackmann / Tennis Abstract (CC BY-NC-SA 4.0), mirror:
https://github.com/5ky9uy/tennis-pt-by-point-generic
Odds: https://www.tennis-data.co.uk/data.php
"""
import argparse, collections, io, math, pathlib, re, unicodedata
import pandas as pd
import requests

ROOT='https://raw.githubusercontent.com/5ky9uy/tennis-pt-by-point-generic/master/'
BUCKETS=[0,.1,.2,.3,.35,.4,.45,.50000001]

def get(url, cache):
    if cache.exists(): return cache.read_bytes()
    r=requests.get(url,timeout=90); r.raise_for_status()
    cache.write_bytes(r.content); return r.content

def normalize(s):
    return re.sub('[^a-z0-9 ]','',unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower().replace('-',' ')).strip()

def name_keys(s):
    t=normalize(s).split()
    if len(t)<2: return set()
    # Tennis-Data names are surname + initial(s); PBP typically full names.
    return {(' '.join(t[:-1]),t[-1][0]),(' '.join(t[1:]),t[0][0]),(t[-1],t[0][0]),(t[0],t[-1][0])}

def valid_game(a,b,target): return max(a,b)>=target and abs(a-b)>=2

def complete_set(a,b): return (max(a,b)==6 and min(a,b)<=4) or (max(a,b)==7 and min(a,b) in (5,6))

def parse_pbp(pbp):
    """Server indices 0/1; slash toggles serve in TB. Reject malformed matches."""
    server=0; sets=[]; wins=[0,0]
    for part in str(pbp).upper().strip('.;').split('.'):
        if max(wins)==2: raise ValueError('extra set')
        games=[0,0]; out=[]
        for token in part.strip(';').split(';'):
            if complete_set(*games): raise ValueError('extra game')
            tb=games==[6,6]; points=[0,0]; events=[]; s=server
            for ch in token:
                if ch=='/':
                    if not tb: raise ValueError('slash outside TB')
                    s=1-s; continue
                if ch not in 'SRAD': raise ValueError('unknown point')
                if valid_game(*points,7 if tb else 4): raise ValueError('extra point')
                if tb:
                    k=sum(points); expected=server if k==0 or ((k-1)//2)%2==1 else 1-server
                    if s!=expected: raise ValueError('TB serve sequence')
                w=s if ch in 'SA' else 1-s
                points[w]+=1; events.append((s,w))
            if not valid_game(*points,7 if tb else 4): raise ValueError('incomplete game')
            w=int(points[1]>points[0]); games[w]+=1
            out.append((server,w,tb,events,tuple(games))); server=1-server
        if not complete_set(*games): raise ValueError('incomplete set')
        wins[int(games[1]>games[0])]+=1; sets.append(out)
    if max(wins)!=2 or len(sets) not in (2,3): raise ValueError('not completed BO3')
    return sets,int(wins[1]>wins[0])

def scores(sets,winner):
    return tuple((s[-1][-1][winner],s[-1][-1][1-winner]) for s in sets)

def odds_pair(row):
    for prefix in ('PS','B365','Avg'):
        try:
            w,l=float(row[prefix+'W']),float(row[prefix+'L'])
            if math.isfinite(w) and math.isfinite(l) and min(w,l)>1:
                return (1/w)/(1/w+1/l),prefix
        except (ValueError,TypeError,KeyError): pass
    return None

def odds_index(df):
    index=collections.defaultdict(list)
    for row in df.to_dict('records'):
        try:
            if float(row['Best of'])!=3 or str(row.get('Comment','Completed')).lower()!='completed': continue
            date=parse_date(row['Date']); p=odds_pair(row)
            if pd.isna(date) or p is None: continue
            date=date.normalize()
            pairs=[]
            for k in range(1,4):
                a,b=row.get('W'+str(k)),row.get('L'+str(k))
                if pd.isna(a) or pd.isna(b): break
                pairs.append((int(a),int(b)))
            if len(pairs)<2 or any(not complete_set(*x) for x in pairs): continue
            wk,lk=name_keys(row['Winner']),name_keys(row['Loser'])
            index[date].append((wk,lk,tuple(pairs),p,row.get('Surface','unknown')))
        except (ValueError,TypeError,KeyError): continue
    return index

def parse_date(value):
    text=str(value).strip()
    if re.match(r'^\d{4}-\d{2}-\d{2}',text):
        return pd.to_datetime(text,errors='coerce')
    return pd.to_datetime(text,dayfirst=True,errors='coerce')

def match_odds(row,sets,winner,index):
    date=parse_date(row['date'])
    if pd.isna(date): return None
    names=[name_keys(row['server1']),name_keys(row['server2'])]
    sc=scores(sets,winner); hits=[]
    for delta in (0,-1,1):
        for wk,lk,score,p,surface in index.get(date.normalize()+pd.Timedelta(days=delta),[]):
            if sc==score and names[winner]&wk and names[1-winner]&lk: hits.append((p,surface))
    if len(hits)!=1: return None
    (p,source),surface=hits[0]
    return (p if winner==0 else 1-p),source,surface

def signals(sets,dog):
    # Each signal is emitted at the first qualifying, nonterminal checkpoint.
    # S2 and S3 are also split by the result of the preceding set(s).
    result={}; opp=1-dog
    first_set_won=None; first_set_points=None; first_set_tiebreak_loss=False
    def emit(signal, stage):
        result.setdefault((signal,stage),j)
        if stage=='S2' and first_set_won is not None:
            result.setdefault((signal, 'S2_after_S1_win' if first_set_won else 'S2_after_S1_loss'),j)
        if stage=='S3' and first_set_won is not None:
            result.setdefault((signal, 'S3_after_S2_loss' if first_set_won else 'S3_after_S2_win'),j)
    for i,games in enumerate(sets):
        stage=f'S{i+1}'; first_break=None; net=0; was_down=False
        first_break_wait=False; first_break_held=False; recovered=False; ret_streak=0
        total=[0,0]; serve_w=[0,0]; serve_n=[0,0]
        for j,(server,w,tb,points,score) in enumerate(games,1):
            for s,p in points:
                total[p]+=1; serve_n[s]+=1; serve_w[s]+=int(s==p)
            # A completed set is a different checkpoint. Do not mix with live games.
            if j==len(games):
                continue
            if not tb:
                if first_break_wait and server==dog:
                    first_break_held=(w==dog)
                    first_break_wait=False
                    if first_break_held:
                        emit('breaks_first_and_holds_next',stage)
                    else:
                        emit('breaks_first_then_broken',stage)
                if server!=w:
                    if first_break is None:
                        first_break=w
                        if w==dog:
                            first_break_wait=True
                            emit('breaks_first',stage)
                    net+=1 if w==dog else -1
                    if net<0: was_down=True
                    if was_down and net==0 and not recovered:
                        recovered=True
                        emit('recovers_break_deficit',stage)
                        if serve_n[opp]>=8 and serve_n[dog]>=8:
                            if (1-serve_w[opp]/serve_n[opp])>(1-serve_w[dog]/serve_n[dog]):
                                emit('recovers_break_and_return_edge',stage)
                if server==opp:
                    ret_streak=ret_streak+1 if w==dog else 0
                    if ret_streak>=2:
                        emit('two_consecutive_return_games',stage)
            a,b=score[dog],score[opp]
            if i==0 and (a,b) in ((3,1),(4,2),(5,3)):
                emit(f'leads_{a}-{b}',stage)
                if net>0: emit(f'leads_{a}-{b}_net_break',stage)
            if j not in (4,6,8) or min(serve_n)<8 or tb:
                continue
            emit(f'baseline_after_{j}_games',stage)
            point_lead=total[dog]>total[opp]
            edge=serve_w[dog]/serve_n[dog]-serve_w[opp]/serve_n[opp]
            if point_lead: emit(f'point_lead_after_{j}_games',stage)
            if first_break==dog and point_lead and net>0:
                emit(f'first_break_net_lead_and_points_after_{j}',stage)
            if first_break_held and net>0 and point_lead:
                emit(f'first_break_hold_and_points_after_{j}',stage)
            if point_lead and a<b:
                emit(f'point_lead_while_trailing_games_after_{j}',stage)
            if point_lead and a==b:
                emit(f'point_lead_while_tied_games_after_{j}',stage)
            if recovered and net>=0 and point_lead:
                emit(f'recovered_break_and_point_lead_after_{j}',stage)
            for threshold in (.05,.10,.15):
                pp=int(threshold*100)
                if edge+1e-12>=threshold:
                    emit(f'serve_edge_{pp}pp_after_{j}',stage)
                    if point_lead: emit(f'point_lead_and_serve_edge_{pp}pp_after_{j}',stage)
                    if a==b: emit(f'tied_games_and_serve_edge_{pp}pp_after_{j}',stage)
                    if first_break_held and net>0:
                        emit(f'first_break_hold_and_serve_edge_{pp}pp_after_{j}',stage)
            if i==1 and first_set_won is False and point_lead:
                emit(f'lost_S1_leads_S2_points_after_{j}',stage)
                if first_set_points is not None and first_set_points+total[dog]-total[opp]>0:
                    emit(f'lost_S1_leads_match_points_after_{j}',stage)
                if first_set_tiebreak_loss:
                    emit(f'lost_S1_tiebreak_leads_S2_points_after_{j}',stage)
        if i==0:
            a,b=games[-1][-1][dog],games[-1][-1][opp]
            first_set_won=a>b
            first_set_points=total[dog]-total[opp]
            first_set_tiebreak_loss=(a,b)==(6,7)
            emit('wins_set1' if first_set_won else 'loses_set1','S2_start')
            if first_set_tiebreak_loss: emit('loses_set1_tiebreak','S2_start')
            if not first_set_won and first_set_points>0: emit('loses_set1_wins_more_points','S2_start')
            if not first_set_won and first_set_points==0: emit('loses_set1_equal_points','S2_start')
            if min(serve_n)>0:
                edge=serve_w[dog]/serve_n[dog]-serve_w[opp]/serve_n[opp]
                for threshold in (.05,.10,.15):
                    if edge+1e-12>=threshold:
                        pp=int(threshold*100)
                        emit(f'serve_edge_{pp}pp_set1','S2_start')
                        emit(f"{'wins' if first_set_won else 'loses'}_S1_and_serve_edge_{pp}pp",'S2_start')
    return result

def bucket(p):
    return next(f'{int(a*100)}-{round(b*100)}%' for a,b in zip(BUCKETS,BUCKETS[1:]) if a<=p<b)

def ci(w,n):
    z=1.96;p=w/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return c-r,c+r

def summarize(df,keys):
    rows=[]
    for key,g in df.groupby(keys):
        n=len(g);w=int(g.won.sum());lo,hi=ci(w,n)
        if not isinstance(key,tuple): key=(key,)
        rows.append(dict(zip(keys,key))|dict(n=n,wins=w,win_rate=w/n,ci_low=lo,ci_high=hi,mean_p=g.p.mean(),delta_vs_prematch=w/n-g.p.mean()))
    return pd.DataFrame(rows,columns=keys+['n','wins','win_rate','ci_low','ci_high','mean_p','delta_vs_prematch'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default='tennis_combined_results');ap.add_argument('--cache',default='tennis_break_cache')
    ap.add_argument('--pbp',nargs='*',help='Optional local Sackmann-format CSVs (with tour, date, winner, server1, server2, pbp)')
    ap.add_argument('--odds',nargs='*',help='Optional local Tennis-Data-format XLS/XLSX/CSV files with tour column or ATP/WTA in filename')
    ap.add_argument('--start',type=int,default=2012);ap.add_argument('--end',type=int,default=2015);ap.add_argument('--holdout',type=int,default=2014)
    args=ap.parse_args(); out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True);cache=pathlib.Path(args.cache);cache.mkdir(parents=True,exist_ok=True)
    frames=[]
    if args.pbp:
        frames=[pd.read_csv(x) for x in args.pbp]
    else:
        for tour in ('atp','wta'):
            for era in ('archive','current'):
                f=f'pbp_matches_{tour}_main_{era}.csv';frames.append(pd.read_csv(io.BytesIO(get(ROOT+f,cache/f))))
    pbp=pd.concat(frames,ignore_index=True)
    odds=collections.defaultdict(list)
    if args.odds:
        for file in args.odds:
            path=pathlib.Path(file);df=pd.read_csv(path, low_memory=False) if path.suffix.lower()=='.csv' else pd.read_excel(path)
            if 'tour' in df:
                for tour,g in df.groupby(df.tour.str.upper()): odds[tour].append(g)
            else:
                tour='WTA' if 'wta' in path.name.lower() else 'ATP' if 'atp' in path.name.lower() else None
                if not tour: raise ValueError('Put ATP or WTA in local odds filename or add tour column')
                odds[tour].append(df)
    else:
        for tour in ('ATP','WTA'):
            for year in range(args.start,args.end+1):
                last=None
                for ext in ('xlsx','xls'):
                    try:
                        folder=str(year)+('w' if tour=='WTA' else '');url=f'https://www.tennis-data.co.uk/{folder}/{year}.{ext}'
                        data=get(url,cache/f'{tour}_{year}.{ext}'); df=pd.read_excel(io.BytesIO(data));odds[tour].append(df);last=None;break
                    except Exception as exc: last=exc
                if last: print(f'Could not load {tour} {year}: {last}',flush=True)
    indexes={tour:odds_index(pd.concat(fs,ignore_index=True)) for tour,fs in odds.items() if fs}
    stats=collections.Counter(); rows=[]; seen=set()
    for row in pbp.to_dict('records'):
        tour=str(row.get('tour','')).upper();date=parse_date(row.get('date'))
        if tour not in indexes or pd.isna(date) or not args.start<=date.year<=args.end: continue
        stats['eligible_pbp']+=1
        try:
            sets,winner=parse_pbp(row['pbp'])
            if int(row['winner'])-1!=winner: raise ValueError('winner mismatch')
        except (ValueError,TypeError,KeyError): stats['invalid_or_non_bo3']+=1;continue
        matched=match_odds(row,sets,winner,indexes[tour])
        if not matched: stats['unmatched_or_ambiguous_odds']+=1;continue
        p1,source,surface=matched
        if abs(p1-.5)<1e-10: continue
        dog=int(p1>.5); p=min(p1,1-p1)
        key=(tour,date.date(),tuple(sorted((normalize(row['server1']),normalize(row['server2'])))))
        if key in seen: stats['duplicate']+=1;continue
        seen.add(key);stats['matched']+=1
        base=dict(match=str(key),year=date.year,split='train' if date.year<args.holdout else 'test',tour=tour,surface=surface,source=source,p=p,bucket=bucket(p),won=int(dog==winner))
        rows.append(base|dict(signal='baseline',stage='prematch'))
        for (sig,stage),game in signals(sets,dog).items(): rows.append(base|dict(signal=sig,stage=stage,game_index=game))
    print('Audit:',dict(stats));pd.DataFrame([stats]).to_csv(out/'audit.csv',index=False)
    if not rows: raise SystemExit('No joined matches. Check dates, names, odds files and parser coverage.')
    df=pd.DataFrame(rows);df.to_csv(out/'observations.csv',index=False)
    keys=['signal','stage','bucket']; all_rows=summarize(df,['split']+keys);all_rows.to_csv(out/'all_rules.csv',index=False)
    summarize(df,['split','tour']+keys).to_csv(out/'by_tour.csv',index=False)
    summarize(df,['split']+keys+['surface']).to_csv(out/'by_surface.csv',index=False)
    tr=all_rows[all_rows.split=='train'].drop(columns='split');te=all_rows[all_rows.split=='test'].drop(columns='split')
    # Select only on training: minimum n and positive gap from original odds.
    shortlist=tr[(tr.n>=50)&(tr.delta_vs_prematch>0.05)].merge(te,on=keys,suffixes=('_train','_test'),how='left')
    shortlist=shortlist.sort_values(['n_train','delta_vs_prematch_train'],ascending=False)
    shortlist.to_csv(out/'holdout.csv',index=False)
    # Fixed-game checkpoints have a directly comparable stage/bucket risk set.
    fixed=all_rows.copy()
    fixed['game_count']=pd.to_numeric(fixed.signal.str.extract(r'(?:after_|after_)([468])(?:_games)?$')[0],errors='coerce')
    baseline=fixed[fixed.signal.str.startswith('baseline_after_')][['split','stage','bucket','game_count','n','win_rate']].rename(columns={'n':'checkpoint_n','win_rate':'checkpoint_win_rate'})
    fixed=fixed[fixed.game_count.notna()].merge(baseline,on=['split','stage','bucket','game_count'],how='left')
    fixed['delta_vs_checkpoint']=fixed.win_rate-fixed.checkpoint_win_rate
    fixed.to_csv(out/'checkpoint_comparison.csv',index=False)
    # Also compare the actual first-break cohort with the subset holding next serve.
    # A first-break at the end of a set cannot have a following serve in that set.
    hold=all_rows[all_rows.signal.isin(['breaks_first_and_holds_next','breaks_first_then_broken'])]
    hold.to_csv(out/'first_break_followup.csv',index=False)

    print(shortlist[keys+['n_train','win_rate_train','n_test','win_rate_test','ci_low_test','ci_high_test']].head(40).to_string(index=False))
    print('Research only: no live odds, no realized ROI. Older archive may not transfer to modern ITF/ATP/WTA.')

if __name__=='__main__':main()
