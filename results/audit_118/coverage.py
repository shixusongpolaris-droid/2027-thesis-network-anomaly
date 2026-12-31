"""Recompute source-host recurrence from the five local CSVs and the fold calendar."""
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).parent
root=Path('results/p2')
grid=pd.read_csv('configs/p2/m3_folds.csv',parse_dates=['window_start'])
sources=pd.read_csv(root/'m2_strict_v2_20261230_1337/strict_split_epochs.csv').groupby('session').file.first()
targets=pd.read_csv(root/'m3_20261230_1400/prepared/oof_manifest.csv.gz',usecols=['session','record','fold','y','avail_window'],parse_dates=['avail_window'])
counts=[]; segments=[]
for ses,file in sources.items():
    sched=grid[grid.session==ses].sort_values('window_start').set_index('window_start')
    seg=(sched.fold.ne(sched.fold.shift())|sched.index.to_series().diff().ne(pd.Timedelta(minutes=1))).cumsum()
    data=pd.read_csv(Path('datasets/raw/CICIDS2017/extracted/TrafficLabelling')/file,encoding='latin1',low_memory=False,usecols=lambda c:c.strip() in ['Source IP','Timestamp','Flow Duration'])
    data.columns=data.columns.str.strip()
    data=data.dropna(subset=['Timestamp'])
    start=pd.to_datetime(data.Timestamp,format='%d/%m/%Y %H:%M')
    start=start.where(start>=sched.index.min(),start+pd.Timedelta(hours=12))
    assert set(start)==set(sched.index)
    avail=start+pd.to_timedelta(((data['Flow Duration']-1)//60000000).clip(lower=0),unit='min')
    d=pd.DataFrame(dict(rec=data.index+2,src=data['Source IP'].str.strip(),seg=avail.map(seg),time=avail))
    d=d.loc[d.seg==start.map(seg)].set_index('rec')
    lookup=targets[targets.session==ses].set_index('record')
    assert (d.loc[lookup.index,'time']==lookup.avail_window).all()
    assert (lookup.avail_window.map(sched.fold)==lookup.fold).all()
    obs=d[['seg','src','time']].drop_duplicates().sort_values('time')
    obs['gap']=obs.groupby(['seg','src']).time.diff()/pd.Timedelta(minutes=1)
    scored=lookup.join(d).merge(obs,on=['seg','src','time'],how='left',validate='many_to_one')
    for (fold,label),part in scored.groupby(['fold','y']):
        counts.append([fold,label,len(part),part.gap.isna().sum(),(part.gap>60).sum(),part.gap.between(1,60).sum()])
    for i,times in seg.groupby(seg):
        observed=d[d.seg==i].groupby('time').size()
        tar=pd.Index(scored.loc[scored.seg==i,'time'].unique())
        ctx=observed[~observed.index.isin(tar)]
        segments.append([ses,i,len(times),len(times)-len(observed),len(tar),len(ctx[ctx.index<tar.min()]),len(ctx[ctx.index<tar.max()]),len(ctx[ctx.index>tar.max()]),ctx[ctx.index<tar.max()].sum(),ctx[ctx.index>tar.max()].sum(),observed.sum()])
a=pd.DataFrame(counts,columns='fold label oof first_seen expired valid_memory'.split()).groupby(['fold','label']).sum()
b=pd.DataFrame(segments,columns='session segment grid empty targets before_first through_last after_last rows_through_last rows_after_last available'.split())
print(a);print(a.sum());print(b.iloc[:,2:].sum())
a.to_csv(out/'cold.csv');b.to_csv(out/'windows.csv',index=False)
assert list(a.sum())==[704192,16630,1510,686052]
assert len(b)==12 and list(b.iloc[:,2:8].sum())==[1481,1,301,517,528,651]
assert b.available.sum()==1820491
