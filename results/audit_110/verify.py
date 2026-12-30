"""Independent raw-to-key and graph coverage check. Run from project root."""
import pandas as pd
from pathlib import Path
d=Path('results/p2/m2_strict_20261230_1127')
r=pd.read_csv('results/activity_clock/activity/rows.csv.gz')
grid=pd.read_csv(d/'strict_split_epochs.csv',parse_dates=['window_start'])
graph=pd.read_csv(d/'graph_fingerprints.csv',parse_dates=['window_start'])
s=pd.read_csv(d/'strict_scored_keys.csv.gz',parse_dates=['avail_window','flow_start_window'])
parts=[]
for f,a in r.groupby('file'):
 raw=pd.read_csv(Path('datasets/raw/CICIDS2017/extracted/TrafficLabelling')/f,encoding='latin1',low_memory=False,usecols=lambda x:x.strip() in ['Flow Duration','Timestamp'],dtype=str)
 raw.columns=raw.columns.str.strip()
 raw=raw.iloc[a.record.values-2].reset_index(drop=True)
 assert (raw.Timestamp.values==a.Timestamp.values).all()
 t=pd.to_datetime(raw.Timestamp,format='mixed',dayfirst=True)
 t+=pd.to_timedelta((t.dt.hour<6).astype(int)*12,unit='h')
 assert (t.dt.floor('min').values==pd.to_datetime(a.window_1min).values).all()
 dur=pd.to_numeric(raw['Flow Duration']).clip(lower=0)
 epochs=grid[grid.file==f].set_index('window_start').epoch
 sub=a[['file','record','split','y']].reset_index(drop=True)
 for us in [0,30000000,59999999]:
  # First minute whose right boundary reaches the completion time
  w=t+pd.to_timedelta(((dur+us-1)//60000000).clip(lower=0),unit='min')
  sub[str(us)]=w
  sub['keep'+str(us)]=w.map(epochs).eq(sub.split)
 parts.append(sub)
x=pd.concat(parts,ignore_index=True)
for us in ['0','30000000','59999999']:
 print('offset_us',us,'moved',sum(x[us]!=x['0']),'kept',x[x['keep'+us]].split.value_counts().to_dict())
expected=x[x.keep0].rename(columns={'0':'avail_window','split':'split_start'})
keys=['file','record','avail_window','split_start','y']
assert len(expected)==len(s)==len(expected.merge(s,on=keys,validate='1:1'))
print('matched strict keys',len(s))
a=s.merge(graph,left_on=['session','avail_window'],right_on=['session','window_start'],how='left',validate='m:1')
m=a[a.epoch.isna()]
print('missing from fingerprinted graphs',len(m))
print(pd.crosstab(m.split_start,m.y))
print('missing windows',m.groupby('split_start').avail_window.nunique().to_dict())
print('required windows',s.groupby('split_start').avail_window.nunique().to_dict())
print('existing windows',graph.groupby('epoch').size().to_dict())
print('coverage by class')
print(pd.crosstab(a.split_start,a.y))
assert (a.dropna(subset=['epoch']).eval('epoch == split_start')).all()
import numpy as np
for name in ('fit_stats.npz','fold_fit_stats.npz'):
 a,b=[np.load(d.parent/('m2_strict_20261230_'+run)/name,allow_pickle=False) for run in ('1127','1135')]
 assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
 print('identical across strict runs',name,len(a.files))
for col in ['0','30000000','59999999']:
 kept=x[x['keep'+col]].copy()
 z=kept.merge(grid[['file','window_start','scored']],left_on=['file',col],right_on=['file','window_start'],validate='m:1')
 assert len(z)==len(kept)
 print('offset_us',col,'outside legacy window list',z[~z.scored].groupby('split').size().to_dict(),'unique required windows',z.drop_duplicates(['file',col]).groupby('split').size().to_dict())
