"""Independent raw-to-key and graph coverage check. Run from project root."""
import pandas as pd
from pathlib import Path
d=Path('results/p2/m2_strict_v2_20261230_1337')
r=pd.read_csv('results/activity_clock/activity/rows.csv.gz')
grid=pd.read_csv(d/'strict_split_epochs.csv',parse_dates=['window_start'])
graph=pd.read_csv(d/'target_window_graphs.csv',parse_dates=['window_start'])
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
 sub["session"]=grid[grid.file==f].session.iloc[0]; sub["start"]=t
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
import numpy as np
def equal(a,b,k):
 assert not a.duplicated(k).any() and not b.duplicated(k).any()
 assert len(a)==len(b)==len(a[k].merge(b[k],on=k,validate='1:1'))
for us in ['0','30000000','59999999']:
 a=x[x['keep'+us]]
 print(us,'windows',a.groupby('split')[us].nunique().to_dict())
g=graph.rename(columns={'window_start':'avail_window','epoch':'split_start'})
w=['session','avail_window','split_start']
equal(s.groupby(w).size().reset_index(name='n_supervised'),g,w+['n_supervised'])
for f in ['supervised_nodes','prediction_key_manifest']:
 a=pd.read_csv(d/(f+'.csv.gz'),parse_dates=['avail_window']).rename(columns={'split':'split_start'})
 equal(s,a,keys+['session','row_id'])
 assert a.y.eq(a.y_graph).all() and not a.duplicated(w+['node_index']).any()
 assert a.node_index.between(0,a.n_window_nodes-1).all()
 assert len(a.merge(g,on=w+['graph_fingerprint'],validate='m:1'))==len(a)
 print(f,len(a),'matched',len(g),'graphs')
v1=np.load(d.parent/'m2_strict_20261230_1127/fit_stats.npz')
v2=np.load(d/'fit_stats_v2.npz')
for k in v2.files:
 if k.startswith(('flow_','temporal_')): assert np.array_equal(v1[k],v2[k]),k
for k in ['host','service']:
 assert g[g.split_start=='train']['n_'+k+'s'].sum()==v2[k+'_n']
 print(k,v1[k+'_n'],v2[k+'_n'],'mean change',v2[k+'_mean']-v1[k+'_mean'])
ft=pd.read_csv('configs/p2/m3_folds.csv',parse_dates=['window_start'])
cache=d.parent/'m2_strict_v2_foldcache_20261230_1326'
equal(ft,pd.read_csv(cache/'fold_table.csv',parse_dates=['window_start']),['session','window_start','fold'])
for col in ['start','0']:
 x=x.merge(ft[['session','window_start','fold']].rename(columns={'window_start':col,'fold':'fold'+col}),on=['session',col],how='left',validate='m:1')
b=x[x.foldstart==x.fold0].rename(columns={'fold0':'fold','0':'avail_window'})
k=['session','record','fold','avail_window','y']
for f in [cache/'oof_supervised_manifest.csv.gz',d.parent/'m3_20261230_1400/prepared/oof_manifest.csv.gz']:
 a=pd.read_csv(f,parse_dates=['avail_window'])
 equal(b,a,k)
 print(f,len(a),'exact match')
print(pd.crosstab(b.fold,b.y))
print('OOF activity',pd.crosstab(a.activity,a.fold))
