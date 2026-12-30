"""Read-only consistency checks for the frozen M3 sources. No model imports."""
from pathlib import Path
import pandas as pd
root=Path('results/p2')
v=root/'m2_strict_v2_20261230_1337'
cache=root/'m2_strict_v2_foldcache_20261230_1326'
grid=pd.read_csv(v/'strict_split_epochs.csv',parse_dates=['window_start'])
ref=pd.read_csv('results/activity_clock/time_map.csv',parse_dates=['window_1min','raw_window'])
meta=pd.read_csv(v/'strict_stream_meta.csv',parse_dates=['window_start'])
fold=pd.read_csv('configs/p2/m3_folds.csv',parse_dates=['window_start'])
keys=['session','window_start']
assert len(grid)==len(meta)==len(fold)==1481
m=grid.merge(meta,on=keys+['split'],validate='1:1').merge(fold,on=keys,validate='1:1')
assert len(m)==1481
total=shift=minutes=0
for session,z in m.groupby('session'):
 assert z.window_start.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()
 assert z.loc[z.split.ne(z.split.shift()),'reset'].all()
 file=z.file.unique().item()
 s=pd.read_csv(Path('datasets/raw/CICIDS2017/extracted/TrafficLabelling')/file,encoding='latin1',usecols=lambda k:k.strip()=='Timestamp',dtype=str,low_memory=False).iloc[:,0].dropna()
 t=pd.to_datetime(s,format='%d/%m/%Y %H:%M')
 assert t.dt.date.nunique()==1
 u=t.value_counts().sort_index()
 # Explicit source ranges for these five files only. Clock origin remains an assumption.
 offset=pd.Series(0,index=u.index)
 if session in ['FriDDoS','FriPortScan']:
  assert u.index.hour.max()<6
  offset[:]=12
 elif session in ['Tue','Wed','ThuAM']:
  assert not ((u.index.hour>=6)&(u.index.hour<8)).any()
  offset[u.index.hour<6]=12
 else: raise ValueError(session)
 corrected=u.index+pd.to_timedelta(offset.to_numpy(),unit='h')
 assert corrected.is_unique and set(corrected)==set(z.window_start)
 old=ref[ref.file==file]
 assert set(old.window_1min)==set(z.loc[z.scored,'window_start'])
 assert old.raw_window.map(dict(zip(u.index,corrected))).eq(old.window_1min).all()
 n=int((offset==12).sum())
 print(session,sorted(set(u.index.hour)),corrected.min(),corrected.max(),len(s),len(u),'shifted_windows',n,'outside_reference',n-int(old.offset_hours.eq(12).sum()))
 total+=len(s);shift+=n;minutes+=len(u)
assert total==1821190 and len(ref)==284 and ref.offset_hours.eq(12).sum()==99
print('timestamps',total,'minutes',minutes,'shifted',shift,'mapped_reference',len(ref),'extra_shifted',shift-99)
for f in ['fold_a','fold_b']:
 for part in ['fit','val']:
  g=pd.read_csv(cache/f'fold_{f}_graph_index_{part}.csv',parse_dates=['window_start'])
  j=g.merge(fold,on=keys,validate='1:1')
  assert len(j)==len(g) and j.fold.eq(f).eq(part=='val').all()
  assert g.target_order.is_unique
  a=g.sort_values('target_order')
  print(f,part,len(g),'backsteps_disk',int(g.window_start.diff().lt(pd.Timedelta(0)).sum()),'backsteps_target',int(a.window_start.diff().lt(pd.Timedelta(0)).sum()))
  assert a.window_start.is_monotonic_increasing
print('PASS for internal consistency only. No packet timestamps checked.')
