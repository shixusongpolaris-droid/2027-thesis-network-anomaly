"""Run with .venv/bin/python -B results/audit_108/verify.py from project root."""
from pathlib import Path
import json,collections
import pandas as pd
base=Path('results/p1/p1_v2_20m_20261230_0950')
logs=[json.loads(l) for l in (base/'window_log.jsonl').read_text().splitlines()]
for width in (15,60):
 rows=[r for r in logs if r['width_s']==width and 1798595400<=r['start_at']<1798596600]
 assert sorted(r['start_at'] for r in rows)==list(range(1798595400,1798596600,width))
 print(width,collections.Counter((r['status'],r['flow_count']>0,r['alert']) for r in rows))
print('display log rows',len((base/'display_log.jsonl').read_text().splitlines()))
r=pd.read_csv('results/activity_clock/activity/rows.csv.gz')
g=pd.read_csv('results/p2/m2_history_20261230_1023/split_epochs.csv',parse_dates=['window_start'])
out=[]
for f,d in r.groupby('file'):
 a=pd.read_csv('datasets/raw/CICIDS2017/extracted/TrafficLabelling/'+f,encoding='latin1',low_memory=False,usecols=lambda x:x.strip() in ['Flow Duration','Timestamp'],dtype=str)
 a.columns=a.columns.str.strip()
 a=a.iloc[d.record.values-2].reset_index(drop=True)
 assert (a.Timestamp.values==d.Timestamp.values).all()
 t=pd.to_datetime(a.Timestamp,format='mixed',dayfirst=True)
 t+=pd.to_timedelta((t.dt.hour<6).astype(int)*12,unit='h')
 assert (t.dt.floor('min').values==pd.to_datetime(d.window_1min).values).all()
 b=t+pd.to_timedelta(pd.to_numeric(a['Flow Duration']).clip(lower=0),unit='us')
 w=(b-pd.Timedelta(1,'ns')).dt.floor('min').clip(lower=t.dt.floor('min'))
 s=g[g.session=={'Tu':'Tue','We':'Wed','Th':'ThuAM','Fr':'FriDDoS' if 'DDos' in f else 'FriPortScan'}[f[:2]]].set_index('window_start').split_epoch
 print(f,len(t),'nonzero seconds',int((t.dt.second!=0).sum()),'example',a.Timestamp.iloc[0])
 out.append(pd.DataFrame({'start':d.split.values,'available':w.map(s).fillna('pending')}))
x=pd.concat(out,ignore_index=True)
print(pd.crosstab(x.start,x.available))
print('matching display receipts',sum(1 for l in (base/'display_log.jsonl').read_text().splitlines() if (j:=json.loads(l))['run_id']==base.name and 1798595400<=j['start_at']<1798596600))
fit=json.loads(Path('results/p2/m2_history_20261230_1023/fit_scope.json').read_text())
def find_fit(obj):
 if isinstance(obj,dict):
  for k,v in obj.items():
   if k=='online_full_nolabel': print('online fit n',v['n_flows'])
   find_fit(v)
find_fit(fit)
