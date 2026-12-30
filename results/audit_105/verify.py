from pathlib import Path
import pandas as pd, hashlib,json
root=Path('results/p1')
run=root/'live15_30m_20261230_0647'
def read(name):
 return pd.DataFrame([json.loads(x) for x in (run/(name+'_log.jsonl')).read_text().splitlines() if x.strip() and 1798584360<=json.loads(x).get('start_at',0)<1798586160])
w,d,h=map(read,['window','display','health'])
out={}
for size,g in w.groupby('width_s'):
 assert sorted(g.start_at)==list(range(1798584360,1798586160,size))
 assert g.status.eq('ok').all() and g.flow_count.gt(0).all()
 dt=g.written_epoch_ms-g.end_at*1000
 assert (dt-g.end_to_written_ms).abs().max()<2
 a=d[d.width_s==size]
 out[str(size)]=dict(packets=int(g.packet_count.sum()),flows=int(g.flow_count.sum()),alerts=int(g.alert.sum()),late=int(g.late_count.sum()),windows=len(g),instances=g.instance_id.nunique(),written_ms=dt.quantile([.5,.95]).tolist(),visible=a[a.page_visible].start_at.nunique(),foreground=a[a.page_foreground].start_at.nunique())
assert w.groupby(['width_s',w.start_at//60]).packet_count.sum().unstack(0).nunique(axis=1).eq(1).all()
out['cpu']=pd.json_normalize(h.health)['cpu_percent'].describe().to_dict()
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
out['changed_from_102']=[p for p,x in json.load(open('results/audit_102/postfix.json')).items() if digest(p)!=x]
p=root/'p1_4_paired_20261230_0718'
a=pd.read_csv(p/'paired_events.csv').query("variant=='temporal' and seed!='ensemble'")
assert len(a)==36
for col in ['short','long']:
 delta=(pd.to_datetime(a[col+'_matched_window_end'])-pd.to_datetime(a.event_start)).dt.total_seconds()
 assert delta.equals(a[col+'_latency_s'])
out['paired']=a.groupby('alignment').agg({'event_id':'nunique','short_hit':'mean','long_hit':'mean','latency_diff_s':'mean'}).to_dict()
out['events']={}
for path in (root/'p1_3_events_20261230_0652').glob('event_matches*.csv'):
 t=pd.read_csv(path)
 out['events'][path.name]=pd.crosstab(t.split,t.match_row_type).to_dict()
print(json.dumps(out,indent=1,allow_nan=False))
