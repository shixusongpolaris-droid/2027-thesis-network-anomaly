"""Run from repository root. Verify frozen project artifacts before loading trusted local prepared data."""
import hashlib,sys,yaml
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path.cwd()))
from scripts.p2 import m3_train as t
p=Path('results/p2/m3_20261230_1400').resolve()
cfg=t.mc.load_protocol()
def check(path,expected):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
 assert h.hexdigest()==expected,path
for l in (p/'prepared/prepared_checksums.txt').read_text().splitlines():
 h,name=l.split()
 check(p/'prepared'/name,h)
fr=cfg['strict_v2_freeze']
for name,key in [('scripts/p2/strict_v2.py','script'),('scripts/p2/strict_v2_fold_cache.py','fold_cache_script'),('configs/p2/features_strict_v2.yaml','config')]:
 check(Path(name),fr[key+'_sha256'])
for name in ('canonical','fold_cache'):
 root=Path(fr[name+'_run'])
 for key,filename in [('manifest','manifest.json'),('checksums','checksums.txt')]:
  check(root/filename,fr[name+'_'+key+'_sha256'])
data=t.load_prepared_data(p)
v=t.validate_prepared_for_formal(data,cfg,p)
print('preflight',len(v['checks']),v['passed'])
a=data['oof_manifest']
for fold,f in data['folds'].items():
 for part in ('graphs_fit','graphs_val'):
  rows=[]
  for g in f[part]:
   ids=np.flatnonzero(g['supervised'])
   keys=[g['flow_keys'][int(i)] for i in ids]
   rows.append(pd.DataFrame(dict(session=[str(k[0]) for k in keys],record=[int(k[1]) for k in keys],y=np.asarray(g['y'])[ids],avail_window=str(g['window_start']),node_index=ids)))
  b=pd.concat(rows,ignore_index=True)
  expected=a[(a.fold==fold)==(part=='graphs_val')]
  assert len(b)==len(expected)==len(b.merge(expected,on=list(b.columns),validate='1:1'))
  print(fold,part,len(rows),len(b),'exact')
