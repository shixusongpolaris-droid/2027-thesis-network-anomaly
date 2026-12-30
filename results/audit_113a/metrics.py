from pathlib import Path
import pandas as pd,numpy as np,yaml,json,hashlib
d=Path('results/p2/m3_20261230_1400')
p=Path('configs/p2/m3_protocol.yaml')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='98701da3fca3bb44f0ac20c383f94d231a62317bbac4452ae0936cc8997a0791'
ids=[c['id'] for c in yaml.safe_load(p.read_text())['candidate_matrix']['candidates']]
s=pd.read_csv(d/'summary.csv').set_index(['candidate','seed'])
keys=['session','record','fold','y','window_key','activity','capture_batch']
a=pd.read_csv(d/'prepared/oof_manifest.csv.gz',usecols=keys)
assert len(a)==704192 and not a.duplicated(['session','record']).any()
def order(df):
 return np.lexsort((df.record.to_numpy(),df.session.to_numpy()))
o=order(a)
P=['p_'+c for c in ['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']]
def stats(y,h):
 m=np.bincount(y*5+h,minlength=25).reshape(5,5)
 r=m.diagonal()/m.sum(1)
 return (2*m.diagonal()/(m.sum(1)+m.sum(0))).mean(),m.trace()/m.sum(),r[2],r[3],m[0,1:].sum()
rows=[]
for c in ids:
 for seed in [42,2027,3407]:
  z=pd.read_parquet(d/f'predictions/{c}_seed_{seed}_oof.parquet')
  assert (z.candidate==c).all() and (z.seed==seed).all()
  if not all(np.array_equal(a[k],z[k]) for k in keys):
   q=order(z)
   assert all(np.array_equal(a[k].to_numpy()[o],z[k].to_numpy()[q]) for k in keys)
  w=z[P].to_numpy()
  assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1 and abs(w.sum(1)-1).max()<=1e-5 and np.array_equal(w.argmax(1),z.pred)
  def stat(t):return stats(t.y.to_numpy(dtype=int),t.pred.to_numpy(dtype=int))
  f=stat(z)
  assert np.allclose(f[:4],s.loc[(c,seed),['macro_f1_fixed5','accuracy','recall_DoS/DDoS','recall_BruteForce']].to_numpy(float),rtol=0,atol=1e-12)
  rows.append([c,seed,'oof',*f])
  for fold in ['fold_a','fold_b']:
   t=z[z.fold==fold]
   j=json.loads((d/f'results/{c}/{fold}_seed_{seed}.json').read_text())
   assert j['stop_reason']=='early_stop'
   for path,h in [(d/j['paths'][k],j[k+'_sha256']) for k in ['log','predictions']]+[(Path(j['checkpoint']['path']),j['checkpoint']['sha256'])]:
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h
   b=pd.read_parquet(d/j['paths']['predictions'])
   l,r=order(t),order(b)
   assert all(np.array_equal(t[k].to_numpy()[l],b[k].to_numpy()[r]) for k in ['session','record','pred','y']+P)
   rows.append([c,seed,fold,*stat(t)])
 print(c,flush=True)
u=pd.DataFrame(rows,columns=['candidate','seed','part','f1','acc','dos','bf','normal_fp'])
u.to_csv(Path(__file__).with_name('recomputed.csv'),index=False)
v=u[u.part=='oof'].groupby('candidate')
m=v[['f1','acc','dos','bf','normal_fp']].mean()
m['eligible']=(v[['dos','bf']].min().min(axis=1)>0)&(m[['dos','bf']]>=m.loc['C0-GAT',['dos','bf']]).all(axis=1)
g=u[u.part!='oof'].groupby('candidate')
m['min_fold']=g.f1.min()
m['foldzeros']=g[['dos','bf']].min().min(axis=1)==0
print(m.sort_values('f1',ascending=False).to_string())
assert list(m[m.eligible].sort_values('f1',ascending=False).index)==[r['candidate'] for r in json.loads((d/'selection.json').read_text())['eligible']]
