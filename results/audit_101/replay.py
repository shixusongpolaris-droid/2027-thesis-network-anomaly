import sys,hashlib,json,ast
from pathlib import Path
sys.path.insert(0,'scripts')
import _activity_repair_lib as lib
import numpy as np,pandas as pd,torch,xgboost as xgb
from sklearn.metrics import confusion_matrix
torch.set_num_threads(3)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=Path("results/activity_clock/baseline_sha256.json")
assert sha(p)=="74597791a11c7d60dd9c63352974b09a44967b3d69f73079c14a06298daf9e8e"
assert all(sha(k)==v for k,v in json.loads(p.read_text()).items())
print('53 verified',flush=True)
# Import only definitions, avoiding the ablation CLI.
p=Path('scripts/_activity_hetero_ablation.py')
m=ast.parse(p.read_text())
m.body=[n for n in m.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef))]
ns={'__file__':str(p)}
exec(compile(m,str(p),'exec'),ns)
gs=[g for g in lib.load_graphs() if g.split=='test']
y=np.concatenate([g['flow'].y.numpy() for g in gs])
assert np.array_equal(y,pd.read_csv(lib.DATA/'rows.csv.gz').query("split=='test'").y)
out=[]
def score(v,s,b,r):
 cm=confusion_matrix(y,b.argmax(1),labels=range(5))
 f=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
 a=cm.trace()/len(y)
 assert abs(f-r.test_macro_f1_fixed5)<1e-9 and abs(a-r.test_accuracy)<1e-9
 out.append(dict(model=v,seed=s,accuracy=a,macro=f,bf=int(cm[3,3]),dos=int(cm[2,2]),confusion=cm.tolist()))
 print(v,s,round(f,5),flush=True)
for root in sorted(Path('results/activity_repair').glob('20261229_*')):
 table=pd.read_csv(root/'per_seed_comparison.csv')
 for r in pd.read_csv(root/'candidate_weights.csv').itertuples():
  assert sha(r.weight)==r.weight_sha256
  v=r[1]; s=r.seed
  if v.startswith('E'):
   mode={'E3-service-zero':'service_zero','E3-no-service-edge':'no_service_edge'}.get(v,'baseline')
   data=[g.clone() for g in gs]
   if mode=='service_zero':
    for g in data:g['service'].x.zero_()
   kind='mlp' if v=='E3-flow-mlp' else 'hetero'
   model=lib.FlowMLP() if kind=='mlp' else lib.HeteroGAT(lib.edge_types_for(data,mode))
  else:
   data,kind=ns['prepare'](v,[g.clone() for g in gs])
   model=ns['HomoGAT']() if kind=='homo' else ns['MLP']() if kind=='mlp' else ns['HeteroGATShared' if v=='shared_params' else 'HeteroGAT'](list(data[0].edge_types))
  model.load_state_dict(torch.load(r.weight,weights_only=True,map_location='cpu'))
  z,b=ns['collect'](kind,model,data)
  assert np.array_equal(z,y)
  score(v,s,b,table[(table.iloc[:,0]==v)&(table.seed==s)].iloc[0])
root=Path('results/p0_4_xgb/20261229_2345')
X=np.concatenate([g['flow'].x.numpy() for g in gs])
for r in pd.read_csv(root/'per_seed_comparison.csv').query("row_type=='seed'").itertuples():
 s=int(r.seed)
 model=xgb.Booster()
 model.load_model(root/f'models/xgb_seed{s}.json')
 score('XGB',s,model.inplace_predict(X),r)
assert len(out)==36
Path('results/audit_101/replay.json').write_text(json.dumps(out,indent=1))
