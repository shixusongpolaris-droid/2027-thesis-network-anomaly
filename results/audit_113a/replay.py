from pathlib import Path
import sys,pandas as pd,numpy as np,torch
sys.path.insert(0,str(Path.cwd()))
from scripts.p2 import m3_train as t
from scripts.p2 import m3_models as m
torch.set_num_threads(4)
d=Path('results/p2/m3_20261230_1400')
data=t.load_prepared_data(d)
P=['p_'+c for c in t.mc.CLASSES]
for fold,f in data['folds'].items():
 for c in ['C4-zero-service-attrs','C0-GAT','C2-activity-equal']:
  cand=t.mc.CANDIDATE_BY_ID[c]
  _,v,_=t.build_view_pair([],f['graphs_val'],cand)
  items=m._prepare_items(v,'gat')
  for seed in [42,2027,3407]:
   stem=f'{fold}_seed_{seed}'
   model=m.make_model(cand,99,seed)
   model.load_state_dict(torch.load(d/f'checkpoints/{c}/{stem}.pt',map_location='cpu',weights_only=True))
   a=m._eval_views(model,items,'gat')
   z=pd.read_parquet(d/f'predictions/per_run/{c}/{stem}.parquet').set_index(['session','record']).loc[a['keys']]
   diff=np.abs(a['probs']-z[P].to_numpy()).max()
   flips=(a['probs'].argmax(1)!=z.pred.to_numpy()).sum()
   print(c,stem,len(z),diff,flips,flush=True)
   assert flips==0 and diff<1e-5 and np.array_equal(a['y'],z.y)
