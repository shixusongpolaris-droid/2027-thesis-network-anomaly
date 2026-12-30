import sys,json,torch
sys.path.insert(0,'scripts')
import _activity_repair_lib as lib
from sklearn.metrics import confusion_matrix
torch.set_num_threads(3)
gs=[g for g in lib.load_graphs(variant='static') if g.split=='test']
rows=[]
for r in json.loads((lib.DATA/'activity_holdout_metrics.json').read_text())['variants']['static']:
 s=r['seed']
 model=lib.HeteroGAT(gs[0].edge_types)
 model.load_state_dict(torch.load(lib.DATA/f'static_{s}.pt',weights_only=True))
 y,p=lib.collect(model,gs)
 c=confusion_matrix(y,p.argmax(1)).tolist()
 assert c==r['confusion']
 rows.append(dict(seed=s,confusion=c))
print(json.dumps(rows))
