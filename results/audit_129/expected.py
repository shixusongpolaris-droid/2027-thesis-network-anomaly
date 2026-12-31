"""Independent non-training all-node input digests from strict v2, without host identifiers."""
import hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.p2 import m4b_arch, m4b_nograph_arch

def sha(a,dt):
    return hashlib.sha256(np.ascontiguousarray(a,dtype=dt).tobytes()).hexdigest()
def load(p):
    with p.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==ref['inputs'][str(p)]
        f.seek(0)
        return pickle.load(f)
ref=json.loads(Path('results/audit_128/reference.json').read_text())
raw=np.load('results/p2/sequence_129_20270101_0025/history_counts.npy')
assert sha(raw,'<i4')==ref['counts_sha256']
pair_path=Path('results/p2/m4b_nograph_120b_20261231_1045/temporal/host_window_pairs.csv')
assert hashlib.sha256(pair_path.read_bytes()).hexdigest()==ref['inputs'][str(pair_path)]
pairs=pd.read_csv(pair_path)
target=pairs[pairs.is_target].sort_values(['segment_id','seg_index','host']).reset_index(drop=True)
maps={w:dict(zip(v.host,v.index)) for w,v in target.groupby('window_key')}
records={}
def check(z):
    w=z['window_key']
    src=np.asarray(z['host_keys'])[z['src_idx']]
    ix=np.array([maps[w][h] for h in src])
    ids,local=np.unique(ix,return_inverse=True)
    assert list(ids)==list(maps[w].values())
    sup=np.flatnonzero(z['supervised'])
    assert len(ix)==len(z['flow_keys']) and np.array_equal(ix,ids[local])
    return dict(nodes=len(ix),supervised=len(sup),hosts=len(ids),first_row=int(ids[0]),
                counts_sha256=sha(raw[ids],'<i4'),local_sha256=sha(local,'<i4'),
                global_sha256=sha(ix,'<i4'),sup_idx_sha256=sha(sup,'<i4'))
for fold in ['fold_a','fold_b']:
    for graph in load(Path(f'results/p2/m2_strict_v2_foldcache_20261230_1326/fold_{fold}_graphs_val.pkl')):
        assert graph['window_key'] not in records
        records[graph['window_key']]=check(graph)
assert len(records)==301 and sum(i['nodes'] for i in records.values())==837374
for fold in ['fold_a','fold_b']:
    data=load(Path(f'results/p2/m3_20261230_1400/prepared/fold_{fold}_prepared.pkl'))
    for z in data['graphs_fit']+data['graphs_val']:
        assert records[z['window_key']]==check(z)
    del data
m=m4b_arch.build_model_for_architecture('G1',99,42)
rng=torch.get_rng_state()
n=m4b_nograph_arch.build_model(seed=42)
assert torch.equal(rng,torch.get_rng_state())
print(json.dumps(dict(windows=records,post_base_cpu_rng_sha256_seed42=sha(rng.numpy(),'u1'),
                      torch_version=torch.__version__),sort_keys=True,indent=2))
