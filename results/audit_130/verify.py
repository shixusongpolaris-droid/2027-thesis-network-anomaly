"""Run from project root. Inspect frozen 130 evidence and reference tables, no updates."""
import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from scripts.p2 import sequence_130 as s, g3_122d as g, synthetic_graph as sg, m4b_nograph_arch as ng

torch.set_num_threads(4)
def sha(b): return hashlib.sha256(b).hexdigest()
def read(f): return json.loads(f.read_text())
d=Path('results/p2/sequence_130_20270101_0059')
man=read(d/'manifest.json')
for f,h in man['code_and_config_hashes'].items():
    assert sha(Path(f).read_bytes())==h,f
for r in man['outputs']:
    assert sha((d/r['path']).read_bytes())==r['sha256']
assert man['training_runs']==man['formal_training']==man['optimizer_step_calls']==0
checks=read(d/'measured_checks.json')
passed={r['name'] for r in checks['checks'] if r['passed'] is True}
assert len(passed)==len(checks['checks'])==60 and set(checks['required'])<=passed
print('PASS checks',len(passed),'code and config',len(man['code_and_config_hashes']),'outputs',len(man['outputs']))
ref=read(Path('results/audit_129/expected.json'))
bound=read(g.ROOT/'bound.json')
tab=pd.read_csv(d/'window_alignment.csv')
assert len(tab)==602 and not tab.duplicated(['fold','window_key']).any() and tab.valid.all()
assert set(tab.window_key)==set(ref['windows'])
oof=pd.read_csv(g.PREP/'oof_manifest.csv.gz')
assert not oof.duplicated(['session','record']).any()
by={w:v.sort_values('node_index') for w,v in oof.groupby('window_key')}
for (fold,split),part in tab.groupby(['fold','split']):
    detail=bound['detail'][fold]
    assert list(part.window_key)==detail['windows_'+split]
    assert list(part.target_order)==detail['target_orders_'+split]
    for row in part.itertuples():
        w=row.window_key
        z=by[w]
        assert all(getattr(row,k)==v for k,v in ref['windows'][w].items())
        assert row.supervised==len(z) and z.fold.eq(row.oof_fold).all()
        assert (row.oof_fold==fold)==(split=='val') and z.target_order.eq(row.target_order).all()
        assert sha(z.y.to_numpy(dtype='<i8').tobytes())==row.labels_sha256
        payload=b''.join(f'{session}\x00{int(record)}\n'.encode() for session,record in zip(z.session,z.record))
        assert sha(payload)==row.keys_sha256
        assert sha(z.node_index.to_numpy(dtype='<i4').tobytes())==row.sup_idx_sha256
    print('PASS independent alignment',fold,split,len(part),part.nodes.sum(),part.supervised.sum())
# Synthetic comparisons with a fresh graph, changed initial seeds and two consecutive forwards.
q=sg.multi_neighbor_graph(flow_dim=99,seed=11)
x,e=q.x_dict,q.edges('legacy')
h=torch.arange(180,dtype=torch.float32).view(3,60)%17
idx=torch.as_tensor(q.src_idx).long()%3
for seed in [42,2027,3407]:
    for arm in 'TSU':
        b=ng.build_model(seed=seed) if arm=='U' else g.arch.build_model_for_architecture('G1',99,seed)
        state=torch.get_rng_state().clone()
        if seed==42: assert sha(state.numpy().tobytes())==ref['post_base_cpu_rng_sha256_seed42']
        b.train()
        with torch.no_grad(): pred=[b(x,e) for _ in range(2)]
        after=torch.get_rng_state().clone()
        m=s.build_sequence_model(arm,seed)
        assert torch.equal(torch.get_rng_state(),state)
        assert all(torch.equal(m.base.state_dict()[k],p) for k,p in b.state_dict().items())
        m.train()
        with torch.no_grad(): out=[m(x,e,h*0,idx) for _ in range(2)]
        assert torch.equal(after,torch.get_rng_state()) and all(torch.equal(a,c) for a,c in zip(pred,out))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(200000+seed)
            seq=torch.nn.GRU(1,8,batch_first=True)
            proj=torch.nn.Linear(8,32,bias=False)
        b.eval();m.eval()
        with torch.no_grad():
            inp=h.sort(1).values if arm=='S' else h
            u=seq(inp.log1p().unsqueeze(-1))[0][:,-1,:]
            pred=b.classifier(b.norm(b(x,e,debug=True)['fused']+proj(u)[idx]))
            assert torch.equal(m(x,e,h,idx),pred)
        print('PASS',seed,arm,'post-base RNG, two consecutive zero-history train forwards and eval formula exact')
