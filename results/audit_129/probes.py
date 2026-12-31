"""Non-destructive in-memory checks, no parameter updates or external data."""
import torch, numpy as np, pandas as pd
from unittest.mock import patch
from scripts.p2 import sequence_preflight as pf, g1_sequence as gs, host_sequence as hs
from scripts.p2 import m4b_arch as arch, m4b_nograph_arch as ng, synthetic_graph as sg
from pathlib import Path
torch.set_num_threads(4)
base=Path('results/p2/sequence_129_20270101_0025')
graph=sg.multi_neighbor_graph(flow_dim=99,seed=42)
x,e=graph.x_dict,graph.edges('legacy')
h=(torch.rand((3,60),generator=torch.Generator().manual_seed(101))*5).round().clamp(min=1)
idx=torch.as_tensor(graph.src_idx).long()%3
for arm in 'TSU':
    torch.manual_seed(42)
    m=gs.build_sequence_model(arm,42)
    rng_ds=torch.get_rng_state()
    old=ng.build_model(seed=42) if arm=='U' else arch.build_model_for_architecture('G1',99,42)
    rng_ref=torch.get_rng_state()
    def run(rng):
        m.train()
        m.zero_grad(set_to_none=True)
        torch.set_rng_state(rng)
        pred=m(x,e,h,idx)
        torch.nn.functional.cross_entropy(pred,torch.tensor([0,1,2,3,4,0,1])).backward()
        gg=[m.gru.weight_ih_l0.grad, m.gru.weight_hh_l0.grad, m.proj.weight.grad]
        assert all(torch.isfinite(t).all() and t.norm()>0 for t in gg)
        return pred.detach(),torch.stack([t.norm() for t in gg])
    a,b=run(rng_ds)
    c,d=run(rng_ref)
    c2,d2=run(rng_ref)
    assert torch.equal(c,c2) and torch.equal(d,d2)
    assert torch.equal(a,c)==(arm=='U')
    print(arm,'train-mode post-factory comparison, same initial parameters, logits max difference',float((a-c).abs().max()),'fixed RNG repeat diff',float((d-d2).abs().max()))
    with torch.no_grad():
        torch.set_rng_state(rng_ref)
        ref=old.train()(x,e)
        torch.set_rng_state(rng_ref)
        cold=m.train()(x,e,h*0,idx)
        torch.set_rng_state(rng_ds)
        default=m.train()(x,e,h*0,idx)
        assert torch.equal(ref,cold)
        print(arm,'zero-history train vs original base, default RNG difference',float((ref-default).abs().max()),'restored RNG difference',float((ref-cold).abs().max()))
        m.eval()
        out=m(x,e,h,idx)
        a=m(x,e,h.flip(0),idx)
        assert not torch.equal(out,a)
        # The same-length history index can pick a different host.
        b=m(x,e,h,(idx+1)%3)
        print(arm,'different in-range history mapping accepted, changed logits max',float((b-out).abs().max()))
# Test if the real-sample check also binds historical values and actual view masks.
pairs=hs.load_pairs(pf.PAIRS)
grid=hs.load_grid(pf.GRID)
p=pairs[pairs.is_target].sort_values(['segment_id','seg_index','host'])
lookup={(w,h):i for i,(w,h) in enumerate(zip(p.window_key,p.host))}
counts={(w,h):n for w,h,n in zip(p.window_key,p.host,p.n_obs)}
raw=np.load(base/'history_counts.npy')
mapping=np.load(base/'oof_to_history.npy')
man=hs.load_oof_manifest(pf.OOF)
g,w=pf.load_graph_for_sample('fold_a')
models={k:gs.build_sequence_model(k,42) for k in 'TSU'}
seen=[]
for m in models.values():
    m.register_forward_hook(lambda m,i,o:seen.append(o.detach().clone()))
def sample(a):
    seen.clear()
    r=pf.real_sample_check('fold_a',g,grid,pairs,a,lookup,counts,man,mapping,models)
    return r,[p.clone() for p in seen]
r,out=sample(raw)
ix=next(i for (window,host),i in lookup.items() if w==window and raw[i].any())
bad=raw.copy()
bad[ix,-1]+=77
r2,out2=sample(bad)
diff=[float((a-b).abs().max()) for a,b in zip(out,out2)]
assert r==r2 and diff[0]>0
print('WARN post-hash COUNT mutation, sample reports unchanged, max abs logit delta T/S/U',diff)
orig=pf.m3_train.build_view_pair
def modified(*args,**kwargs):
    fit,val,meta=orig(*args,**kwargs)
    v=val[0]
    v['supervised']=v['supervised'].clone()
    v['supervised'][0]=~v['supervised'][0]
    return fit,val,meta
with patch.object(pf.m3_train,'build_view_pair',modified):
    r3,_=sample(raw)
assert r3==r
print('WARN actual view supervision bit flipped, real_sample_check still passed and called',len(seen),'models')
# Check host ownership on the actual context slice, preserving counts and supervised map.
src=np.asarray(g['src_idx'])
ctx=np.flatnonzero(~np.asarray(g['supervised'],bool))
print('distinct context hosts',len(np.unique(src[ctx])))
if len(np.unique(src[ctx]))>=2:
    i,j=ctx[0],next(k for k in ctx if src[k]!=src[ctx[0]])
    g=dict(g,src_idx=src.copy())
    g['src_idx'][[i,j]]=g['src_idx'][[j,i]]
    r4,out4=sample(raw)
    assert r4==r
    print('WARN two context host assignments swapped, accepted. Max T/S/U logit delta',[float((a-b).abs().max()) for a,b in zip(out,out4)])
print('No persisted input changed. No optimizer.')
