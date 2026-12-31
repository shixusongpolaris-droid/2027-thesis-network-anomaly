"""Run at project root with PYTHONPATH=. No training. Output only to stdout."""
import gc, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from scripts.p2 import g3_122d as g, g1_sequence as seq, m4b_nograph_arch as ng

d=Path('results/p2/sequence_129_20270101_0025')
ref=g.read(Path('results/audit_128/reference.json'))
manifest=g.read(d/'manifest.json')
for k,h in {**manifest['code'],**ref['inputs']}.items(): assert g.sha(Path(k))==h,k
assert g.sha(Path('results/audit_128/reference.json'))==manifest['reference']['sha256']
for rec in manifest['outputs']: assert g.sha(d/rec['path'])==rec['sha256']
for key in ['training_runs','optimizer_step_calls','formal_training']: assert manifest[key]==0
def array(name,k):
    a=np.load(d/(name+'.npy'),allow_pickle=False)
    assert a.dtype==np.dtype('<i4') and hashlib.sha256(a.tobytes()).hexdigest()==ref[k]
    return a
raw=array('history_counts','counts_sha256')
assert (raw>=0).all()
np.testing.assert_array_equal(np.sort(raw,axis=1),array('history_sorted_counts','sorted_sha256'))
oof_map=array('oof_to_history','oof_to_history_sha256')
pairs=pd.read_csv('results/p2/m4b_nograph_120b_20261231_1045/temporal/host_window_pairs.csv')
t=pairs[pairs.is_target].sort_values(['segment_id','seg_index','host']).reset_index(drop=True)
t['host_ordinal']=t.groupby('window_key').cumcount()
t['history_row']=t.index
rows=pd.read_csv(d/'target_rows.csv')
pd.testing.assert_frame_equal(t[rows.columns],rows)
lookup={(w,h):i for i,(w,h) in enumerate(zip(t.window_key,t.host))}
print('PASS verified source hashes',len(manifest['code']),len(ref['inputs']),'output hashes',len(manifest['outputs']),'and all 3 reference digests')
g.guard()
data,man=g.load()
man['refrow']=oof_map
refgroups={k:v for k,v in man.groupby('window_key')}
ngroot=Path('results/p2/m4b_nograph_120b_20261231_1045')
def checkfile(path,root):
    hashes={s.split(maxsplit=1)[1]:s.split()[0] for s in (root/'checksums.txt').read_text().splitlines()}
    assert g.sha(path)==hashes[str(path.relative_to(root))]
def factory(arm,seed):
    return ng.build_model(seed=seed) if arm=='U' else g.arch.build_model_for_architecture('G1',99,seed)
def same_state(a,b):
    assert a.state_dict().keys()==b.state_dict().keys()
    for k,p in a.state_dict().items(): assert torch.equal(p,b.state_dict()[k]), k
# The historic model factory leaves RNG at the end of base initialization.
for arm in 'TSU':
    torch.manual_seed(42)
    before=torch.get_rng_state()
    m=seq.build_sequence_model(arm,42)
    assert torch.equal(before,torch.get_rng_state())
    base=factory(arm,42)
    after=torch.get_rng_state()
    assert not torch.equal(before,after)
    same_state(m.base,base)
    torch.manual_seed(200042)
    same_state(m.gru,torch.nn.GRU(1,8,batch_first=True))
    same_state(m.proj,torch.nn.Linear(8,32,bias=False))
    print('PASS',arm,'seed 42 weights, WARNING post-factory CPU RNG differs from historical baseline')
for fold in g.FOLDS:
    views=g.adapter.build_verified_views(g.VIEW,data,fold,g.read(g.ROOT/'bound.json'))
    valid=g.trainer._prepare_items(views['views_val'],'gat')
    print('PASS adapter',fold,views['combined_digest'])
    for split in ('fit','val'):
        graph_map={v['window_key']:v for v in data['folds'][fold]['graphs_'+split]}
        n=ns=0
        for v in views['views_'+split]:
            w=v['window_key']
            z=graph_map[w]
            assert list(z['flow_keys'])==list(v['flow_keys'])
            assert not torch.count_nonzero(v['x_dict']['service'])
            assert v['x_dict']['flow'].shape[1]==99
            src=np.asarray(z['host_keys'])[z['src_idx']]
            ix=np.array([lookup[w,h] for h in src])
            truth=refgroups[w]
            assert truth.fold.eq(fold).all()==(split=='val')
            sel=truth.node_index.to_numpy()
            np.testing.assert_array_equal(np.flatnonzero(v['supervised']),np.sort(sel))
            np.testing.assert_array_equal(ix[sel],truth.refrow)
            assert [tuple(v['flow_keys'][j]) for j in sel]==list(zip(truth.session,truth.record))
            n+=len(src);ns+=len(sel)
        print('PASS',fold,split,len(graph_map),'actual views, nodes',n,'supervised',ns)
    # Freshly derive host-index rows for a different, high-volume example in each fold.
    item=max(valid,key=lambda it:it['n_total'])
    w=item['window_key']
    z=graph_map[w]
    src=np.asarray(z['host_keys'])[z['src_idx']]
    rows,inv=np.unique([lookup[w,h] for h in src],return_inverse=True)
    hist=torch.from_numpy(raw[rows]).float()
    idx=torch.from_numpy(inv).long()
    x,e=item['x_dict'],item['edge_index_dict']
    with torch.inference_mode():
        for arm in 'TSU':
            m=seq.build_sequence_model(arm,42).eval()
            base=factory(arm,42).eval()
            b=base(x,e,debug=True)
            torch.manual_seed(200042)
            gru=torch.nn.GRU(1,8,batch_first=True)
            proj=torch.nn.Linear(8,32,bias=False)
            inp=torch.log1p(hist.sort(1).values if arm=='S' else hist).unsqueeze(-1)
            temporal=proj(gru(inp)[0][:,-1,:])
            temporal[~hist.any(1)]=0
            expected=base.classifier(base.norm(b['fused']+temporal[idx]))
            got=m(x,e,hist,idx)
            assert got.shape==(len(src),5) and torch.isfinite(got).all()
            torch.testing.assert_close(got,expected,rtol=0,atol=1e-6)
            cold=m(x,e,hist*0,idx)
            assert torch.equal(cold,b['logits'])
            print('PASS',fold,arm,'real nodes',len(src),'max logit diff',float((got-expected).abs().max()),'cold exact')
        keys=pd.MultiIndex.from_tuples([tuple(k) for it in valid for k in it['keys']],names=g.KEY)
        assert keys.is_unique
        for tag,root,arch,arm in [('P',g.P,'G1','T'),('N',ngroot,'G1_no_graph','U')]:
            for seed in g.SEEDS:
                path=root/f'arch/checkpoints/{arch}/{fold}_seed_{seed}.pt'
                checkfile(path,root)
                m=factory(arm,seed).eval()
                m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                ps=torch.cat([m(it['x_dict'],it['edge_index_dict'])[it['sup_idx']].softmax(1) for it in valid]).numpy()
                file=g.baseline(tag,seed)
                checkfile(file,g.REF)
                df=pd.read_parquet(file).set_index(g.KEY)
                assert df.index.is_unique and len(df)==704192
                q=df.loc[keys,g.PROBS].to_numpy()
                err=np.abs(q-ps).max()
                flips=int((ps.argmax(1)!=q.argmax(1)).sum())
                print('baseline',fold,tag,seed,len(ps),'max abs prob diff',err,'flips',flips,flush=True)
                assert err<=1e-5 and flips==0
    del views,valid,df
    gc.collect()
g.guard()
print('DONE, no training')
