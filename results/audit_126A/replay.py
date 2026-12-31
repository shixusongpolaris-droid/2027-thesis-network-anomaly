"""Read-only replay using 122D model factory, independent of the 126 implementation."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.p2 import g3_122d as g

R=Path("results/p2/g3_cap_126_20261231_2340")
K=['session','record']
g.guard()
data,man=g.load()
with torch.inference_mode():
    for fold in g.FOLDS:
        v=g.adapter.build_verified_views(g.VIEW,data,fold,g.read(g.ROOT/'bound.json'))
        items=g.trainer._prepare_items(v['views_val'],'gat')
        train=g.trainer._prepare_items(v['views_fit'],'gat')
        def keys(items):
            return pd.MultiIndex.from_tuples([(str(k[0]),int(k[1])) for it in items for k in it['keys']],names=K)
        fit,val=keys(train),keys(items)
        assert val.is_unique and fit.is_unique and fit.intersection(val).empty
        for idx,on in [(fit,man.fold!=fold),(val,man.fold==fold)]:
            assert pd.MultiIndex.from_frame(man.loc[on,K]).symmetric_difference(idx).empty
        print(fold,'verified real fit/val keys',len(fit),len(val),'intersection=0',flush=True)
        for seed in g.SEEDS:
            paths=g.paths('A',fold,seed)
            assert g.sha(paths['weights'])==g.read(paths['verified'])['hashes']['weights']
            model=g.reload_model('A',fold,seed)
            assert not model.training
            chunks=[]
            for it in items:
                logits,f,graph,z,inc=model(it['x_dict'],it['edge_index_dict'],True)
                r=graph*z
                F=f.norm(dim=1)
                length=r.norm(dim=1)
                # Evaluate the original head on ALL nodes, before masking to supervised rows.
                scale=torch.ones_like(F)
                high=length>F
                scale[high]=F[high]/length[high]
                cap=r*scale[:,None]
                assert (cap.norm(dim=1)<=F+1e-6*F.clamp(min=1)).all()
                assert torch.equal(cap[~high],r[~high])
                assert ((cap*r).sum(1)>=0).all()
                changed=model.head(f+cap)
                idx=it['sup_idx']
                chunks.append(torch.cat([logits.softmax(1),changed.softmax(1),torch.stack(
                    [F,length,scale,cap.norm(dim=1),high,inc],1)],1)[idx].numpy())
            values=np.vstack(chunks)
            saved=pd.read_parquet(R/'predictions'/f'{fold}_seed_{seed}.parquet').set_index(K)
            assert saved.index.is_unique and len(saved)==len(val)
            d=saved.loc[val]
            for j,arm in enumerate('AC'):
                p=values[:,5*j:5*j+5]
                q=d[[f'p_{arm}_{c}' for c in g.CLASSES]].values
                delta=float(np.abs(p-q).max())
                flips=int((p.argmax(1)!=d['pred_'+arm].values).sum())
                assert delta<=1e-5 and not flips
                if arm=='A':
                    orig=pd.read_parquet(paths['pred']).set_index(K).loc[val]
                    np.testing.assert_array_equal(p,orig[g.PROBS].values)
                print(seed,arm,'max probability delta',delta,'flips',flips,flush=True)
            for j,col in enumerate(['F','R','s','R_cap','triggered','incoming']):
                np.testing.assert_array_equal(values[:,10+j],d[col].values)
            print('PASS',fold,seed,len(d),'norms and trigger masks match',flush=True)
g.guard()
