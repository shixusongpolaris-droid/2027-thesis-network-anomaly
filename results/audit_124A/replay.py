"""From repo root. Frozen fold_b only. No model edits, training or threshold search."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.p2 import g3_122d as g

out = Path(__file__).resolve().parent
run = Path('results/p2/g3_miss_124_20261231_2130')
K = ['session','record']
fold = 'fold_b'
g.guard()
data, man = g.load()
man = man[man.fold==fold].set_index(K)
v = g.adapter.build_verified_views(g.VIEW,data,fold,g.read(g.ROOT/'bound.json'))
items = g.trainer._prepare_items(v['views_val'],'gat')
rows,classes = [],[]
assert len(items)==142 and len(man)==476493

def score(y,p):
    cm=np.bincount(5*y+p,minlength=25).reshape(5,5)
    return (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()

with torch.inference_mode():
    for s in g.SEEDS:
        m = g.reload_model('A',fold,s)
        assert not m.training
        q = pd.read_parquet(run/'flow_diagnostics.parquet',filters=[('seed','=',s)]).set_index(K)
        assert q.index.is_unique and len(q)==len(man)
        keys, scalars = [], []
        # Algebraic equivalent at alpha=0.5. Only local tensors are used.
        weight=m.gate.weight.clone()
        weight[:,32:] *= .5
        max_gap=0.
        changes=0
        all_p = {k:[] for k in ['A0','A','half']}
        for it in items:
            logits,f,graph,z,incoming = m(it['x_dict'],it['edge_index_dict'],True)
            j = it['sup_idx']
            f,graph,z = f[j],graph[j],z[j]
            assert incoming[j].all()
            r = z*graph
            origin = m.head(f)
            end = logits[j]
            mid = m.head(f+.5*r)
            # The last projection has no bias. Doubling its weight doubles g.
            other_g=2*graph
            other_z=torch.nn.functional.linear(torch.cat([f,other_g],dim=1),weight,m.gate.bias).sigmoid()
            eq=m.head(f+.5*other_z*other_g)
            max_gap=max(max_gap,(end-eq).abs().max().item())
            changes+=int((end.argmax(1)!=eq.argmax(1)).sum())
            for name,l in zip(all_p,[origin,end,mid]):
                all_p[name].append(l.softmax(1).numpy())
            vals = [f.norm(dim=1),graph.norm(dim=1),r.norm(dim=1),r.norm(dim=1)/(f.norm(dim=1)+1e-8),
                    z.mean(1),(z<=.05).float().mean(1),(z>=.95).float().mean(1),
                    origin[:,0]-origin[:,1:].amax(1),end[:,0]-end[:,1:].amax(1)]
            scalars.append(torch.stack(vals,1).numpy())
            keys.extend(it['keys'])
        print('factor compensation check',s,'max absolute logit gap',max_gap,'flips',changes,flush=True)
        assert changes==0 and max_gap<1e-5
        idx = pd.MultiIndex.from_tuples(keys,names=K)
        assert len(idx)==len(man) and idx.is_unique
        ref = man.loc[idx]
        q = q.loc[idx]
        for c in ['fold','activity','y','window_key','avail_window','capture_batch','oof_order','target_order']:
            np.testing.assert_array_equal(q[c],ref[c])
        cols = ['norm_f','norm_g','norm_r','ratio_r_f','z_mean','z_low_frac','z_high_frac','margin_A0','margin_A']
        np.testing.assert_array_equal(np.concatenate(scalars),q[cols].to_numpy())
        preds={}
        for name,ps in all_p.items():
            p=np.concatenate(ps)
            assert np.isfinite(p).all()
            preds[name]=p.argmax(1)
            if name=='half':
                continue
            path = (g.paths('A',fold,s)['pred'] if name=='A' else g.ROOT/'diagnostics'/f'zero_{fold}_{s}.parquet')
            orig = pd.read_parquet(path).set_index(K).loc[idx]
            np.testing.assert_array_equal(p,orig[g.PROBS].values)
            np.testing.assert_array_equal(p[:,0],q['p_Normal_'+name])
            np.testing.assert_array_equal(preds[name],q['pred_'+name])
        print('PASS identical A/A0 probabilities, classes, keys and 9 diagnostics',s,len(q),flush=True)
        y = ref.y.to_numpy(int)
        h = (ref.activity=='DoS Hulk').to_numpy()
        zone = ref.window_key.isin(ref.window_key[h]).to_numpy()
        two = ref.window_key.isin(['Wed|2017-07-05 10:59:00','Wed|2017-07-05 11:00:00']).to_numpy()
        assert (h[two].sum(),h.sum(),(two&(y==0)).sum())==(29622,154669,3004)
        for name,p in preds.items():
            cm=np.bincount(5*y+p,minlength=25).reshape(5,5)
            for j,c in enumerate(g.CLASSES):
                tp=cm[j,j]
                classes.append(dict(seed=s,mode=name,label=c,actual=cm[j].sum(),predicted=cm[:,j].sum(),
                    correct=tp,f1=2*tp/(cm[j].sum()+cm[:,j].sum())))
        for group,t in [('all',np.ones(len(q),bool)),('two',two),('hulk18',zone),('other16',zone&~two),('other124',~zone)]:
            for k,p in preds.items():
                rows.append(dict(seed=s,scope=group,mode=k,hulk_n=(t&h).sum(),hulk_miss=(t&h&(p==0)).sum(),
                    normal_n=(t&(y==0)).sum(),fp=(t&(y==0)&(p!=0)).sum(),
                    attack_n=(t&(y!=0)).sum(),miss=(t&(y!=0)&(p==0)).sum(),
                    wrong_type=(t&(y!=0)&(p!=0)&(p!=y)).sum(),
                    acc=(p[t]==y[t]).mean(),macro=score(y[t],p[t]) if group=='all' else np.nan))
        if s==3407:
            for w,mask in [('two',two),('18',zone)]:
                sel=q[mask&h]
                print(w,sel.groupby('A0A_outcome')[cols].median().to_string(),flush=True)
pd.DataFrame(classes).to_csv(out/'class_scores.csv',index=False)
df=pd.DataFrame(rows)
df.to_csv(out/'fixed_weights.csv',index=False)
print(df[df.scope.isin(['all','two','hulk18'])].to_string(index=False))
g.guard()
