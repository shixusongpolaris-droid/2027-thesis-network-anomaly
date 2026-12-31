"""Frozen-weight counterfactual evaluation. No optimization or threshold fitting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from scripts.p2.g3_122d import (
    ROOT, PROBS, FOLDS, SEEDS, CLASSES, KEY, VIEW, align, guard, load, paths, read, save,
    reload_model, require, trainer, adapter, verify, P, arch, baseline,
)

MODES = ['zero','one','mean']


def gate_stats(z, ratios, eligible):
    t = z[eligible]
    if not len(t):
        return dict(eligible=0, isolated=len(z))
    lo, mid, hi = np.quantile(t,[.05,.5,.95])
    return dict(eligible=len(t), isolated=len(z)-len(t), z_avg=t.mean(), z05=lo, z50=mid, z95=hi,
                low=(t<=.05).mean(), high=(t>=.95).mean(), all_low=(t<=.05).all(1).mean(),
                all_low_count=(t<=.05).all(1).sum(), ratio_avg=ratios[eligible].mean(),
                ratio_med=np.median(ratios[eligible]))


def groups(d, z, ratio, eligible, probs, seed, fold):
    y = d.y.to_numpy()
    ref = probs['learned']
    pred = ref.argmax(1)
    indices = [('fold',fold,np.arange(len(y)))]
    for col in ['window_key','activity','y']:
        for value, i in d.groupby(col).indices.items():
            indices.append((col, CLASSES[value] if col=='y' else value, i))
    rows = []
    for kind, val, i in indices:
        r = dict(seed=seed,fold=fold,group=kind,value=val,n=len(i),correct=(pred[i]==y[i]).sum())
        r.update(gate_stats(z[i],ratio[i],eligible[i]))
        for mode in MODES:
            other = probs[mode][i]
            p = other.argmax(1)
            r[mode+'_flips'] = (pred[i]!=p).sum()
            r[mode+'_gain'] = ((pred[i]==y[i]) & (p!=y[i])).sum()
            r[mode+'_loss'] = ((pred[i]!=y[i]) & (p==y[i])).sum()
            r[mode+'_net'] = r[mode+'_gain'] - r[mode+'_loss']
            r[mode+'_max_delta'] = np.abs(other-ref[i]).max()
        rows.append(r)
    return rows


def extract(model, it):
    out,f,g,z,incoming = model(it['x_dict'],it['edge_index_dict'],True)
    return [x[it['sup_idx']] for x in (out,f,g,z,incoming)]


@torch.inference_mode()
def counterfactuals(seed, fold, v, sub, out):
    a = reload_model('A',fold,seed)
    b = reload_model('B',fold,seed)
    total = torch.zeros(32,dtype=torch.float64)
    n = 0
    for it in trainer._prepare_items(v['views_fit'],'gat'):
        _,_,_,z,ok = extract(a,it)
        total += z[ok].double().sum(0)
        n += int(ok.sum())
    require(n>0, 'empty training mean')
    avg = (total/n).float()
    weights = b.projection.weight.detach()
    details = dict(seed=seed,fold=fold,n=n,mean=avg.tolist(),
                   B_flow_weight_norm=float(weights[:,:32].norm()),
                   B_graph_weight_norm=float(weights[:,32:].norm()))
    gates, masks, ratios, keys, norms = [], [], [], [], []
    chunks = {k:[] for k in ['learned',*MODES]}
    for it in trainer._prepare_items(v['views_val'],'gat'):
        logits,f,g,z,ok = extract(a,it)
        _,bf,bg,_,bok = extract(b,it)
        require(torch.equal(ok,bok),'different neighbor masks')
        norms.append(torch.stack([bf.norm(dim=1),bg.norm(dim=1)],1).numpy())
        keys.extend(it['keys'])
        gates.append(z.numpy())
        masks.append(ok.numpy())
        ratios.append(((z*g).norm(dim=1)/(f.norm(dim=1)+1e-8)).numpy())
        for mode, h in [('learned',None), ('zero',f), ('one',f+g), ('mean',f+avg*g)]:
            q = logits if h is None else a.head(h)
            chunks[mode].append(q.softmax(1).numpy())
    norms = np.concatenate(norms)
    details.update(B_flow_input_norm=float(norms[:,0].mean()),B_graph_input_norm=float(norms[:,1].mean()))
    save(out/'means'/f'{fold}_{seed}.json',details)
    keys = pd.MultiIndex.from_tuples([(str(s),int(r)) for s,r in keys],names=KEY)
    require(keys.is_unique and len(keys)==len(sub), 'diagnostic keys')
    d = sub.set_index(KEY).loc[keys].reset_index()
    z,ratio,ok = np.concatenate(gates),np.concatenate(ratios),np.concatenate(masks)
    require(np.isfinite(z).all() and np.isfinite(ratio).all(),'non-finite gate diagnostic')
    probs = {k:np.concatenate(v) for k,v in chunks.items()}
    orig = align(pd.read_parquet(paths('A',fold,seed)['pred']),d)
    np.testing.assert_allclose(probs['learned'],orig[PROBS].values,rtol=0,atol=1e-5)
    np.testing.assert_array_equal(probs['learned'].argmax(1),orig.pred)
    for mode in MODES:
        probs_m = probs[mode]
        require(np.isfinite(probs_m).all(),'invalid counterfactual')
        np.testing.assert_allclose(probs_m[~ok],probs['learned'][~ok],rtol=0,atol=1e-5)
        np.testing.assert_array_equal(probs_m[~ok].argmax(1),probs['learned'][~ok].argmax(1))
        t = d.copy()
        t[PROBS] = probs_m
        t['pred'] = probs_m.argmax(1)
        t.to_parquet(out/f'{mode}_{fold}_{seed}.parquet',index=False)
    return groups(d,z,ratio,ok,probs,seed,fold)


def main(seeds):
    guard()
    data, man = load()
    out = ROOT/'diagnostics'
    out.mkdir(exist_ok=True)
    for seed in seeds:
        rows = []
        for fold in FOLDS:
            sub = man[man.fold==fold]
            for arm in 'AB':
                verify(arm,fold,seed,data,man)
            left, right = [read(paths(arm,fold,seed)['audit']) for arm in 'AB']
            require(left['rng']==right['rng'],'unpaired dropout RNG')
            require(list(left['initial_state'].values())==list(right['initial_state'].values()), 'initial state')
            v = adapter.build_verified_views(VIEW,data,fold,read(ROOT/'bound.json'))
            rep,_ = arch.load_and_replay(P/f'arch/checkpoints/G1/{fold}_seed_{seed}.pt',
                                        dict(id='G1',architecture='G1'),v['views_val'],seed)
            replay = trainer._build_predictions(rep,fold,'P',seed,data['activity_vocab'],data['batch_vocab'])
            saved = pd.read_parquet(baseline('P',seed))
            saved = align(saved[saved.fold==fold],sub)
            replay = align(replay,sub)
            np.testing.assert_allclose(replay[PROBS],saved[PROBS],atol=1e-5,rtol=0)
            np.testing.assert_array_equal(replay.pred,saved.pred)
            print('verified A B P',seed,fold,'P max error',np.abs(replay[PROBS]-saved[PROBS]).values.max(),flush=True)
            rows.extend(counterfactuals(seed,fold,v,sub,out))
        pd.DataFrame(rows).to_csv(out/f'gate_{seed}.csv',index=False)
        print('four conditions complete',seed,flush=True)
    guard()


if __name__=='__main__':
    main([int(x) for x in sys.argv[1:]] or SEEDS)
