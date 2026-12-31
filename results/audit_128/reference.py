"""Read only the frozen 120B/M3 project inputs. No model or label metrics."""
import gc
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

d = Path('results/p2/m4b_nograph_120b_20261231_1045')
p = Path('results/p2/m3_20261230_1400/prepared')
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
inputs = {}
for root, file, names in [
    (d,'checksums.txt',['temporal_index.csv','temporal/host_window_pairs.csv']),
    (p,'prepared_checksums.txt',['fold_fold_a_prepared.pkl','fold_fold_b_prepared.pkl','oof_manifest.csv.gz'])]:
    expected = {line.split()[1]:line.split()[0] for line in (root/file).read_text().splitlines()}
    for name in names:
        inputs[str(root/name)] = digest(root/name)
        assert inputs[str(root/name)] == expected[name]
grid = pd.read_csv(d/'temporal_index.csv')
f = pd.read_csv('configs/p2/m3_folds.csv')
inputs['configs/p2/m3_folds.csv'] = digest(Path('configs/p2/m3_folds.csv'))
assert len(grid)==1481 and grid.window_key.is_unique and grid.is_target.sum()==301
assert len(f)==1481 and not f.duplicated(['session','window_start']).any()
assert len(grid.merge(f,on=['session','window_start','fold'],validate='1:1'))==1481
assert grid.segment_id.nunique()==12
for _,v in grid.groupby('segment_id'):
    assert v.fold.nunique()==v.session.nunique()==1 and list(v.seg_index)==list(range(len(v)))
    assert pd.to_datetime(v.window_start).diff().dropna().eq(pd.Timedelta('1min')).all()
pairs = pd.read_csv(d/'temporal/host_window_pairs.csv',usecols=['segment_id','seg_index','window_key','session','fold','host','n_obs'])
assert len(pairs)==111910 and not pairs.duplicated(['window_key','host']).any()
assert len(pairs.merge(grid, on=['segment_id','seg_index','window_key','session','fold'],validate='m:1'))==len(pairs)
assert (pairs.n_obs>0).all() and pairs.n_obs.sum()==1820491
assert (pairs.groupby('window_key').n_obs.sum().reindex(grid.window_key,fill_value=0).values==grid.n_obs.values).all()
# For each segment and host, slice the strictly earlier grid, padded on the left.
counts = {(s,h,t):n for s,h,t,n in pairs[['segment_id','host','seg_index','n_obs']].itertuples(index=False,name=None)}
target = pairs[pairs.window_key.isin(grid.loc[grid.is_target,'window_key'])].sort_values(['segment_id','seg_index','host'])
assert len(target)==28932
lookup = {(w,h):i for i,(w,h) in enumerate(zip(target.window_key,target.host))}
raw = np.asarray([[counts.get((s,h,k),0) for k in range(t-60,t)] for s,h,t in target[['segment_id','host','seg_index']].itertuples(index=False,name=None)],dtype='<i4')
sorted_counts = np.sort(raw,axis=1)
def sha(v):
    return hashlib.sha256(v.tobytes(order='C')).hexdigest()
def stats(index):
    r = raw[index]
    nz = (r>0).sum(axis=1)
    return dict(rows=len(r),valid=int((nz>0).sum()),cold=int((nz==0).sum()),at_least_two_active=int((nz>=2).sum()),
                differs_from_sorted=int((r!=sorted_counts[index]).any(axis=1).sum()))
out = dict(inputs=inputs,shape=list(raw.shape),counts_sha256=sha(raw),sorted_sha256=sha(sorted_counts),host_windows=stats(slice(None)))
oof = pd.read_csv(p/'oof_manifest.csv.gz',usecols=['oof_order','window_key','fold','node_index','session','record']).sort_values('oof_order')
assert len(oof)==704192 and not oof.duplicated(['session','record']).any() and oof.oof_order.is_unique
def map_graphs(fold):
    with (p/f'fold_{fold}_prepared.pkl').open('rb') as file:
        dataset = pickle.load(file)
    bywindow = {k:v for k,v in oof.groupby('window_key')}
    mapping = np.full(len(oof),-1,dtype='<i4')
    seen=set()
    for key in ['graphs_fit','graphs_val']:
        for g in dataset[key]:
            w=g['window_key']
            assert w not in seen
            seen.add(w)
            v=bywindow[w]
            assert v.fold.eq(fold).all()==(key=='graphs_val')
            src=np.asarray(g['host_keys'])[g['src_idx']]
            freq=Counter(src)
            for host,num in freq.items():
                assert num==target.n_obs.iloc[lookup[w,host]]
            ix = v.node_index.to_numpy()
            np.testing.assert_array_equal(np.sort(ix),np.flatnonzero(g['supervised']))
            assert [tuple(g['flow_keys'][i]) for i in ix]==list(zip(v.session,v.record))
            mapping[v.oof_order.to_numpy()-oof.oof_order.min()]=[lookup[w,h] for h in src[ix]]
    assert len(seen)==301 and mapping.min()>=0
    return mapping
a = map_graphs('fold_a')
gc.collect()
b = map_graphs('fold_b')
np.testing.assert_array_equal(a,b)
out.update(oof_to_history_sha256=sha(a),oof=stats(a),folds={fold:stats(a[oof.fold.to_numpy()==fold]) for fold in ('fold_a','fold_b')})
assert out['oof']['valid']==686052 and out['oof']['cold']==18140
# Independent cross-check against existing handcrafted source-host activity counts.
cache = Path('results/p2/m2_strict_v2_foldcache_20261230_1326')
expected = {line.split()[1]:line.split()[0] for line in (cache/'checksums.txt').read_text().splitlines()}
def match_history(fold):
    name = f'fold_{fold}_graphs_val.pkl'
    inputs[str(cache/name)] = digest(cache/name)
    assert inputs[str(cache/name)] == expected[name]
    with (cache/name).open('rb') as file:
        graphs = pickle.load(file)
    n=0
    bad=np.zeros(2,dtype=int)
    for g in graphs:
        src=np.asarray(g['host_keys'])[g['src_idx']]
        rows=[lookup[g['window_key'],h] for h in src]
        sh = np.stack([(raw[rows,-k:]>0).sum(1) for k in (15,60)],axis=1)
        bad += (sh!=g['temporal_raw'][:,-2:]).sum(0)
        n += len(rows)
    return dict(nodes=n,mismatch15=int(bad[0]),mismatch60=int(bad[1]))
out['against_strict_v2']={fold:match_history(fold) for fold in ('fold_a','fold_b')}
assert sum(v['nodes'] for v in out['against_strict_v2'].values())==837374
assert all(v['mismatch15']==v['mismatch60']==0 for v in out['against_strict_v2'].values())
print(json.dumps(out,indent=2))
