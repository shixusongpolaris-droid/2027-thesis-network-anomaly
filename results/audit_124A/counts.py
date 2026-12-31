"""Audit 124 from 122D predictions without using the project modules."""
import json, hashlib
import numpy as np
import pandas as pd
from pathlib import Path

R=Path('results/p2/g3_miss_124_20261231_2130')
D=Path('results/p2/g3_122d')
B=Path('results/p2/m4b_no_service_122b_20261231_1500/arch')
K=['session','record']
audit=Path('results/audit_124')
assert hashlib.sha256(next(Path('docs').glob('124-*.md')).read_bytes()).hexdigest()==json.loads((audit/'post_audit_verification.json').read_text())['checks'][0]['expected']['sha']
m=pd.read_csv('results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz').set_index(K)
assert m.index.is_unique and len(m)==704192
Y=m.y.values
H=(m.activity=='DoS Hulk').values
all_i=np.arange(len(m))
scopes={'oof':all_i,**m.groupby('fold').indices}
windows={w:ix for w,ix in m.groupby('window_key').indices.items() if m.fold.iloc[ix[0]]=='fold_b'}
assert len(windows)==142
scopes.update(windows)
metrics=pd.read_csv(R/'model_metrics.csv',keep_default_na=False)
pairs=pd.read_csv(R/'paired_counts.csv',keep_default_na=False)
levels=pd.read_csv(R/'window_level_rates.csv')
rates=pd.read_csv(R/'window_rates.csv')
assert len(pairs)==12069 and len(metrics)==4060 and len(levels)==426
assert not pairs.duplicated(['seed','pair','scope','window_key','flow_group','activity']).any()
assert not metrics.duplicated(['seed','model','scope','window_key']).any()
assert not levels.duplicated(['seed','window_key']).any()
activity=m.activity.values
sub={}
for name,i in scopes.items():
    sub[name,'attack_all']=i[Y[i]>0]
    sub[name,'normal']=i[Y[i]==0]
    sub[name,'Hulk']=i[H[i]]
    sub[name,'attack_other']=i[(~H[i])&(Y[i]>0)]
    if name not in windows:
        for a in np.unique(activity[i]):
            sub[name,a]=i[activity[i]==a]

def rates_for(y,p):
    mat=np.bincount(5*y+p,minlength=25).reshape(5,5)
    diag=np.diag(mat)
    denom=mat.sum(1)+mat.sum(0)
    macro=(2*diag/np.maximum(denom,1)).mean()
    return [len(y),mat[1:,0].sum(),mat[0,1:].sum(),mat[1:,1:].sum()-diag[1:].sum(),diag.sum(),macro,diag.sum()/len(y)]

for seed in [42,2027,3407]:
    preds={}
    for a in ['A','B','P','N','A0','A1','Amu']:
        if a in ('A','B'):
            d=pd.read_parquet(D/f'arch/predictions/{a}_seed_{seed}_oof.parquet')
        elif a in ('P','N'):
            d=pd.read_parquet(B/(f'replay/g1_predictions/G1_seed_{seed}_oof.parquet' if a=='P' else f'predictions/G1_no_graph_seed_{seed}_oof.parquet'))
        else:
            mode={'A0':'zero','A1':'one','Amu':'mean'}[a]
            d=pd.concat([pd.read_parquet(D/f'diagnostics/{mode}_{f}_{seed}.parquet') for f in ['fold_a','fold_b']])
        assert len(d)==len(m) and not d.duplicated(K).any()
        d=d.set_index(K).loc[m.index]
        for col in ['y','fold','activity','window_key','avail_window','capture_batch']:
            np.testing.assert_array_equal(d[col],m[col])
        p=d[['p_'+x for x in ['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']]].values
        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and abs(p.sum(1)-1).max()<=1e-5
        preds[a]=p.argmax(1)
        np.testing.assert_array_equal(d.pred,preds[a])
    rows=metrics[metrics.seed==str(seed)]
    assert len(rows)==1015
    for row in rows.itertuples():
        i=scopes[row.window_key or row.scope]
        expected=rates_for(Y[i],preds[row.model][i])
        np.testing.assert_allclose(expected,[row.n,row.miss,row.normal_fp,row.type_confusion,row.correct,row.macro_f1,row.accuracy],rtol=0,atol=1e-10)
    for r in pairs[pairs.seed==seed].itertuples():
        i=sub[r.window_key or r.scope,r.activity or r.flow_group]
        assert r.pair==r.old_arm+'->'+r.new_arm
        old,new=preds[r.old_arm][i],preds[r.new_arm][i]
        y=Y[i]
        err_old=(old==0)!=(y==0)
        err_new=(new==0)!=(y==0)
        cells=np.bincount(2*err_old+err_new,minlength=4)
        assert list(cells)==[r.always_good,r.new_bad,r.rescued,r.always_bad]
        assert len(i)==r.n_support==r.sum4 and cells[1]-cells[2]==r.bad_delta==r.new_bad_minus_rescued
        for name,pred in [('old',old),('new',new)]:
            assert getattr(r,name+'_type_confusion')==((pred!=y)&(pred!=0)&(y!=0)).sum()
            assert getattr(r,name+'_fp')==((pred!=0)&(y==0)).sum()
            assert getattr(r,name+'_miss')==((pred==0)&(y!=0)).sum()
    w=levels[levels.seed==seed]
    for row in w.itertuples():
        h,n=[sub[row.window_key,k] for k in ('Hulk','normal')]
        assert row.hulk_support==len(h) and row.normal_support==len(n)
        for a in ['A','A0']:
            assert getattr(row,'hulk_miss_'+a)==(preds[a][h]==0).sum()
            assert getattr(row,'normal_fp_'+a)==(preds[a][n]!=0).sum()
    for row in rates[rates.seed==str(seed)].itertuples():
        sel={'fold_b_all142':np.ones(len(w),bool),'hulk18':w.hulk_support>0,
             'non_hulk124':w.hulk_support==0,'key2':w.window_group.str.startswith('key2'),
             'hulk_other16':w.window_group=='hulk_other16'}[row.range]
        t=w[sel]
        for cat,metric in [('hulk','miss'),('normal','fp')]:
            den=t[cat+'_support']
            assert getattr(row,cat+'_unsupported_windows')==(den==0).sum()
            for a in ['A','A0']:
                num=t[f'{cat}_{metric}_{a}']
                exp=[num.sum()/den.sum() if den.sum() else np.nan,(num/den).mean()]
                np.testing.assert_allclose(exp,[getattr(row,f'{cat}_{k}_{metric}_rate_{a}') for k in ['flow','window']],rtol=0,atol=1e-10,equal_nan=True)
    print('PASS',seed, '7 aligned models, 1015 metric rows, 4023 paired rows, 142 windows, 5 ranges', flush=True)
print('PASS all')
