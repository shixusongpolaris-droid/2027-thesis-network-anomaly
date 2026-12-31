"""Independent check of the 122B derived tables and inputs. Run from repo root."""
import hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
D=Path('results/p2/m4b_no_service_122b_20261231_1500')
O=Path('results/p2/m4b_no_service_20261231_1250')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
for f in [O/'checksums.txt', D/'checksums.txt',Path('results/audit_122B/post_audit_checksums.txt')]:
    lines=f.read_text().splitlines()
    for line in lines:
        digest,name=line.split(maxsplit=1)
        assert sha(f.parent/name)==digest,name
    print('PASS',f,len(lines))
for glob,expected in [('122B-G1*','c151976b10dffdc34b505979525ace8e0db67984e90231a8bf84e76edb5661c6'),('122B-G3*','6e1e1935ea42382f817b697d884f9605b33a3b57fadb1699ca2db219d888d2bb')]:
    assert sha(next(Path('docs').glob(glob)))==expected
for sub in ['checkpoints','logs','predictions/per_run','order_traces']:
    files=[p for p in (D/'arch'/sub).rglob('*') if p.is_file()]
    assert len(files)==6
    for p in files: assert sha(p)==sha(O/p.relative_to(D)),p
print('PASS 24 raw artifacts + both final docs')
def align(t):
    assert len(t)==704192 and not t.duplicated(['session','record']).any()
    return t.set_index(['session','record']).sort_index()
man=align(pd.read_csv('results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz'))
y=man.y.to_numpy(int)
classes=['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']
probs=['p_'+c for c in classes]
def table(name):
    return pd.read_csv(D/f'm4b_no_service_{name}.csv')
tables=[table(i).set_index(['scope','seed','true_class']) for i in
        ['error_decomposition','same_key_2x2','error_decomposition_120b_convention']]
main=table('main_table').set_index(['scope','seed','arm'])
assert all(len(t)==63 and t.index.is_unique for t in tables)
bidirectional=np.zeros(5,dtype=int)
means=[]
for seed in [42,2027,3407]:
    preds=[]
    for model in ['G1','G1_no_service','G1_no_graph']:
        rel='replay/g1_predictions' if model=='G1' else 'predictions'
        p=D/'arch'/rel/f'{model}_seed_{seed}_oof.parquet'
        df=align(pd.read_parquet(p))
        assert sha(p)==sha(O/p.relative_to(D))
        assert man.index.equals(df.index)
        for col in ('window_key','avail_window','y','activity','capture_batch','fold','oof_order'):
            np.testing.assert_array_equal(df[col],man[col])
        pred=df[probs].to_numpy().argmax(1)
        np.testing.assert_array_equal(pred,df.pred)
        preds.append(pred)
        cm=np.bincount(y*5+pred,minlength=25).reshape(5,5)
        f1=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
        row=[f1,(pred==y).mean(),(pred[y!=0]!=0).mean(),(pred[y==0]!=0).mean()]
        np.testing.assert_allclose(main.loc[('per_seed_oof',str(seed),model),['macro_f1','accuracy','anomaly_recall','normal_fp_rate']].to_numpy(float),row,atol=1e-10)
        means.append(row)
    u,v,n=preds
    for scope in ['per_seed_oof','fold_a','fold_b']:
        scope_mask=(man.fold.to_numpy()==scope) if scope.startswith('fold') else y>=0
        for i,c in enumerate(classes+['ALL_ATTACK','ALL_CLASSES']):
            m=scope_mask & ((y==i) if i<5 else (y!=0) if i==5 else (y>=0))
            if i<5 and scope.startswith('fold'):
                bidirectional[i]+=int((m&(u==y)&(n!=y)).any() and (m&(n==y)&(u!=y)).any())
            errors=m&(u!=y)&(v!=y)
            attack=errors&(y!=0)
            counts=[m.sum(),(m&(u==y)&(v==y)).sum(),(m&(u==y)&(v!=y)).sum(),(m&(v==y)&(u!=y)).sum(),errors.sum()]
            splits=np.bincount(2*(u[attack]!=0).astype(int)+(v[attack]!=0).astype(int),minlength=4)
            counts.extend([*splits,attack.sum(),(errors&(y==0)).sum()])
            assert counts[0]==sum(counts[1:5]) and counts[4]==sum(counts[5:9])+counts[10]
            for idx,t in enumerate(tables):
                values=t.loc[(scope,seed,c)]
                if idx==2: values=values.drop('pair')
                np.testing.assert_array_equal(values.iloc[:11].to_numpy(float),counts)
            if scope=='per_seed_oof' and i>=5:print(seed,c,counts[0],counts[4],sum(splits),counts[10])
print('PASS 63 x 3 rows, 11 counts per row. Bidirectional across folds x seeds (G1 vs no graph):',bidirectional)
print('PASS 9 OOF tables aligned to M3. Macro-F1, accuracy, anomaly recall, normal FPR (G1 / no service / no graph)')
print(np.mean(np.array(means).reshape(3,3,4),axis=0))
