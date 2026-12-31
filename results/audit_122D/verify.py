"""Independent read-only numerical checks, from repository root. No project imports."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

R = Path('results/p2/g3_122d')
T = R/'tables'
D = R/'diagnostics'
B = Path('results/p2/m4b_no_service_122b_20261231_1500/arch')
K = ['session','record']
C = ['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']
SEEDS = [42,2027,3407]
FOLDS = ['fold_a','fold_b']


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


assert sha(R/'freeze.json')=='c9d46f53fd8376fb56a2b5b3e2b4e05d01a767bbf51100619e09906189efde4b'
for file,h in read(R/'freeze.json')['hashes'].items():
    assert sha(Path(file))==h,file
    snap=R/'snapshot'/file
    if snap.is_file():
        assert sha(snap)==h
bound=read(R/'bound.json')
assert len(list((R/'arch/checkpoints').glob('*/*.pt')))==12
epochs=steps=0
for a,f,s in read(R/'freeze.json')['matrix']:
    path=lambda folder,ext='json': R/'arch'/folder/a/f'{f}_seed_{s}.{ext}'
    verified=read(path('verified'))
    assert verified['passed'] and verified['flips']==0 and verified['max_probability_delta']<=1e-5
    for key,folder,ext in [('weights','checkpoints','pt'),('pred','predictions/per_run','parquet'),
                           ('log','logs','jsonl'),('result','results','json'),('trace','order_traces','json'),
                           ('inputs','input_adapter','json'),('audit','audits','json')]:
        assert sha(path(folder,ext))==verified['hashes'][key]
    v,t,u = [read(path(d)) for d in ['input_adapter','order_traces','audits']]
    assert v['input_digest']==bound['input_digests'][f]
    actual=t['actual_epochs']
    digest=hashlib.sha256(json.dumps(actual,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert actual==v['actual_epochs']
    assert all(doc['order_evidence_version']==2 and doc['actual_epochs_sha256']==digest and
               doc['order_epoch_evidence_passed'] for doc in (v,t,u))
    n={'fold_a':142,'fold_b':159}[f]
    logs=list(map(json.loads,path('logs','jsonl').read_text().splitlines()))
    assert len(logs)==verified['epochs']==len(actual) and u['steps']==n*len(logs)
    best=-1
    for i,(rec,ep) in enumerate(zip(logs,actual),1):
        assert i==ep['epoch']==rec['epoch'] and ep['window_index_sequence']==list(range(n))
        assert ep['fingerprint_digest']==v['expected_trainer_input_digest_first_epoch']
        assert ep['matches_plan'] and ep['n_forwards']==rec['n_train_graphs']==n
        if rec['selector_value']>best+1e-5:
            best=rec['selector_value']
            at=i
        assert rec['best_epoch_so_far']==at and (i-at<6 or i==len(logs))
    assert at==verified['best_epoch'] and (len(logs)==61 or len(logs)-at==6)
    epochs+=len(logs)
    steps+=n*len(logs)
print('PASS 12 tasks. Total epochs',epochs,'forwards',steps,flush=True)
m=pd.read_csv('results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz').set_index(K)
assert m.index.is_unique and len(m)==704192
groups=pd.read_parquet('results/p2/m4_preflight_20261230_1608/scoring/group_assign.parquet').set_index(K).loc[m.index]
assert np.array_equal(groups.fold_raw,m.fold)
weights=(1/groups.groupby('group_id').group_id.transform('size')).to_numpy()
assert np.isclose(weights.sum(),148278)
y=m.y.to_numpy()
metrics=pd.read_csv(T/'metrics.csv').set_index(['arm','scope','seed'])
pairs=pd.read_csv(T/'paired_errors.csv').set_index(['seed','pair','scope','true_class'])
assert pairs.index.is_unique and metrics.index.is_unique and len(pairs)==567
scopes={'oof':np.ones(len(m),bool),**{f:m.fold.to_numpy()==f for f in FOLDS}}
for s in SEEDS:
    preds={}
    for a in ['A','B','N','P','zero','one','mean']:
        if a in ('A','B'):
            df=pd.read_parquet(R/f'arch/predictions/{a}_seed_{s}_oof.parquet')
        elif a in ('P','N'):
            df=pd.read_parquet(B/(f'replay/g1_predictions/G1_seed_{s}_oof.parquet' if a=='P' else f'predictions/G1_no_graph_seed_{s}_oof.parquet'))
        else:
            df=pd.concat([pd.read_parquet(D/f'{a}_{f}_{s}.parquet') for f in FOLDS])
        assert len(df)==len(m) and not df.duplicated(K).any()
        df=df.set_index(K).loc[m.index]
        for k in ['fold','activity','avail_window','window_key','y','capture_batch','oof_order']:
            np.testing.assert_array_equal(df[k],m[k])
        q=df[['p_'+x for x in C]].values
        assert np.max(abs(q.sum(1)-1))<1e-5
        p=preds[a]=q.argmax(1)
        np.testing.assert_array_equal(df.pred,p)
        rows=[]
        for scope,i in dict(scopes,group_equal=scopes['oof']).items():
            cm=confusion_matrix(y[i],p[i],labels=range(5),sample_weight=weights if scope=='group_equal' else None)
            rowsum=cm.sum(1)
            tp=np.diag(cm)
            f1=(2*tp/(rowsum+cm.sum(0))).mean()
            vals=[f1,tp.sum()/cm.sum(),cm[1:,1:].sum()/rowsum[1:].sum(),cm[0,1:].sum()/rowsum[0],
                  (cm[1:,1:].sum()-tp[1:].sum())/rowsum[1:].sum()]
            names=['macro','accuracy','recall','fpr','type_error']
            np.testing.assert_allclose(metrics.loc[(a,scope,s),names],vals,atol=1e-9,rtol=0)
            if scope in FOLDS:
                rows.append(vals)
        np.testing.assert_allclose(metrics.loc[(a,'fold_equal',s),names],np.mean(rows,0),atol=1e-10,rtol=0)
    for pair in pairs.index.get_level_values('pair').unique():
        l,r=pair.split('-')
        p,q=preds[l],preds[r]
        for scope,i in scopes.items():
            for j,label in enumerate(C+['ALL_ATTACK','ALL_CLASSES']):
                mask=i & (y==j if j<5 else y>0 if j==5 else y>=0)
                err=mask&(p!=y)&(q!=y)
                wrong=err & (y>0)
                cells=[np.sum(wrong&u&v) for u in (p==0,p!=0) for v in (q==0,q!=0)]
                expected=[mask.sum(),np.sum(mask&(p==y)&(q==y)),np.sum(mask&(p==y)&(q!=y)),
                          np.sum(mask&(p!=y)&(q==y)),err.sum(),*cells,wrong.sum(),np.sum(err&(y==0)),
                          np.sum(mask&(p!=q))]
                np.testing.assert_array_equal(pairs.loc[(s,pair,scope,label)].values,expected)
    g=pd.read_csv(D/f'gate_{s}.csv')
    w=g[g.group=='window_key'].set_index('value')
    assert w.index.is_unique and len(w)==301 and w.n.sum()==len(m) and (w.eligible+w.isolated==w.n).all()
    for mode in ['zero','one','mean']:
        left,right=preds['A'],preds[mode]
        for k,x in {'gain':(left==y)&(right!=y),'loss':(left!=y)&(right==y),'flips':left!=right}.items():
            d=pd.Series(x,index=m.index).groupby(m.window_key).sum()
            np.testing.assert_array_equal(w[mode+'_'+k],d.loc[w.index])
    print('PASS',s,'7 aligned predictions, 35 metric rows, 189 paired rows, 301 windows',flush=True)

def delta(l,r,scope,k):
    return metrics.loc[(l,scope),k].sort_index().values-metrics.loc[(r,scope),k].sort_index().values

decision=read(T/'decision.json')
metrics=metrics.sort_index()
for j,r in enumerate(['B','P']):
    a=delta('A',r,'oof','macro')
    assert decision['primary'][j]==(a.mean()>0 and np.sum(a>0)>=2 and min(a)>=-.005 and
                                    delta('A',r,'fold_equal','macro').mean()>0)
    cost=all(delta('A',r,'oof',k).mean()*direction<=hi for k,direction,hi in
             [('fpr',1,.005),('type_error',1,.01),('accuracy',-1,.005),('recall',-1,.01)])
    assert cost==decision['cost'][j]
a=delta('A','N','oof','accuracy')
assert decision['accuracy_goal']==(a.mean()>0 and (a>0).sum()>=2 and delta('A','P','oof','accuracy').mean()>0)
assert decision['net']==all(decision['primary']+decision['cost'])
print('PASS decisions',decision)
