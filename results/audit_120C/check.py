"""Read-only audit of 120B. Run with the project .venv from repo root."""
from pathlib import Path
import re, json, hashlib
import pandas as pd, numpy as np
b=Path('results/p2/m4b_nograph_120b_20261231_1045')
d=b.parent/'m4b_nograph_20261231_0930'
g=d.parent/'m4b_20261230_1930'
prior=Path('results/audit_120')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify(p):
    entries=p.read_text().splitlines()
    for line in entries:
        want,name=line.split(maxsplit=1)
        file=Path(name) if p.parent==b/'temporal' else p.parent/name
        assert sha(file)==want,file
    print('verified',p,len(entries),sha(p)[:12])
for p in [d/'checksums.txt',g/'checksums.txt',prior/'checksums.txt',Path('results/audit_120B/post_audit_checksums.txt'),*sorted(b.rglob('checksums.txt'))]:
    verify(p)
assert sha(b/'checksums.txt')=='95aadc44a640bcf7bf5e025d3c5efe25e5905983aac51ea250d029553e2df572'
doc=next(Path('docs').glob('120B-*.md'))
assert sha(doc)=='4e2770e256acf40479c17ca5fae35edc9e2ce639dd61195069ca34f9e9bc037c'
links=re.findall(r'\]\(([^)]+)\)',doc.read_text())
assert all((doc.parent/item).exists() for item in links)
allfiles={str(p.relative_to(b)) for p in b.rglob('*') if p.is_file() and p.name!='checksums.txt'}
assert allfiles=={line.split(maxsplit=1)[1] for line in (b/'checksums.txt').read_text().splitlines()}
print('root coverage',len(allfiles),'links',len(links))
for file in (b/'source_after').rglob('*'):
    if file.suffix in ['.py','.yaml']:assert sha(file)==sha(file.relative_to(b/'source_after')),file
for folder in ['checkpoints','predictions','logs','order_traces','identity','audits','results']:
    files=[p for p in (d/'arch'/folder).rglob('*') if p.is_file()]
    assert all(sha(p)==sha(b/p.relative_to(d)) for p in files)
    print('unchanged',folder,len(files))
for path in ['m4b_nograph_main_table.csv','m4b_nograph_anomaly_detection.csv','m4b_nograph_group_equal.csv','temporal/target_host_replay.csv','temporal/target_window_replay.csv','temporal/host_window_pairs.csv','temporal/cold_start_by_fold_class.csv']:
    assert sha(d/path)==sha(b/path),path
idx=pd.read_csv(b/'temporal_index.csv').set_index('window_key')
old=pd.read_csv(d/'temporal_index.csv').set_index('window_key')
ref=pd.read_csv(prior/'index_comparison.csv').set_index('window_key').loc[idx.index]
assert len(idx)==1481 and idx.index.is_unique and idx.index.equals(old.index)
assert idx.is_target.sum()==301 and idx.state_reset_before.sum()==12
pd.testing.assert_frame_equal(idx.loc[idx.is_target,old.columns],old[old.is_target])
changes=[c for c in old if not idx[c].equals(old[c])]
assert set(changes)=={'n_context_first_in_segment','n_context_recurrent_in_segment'}
for c in changes+['non_target_first','non_target_recurrent']:
    assert (idx[c]==ref[c]).all()
for c in idx.columns:
    if c.startswith(('n_','non_target_')):assert (idx[c]>=0).all(),c
assert (idx.n_context==idx.n_context_first_in_segment+idx.n_context_recurrent_in_segment).all()
assert (idx.n_obs==idx.n_context+idx.n_supervised+idx.non_target_first+idx.non_target_recurrent).all()
assert (idx.n_oof==idx.n_oof_first_in_segment+idx.n_oof_expired+idx.n_oof_valid).all()
print('index changes',{c:int((idx[c]!=old[c]).sum()) for c in changes},'cold/expired/valid',idx[['n_oof_first_in_segment','n_oof_expired','n_oof_valid']].sum().tolist())
def table(name):return pd.read_csv(b/f'm4b_nograph_{name}.csv')
def close(x,y):np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
pairs=table('paired_deltas')
low=['normal_fp_rate','attack_to_normal_rate','type_confusion_rate']
worst=pd.read_csv(prior/'worst.csv')
for row in worst.itertuples():
    chosen=pairs[(pairs.metric==row.metric)&(pairs.scope==row.scope)&(pairs.seed=='mean')]
    assert len(chosen)==1
    t=chosen.iloc[0]
    assert t.worst_seed==row.worst_seed
    if row.worst_fold!='OOF':assert t.worst_fold==row.worst_fold
    close([t.worst_delta,t.min_delta],[row.worst_delta,row.reported_delta])
    assert t.min_seed==row.reported_seed
print('corrected worst direction',len(worst))
classes=['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']
data={};errors={}
for s in ['42','2027','3407']:
    pred=[];index=None
    for root,c in [(g,'G1'),(b,'G1_no_graph')]:
        z=pd.read_parquet(root/f'arch/predictions/{c}_seed_{s}_oof.parquet').set_index(['session','record'])
        assert z.index.is_unique and len(z)==704192
        if index is None:index=z.index;meta=z[['fold','window_key','activity','y']]
        z=z.loc[index]
        pd.testing.assert_frame_equal(meta,z[meta.columns])
        p=z.pred.values;y=z.y.values
        assert np.array_equal(p,z[['p_'+v for v in classes]].values.argmax(1))
        pred.append(p)
        for scope in ['fold_a','fold_b','OOF']:
            mask=np.ones(len(z),bool) if scope=='OOF' else z.fold.values==scope
            a=np.bincount((y[mask]*5+p[mask]).astype(int),minlength=25).reshape(5,5)
            n=a[1:].sum()
            d0=a.diagonal()
            data[c,s,scope]=dict(macro_f1=(2*d0/(a.sum(0)+a.sum(1))).mean(),accuracy=d0.sum()/a.sum(),
                normal_fp_rate=1-d0[0]/a[0].sum(),attack_to_normal_rate=a[1:,0].sum()/n,anomaly_recall=1-a[1:,0].sum()/n,
                type_confusion_rate=(a[1:,1:].sum()-d0[1:].sum())/n,DoS_recall=d0[2]/a[2].sum(),BruteForce_recall=d0[3]/a[3].sum())
            for act,tag in [('FTP-Patator','FTP_recall'),('SSH-Patator','SSH_recall')]:
                select=mask&(z.activity.values==act)
                if select.any():data[c,s,scope][tag]=np.mean(p[select]==3)
    a,bp=pred
    for scope in ['fold_a','fold_b','OOF']:
        mask=np.ones(len(z),bool) if scope=='OOF' else z.fold.values==scope
        for i,label in enumerate(classes):
            sel=mask&(y==i)
            bad=sel&(a!=y)&(bp!=y)
            cases=np.bincount((a[bad]==0).astype(int)*2+(bp[bad]==0).astype(int),minlength=4)[::-1]
            errors[scope,s,label]=np.array([sel.sum(),(sel&(a==y)&(bp==y)).sum(),(sel&(a==y)&(bp!=y)).sum(),(sel&(a!=y)&(bp==y)).sum(),bad.sum(),*(cases if i else [0]*4),bad.sum() if i else 0,bad.sum() if not i else 0])
        for label,labels in [('ALL_CLASSES',classes),('ALL_ATTACK',classes[1:])]:
            errors[scope,s,label]=sum(errors[scope,s,k] for k in labels)
for label in classes+['ALL_CLASSES','ALL_ATTACK']:
    for scope in ['fold_a','fold_b','OOF']:
        errors[scope,'mean',label]=np.mean([errors[scope,s,label] for s in ['42','2027','3407']],axis=0)
e=table('error_decomposition')
assert len(e)==len(errors)==84
for t in e.itertuples(index=False,name=None):
    close(t[4:15],errors[t[1],t[2],t[3]])
    assert t[-1]
same=table('same_key_2x2')
for t in same.fillna(0).itertuples(index=False,name=None):
    close(t[4:13],errors[t[1],t[2],t[3]][:9])
print('validated',len(e),'error rows and',len(same),'same-key rows')
for t in pairs.itertuples():
    if t.seed=='mean' or t.scope in ('fold_equal','group_equal'):continue
    scope='OOF' if t.scope=='per_seed_oof' else t.scope
    a,v=(data[c,t.seed,scope][t.metric] for c in ['G1','G1_no_graph'])
    close([t.A_value,t.B_value,t.delta],[a,v,a-v])
print('paired metrics from OOF passed')
for t in pairs[pairs.seed=='mean'].itertuples():
    scopes={'oof_mean_of_seeds':['per_seed_oof'],'all_3_cells':['per_seed_oof'],'all_6_cells':['fold_a','fold_b'],'fold_equal_mean_of_seeds':['fold_equal'],'group_equal_mean_of_seeds':['group_equal']}.get(t.scope,[t.scope])
    v=pairs[(pairs.seed!='mean')&(pairs.metric==t.metric)&pairs.scope.isin(scopes)]
    y=v.delta
    assert len(v)==t.n_cells
    close([t.mean_delta,t.sample_std,t.min_delta,t.worst_delta],[y.mean(),y.std(),y.min(),y.max() if t.metric in low else y.min()])
print('PASS',len(pairs[pairs.seed=='mean']),'summary rows')
unchanged=pd.read_csv(b/'comparisons/unchanged_artifacts.csv')
changed=pd.read_csv(b/'comparisons/changed_artifacts.csv')
for t in unchanged.itertuples():
    assert sha(d/t.path)==sha(b/t.path)==t.sha256,t.path
for t in changed.itertuples():
    assert sha(d/t.path)==t.original_sha256 and sha(b/t.path)==t.revised_sha256,t.path
print('verified comparison inventories',len(unchanged),len(changed))
for t in table('main_table').itertuples():
    if t.architecture not in ['G1','G1_no_graph']:continue
    seeds=[t.seed] if t.seed!='mean' else ['42','2027','3407']
    for key,field in dict(macro_f1='macro_f1',accuracy='accuracy',normal_fp_rate='normal_misclassification_rate',attack_to_normal_rate='attack_to_normal_rate',anomaly_recall='anomaly_recall',type_confusion_rate='type_confusion_rate',DoS_recall='recall_DoS_DDoS',BruteForce_recall='recall_BruteForce').items():
        close(np.mean([data[t.architecture,s,t.scope][key] for s in seeds]),getattr(t,field))
print('PASS primary tables 24 rows x 8 metrics')
