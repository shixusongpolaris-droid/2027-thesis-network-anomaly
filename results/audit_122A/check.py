"""Run from project root. Read-only, no training code imported."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
base=Path("results/p2")
r=base/"m4b_no_service_20261231_1250"
g=base/"m4b_20261230_1930"
n=base/"m4b_nograph_120b_20261231_1045"
prep=base/"m3_20261230_1400/prepared"
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
for path in (r/'checksums.txt',r/'g3/checksums.txt',r/'g3/phase2_no_service/checksums.txt',
             Path('results/audit_121/post_audit_checksums.txt'),prep/'prepared_checksums.txt',g/'checksums.txt',n/'checksums.txt'):
    lines=path.read_text().splitlines()
    for line in lines:
        h,f=line.split(maxsplit=1)
        assert sha(path.parent/f)==h,f
    print('PASS checksums',path,len(lines))
assert sha(next(Path("docs").glob('122-*'))).startswith("a8abfeb090cbdcc51f6e71f3259d6990")
assert sha(r/'config_snapshot.yaml')==sha(Path('configs/p2/m4b_no_service_protocol.yaml'))
for src in (r/'snapshots/train/scripts/p2').glob('*.py'):
    if sha(src)!=sha(Path('scripts/p2')/src.name):print('Changed since training:',src.name)
classes=['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']
probs=['p_'+c for c in classes]
key=['session','record']
def align(df):
    assert len(df)==704192 and not df.duplicated(key).any()
    return df.set_index(key).sort_index()
m=align(pd.read_csv(prep/'oof_manifest.csv.gz'))
assert (m.window_key==m.index.get_level_values('session')+'|'+m.avail_window).all()
group=align(pd.read_parquet(base/'m4_preflight_20261230_1608/scoring/group_assign.parquet'))
assert group.index.equals(m.index) and group.group_id.nunique()==148278
w=1/group.groupby('group_id').group_id.transform('size').to_numpy()
np.testing.assert_allclose(w,1/group.group_size)
y=m.y.to_numpy(dtype=int)
a=(m.fold=='fold_a').to_numpy()
assert a.sum()==227699 and (m.fold=='fold_b').sum()==476493
assert m.window_key.nunique()==301 and m.groupby('window_key').fold.nunique().max()==1
masks={'per_seed_oof':np.ones(len(y),bool),'fold_a':a,'fold_b':~a}
arms=['G1','G1_no_service','G1_no_graph']
table=pd.read_csv(r/'m4b_no_service_main_table.csv').set_index(['arm','seed','scope'])
decomp=pd.read_csv(r/'m4b_no_service_error_decomposition.csv')
print('Error CSV:',len(decomp),'rows,',decomp.true_class.isna().sum(),'unlabelled rows, support',decomp.loc[decomp.true_class.isna(),'n_support'].sum())
fields=['accuracy','macro_f1','anomaly_recall','normal_fp_rate','type_confusion_rate','DoS_recall','BruteForce_recall']
def stats(y,p,w=None):
    cm=np.bincount(5*y+p,weights=w,minlength=25).reshape(5,5)
    tp=cm.diagonal()
    pos=cm.sum(1)
    f1=2*tp/(pos+cm.sum(0))
    return np.array([tp.sum()/pos.sum(),f1.mean(),1-cm[1:,0].sum()/pos[1:].sum(),cm[0,1:].sum()/pos[0],
                     (cm[1:,1:].sum()-tp[1:].sum())/pos[1:].sum(),tp[2]/pos[2],tp[3]/pos[3]]),f1
f1s={arm:[] for arm in arms}
metrics={arm:[] for arm in arms}
bidirectional=np.zeros(5,int)
splits=[]
for seed in (42,2027,3407):
    preds=[]
    for arm,root in zip(arms,[g,r,n]):
        rel=Path(f'arch/predictions/{arm}_seed_{seed}_oof.parquet')
        t=align(pd.read_parquet(root/rel))
        assert t.index.equals(m.index) and (t.seed==seed).all() and (t.candidate==arm).all()
        for c in ['oof_order','window_key','y','fold','activity','capture_batch']+([] if arm=='G1' else ['avail_window']):
            assert (t[c]==m[c]).all(),(arm,c)
        if arm=='G1_no_service':
            parts=align(pd.concat([pd.read_parquet(r/f'arch/predictions/per_run/{arm}/{f}_seed_{seed}.parquet')
                                   for f in ['fold_a','fold_b']]))
            pd.testing.assert_frame_equal(parts,t[parts.columns],check_dtype=False,check_exact=True)
        if arm=='G1_no_graph': assert sha(r/rel)==sha(root/rel)
        if arm=='G1':
            rt=align(pd.read_parquet(r/'arch/replay/g1_predictions'/rel.name))
            assert rt.index.equals(t.index)
            np.testing.assert_array_equal(t[probs+['pred']],rt[probs+['pred']])
        pp=t[probs].to_numpy()
        assert np.isfinite(pp).all() and pp.min()>=0 and pp.max()<=1 and abs(pp.sum(1)-1).max()<1e-5
        p=pp.argmax(1)
        np.testing.assert_array_equal(p,t.pred)
        preds.append(p)
        s={k:stats(y[v],p[v])[0] for k,v in masks.items()}
        s['fold_equal']=(s['fold_a']+s['fold_b'])/2
        s['group_equal']=stats(y,p,w)[0]
        for scope,val in s.items():
            np.testing.assert_allclose(val,table.loc[(arm,str(seed),scope),fields].to_numpy(float),atol=1e-9)
        metrics[arm].append(list(s.values()))
        f1s[arm].append(stats(y,p)[1])
        print(seed,arm,'pooled',s['per_seed_oof'].round(6))
    u,v,z=preds
    for cname,mask in [('all',y>=0),('attacks',y!=0)]:
        for fold in [a,~a]:
            assert np.any(mask&fold&(u==y)&(z!=y)) and np.any(mask&fold&(u!=y)&(z==y))
    print('PASS merged vs raw predictions; bidirectional on all rows and on attack subset in both folds',seed)
    for scope,mask in masks.items():
        for i,c in enumerate(classes):
            sub=mask&(y==i)
            both=sub&(u!=i)&(v!=i)
            data=[sub.sum(),(sub&(u==i)&(v==i)).sum(),(sub&(u==i)&(v!=i)).sum(),(sub&(v==i)&(u!=i)).sum(),both.sum()]
            row=decomp[(decomp.seed==seed)&(decomp.scope==scope)&(decomp.true_class==c)]
            assert len(row)==1
            np.testing.assert_array_equal(row.iloc[0,3:8].to_numpy(int),data)
            if i:
                parts=[(both&x1&x2).sum() for x1,x2 in [(u==0,v==0),(u==0,v!=0),(u!=0,v==0),(u!=0,v!=0)]]
                np.testing.assert_array_equal(row.iloc[0,8:12].to_numpy(int),parts)
                if scope=='per_seed_oof':splits.append(parts)
            if scope!='per_seed_oof':
                only=[(sub&(u==i)&(z!=i)).sum(),(sub&(z==i)&(u!=i)).sum()]
                bidirectional[i]+=int(min(only)>0)
                if min(only)==0:print('One-sided G1 vs no_graph',seed,scope,c,only)
        if scope=='per_seed_oof':continue
        stem=f'{scope}_seed_{seed}'
        def task(folder,suffix):
            return r/'arch'/folder/arms[1]/(stem+'.'+suffix)
        result=json.loads(task('results','json').read_text())
        logs=[json.loads(l) for l in task('logs','jsonl').read_text().splitlines()]
        trace=json.loads(task('order_traces','json').read_text())
        assert sha(task('checkpoints','pt'))==result['checkpoint']['sha256']
        assert result['n_params']==47653 and len(logs)==result['epochs_run']
        assert result['log_sha256']==sha(task('logs','jsonl'))
        best=-1;be=0
        for epoch,row in enumerate(logs,1):
            score=row['val']['pooled']['macro_f1_fixed5']
            if score>best+1e-5:best=score;be=epoch
            assert row['epoch']==epoch and be==row['best_epoch_so_far']
            assert row['n_train_graphs']==(142 if scope=='fold_a' else 159)
            assert epoch==len(logs) or epoch-be<6
        assert be==result['best_epoch'] and (len(logs)-be==6 or len(logs)==61)
        assert abs(best-stats(y[mask],v[mask])[0][1])<1e-10
        assert trace['actual_forward_count']==len(logs)*row['n_train_graphs'] and trace['all_epochs_match']
        seq=m.loc[~mask,['target_order','window_key']].drop_duplicates().sort_values('target_order')
        assert seq.to_dict('records')==trace['planned_train_order']
        print('PASS',stem,'best/epochs',be,len(logs),'forwards',trace['actual_forward_count'])
print('Both sides correct on distinct rows, cells out of 6',classes,bidirectional)
print('Both wrong, 4 attack splits, avg per seed',np.sum(splits,axis=0)/3)
print('Metrics',fields)
for arm in arms:
    print(arm,'mean by scope: pooled / A / B / fold equal / group equal\n',np.mean(metrics[arm],axis=0).round(7))
    print(arm,'mean class F1',np.mean(f1s[arm],axis=0).round(7))
print('G1 minus no graph: class contribution to macro-F1 (pp)',((np.mean(f1s[arms[0]],0)-np.mean(f1s[arms[2]],0))*20).round(4))
print('PASS independent: 9 OOF files, 45 scope rows x 7 metrics, 45 effective decomposition rows, 6 early stops')
