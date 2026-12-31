"""Review paired worst cases, split simultaneous errors, and calculate descriptive ROC points."""
from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).parent
r=Path('results/p2/m4b_nograph_20261231_0930')
g=r.parent/'m4b_20261230_1930'
base=pd.read_csv(o/'metrics.csv')
d=pd.read_csv(r/'m4b_nograph_paired_deltas.csv')
fix=[]
for t in d[(d.direction=='lower_better')&(d.seed=='mean')].itertuples():
    a=base
    if t.scope=='oof_mean_of_seeds':a=a[a.scope=='OOF']
    elif t.scope=='all_6_cells':a=a[a.scope!='OOF']
    else:a=a[a.scope==t.scope]
    f={'attack_to_normal_rate':'anomaly_recall','normal_fp_rate':'normal_misclassification_rate','type_confusion_rate':'type_confusion_rate'}[t.metric]
    v=a.pivot(index=['seed','scope'],columns='model',values=f)
    delta=(v.G1-v.G1_no_graph)*(-1 if t.metric=='attack_to_normal_rate' else 1)
    assert np.isclose(t.mean_delta,delta.mean()) and np.isclose(t.worst_delta,delta.min())
    s,fold=delta.idxmax()
    fix.append([t.scope,t.metric,t.worst_seed,t.worst_delta,s,fold,delta.max()])
x=pd.DataFrame(fix,columns='scope metric reported_seed reported_delta worst_seed worst_fold worst_delta'.split())
print(x.to_string(index=False));x.to_csv(o/'worst.csv',index=False)
cells=[];roc=[]
for s in [42,2027,3407]:
    for fold in ['fold_a','fold_b']:
        preds=[]
        for folder,name in [(g,'G1'),(r,'G1_no_graph')]:
            p=pd.read_parquet(folder/f'arch/predictions/per_run/{name}/{fold}_seed_{s}.parquet').set_index(['session','record'])
            if not preds: index=p.index;y=p.y.to_numpy()
            else:p=p.loc[index];assert (y==p.y.values).all()
            preds.append(p.pred.values)
            # Compare empirical ROC at fixed FP limits within each fold/seed, with ties kept intact.
            neg=np.sort(p.p_Normal.values[y==0])
            pos=np.sort(p.p_Normal.values[y!=0])
            for cap in [.001,.005,.01]:
                cut=neg[int(np.floor(len(neg)*cap))]
                fp=np.searchsorted(neg,cut,side='left')/len(neg)
                tp=np.searchsorted(pos,cut,side='left')/len(pos)
                assert fp<=cap
                roc.append([name,s,fold,cap,fp,tp,len(pos)])
        a,b=preds
        for label in range(1,5):
            sel=(y==label)&(a!=label)&(b!=label)
            counts=np.bincount((a[sel]!=0).astype(int)*2+(b[sel]!=0).astype(int),minlength=4)
            cells.append([s,fold,label,*counts])
e=pd.DataFrame(cells,columns='seed fold label both_miss only_G1_miss only_no_graph_miss both_wrong_attack_type'.split())
e.to_csv(o/'error_cells.csv',index=False)
q=e.groupby('seed').sum(numeric_only=True).drop(columns='label')
print(q);print(q.mean());print('both_wrong',q.sum(axis=1).mean())
print('original 2x2 means')
z=pd.read_csv(r/'m4b_nograph_same_key_2x2.csv')
print(z[(z.seed=='mean')&(z.scope=='OOF')].sum(numeric_only=True).head(7))
v=pd.DataFrame(roc,columns='model seed fold cap actual_fpr attack_recall attack_n'.split())
v.to_csv(o/'roc.csv',index=False)
print(v.groupby(['cap','fold','model']).mean()[['actual_fpr','attack_recall']])
w=v.pivot(index=['cap','fold','seed'],columns='model',values='attack_recall')
print((w.G1-w.G1_no_graph).unstack())
