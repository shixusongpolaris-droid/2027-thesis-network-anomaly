"""122D paired OOF tables and preregistered decisions, with no training calls."""
from collections import defaultdict

import numpy as np
import pandas as pd

from scripts.p2.g3_122d import (ROOT, PROBS, KEY, PREP, CFG, FOLDS, SEEDS, CLASSES, guard,
                               paths, baseline, align, save, require, decide)
from scripts.p2.g3_diagnostics import MODES

PAIRS = ['A-B','A-P','B-P','A-N','B-N','P-N'] + ['A-'+m for m in MODES]
METRICS = ['macro','accuracy','recall','fpr','type_error','miss','web_precision',
           'brute_recall','dos_recall','min_recall','ssh_recall']


def scores(y, p, w, activity, ident, tables):
    cm = np.bincount(5*y+p,weights=w,minlength=25).reshape(5,5)
    t = cm.diagonal()
    support, estimated = cm.sum(1), cm.sum(0)
    rec = np.divide(t,support,out=np.full(5,np.nan),where=support>0)
    prec = np.divide(t,estimated,out=np.full(5,np.nan),where=estimated>0)
    f1 = np.divide(2*t,support+estimated,out=np.zeros(5),where=(support+estimated)>0)
    for k,c in enumerate(CLASSES):
        tables['classes'].append(dict(ident,true_class=c,support=support[k],predicted=estimated[k],
                correct=t[k],precision=prec[k],recall=rec[k],f1=f1[k],zero_recall=rec[k]==0,
                **dict(zip(['pred_'+x for x in CLASSES],cm[k]))))
    ssh = np.nan
    for label,idx in pd.Series(activity).groupby(pd.Series(activity)).indices.items():
        correct = p[idx]==y[idx]
        wt = w[idx] if w is not None else np.ones(len(idx))
        r = wt[correct].sum()/wt.sum()
        if label=='SSH-Patator':
            ssh = r
        tables['activities'].append(dict(ident,activity=label,n=len(idx),support=wt.sum(),
                    correct=wt[correct].sum(),recall=r))
    attacks = support[1:].sum()
    miss = cm[1:,0].sum()
    fp = support[0]-t[0]
    wrong = cm[1:,1:].sum()-t[1:].sum()
    return dict(ident,n=len(y),weight=cm.sum(),correct=t.sum(),attack=attacks,normal=support[0],
                fp=fp,missed=miss,type_wrong=wrong,accuracy=t.sum()/cm.sum(),macro=f1.mean(),
                recall=1-miss/attacks,fpr=fp/support[0],miss=miss/attacks,type_error=wrong/attacks,
                web_precision=prec[4],brute_recall=rec[3],dos_recall=rec[2],
                min_recall=np.nanmin(rec),ssh_recall=ssh)


def budget(y, score, ident, tables):
    normal = np.sort(score[y==0])[::-1]
    for b in [.001,.005,.01]:
        cap = int(len(normal)*b)
        threshold = normal[cap]
        flagged = score>threshold
        fp = flagged[y==0].sum()
        hits = flagged[y!=0].sum()
        require(fp<=cap, 'FPR budget')
        tables['fpr_budgets'].append(dict(ident,budget=b,threshold_strict_gt=threshold,fp=fp,
            normal=len(normal),actual_fpr=fp/len(normal),hits=hits,attack=(y!=0).sum(),recall=flagged[y!=0].mean()))


def paired(y, u, v, ident, tables):
    ix = np.arange(len(y))
    for k,c in enumerate(CLASSES+['ALL_ATTACK','ALL_CLASSES']):
        m = y==k if k<5 else (y!=0 if k==5 else y>=0)
        a,b = u==y,v==y
        wrong = m & ~a & ~b
        idx = ix[wrong & (y!=0)]
        cells = np.bincount(2*(u[idx]!=0)+(v[idx]!=0),minlength=4)
        row = dict(ident,true_class=c,n=m.sum(),both_right=(m&a&b).sum(),left_only=(m&a&~b).sum(),
                   right_only=(m&~a&b).sum(),both_wrong=wrong.sum(),both_miss=cells[0],
                   left_miss_right_type=cells[1],left_type_right_miss=cells[2],both_type=cells[3],
                   attack_both_wrong=len(idx),normal_both_fp=(wrong&(y==0)).sum(),flips=(m&(u!=v)).sum())
        require(row['both_wrong']==sum(cells)+row['normal_both_fp'],'partition')
        tables['paired_errors'].append(row)


def source(arm,seed,man):
    if arm in ['P','N']:
        return align(pd.read_parquet(baseline(arm,seed)),man)
    files = [(paths(arm,f,seed)['pred'] if arm in ['A','B'] else
              ROOT/'diagnostics'/f'{arm}_{f}_{seed}.parquet') for f in FOLDS]
    pred = align(pd.concat([pd.read_parquet(p) for p in files],ignore_index=True),man)
    if arm in ['A','B']:
        for c in ['oof_order','avail_window','node_index','target_order']:
            pred[c] = man[c]
        pred.to_parquet(ROOT/'arch/predictions'/f'{arm}_seed_{seed}_oof.parquet',index=False)
    return pred


def main():
    guard()
    man = pd.read_csv(PREP/'oof_manifest.csv.gz').sort_values('oof_order').reset_index(drop=True)
    groups = man[KEY].merge(pd.read_parquet(CFG['groups']),on=KEY,how='left',validate='1:1')
    require(groups.group_id.nunique()==148278 and (groups.groupby('group_id').group_id.transform('size')==
            groups.group_size).all() and (groups.y_raw==man.y).all(), 'group assignment')
    w = 1.0/groups.group_size.to_numpy()
    y = man.y.to_numpy(dtype=int)
    activity = man.activity.to_numpy()
    tables = defaultdict(list)
    all_rows = np.ones(len(man),dtype=bool)
    scopes = {'oof':all_rows, **{f:(man.fold==f).to_numpy() for f in FOLDS}}
    for seed in SEEDS:
        preds = {}
        for arm in ['A','B','P','N',*MODES]:
            df = source(arm,seed,man)
            p = preds[arm] = df.pred.to_numpy(dtype=int)
            score = 1-df.p_Normal.to_numpy(dtype=float)
            fold_rows = []
            for scope, m in dict(scopes, group_equal=all_rows).items():
                ident = dict(seed=seed,arm=arm,scope=scope)
                row = scores(y[m],p[m],w if scope=='group_equal' else None,activity[m],ident,tables)
                tables['metrics'].append(row)
                if scope in FOLDS:
                    fold_rows.append(row)
                if scope!='group_equal':
                    budget(y[m],score[m],ident,tables)
            tables['metrics'].append(dict(seed=seed,arm=arm,scope='fold_equal',
                **{k:np.mean([r[k] for r in fold_rows]) for k in METRICS}))
        for pair in PAIRS:
            left,right = pair.split('-')
            for scope,m in scopes.items():
                paired(y[m],preds[left][m],preds[right][m],dict(seed=seed,pair=pair,scope=scope),tables)
        print('tables',seed,flush=True)
    metrics = pd.DataFrame(tables['metrics'])
    wide = metrics.set_index(['arm','scope','seed'])[METRICS].sort_index()
    require(wide.index.is_unique and len(wide)==105,'scope rows')
    effects = {}
    for pair in PAIRS:
        l,r = pair.split('-')
        delta = wide.loc[l]-wide.loc[r]
        effects[pair] = {**delta.loc['oof'].to_dict('list'),'fold_macro':delta.loc['fold_equal'].macro.tolist()}
        tables['paired_deltas'].extend(delta.reset_index().assign(pair=pair).to_dict('records'))
        for scope, block in delta.groupby(level='scope'):
            for k in METRICS:
                v = block[k].droplevel('scope')
                if v.isna().any():
                    continue
                sign = -1 if k in ['miss','type_error','fpr'] else 1
                tables['paired_summary'].append(dict(pair=pair,scope=scope,metric=k,mean=v.mean(),
                   std=v.std(),variance=v.var(),wins=(sign*v>0).sum(),worst_seed=(sign*v).idxmin(),
                   worst_delta=v[(sign*v).idxmin()]))
    require(len(tables['paired_errors'])==len(PAIRS)*63,'paired coverage')
    dest = ROOT/'tables'
    dest.mkdir(exist_ok=True)
    for k,records in tables.items():
        pd.DataFrame(records).to_csv(dest/(k+'.csv'),index=False,na_rep='NA')
    means = metrics.groupby(['arm','scope'])[METRICS].mean()
    means.to_csv(dest/'means.csv',na_rep='NA')
    decision = decide(effects['A-B'],effects['A-P'],effects['A-N'])
    save(dest/'decision.json',decision)
    print(means.xs('oof',level='scope').to_string())
    print(decision)


if __name__=='__main__':
    main()
