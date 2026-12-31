"""Read-only checks from project root. No 126 or training imports."""
from pathlib import Path
import json, hashlib, yaml
import pandas as pd
import numpy as np

R=Path('results/p2/g3_cap_126_20261231_2340')
G=Path('results/p2/g3_122d')
D=Path('results/audit_126')
out=Path(__file__).resolve().parent
K=['session','record']
names=['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(next(Path('docs').glob('126-*')))==read(D/'post_audit_verification.json')['checks'][0]['expected']['sha']
def same(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: same(a[k],b[k])
    elif isinstance(a,float):
        np.testing.assert_allclose(a,b,atol=1e-15,rtol=0)
    else: assert a==b
allcfg=[]
for d in sorted(R.parent.glob('g3_cap_126_20261231_*')):
    cfg=yaml.safe_load((d/'snapshot/configs/p2/g3_cap_125.yaml').read_text())
    assert cfg.pop('output')==str(d)
    allcfg.append(cfg)
    if (d/'decision.json').exists():
        for p in sorted((R/'predictions').glob('*.parquet')):
            assert sha(d/'predictions'/p.name)==sha(p)
        same(read(d/'decision.json')['experimental_performance'],read(R/'decision.json')['experimental_performance'])
assert len(allcfg)==8 and all(c==allcfg[0] for c in allcfg)
for p in (R/'snapshot').rglob('*'):
    if p.is_file(): assert sha(p)==sha(p.relative_to(R/'snapshot'))
print('PASS 8 same configs except output, completed versions 2320-2340 prediction and decision agreement')
def table(name,ks):
    t=pd.read_csv(R/(name+'.csv')).set_index(ks)
    assert t.index.is_unique
    return t.sort_index()
metrics=table('metrics',['model','seed','scope'])
classes=table('classes',['model','seed','scope','class'])
confusions=table('confusions',['model','seed','scope','actual','predicted'])
pairs=table('paired_counts',['seed','scope','flow_group'])
five=table('paired_fiveclass',['seed','scope','class'])
windows=table('windows',['seed','window_key'])
ranges=table('window_ranges',['seed','range'])
trig=table('trigger_rates',['seed','scope','class'])
summary=table('trigger_summary',['seed','scope'])
def eq(a,b):
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),atol=1e-9,rtol=1e-12,equal_nan=True)
def verify(row,**kwargs):
    eq(row[list(kwargs)].values,list(kwargs.values()))
def rate(n,d):
    return n/d if d else np.nan
man=pd.read_csv('results/p2/m3_20261230_1400/prepared/oof_manifest.csv.gz').set_index(K)
assert man.index.is_unique and len(man)==704192
y=man.y.to_numpy(dtype=int)
h=(man.activity=='DoS Hulk').values
hw=man.window_key.isin(man.window_key[h]).values
two=man.window_key.isin(['Wed|2017-07-05 10:59:00','Wed|2017-07-05 11:00:00']).values
fb=(man.fold=='fold_b').values
masks={'oof':y>=0,'fold_a':~fb,'fold_b':fb,'fold_b_all142':fb,'key2':two,'hulk18':hw,'hulk_other16':hw&~two,'non_hulk124':fb&~hw}
ix={k:i for k,i in man.groupby('window_key').indices.items() if fb[i[0]]}
assert len(ix)==142
sn=[]; records=[]; detail=[]; drop=[]; checkn=[0,0,0,0]
ts=[]
for seed in [42,2027,3407]:
    s=str(seed)
    d=pd.concat([pd.read_parquet(R/f'predictions/{f}_seed_{s}.parquet') for f in ('fold_a','fold_b')]).set_index(K)
    assert d.index.is_unique and len(d)==len(man) and (d.seed==seed).all()
    d=d.loc[man.index]
    for k in ('fold','window_key','avail_window','target_order','y','activity','capture_batch','oof_order','node_index','n_window_nodes','n_window_supervised'):
        np.testing.assert_array_equal(man[k],d[k])
    a,c=d.pred_A.to_numpy(),d.pred_C.to_numpy()
    t=(d.R>d.F).to_numpy()
    for col in ['s','ratio_before','ratio_after']:
        for pct in ([.05,.50,.95] if col=='s' else [.50,.95]):
            eq(d.loc[t,col].quantile(pct),summary.loc[(s,'oof'),col+'_p%02d'%int(pct*100)])
    assert np.array_equal(t,d.triggered) and (d.R_cap<=d.F+1e-6*np.maximum(1,d.F)).all()
    assert d.incoming.all() and (d.loc[~t,'s']==1).all()
    ts.append(d.loc[t,['s','ratio_before','ratio_after']])
    prob={}
    for arm in 'AC':
        q=prob[arm]=d[[f'p_{arm}_{i}' for i in names]].to_numpy()
        assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1 and abs(q.sum(1)-1).max()<1e-5
        np.testing.assert_array_equal(q.argmax(1),d['pred_'+arm])
    np.testing.assert_array_equal(prob['A'][~t],prob['C'][~t])
    base=pd.read_parquet(G/f'arch/predictions/A_seed_{seed}_oof.parquet').set_index(K).loc[man.index]
    np.testing.assert_array_equal(prob['A'],base[['p_'+n for n in names]].values)
    for scope,m in masks.items():
        if scope in ('oof','fold_a','fold_b'):
            verify(summary.loc[(s,scope)],n=m.sum(),triggered=(m&t).sum(),flips=(m&(a!=c)).sum())
            for cl,clmask in [('ALL',m)]+[(n,m&(y==i)) for i,n in enumerate(names)]:
                verify(trig.loc[(seed,scope,cl)],n=clmask.sum(),triggered=(clmask&t).sum(),trigger_rate=t[clmask].mean())
        for arm,p in [('A',a),('C',c)]:
            cm=np.bincount(y[m]*5+p[m],minlength=25).reshape(5,5)
            tp=cm.diagonal()
            true=cm.sum(1)
            pred=cm.sum(0)
            f=2*tp/np.maximum(true+pred,1)
            miss=cm[1:,0].sum()
            fp=cm[0,1:].sum()
            wrong=cm[1:,1:].sum()-tp[1:].sum()
            vals=dict(n=m.sum(),macro_f1=f.mean(),accuracy=tp.sum()/m.sum(),anomaly_recall=1-miss/true[1:].sum(),
                normal_fp_rate=fp/true[0],type_confusion_rate=wrong/true[1:].sum(),miss=miss,normal_fp=fp,type_confusion=wrong)
            verify(metrics.loc[(arm,s,scope)],**vals,attack_support=true[1:].sum(),normal_support=true[0],correct=tp.sum(),attack_correct=tp[1:].sum(),normal_correct=tp[0],trigger_n=t[m].sum())
            eq(confusions.loc[(arm,s,scope),:].loc[pd.MultiIndex.from_product([names,names]),'count'].values.reshape(5,5),cm)
            checkn[0]+=1
            records.append(dict(arm=arm,seed=seed,scope=scope,**vals,**dict(zip(names,f))))
            for j,n in enumerate(names):
                verify(classes.loc[(arm,s,scope,n)],support=true[j],predicted=pred[j],tp=tp[j],precision=rate(tp[j],pred[j]),f1=rate(2*tp[j],true[j]+pred[j]),recall=rate(tp[j],true[j]))
                checkn[1]+=1
                if arm=='C' and scope in ['fold_a','fold_b'] and true[j] and tp[j]==0 and ((a==j)&(y==j)&m).any():
                    drop.append((seed,scope,n))
        for group,mask in [('attack_all',m&(y!=0)),('normal',m&(y==0)),('Hulk',m&h),('attack_other',m&(y!=0)&~h)]:
            if not mask.any():continue
            u=((a==0)!=(y==0))[mask]; v=((c==0)!=(y==0))[mask]
            z=np.bincount(2*u+v,minlength=4)
            verify(pairs.loc[(s,scope,group)],n_support=mask.sum(),always_good=z[0],new_bad=z[1],rescued=z[2],always_bad=z[3],bad_old=u.sum(),bad_new=v.sum(),bad_delta=v.sum()-u.sum())
            checkn[2]+=1
        for n,mask in [('ALL_CLASSES',m)]+[(n,m&(y==i)) for i,n in enumerate(names)]:
            if not mask.any(): continue
            verify(five.loc[(s,scope,n)],n_support=mask.sum(),corrected=(mask&(a!=y)&(c==y)).sum(),new_incorrect=(mask&(a==y)&(c!=y)).sum())
            checkn[3]+=1
    for key,i in ix.items():
        ht=i[h[i]]; nt=i[y[i]==0]
        verify(windows.loc[(seed,key)],hulk_support=len(ht),normal_support=len(nt),A_hulk_miss=(a[ht]==0).sum(),
               C_hulk_miss=(c[ht]==0).sum(),A_normal_fp=(a[nt]!=0).sum(),C_normal_fp=(c[nt]!=0).sum(),trigger_n=t[i].sum())
    z=windows.loc[seed].query('hulk_support>0')
    change=z.A_hulk_miss-z.C_hulk_miss
    print('Hulk windows improved/tied/worse',seed,(change>0).sum(),(change==0).sum(),(change<0).sum())
    for name in list(masks)[3:]:
        w=windows.loc[seed].loc[[k for k,i in ix.items() if masks[name][i[0]]]]
        assert (y[masks['hulk18'] & ~h]==0).all()
        verify(ranges.loc[(s,name)],n_windows=len(w),hulk_support=w.hulk_support.sum(),normal_support=w.normal_support.sum(),trigger_rate=t[masks[name]].mean())
        for tag,sel in [('hulk','miss'),('normal','fp')]:
            den=w[tag+'_support']
            for arm in 'AC':
                num=w[f'{arm}_{tag}_{sel}']
                verify(ranges.loc[(s,name)],**{f'{arm}_{tag}_{sel}':num.sum(),f'{arm}_{tag}_flow_{sel}_rate':rate(num.sum(),den.sum()),f'{arm}_{tag}_window_{sel}_rate':(num/den).mean()})
    for (fold,activity),i in man.groupby(['fold','activity']).indices.items():
        for arm,p in [('A',a),('C',c)]:
            detail.append(dict(seed=seed,fold=fold,activity=activity,arm=arm,n=len(i),correct=(p[i]==y[i]).sum(),
                      predicted_normal=(p[i]==0).sum(),recall=(p[i]==y[i]).mean(),trigger=t[i].sum()))
    sn.append(dict(seed=seed,flips=(a!=c).sum(),triggers=t.sum(),miss_reduction=((a==0)&(y>0)).sum()-((c==0)&(y>0)).sum(),
        fp_increase=((c!=0)&(y==0)).sum()-((a!=0)&(y==0)).sum(),net_correct=(c==y).sum()-(a==y).sum()))
    diff=d[(a!=c)]
    diff.groupby(['fold','activity','pred_A','pred_C']).size().rename('n').to_csv(out/f'changes_{seed}.csv')
    print('PASS',seed,flush=True)
for frame in [metrics,classes,confusions,pairs,five,ranges]:
    dat=frame.reset_index()
    keys=[k for k in frame.index.names if k!='seed']
    ind=dat[dat.aggregation=='per_seed']
    avg=dat[dat.aggregation=='seed_mean'].set_index(keys)
    columns=ind.select_dtypes(include='number').columns
    agg=ind.groupby(keys)[columns].agg(lambda x: x.mean(skipna=False)).reindex(avg.index)
    for col in columns:
        if not np.allclose(agg[col],avg[col],equal_nan=True,atol=1e-9,rtol=1e-12):
            assert col=='normal_correct' and avg[col].isna().all()
            print('WARN missing summary field',col,len(avg))
    if 'fold_equal' in set(dat.aggregation):
        cols=[k for k in keys if k!='scope']
        fe=dat[dat.aggregation=='fold_equal'].set_index(cols)
        exp=ind[ind.scope.isin(['fold_a','fold_b'])].groupby(cols)[columns].agg(lambda x: x.mean(skipna=False)).reindex(fe.index)
        for col in columns:
            if not np.allclose(exp[col],fe[col],equal_nan=True,atol=1e-9,rtol=1e-12):
                assert col=='normal_correct' and fe[col].isna().all()
                print('WARN missing fold_equal field',col,len(fe))
tmp=metrics.reset_index().query("seed=='mean'")[['model','scope','normal_support','normal_fp']].copy()
tmp['normal_correct']=tmp.normal_support-tmp.normal_fp
tmp.to_csv(out/'normal_correct.csv',index=False)
print('per seed rows combined: metrics, classes, detection, five-class',checkn)
print(pd.DataFrame(sn).to_string(index=False))
print('pooled triggered quantiles',pd.concat(ts).quantile([0,.05,.5,.95,1]).to_string())
act=pd.DataFrame(detail)
act.to_csv(out/'activities.csv',index=False)
print(act[(act.activity=='SSH-Patator')|((act.fold=='fold_a')&act.activity.str.startswith('DoS'))].groupby(['activity','arm']).recall.mean())
scores=pd.DataFrame(records).set_index(['arm','scope','seed']).sort_index()
scores.to_csv(out/'scores.csv')
delta=(scores.loc['C']-scores.loc['A'])*100
print('pp',delta.loc[['oof','fold_a','fold_b'],['macro_f1','accuracy','anomaly_recall','normal_fp_rate',*names]].round(5).to_string())
print('mean diffs pp',delta.groupby(level='scope').mean().loc[['oof','fold_a','fold_b'],['macro_f1','accuracy','anomaly_recall','normal_fp_rate',*names]].round(6).to_string())
print('2027 OOF',scores.loc[(['A','C'],'oof',2027),names].to_string())
p=delta.loc['oof']
macro=p.macro_f1
fold=delta.loc[['fold_a','fold_b']].macro_f1.mean()
rules=dict(macro=bool(macro.mean()>0 and sum(macro>0)>=2 and macro.min()>=-.5 and fold>0),
           accuracy=p.accuracy.mean()>=-.5,anomaly_recall=p.anomaly_recall.mean()>=-1,
           normal_fp_rate=p.normal_fp_rate.mean()<=.5,type_confusion_rate=p.type_confusion_rate.mean()<=1,
           minority=not drop and min(p.WebAttack.mean(),p.BruteForce.mean())>=-1,
           concentration=all(delta.loc[(sc,3407),'miss']<0 for sc in ['key2','hulk18']) and delta.loc['hulk18'].miss.mean()<0,
           trigger=any(i['triggers'] for i in sn))
result=read(R/'decision.json')['experimental_performance']
assert rules=={k:v['pass'] for k,v in result['rules'].items()}
assert all(rules.values())==result['all_rules_pass']==False and result['recommendation']=='stop'
print('PASS decisions',rules,'fold_equal',fold,'worst',macro.min())
