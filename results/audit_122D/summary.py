from pathlib import Path
import pandas as pd
import numpy as np
r=Path('results/p2/g3_122d')
t=r/'tables'
x=pd.read_csv(t/'metrics.csv')
cols=['macro','accuracy','fpr','recall','type_error','web_precision','brute_recall','dos_recall','ssh_recall']
print('Pooled means (%)')
print((x[x.scope=='oof'].groupby('arm')[cols].mean()*100).round(4).to_string())
print('Seeds, (%)')
print((x[x.scope=='oof'].pivot(index='arm',columns='seed',values=['macro','accuracy'])*100).round(4).to_string())
print('Scopes (%)')
print((x.groupby(['arm','scope']).macro.mean().unstack()*100).round(4))
print('Focus (%)')
print((x[x.scope.isin(['fold_a','fold_b'])].groupby(['arm','scope'])[['dos_recall','brute_recall','ssh_recall','min_recall']].mean()*100).round(3))
j=pd.read_csv(t/'paired_summary.csv')
print(j[(j.scope=='oof')&j.pair.isin(['A-B','A-P','A-N'])&j.metric.isin(cols[:5])].round(6).to_string(index=False))
g=pd.concat([pd.read_csv(f) for f in sorted((r/'diagnostics').glob('gate_*.csv'))])
w=g[g.group=='window_key']
modes=['zero','one','mean']
print('Windows')
for s,v in w.groupby('seed'):
    print(s,len(v),v.n.sum(),v.eligible.sum(),v.all_low_count.sum(),[(k,round(np.average(v[k],weights=v.eligible),5)) for k in ['low','high','z_avg','ratio_avg']])
    for m in modes:
        print(m,[v[m+'_'+k].sum() for k in ['flips','gain','loss','net']],[(v[m+'_flips']==0).sum(),(v[m+'_net']>0).sum(),(v[m+'_net']<0).sum()])
print('by class')
print(g[g.group=='y'].groupby(['seed','value'])[['n','zero_net','one_net','mean_net']].sum())
print('window intersection')
p=w.pivot(index='value',columns='seed',values='zero_flips')
print((p==0).all(axis=1).sum(),p[(p==0).all(axis=1)].head())
print('Budget')
b=pd.read_csv(t/'fpr_budgets.csv')
print((b[b.scope=='oof'].groupby(['arm','budget']).recall.mean().unstack()*100).round(3))
