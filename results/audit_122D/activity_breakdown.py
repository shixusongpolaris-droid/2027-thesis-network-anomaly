"""Localize mistakes for the predeclared attack subtypes by seed and window."""
import pandas as pd
from pathlib import Path
r=Path('results/p2/g3_122d')
base=Path('results/p2/m4b_no_service_122b_20261231_1500/arch')
rows=[]
for s in [42,2027,3407]:
    inputs={a:r/f'arch/predictions/{a}_seed_{s}_oof.parquet' for a in 'AB'}
    inputs['P']=base/f'replay/g1_predictions/G1_seed_{s}_oof.parquet'
    inputs['N']=base/f'predictions/G1_no_graph_seed_{s}_oof.parquet'
    for a,p in inputs.items():
        df=pd.read_parquet(p,columns=['y','pred','activity','window_key','fold'])
        x=df.loc[df.y!=0].copy()
        x['missed']=x.pred==0
        x['correct']=x.pred==x.y
        x['type_error']=~(x.missed|x.correct)
        t=x.groupby(['activity','fold','window_key'])[['missed','correct','type_error']].sum().reset_index()
        t['total']=t.missed+t.correct+t.type_error
        rows.append(t.assign(arm=a,seed=s))
out=pd.concat(rows,ignore_index=True)
out.to_csv(r/'tables/activity_windows.csv',index=False)
print(out[out.activity=='DoS Hulk'].groupby(['seed','arm'])[['total','correct','missed','type_error']].sum())
print(out[(out.arm=='A')&(out.seed==3407)].nlargest(5,'missed').to_string(index=False))
