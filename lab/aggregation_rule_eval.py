# -*- coding: utf-8 -*-
"""Evaluate candidate window aggregation rule on all existing datasets:
alert = (n>=40 and full_frac>=0.05) or (n > 2*max_normal_window_flows); skip first window (warm-up).
Uses current_plus_full_topk.json (full-branch flow scores + window rows), no attack labels.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
REPO=Path(__file__).resolve().parents[1]; LAB=REPO/'datasets'/'experiments'/'vm_lab'
res=json.loads((LAB/'current_plus_full_topk.json').read_text())
norm={'c6':'lab_campaign6_predictions.csv','c7':'lab_campaign7_predictions.csv','c8':'lab_campaign8_predictions.csv','new_machine2':'new_machine_normal_predictions.csv','new_machine3':'new_machine3_normal_predictions.csv'}
out={}
for name,r in res.items():
 d=pd.read_csv(LAB/norm[name]); nr=d[d['y']==0]; maxn=int(nr.groupby(nr['window_1min'].astype(str).str[11:16]).size().max()); rows=r['rows'][1:]  # warm-up first window
 alerts=[]
 for x in rows:
  a=(x['n']>=40 and x['full_frac']>=0.05) or (x['n']>2*maxn)
  alerts.append({'time':x['time'],'n':x['n'],'attack':x['attack'],'full_frac':x['full_frac'],'alert':bool(a)})
 y=np.array([x['attack'] for x in alerts]); a=np.array([x['alert'] for x in alerts]); tp=int((a&y).sum()); fp=int((a&~y).sum()); fn=int((~a&y).sum()); tn=int((~a&~y).sum())
 out[name]={'max_normal_window_flows':maxn,'tp':tp,'fp':fp,'fn':fn,'tn':tn,'alerts':alerts}
 print(name,'maxn',maxn,'TP/FP/FN/TN',tp,fp,fn,tn,'alerts',[x['time'] for x in alerts if x['alert']],flush=True)
(LAB/'aggregation_rule_eval.json').write_text(json.dumps(out,indent=1),encoding='utf-8'); print('saved',flush=True)
