# -*- coding: utf-8 -*-
"""Build replay data for the Web dashboard from campaign8 AE scores."""
import json
from pathlib import Path
import numpy as np, pandas as pd
REPO=Path(__file__).resolve().parents[1]; LAB=REPO/'datasets'/'experiments'/'vm_lab'; OUT=REPO/'web'/'data'/'c8_replay.json'
d=pd.read_csv(LAB/'lab_campaign8_predictions.csv'); y=d['y'].to_numpy(); yb=(y!=0).astype(int)
s=np.load(LAB/'cicids_plus_target_normal_ae_c8_metrics_scores.npz')['lab_campaign8']
ni=np.flatnonzero(yb==0); rng=np.random.RandomState(12345); rng.shuffle(ni); ical=ni[int(len(ni)*.7):]
thr=float(np.quantile(s[ical],.99))
classes={0:'Normal',1:'Scan',2:'DoS/DDoS',3:'BruteForce',4:'WebAttack',5:'Botnet'}
df=pd.DataFrame({'window':d['window_1min'].astype(str).str[11:16].to_numpy(),'y':y,'score':s})
rows=[]
for w,sub in df.groupby('window',sort=True):
    cnt={classes[k]:int(v) for k,v in sub['y'].value_counts().sort_index().items()}
    mean=float(sub['score'].mean()); mx=float(sub['score'].max()); frac=float((sub['score']>thr).mean()); attack=bool((sub['y']!=0).any())
    rows.append({'time':w,'flows':int(len(sub)),'score':round(mean,6),'max_score':round(mx,6),'frac_above_flow_threshold':round(frac,4),'true_attack':attack,'true_labels':cnt,'alert':bool(mean>thr)})
payload={'campaign':'campaign8','title':'VM Lab · 异常流量监测（回放）','t0':'2026-12-26T21:01:02','window_seconds':60,
 'model':'Autoencoder 99维（76 flow + 23 temporal）','training':'CICIDS2017 Normal 30,000 + campaign8 Normal train 853（70%）',
 'calibration':'campaign8 Normal calibration 366（30%）；flow 阈值=99% 分位','target_attack_used':False,
 'flow_threshold':round(thr,6),'window_score':'mean(flow anomaly score)','window_alert_rule':'mean > flow_threshold',
 'windows':rows}
OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(payload,ensure_ascii=False,indent=1),encoding='utf-8')
print(json.dumps(payload,ensure_ascii=False,indent=1))
