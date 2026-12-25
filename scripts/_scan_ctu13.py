# -*- coding: utf-8 -*-
"""Scan CTU-13 original binetflow CSVs for per-minute label counts."""
import glob, json, os
from pathlib import Path
import pandas as pd
from _paths import EXPERIMENTS

SRC = Path("datasets/raw/CTU13_kaggle/CSV-originals")
OUT = Path(EXPERIMENTS) / "CTU13"; OUT.mkdir(parents=True, exist_ok=True)
parts=[]; summaries=[]
for path in sorted(SRC.glob("*.csv")):
    counts={}; rows=0; tmin=None; tmax=None
    for ch in pd.read_csv(path, usecols=['StartTime','Label'], chunksize=500_000, low_memory=False):
        rows+=len(ch); lab=ch['Label'].astype(str); ts=ch['StartTime'].astype(str)
        typ=pd.Series('Other',index=ch.index)
        typ[lab.str.contains('Background',case=False)]='Background'
        typ[lab.str.contains('Normal',case=False)]='Normal'
        typ[lab.str.contains('Botnet',case=False)]='Botnet'
        minute=ts.str.slice(0,16)
        g=pd.DataFrame({'minute':minute,'typ':typ}).groupby(['minute','typ']).size().rename('n').reset_index(); g['scenario']=path.name
        parts.append(g)
        vc=typ.value_counts().to_dict()
        for k,v in vc.items(): counts[k]=counts.get(k,0)+int(v)
        mn,mx=ts.min(),ts.max()
        if tmin is None or mn<tmin: tmin=mn
        if tmax is None or mx>tmax: tmax=mx
    summaries.append({'file':path.name,'rows':rows,'label_types':counts,'time_min':tmin,'time_max':tmax})
    print(path.name, rows, counts, tmin, tmax, flush=True)
allm=pd.concat(parts,ignore_index=True).groupby(['minute','typ','scenario'],as_index=False).n.sum()
allm.to_csv(OUT/'minute_label_counts.csv',index=False)
pd.DataFrame(summaries).to_csv(OUT/'scenario_summary.csv',index=False)
with open(OUT/'scan_summary.json','w',encoding='utf-8') as f: json.dump(summaries,f,ensure_ascii=False,indent=1)
print('saved',OUT, 'minute rows',len(allm),flush=True)
