# -*- coding: utf-8 -*-
"""Scan 01-12 zip for label/time counts (no raw dedup yet)."""
import zipfile, time
from pathlib import Path
import pandas as pd
from _paths import DATA_ROOT, EXPERIMENTS

Z = Path(DATA_ROOT) / 'raw' / 'CIC-DDoS2019' / 'CSV-01-12.zip'
OUT = Path(EXPERIMENTS) / 'cicddos2019_0112'
OUT.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(Z)
parts = []
for name in sorted(n for n in z.namelist() if n.endswith('.csv')):
    t0 = time.time()
    with z.open(name) as f:
        df = pd.read_csv(f, usecols=['Timestamp', 'Label'], skipinitialspace=True, low_memory=False)
    df['minute'] = df['Timestamp'].astype(str).str.slice(0, 16)
    df['Label'] = df['Label'].astype(str).str.strip()
    c = df.groupby(['minute', 'Label'], observed=True).size().rename('n').reset_index()
    c['file'] = name.split('/')[-1]
    parts.append(c)
    print(name, 'rows', len(df), 'labels', df.Label.value_counts().to_dict(), 'time', df.Timestamp.min(), df.Timestamp.max(), 'sec', round(time.time()-t0, 1), flush=True)
allc = pd.concat(parts, ignore_index=True)
allc.to_csv(OUT / 'minute_label_counts_raw.csv', index=False)
counts = allc.groupby('minute').agg(flows=('n', 'sum')).reset_index()
counts['benign'] = counts['minute'].map(allc[allc.Label.eq('BENIGN')].groupby('minute').n.sum()).fillna(0).astype(int)
counts['attack'] = counts['flows'] - counts['benign']
counts.to_csv(OUT / 'minute_counts_raw.csv', index=False)
sel = counts[(counts.attack >= 20) & (counts.benign >= 20) & (counts.flows <= 15000)].sort_values('minute')
print('total minutes', len(counts), 'selected', len(sel), 'time', counts.minute.min(), counts.minute.max(), flush=True)
print(sel.head().to_string(index=False), flush=True)
print(sel.tail().to_string(index=False), flush=True)
sel.to_csv(OUT / 'selected_windows_raw.csv', index=False)
print('saved', OUT, flush=True)
