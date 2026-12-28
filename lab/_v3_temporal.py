# -*- coding: utf-8 -*-
"""Rebuild the 23 causal temporal features, optionally with truncated timeline epochs."""
import numpy as np, pandas as pd
from pathlib import Path
from _paths import EXPERIMENTS

def load_temporal_scaler():
    tf = pd.read_pickle(Path(EXPERIMENTS) / 'window_graphs_7class' / 'temporal_features.pkl')
    TCOLS = [c for c in tf.columns if c != 'window']
    T0 = tf[TCOLS].to_numpy(dtype=np.float32, copy=True)
    log_cols = [i for i, c in enumerate(TCOLS) if any(x in c for x in ['count', 'windows', 'extra_sum', 'streak'])]
    T0[:, log_cols] = np.log1p(np.maximum(T0[:, log_cols], 0))
    import torch
    orig = torch.load(Path(EXPERIMENTS) / 'window_graphs_6class' / 'six_window_graphs.pt', weights_only=False)
    sp = pd.read_csv(Path(EXPERIMENTS) / 'window_graphs_6class' / 'window_split_6class.csv'); sp['window_1min'] = pd.to_datetime(sp.window_1min)
    sm = {str(r.window_1min): r.split for r in sp.itertuples()}
    tr_row = np.concatenate([np.full(int(g['flow'].num_nodes), sm[str(g['window'])]) for g in orig])
    mu = T0[tr_row == 'train'].mean(0); sd = T0[tr_row == 'train'].std(0); sd[sd < 1e-6] = 1.0
    return TCOLS, log_cols, mu.astype(np.float32), sd.astype(np.float32)

def group_ids(df, keys):
    changed = df[keys].ne(df[keys].shift()).any(axis=1).to_numpy()
    return np.flatnonzero(changed), np.r_[np.flatnonzero(changed)[1:], len(df)]

def history_features(df, keys, prefix, extra_sum_col=None, with_cv=False):
    df = df.sort_values(keys + ['window_1min']).reset_index(drop=True)
    n = len(df); t = (df['window_1min'].astype('datetime64[ns]').astype('int64') // 60_000_000_000).to_numpy()
    cnt = df['n'].to_numpy(dtype=np.float32); extra = df[extra_sum_col].to_numpy(dtype=np.float32) if extra_sum_col else None
    starts, ends = group_ids(df, keys)
    out = {f'{prefix}_prev15_count': np.zeros(n, np.float32), f'{prefix}_prev15_windows': np.zeros(n, np.float32),
           f'{prefix}_prev60_count': np.zeros(n, np.float32), f'{prefix}_prev60_windows': np.zeros(n, np.float32),
           f'{prefix}_last_gap': np.full(n, 61.0, np.float32), f'{prefix}_streak': np.zeros(n, np.float32)}
    if extra is not None: out[f'{prefix}_prev15_extra_sum'] = np.zeros(n, np.float32)
    if with_cv: out[f'{prefix}_gap_cv'] = np.zeros(n, np.float32)
    for a, b in zip(starts, ends):
        tt = t[a:b]; cc = cnt[a:b]; pref = np.r_[0.0, np.cumsum(cc, dtype=np.float64)]; ex_pref = np.r_[0.0, np.cumsum(extra[a:b], dtype=np.float64)] if extra is not None else None
        l15 = l60 = 0; streak_run = 0
        for i in range(b - a):
            ti = tt[i]
            while l15 < i and ti - tt[l15] > 15: l15 += 1
            while l60 < i and ti - tt[l60] > 60: l60 += 1
            gi = a + i
            out[f'{prefix}_prev15_count'][gi] = pref[i] - pref[l15]; out[f'{prefix}_prev15_windows'][gi] = i - l15
            out[f'{prefix}_prev60_count'][gi] = pref[i] - pref[l60]; out[f'{prefix}_prev60_windows'][gi] = i - l60
            if ex_pref is not None: out[f'{prefix}_prev15_extra_sum'][gi] = ex_pref[i] - ex_pref[l15]
            if i > 0:
                gap = int(tt[i] - tt[i - 1]); out[f'{prefix}_last_gap'][gi] = min(gap, 61)
                streak_run = streak_run + 1 if gap == 1 else 0
            out[f'{prefix}_streak'][gi] = streak_run
            if with_cv and i >= 2:
                gaps = np.diff(tt[max(0, i - 5):i + 1]).astype(np.float32); mean = float(gaps.mean())
                if mean > 0: out[f'{prefix}_gap_cv'][gi] = float(gaps.std() / mean)
    df = df.copy()
    for k, v in out.items(): df[k] = v
    return df[['window_1min'] + keys + list(out)]

def rebuild_T(base_df, TCOLS, log_cols, mu, sd):
    """base_df: flow rows with window_1min, src_ip, dst_ip, dst_port, protocol.
    Returns T (standardized, same row order as base_df). All rows share one timeline (start at first window).
    """
    f = base_df.drop(columns=[c for c in TCOLS if c in base_df.columns]).copy()
    f['Source IP'] = f['src_ip']; f['Destination IP'] = f['dst_ip']; f['service'] = f['dst_port'].astype('int64').astype(str) + '|' + f['protocol'].astype(str)
    ss = f.groupby(['window_1min', 'Source IP', 'service'], observed=True).size().rename('n').reset_index()
    ds = f.groupby(['window_1min', 'Destination IP', 'service'], observed=True).agg(n=('Source IP', 'size'), src_unique=('Source IP', 'nunique')).reset_index()
    sdg = f.groupby(['window_1min', 'Source IP', 'Destination IP'], observed=True).size().rename('n').reset_index()
    sh = f.groupby(['window_1min', 'Source IP'], observed=True).size().rename('n').reset_index()
    ssf = history_features(ss, ['Source IP', 'service'], 'ss', with_cv=True)
    dsf = history_features(ds, ['Destination IP', 'service'], 'ds', extra_sum_col='src_unique', with_cv=True)
    sdf = history_features(sdg, ['Source IP', 'Destination IP'], 'sd')
    shf = history_features(sh, ['Source IP'], 'sh')[['Source IP', 'window_1min', 'sh_prev15_windows', 'sh_prev60_windows']]
    fl = f.merge(ssf, on=['window_1min', 'Source IP', 'service'], how='left').merge(dsf, on=['window_1min', 'Destination IP', 'service'], how='left')
    fl = fl.merge(sdf, on=['window_1min', 'Source IP', 'Destination IP'], how='left').merge(shf, on=['window_1min', 'Source IP'], how='left')
    T = fl[TCOLS].to_numpy(dtype=np.float32, copy=True)
    T[:, log_cols] = np.log1p(np.maximum(T[:, log_cols], 0)); T = np.clip((T - mu) / sd, -20, 20).astype(np.float32)
    return T
