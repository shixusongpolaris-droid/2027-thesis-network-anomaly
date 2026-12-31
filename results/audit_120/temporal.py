"""Recompute source-host recurrence from the five local CSVs and the fold calendar."""
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).parent
root=Path('results/p2')
grid=pd.read_csv('configs/p2/m3_folds.csv',parse_dates=['window_start'])
sources=pd.read_csv(root/'m2_strict_v2_20261230_1337/strict_split_epochs.csv').groupby('session').file.first()
targets=pd.read_csv(root/'m3_20261230_1400/prepared/oof_manifest.csv.gz',usecols=['session','record','fold','y','avail_window'],parse_dates=['avail_window'])
counts=[]; segments=[]
for ses,file in sources.items():
    sched=grid[grid.session==ses].sort_values('window_start').set_index('window_start')
    seg=(sched.fold.ne(sched.fold.shift())|sched.index.to_series().diff().ne(pd.Timedelta(minutes=1))).cumsum()
    data=pd.read_csv(Path('datasets/raw/CICIDS2017/extracted/TrafficLabelling')/file,encoding='latin1',low_memory=False,usecols=lambda c:c.strip() in ['Source IP','Timestamp','Flow Duration'])
    data.columns=data.columns.str.strip()
    data=data.dropna(subset=['Timestamp'])
    start=pd.to_datetime(data.Timestamp,format='%d/%m/%Y %H:%M')
    start=start.where(start>=sched.index.min(),start+pd.Timedelta(hours=12))
    assert set(start)==set(sched.index)
    avail=start+pd.to_timedelta(((data['Flow Duration']-1)//60000000).clip(lower=0),unit='min')
    d=pd.DataFrame(dict(rec=data.index+2,src=data['Source IP'].str.strip(),seg=avail.map(seg),time=avail))
    d=d.loc[d.seg==start.map(seg)].set_index('rec')
    lookup=targets[targets.session==ses].set_index('record')
    assert (d.loc[lookup.index,'time']==lookup.avail_window).all()
    assert (lookup.avail_window.map(sched.fold)==lookup.fold).all()
    obs=d[['seg','src','time']].drop_duplicates().sort_values('time')
    obs['gap']=obs.groupby(['seg','src']).time.diff()/pd.Timedelta(minutes=1)
    scored=lookup.join(d).merge(obs,on=['seg','src','time'],how='left',validate='many_to_one')
    rows=d.reset_index().merge(obs,on=['seg','src','time'],validate='many_to_one')
    rows['supervised']=rows.rec.isin(lookup.index)
    rows['first']=rows.gap.isna()
    rows['expired']=rows.gap.gt(60)
    rows['valid']=rows.gap.between(1,60)
    x=pd.DataFrame(index=sched.index)
    x['fold']=sched.fold
    x['session']=ses
    x['window_key']=ses+'|'+x.index.strftime('%Y-%m-%d %H:%M:%S')
    x['reset']=~seg.eq(seg.shift())
    for label,part in [('obs',rows),('oof',rows[rows.supervised])]:
        x['n_'+label]=part.groupby('time').size().reindex(x.index,fill_value=0)
        x['n_'+label+'_first_in_segment']=part.groupby('time')['first'].sum().reindex(x.index,fill_value=0)
        if label=='oof':
            for col in ['expired','valid']:x['n_oof_'+col]=part.groupby('time')[col].sum().reindex(x.index,fill_value=0)
    x['is_target']=x.n_oof>0
    x['n_context']=(x.n_obs-x.n_oof).where(x.is_target,0)
    x['n_context_first_in_segment']=(x.n_obs_first_in_segment-x.n_oof_first_in_segment).where(x.is_target,0)
    x['n_context_recurrent_in_segment']=x.n_context-x.n_context_first_in_segment
    x['non_target_first']=(x.n_obs_first_in_segment).where(~x.is_target,0)
    x['non_target_recurrent']=(x.n_obs-x.n_obs_first_in_segment).where(~x.is_target,0)
    counts.append(x.reset_index(drop=True))
    pairs=rows.groupby(['seg','time','src'],as_index=False).agg(n_obs=('rec','size'),gap=('gap','first'))
    pairs['window_key']=ses+'|'+pairs.time.dt.strftime('%Y-%m-%d %H:%M:%S')
    pairs['host']=pairs.src
    pairs['is_target']=pairs.time.isin(scored.time)
    end=pairs[pairs.is_target].groupby('seg').time.max()
    trimmed=pairs[pairs.time<=pairs.seg.map(end)].copy()
    trimmed['trim_gap']=trimmed.groupby(['seg','host']).time.diff()/pd.Timedelta(minutes=1)
    np.testing.assert_equal(trimmed.gap.values,trimmed.trim_gap.values)
    segments.append(pairs[['window_key','host','n_obs','is_target','gap']])
r=root/'m4b_nograph_20261231_0930'
calc=pd.concat(counts).set_index('window_key').sort_index()
orig=pd.read_csv(r/'temporal_index.csv').set_index('window_key').sort_index()
assert calc.index.is_unique and orig.index.equals(calc.index)
assert (calc.reset==orig.state_reset_before).all()
for col in ['fold','session','n_obs','n_oof','is_target','n_context','n_oof_first_in_segment','n_obs_first_in_segment','n_oof_expired','n_oof_valid']:
    assert (calc[col]==orig[col]).all(),col
assert (orig.n_supervised==orig.n_oof).all()
for col in ['n_context_first_in_segment','n_context_recurrent_in_segment']:
    mismatch=orig[col]!=calc[col]
    print(col,'bad',mismatch.sum(),'negative',(orig[col]<0).sum(),'target_bad',(mismatch & orig.is_target).sum())
    calc['observed_'+col]=orig[col]
print('windows',len(calc),'resets',calc.reset.sum(),'targets',calc.is_target.sum())
print(calc.groupby('is_target').sum(numeric_only=True).T)
calc[['is_target','n_obs','n_context','observed_n_context_first_in_segment','observed_n_context_recurrent_in_segment','n_context_first_in_segment','n_context_recurrent_in_segment','non_target_first','non_target_recurrent']].to_csv(out/'index_comparison.csv')
keys=['window_key','host']
pairs=pd.concat(segments).set_index(keys).sort_index()
for fn,suffix,ref in [('host_window_pairs',[''],pairs),('target_host_replay',['_full','_trunc'],pairs[pairs.is_target])]:
    stored=pd.read_csv(r/f'temporal/{fn}.csv').set_index(keys).sort_index()
    assert stored.index.is_unique and stored.index.equals(ref.index)
    assert (stored.n_obs==ref.n_obs).all()
    for branch in suffix:
        np.testing.assert_equal((ref.gap.fillna(-1) if branch else ref.gap).values,stored['gap'+branch].values)
        for field,mask in [('history',ref.gap.notna()),('expired',ref.gap.gt(60)),('valid',ref.gap.between(1,60)),('write_from_zero',~ref.gap.between(1,60))]:
            assert (mask==stored[field+branch]).all(),field
    print('PASS',fn,len(ref),suffix)
