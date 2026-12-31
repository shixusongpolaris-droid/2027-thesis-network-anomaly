"""Rebuild the two additive corrections to run 2340 from the project root."""
from pathlib import Path
import csv
import json
import math

out = Path(__file__).resolve().parent
src = out.parent / 'p2/g3_cap_126_20261231_2340'
audit = out.parent / 'audit_126A'

def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def write_checked(name, rows, expected):
    path = out / name
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    original = read(src / name)
    saved = read(path)
    assert len(original) == len(saved) and saved == rows
    changes = {(i,k) for i,(a,b) in enumerate(zip(original,saved)) for k in a if a[k]!=b[k]}
    assert changes == expected
    print(name, len(rows), 'rows, changed fields', len(changes))

metrics = read(src / 'metrics.csv')
fill = {(r['model'],r['scope']):r['normal_correct'] for r in read(audit/'normal_correct.csv')}
assert len(fill) == 18
changes = set()
for i,r in enumerate(metrics):
    if r['normal_correct'] == '':
        assert r['aggregation'] in ('seed_mean','fold_equal')
        r['normal_correct'] = fill.pop((r['model'],r['scope']))
        changes.add((i,'normal_correct'))
    for total, errors in [('normal_support','normal_fp'), ('correct','attack_correct')]:
        assert math.isclose(float(r['normal_correct']),float(r[total])-float(r[errors]),rel_tol=0,abs_tol=1e-8)
assert not fill and len(metrics)==66
write_checked('metrics.csv', metrics, changes)

claims = read(src / 'claims.csv')
windows = read(src / 'window_ranges.csv')
detail = {}
for cid,scope in [('F12','key2'),('F13','hulk18')]:
    claim, = [r for r in claims if r['claim_id']==cid]
    row, = [r for r in windows if r['seed']=='3407' and r['range']==scope]
    counts = {arm:float(row[arm+'_normal_fp']) for arm in ('A','C')}
    assert all(counts[arm]==float(claim[arm]) for arm in counts)
    detail[cid] = dict(seed=3407,scope=scope,normal_fp=counts)
idx, = [i for i,r in enumerate(claims) if r['claim_id']=='R12']
assert claims[idx]['detail']=='null'
claims[idx]['detail'] = json.dumps(detail,sort_keys=True)
write_checked('claims.csv', claims, {(idx,'detail')})
