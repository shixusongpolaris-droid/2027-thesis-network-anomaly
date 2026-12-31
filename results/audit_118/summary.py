"""Check final bindings and aggregate the independent audit results without training."""
from pathlib import Path
import json,hashlib
import pandas as pd
out=Path(__file__).parent
r=Path('results/p2/m4b_20261230_1930')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
rm=json.loads((r/'run_manifest.json').read_text())
for k,p in [('pilot_gate_sha256','pilot_verification.json'),('preflight_sha256','preflight.json'),('task_matrix_sha256','task_matrix.json')]:
    assert digest(r/p)==rm[k] 
assert rm['pilot_gate']['returncode']==0
assert json.loads((r/'pilot_verification.json').read_text())['all_passed']
train=(r/'arch/train_console.log').read_text()
assert train.index('[m4b 4/12]')<train.index('pilot gate rc=0')<train.index('[m4b 5/12]')
assert len(rm['tasks'])==12
for entry in rm['tasks']:
    assert entry['status']=='ok'
    for field,folder,ext in [('log','logs','jsonl'),('result','results','json'),('predictions','predictions/per_run','parquet'),('checkpoint','checkpoints','pt'),('order_trace','order_traces','json')]:
        path=r/'arch'/folder/entry['architecture']/f"{entry['fold']}_seed_{entry['seed']}.{ext}"
        assert digest(path)==entry[field+'_sha256'],path
print('4 pilot -> gate passed -> 8 others; task files 60/60')
changes={key:digest(Path(key)) for key,info in rm['code_fingerprints'].items() if digest(Path(key))!=info['sha256']}
print('fingerprints',len(rm['code_fingerprints']),'mismatch',changes)
print('docs 118',digest(next(Path('docs').glob('118-*.md'))))
d=pd.read_csv(out/'inference_only.csv')
a=d.groupby('label').sum(numeric_only=True).drop(columns='seed')
a['net']=a.only_full_correct-a.only_muted_correct
print(a.to_string())
print('changed rate',a.loc['all','changed']/a.loc['all','rows'])
b=pd.read_csv(out/'bruteforce.csv')
p=b.pivot(index=['activity','seed'],columns='model',values='to_bf')
p['G1-G0']=p.G1-p.G0
print(p.to_string(),p.groupby(level=0).sum().to_string(),sep='\n')
print('available vs. effective cold')
c=pd.read_csv(out/'cold.csv')
print(c.groupby('label')[['first_seen','expired','valid_memory']].sum())
print('cold if expire after 60', (c.first_seen+c.expired).sum()/c.oof.sum())
