"""Check artifact binding and first-step evidence separately from the inference replay."""
from pathlib import Path
import json,hashlib
r=Path('results/p2/m4b_nograph_20261231_0930')
def load(file):return json.loads(file.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
rm=load(r/'run_manifest.json')
gate=rm['first_batch_gate']
assert gate['passed'] and gate['verification_all_passed'] and gate['verification_exit_code']==0
files={'checkpoint':('checkpoints','pt'),'order_trace':('order_traces','json'),'predictions':('predictions/per_run','parquet'),'audit':('audits','json'),'log':('logs','jsonl'),'result':('results','json'),'identity':('identity','json')}
assert {(u['fold'],u['seed']) for u in rm['tasks']}=={(f,s) for f in ('fold_a','fold_b') for s in [42,2027,3407]}
for u in rm['tasks']:
    k=f"{u['fold']}_seed_{u['seed']}"
    for label,(folder,ext) in files.items():
        path=r/f'arch/{folder}/G1_no_graph/{k}.{ext}'
        assert sha(path)==u[label+'_sha256'],path
    a=load(r/f'arch/audits/G1_no_graph/{k}.json')
    assert a['hook_counts_actual']==a['hook_counts_expected'] and a['graph_calls_zero'] and not a['graph_branch']
    assert a['task_key']==u['task_key'] and a['input_digest']==u['input_digest']
    q=a['first_real_training_batch_update']
    assert q['step_taken'] and q['flow_grads_all_present_nonzero_finite'] and q['graph_grads_all_none_or_zero']
    assert q['graph_params_bitwise_unchanged'] and q['flow_params_any_changed']
    print(k,q['registered_params'],q['n_params_with_grad_tensor'],q['n_params_with_nonzero_grad'],q['lr'],q['weight_decay'])
print('PASS 42/42 task artifacts, 6/6 first-step records')
print('docs/120',sha(next(Path('docs').glob('120-*'))))
