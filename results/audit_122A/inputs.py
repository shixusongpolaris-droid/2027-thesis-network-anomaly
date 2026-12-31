"""Compare current prepared inputs with saved preflight, pilot and traces. Never train."""
from pathlib import Path
import json, yaml, torch, numpy as np
from scripts.p2 import m4b_no_service_arch as ns, m4b_no_service_common as common, m4b_train_adapter as adapter
torch.set_num_threads(4)
r=Path('results/p2/m4b_no_service_20261231_1250')
data,_=common.load_manifest_and_data(yaml.safe_load((r/'config_snapshot.yaml').read_text()))
pre=json.loads((r/'preflight.json').read_text())
pilot=json.loads((r/'pilot_report.json').read_text())
bound={'architecture':ns.ARCH,'detail':pre['input_digest_detail'],'input_digests':pre['input_digests']}
assert bound['detail']==pilot['input_digest_detail']
for fold in ['fold_a','fold_b']:
    pair=adapter.build_verified_views(ns,data,fold,bound)
    plan=adapter.expected_forward_plan(pair['views_fit'])
    for seed in [42,2027,3407]:
        t=json.loads((r/f'arch/order_traces/G1_no_service/{fold}_seed_{seed}.json').read_text())
        assert t['input_digest']==pair['combined_digest']==pre['input_digests'][fold]
        assert plan['epoch_digest']==t['trainer_input_digest_first_epoch']
        assert plan['order']==t['planned_train_order']
        for end,part in [('first3',slice(3)),('last3',slice(-3,None))]:
            assert [a['fingerprint'] for a in t['actual_records_'+end]]==plan['fingerprints'][part]
        print('PASS',fold,seed,'preflight/pilot, input pair, first epoch digest, planned order, first and last three actual records')
    del pair
    for split,key in [('graphs_fit','flow76_std'),('graphs_val','supervised'),('graphs_fit','target_order')]:
        orig=data['folds'][fold]
        graphs=list(orig[split])
        graphs[:2]=[g.copy() for g in graphs[:2]]
        if key=='target_order':
            graphs[0][key],graphs[1][key]=graphs[1][key],graphs[0][key]
        else:
            x=graphs[0][key].copy()
            if key=='supervised': x[np.flatnonzero(x)[0]]=False
            else:x[0,0]+=1
            graphs[0][key]=x
        try:
            adapter.build_verified_views(ns,{'folds':{fold:{**orig,split:graphs}}},fold,bound)
        except adapter.InputMismatch as e:
            print('PASS rejected',fold,key,e.first_diff['key'])
        else: raise AssertionError(key)
assert adapter.STATS['trainer_calls']==adapter.STATS['adam_steps']==0
print('PASS 6 negative checks, no optimizer or training calls')
