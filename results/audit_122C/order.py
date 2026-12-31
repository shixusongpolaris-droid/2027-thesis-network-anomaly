"""Reproduce v2 evidence checks on an ephemeral one-epoch test fixture."""
from pathlib import Path
import json,tempfile,subprocess,sys
cmd=[sys.executable,'-B']
with tempfile.TemporaryDirectory(prefix='order122c-') as tmp:
    r=Path(tmp)/'test'
    path=lambda rel:r/'arch'/rel/'G1_no_service/fold_a_seed_42.json'
    subprocess.run(cmd+['scripts/p2/m4b_no_service_train.py','--run-dir',str(r),'--test-budget','1','--seeds','42','--folds','fold_a','--no-snapshots'],check=True,stdout=subprocess.DEVNULL)
    trace=path('order_traces')
    audit=path('audits')
    clean=json.loads(trace.read_text())
    saved=json.loads(audit.read_text())
    assert clean['order_evidence_version']==saved['order_evidence_version']==2
    assert clean['actual_epochs_sha256']==saved['actual_epochs_sha256']
    print('v2 recorded',len(clean['actual_epochs']),'epochs,',clean['n_train'],'graphs')
    for case in ['clean','swap','missing_version','missing_epochs_and_version','missing_audit_digest']:
        x=json.loads(json.dumps(clean))
        y=saved.copy()
        if case=='swap':
            seq=x['actual_epochs'][0]['window_index_sequence']
            seq[0],seq[1]=seq[1],seq[0]
        if case in ['missing_version','missing_epochs_and_version']:
            del x['order_evidence_version']
        if case=='missing_epochs_and_version': del x['actual_epochs']
        if case=='missing_audit_digest': del y['actual_epochs_sha256']
        trace.write_text(json.dumps(x)); audit.write_text(json.dumps(y))
        p=subprocess.run(cmd+['scripts/p2/m4b_no_service_verify.py','--mode','task','--fold','fold_a','--seed','42','--run-dir',str(r)],capture_output=True,text=True)
        o=json.loads(p.stdout.strip().splitlines()[-1])
        info=o['summary']['order_epoch_evidence']
        print(case,'rc',p.returncode,'passed',o['passed'],'legacy',info['legacy'],'checks',o['failed'], 'expected',case=='clean',flush=True)
