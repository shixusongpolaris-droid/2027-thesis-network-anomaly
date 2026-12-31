"""Check whether failure status reflects a missing task, only on throwaway data."""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
d=Path('results/p2/m4b_no_service_122b_20261231_1500')
with tempfile.TemporaryDirectory() as t:
    r=Path(t)/'run'
    r.mkdir()
    for f in ['config_snapshot.yaml','run_manifest.json']:
        shutil.copyfile(d/f,r/f)
    rel='arch/predictions/per_run/G1_no_service'
    shutil.copytree(d/rel,r/rel)
    (r/rel/'fold_b_seed_3407.parquet').unlink()
    manifest=r/'run_manifest.json'
    obj=json.loads(manifest.read_text())
    obj.update(completed_tasks=5,all_six_complete=False,status='partial',post_steps_all_passed=False)
    for path,extra in [('train',['--post-only']),('finalize',['--log-dir',str(r.parent/'logs')])]:
        manifest.write_text(json.dumps(obj))
        p=subprocess.run([sys.executable,'-B',f'scripts/p2/m4b_no_service_{path}.py','--run-dir',str(r),*extra],capture_output=True,text=True)
        print('entry',path,'rc',p.returncode,p.stdout[:260],p.stderr[-100:])
        result=json.loads(manifest.read_text())
        steps=result['post_steps'] if path=='train' else result['post_step_recovery']['recovered_steps']
        assert p.returncode!=0 and 'fold_b|3407' in steps[0]['error']
        print(steps[0]['error'])
        print('before -> after',[(k,obj[k],result[k]) for k in ['status','completed_tasks','all_six_complete','post_steps_all_passed']])
