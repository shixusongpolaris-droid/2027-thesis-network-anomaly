"""Exercise only fast_guard_non_first with a local synthetic binding and private inputs; no training."""
import sys, tempfile, shutil, json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from scripts.p2 import m4b_nograph_train as t
nc=t.nc
r=Path('results/p2/m4b_nograph_120b_20261231_1045')
cfg,h=nc.load_run_config(r)
data,man=nc.load_manifest_and_data(cfg)
views=nc.views_for_folds(data)
def digest():
    return {f:t.na.input_digest(*views[f]) for f in t.FOLDS}
cached=digest()
assert json.loads((r/'run_manifest.json').read_text())['input_digests']==cached
with tempfile.TemporaryDirectory(prefix='audit120c-guard-') as tmp:
    d=Path(tmp)
    for f in ['config_snapshot.yaml','pilot_verification.json','pilot_report.json','snapshot_manifest_train.json']:
        shutil.copyfile(r/f,d/f)
    for fold in t.FOLDS:
        rel=t.task_paths(Path('arch'),fold,42)['checkpoint']
        (d/rel).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(r/rel,d/rel)
    bound=t._pilot_binding_values(d,h,cfg,cached)
    nc.write_json(d/t.PILOT_BINDING_REL,{'run_id':cfg['output']['run_id'],'values':bound})
    def check(label,inputs):
        gate=t.fast_guard_non_first(d,h,cfg,inputs)
        print(label,'passed',gate['passed'],'reasons',gate['reasons'])
        return gate['passed']
    assert check('before',cached)
    # Mutate only a private in-memory copy of one fit array after the initial binding.
    fold='fold_a'
    graph=data['folds'][fold]['graphs_fit'][0]
    graph['flow76_std']=graph['flow76_std'].copy()
    graph['flow76_std'][0,0]+=1
    now=dict(cached)
    current_fit,current_val,_=t.m3t.build_view_pair(data['folds'][fold]['graphs_fit'],data['folds'][fold]['graphs_val'],t.na.candidate())
    now[fold]=t.na.input_digest(current_fit,current_val)
    assert now!=cached
    print('changed folds',[f for f in now if now[f]!=cached[f]])
    print('prebuilt views still match old digest',digest()==cached)
    check('after change: driver passes cached digest',cached)
    assert not check('after change: recompute from freshly built views',now)
