"""122C. Run from project root. Only temporary copies are modified."""
import sys, tempfile, shutil, json, subprocess, hashlib
from pathlib import Path
import pandas as pd
D=Path('results/p2/m4b_no_service_122b_20261231_1500')
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def raw(r):
    return {str(p.relative_to(r)):sha(p) for sub in ['checkpoints','logs','predictions/per_run','order_traces']
            for p in (r/'arch'/sub).rglob('*') if p.is_file()}
def execute(r,review=False):
    args=['verify.py','--mode','review','--log-dir',str(r.parent/'logs')] if review else ['train.py','--post-only']
    res=subprocess.run([sys.executable,'-B','scripts/p2/m4b_no_service_'+args[0],*args[1:],'--run-dir',str(r)],capture_output=True,text=True)
    print(args[0],res.returncode,res.stdout[-350:],res.stderr[-100:],flush=True)
    return res.returncode
with tempfile.TemporaryDirectory() as td:
    r=Path(td)/'copy'
    shutil.copytree(D,r)
    initial=raw(r)
    assert len(initial)==24
    csv=list(r.glob('m4b_no_service*.csv'))
    oof=list((r/'arch/predictions').glob('G1_no_service_*_oof.parquet'))
    assert len(oof)==3
    for f in oof+csv+[r/p for p in ('independent_review.json','technical_verification.json','m4b_no_service_oof.json','m4b_no_service_summary.json','m4b_no_service_supplement.json')]:
        f.unlink()
    assert execute(r)==0
    for f in oof+csv:
        assert sha(f)==sha(D/f.relative_to(r)),f
    assert raw(r)==initial
    print('PASS rebuilt',len(oof),'OOF files,',len(csv),'CSVs byte-identical, 24 inputs unchanged',flush=True)
    f=r/'m4b_no_service_error_decomposition.csv'
    x=pd.read_csv(f)
    ix=x.index[(x.seed==42)&(x.true_class=='Scan')&(x.scope=='per_seed_oof')][0]
    assert x.loc[ix,'both_miss']==10
    x.loc[ix,'both_miss']+=1
    x.to_csv(f,index=False)
    assert execute(r,True)!=0
    bad=json.loads((r/'independent_review.json').read_text())['error_decomposition_full_check']
    print('mutated row',str(bad['ed'])[:580],flush=True)
    assert not bad['ok'] and bad['ed']['n_mismatches']==1 and bad['ed']['mismatches'][0]['field']=='both_miss'
    shutil.copy2(D/f.name,f)
    print('PASS wrong subcount refused')
    (r/'arch/predictions/per_run/G1_no_service/fold_b_seed_3407.parquet').unlink()
    for p in oof:p.unlink()
    assert execute(r)!=0
    mn=json.loads((r/'run_manifest.json').read_text())
    assert not any(p.exists() for p in oof)
    print('missing fold:',mn['post_steps'][0].get('error'),'manifest status',mn.get('status'),'post_steps_all_passed',mn.get('post_steps_all_passed'),flush=True)
