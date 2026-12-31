"""Run with .venv/bin/python -B results/audit_118/review.py at repository root.
No training. Uses the frozen M3 input builder and project model definitions only.
"""
from pathlib import Path
import sys, json, hashlib, pickle
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path.cwd()))
from scripts.p2 import m3_train as old, models
out=Path(__file__).parent
r=Path('results/p2/m4b_20261230_1930')
m=r.parent/'m3_20261230_1400'
def sha(file):
    with file.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def js(file): return json.loads(file.read_text())
for d,file in [(m,'checksums.txt'),(m/'prepared','prepared_checksums.txt'),
        (r.parent/'m4a_20261230_1640','checksums.txt'),(r,'checksums.txt'),
        (r.parent/'116b_m4a_diag_20261230_1930','checksums.txt'),
        (out.parent/'audit_117','post_audit_checksums_rev2.txt')]:
    h=sha(d/file)
    assert (d/file).name!='checksums.txt' or h[:8] in ['8863527d','5dd41d91','1ec1f2c1','97355825']
    entries=(d/file).read_text().splitlines()
    for line in entries:
        want,path=line.split(maxsplit=1)
        assert sha(d/path)==want,path
    print('checked',d,len(entries),h)
assert sha(Path('configs/p2/m4b_protocol.yaml'))==sha(r/'config_snapshot.yaml')==js(r/'run_manifest.json')['protocol_sha256']
for file,info in js(r/'run_manifest.json')['code_fingerprints'].items():
    print('fingerprint',file,sha(Path(file))==info['sha256'])
torch.set_num_threads(4)
sensitivity=[]
seeds=[42,2027,3407]
archs={'G0':86821,'G1a':87909,'G1':91109}
tab=pd.read_csv(r/'m4b_main_table.csv')
grp=pd.read_csv(r/'m4b_group_equal.csv')
binary=pd.read_csv(r/'m4b_anomaly_detection.csv')
cand=old.mc.CANDIDATE_BY_ID['C4-zero-service-attrs']
probcols=['p_'+c for c in old.mc.CLASSES]
def f1(mat):
    return (2*np.diag(mat)/(mat.sum(0)+mat.sum(1))).mean()
def select(table,c,s,fold):
    x=table[(table.architecture==c)&(table.seed.astype(str)==str(s))&(table.scope==fold)]
    assert len(x)==1
    return x.iloc[0]
def check(a,b):
    assert np.isclose(a,b,atol=1e-10,rtol=0), (a,b)
mats={}; grouped={}; logs=[]; epochs=0; keysets=[]; activities=[]
for fold,n in [('fold_a',227699),('fold_b',476493)]:
    with (m/'prepared'/f'fold_{fold}_prepared.pkl').open('rb') as f: obj=pickle.load(f)
    fit=sorted(obj['graphs_fit'],key=lambda g:g['target_order'])
    order=[g['target_order'] for g in fit]
    digest=hashlib.sha256('\n'.join(g['window_key'] for g in fit).encode()).hexdigest()
    val=sorted(obj['graphs_val'],key=lambda g:g['target_order'])
    _,views,_=old.build_view_pair([],val,cand)
    pieces=[]
    for g,v in zip(val,views,strict=True):
        assert not torch.count_nonzero(v['x_dict']['service'])
        assert np.array_equal(v['x_dict']['flow'].numpy(),np.hstack((g['flow76_std'],g['temporal_std'])))
        idx=np.flatnonzero(g['supervised'])
        pieces.append(pd.DataFrame(dict(session=g['session'],record=[g['flow_keys'][i][1] for i in idx],
            win=g['window_key'],y=g['y'][idx],src=g['src_idx'][idx],dst=g['dst_idx'][idx],svc=g['svc_idx'][idx])))
    ref=pd.concat(pieces,ignore_index=True).set_index(['session','record'])
    assert ref.index.is_unique and len(ref)==n
    keysets.append(ref.index)
    weights=1/ref.groupby(['win','src','dst','svc']).y.transform('size').values
    for c,params in archs.items():
        root=m if c=='G0' else r/'arch'
        name='C4-zero-service-attrs' if c=='G0' else c
        for s in seeds:
            stem=f'{fold}_seed_{s}'
            model=models.build_model('configs/p2/architecture.yaml',metadata=dict(architecture=c,dataset='public_5class',flow_dim=99))
            model.load_state_dict(torch.load(root/f'checkpoints/{name}/{stem}.pt',map_location='cpu',weights_only=True),strict=True)
            model.eval()
            with torch.inference_mode():
                probs=torch.cat([model(v['x_dict'],v['edge_index_dict'])[v['supervised']].softmax(1) for v in views]).numpy()
            assert sum(x.numel() for x in model.parameters())==params
            saved=pd.read_parquet(root/f'predictions/per_run/{name}/{stem}.parquet').set_index(['session','record'])
            assert saved.index.is_unique and len(saved)==n
            saved=saved.loc[ref.index]
            assert (saved.fold==fold).all() and (saved.seed==s).all() and (saved.candidate==name).all()
            assert np.array_equal(saved.window_key,ref.win) and np.array_equal(saved.y,ref.y)
            err=float(np.abs(saved[probcols].values-probs).max())
            pred=probs.argmax(1)
            flips=int((pred!=saved.pred.values).sum())
            assert err<=1e-5 and flips==0
            if c=='G1':
                # Inference-only intervention. Weights shared with G1, no refitting.
                muted=models.build_model('configs/p2/architecture.yaml',metadata=dict(architecture='G1_no_graph',dataset='public_5class',flow_dim=99))
                muted.load_state_dict(model.state_dict(),strict=True)
                muted.eval()
                assert muted.graph_branch is False
                with torch.inference_mode():
                    off=torch.cat([muted(v['x_dict'],v['edge_index_dict'])[v['supervised']].argmax(1) for v in views]).numpy()
                onok=pred==ref.y.values
                offok=off==ref.y.values
                for label,mask in [('all',np.ones(len(ref),dtype=bool))]+[(cl,ref.y.values==j) for j,cl in enumerate(old.mc.CLASSES)]:
                    sensitivity.append([s,fold,label,int(mask.sum()),int(((off!=pred)&mask).sum()),int((onok&~offok&mask).sum()),int((~onok&offok&mask).sum())])
            index=ref.y.values*5+pred
            mat=mats[c,s,fold]=np.bincount(index,minlength=25).reshape(5,5)
            grouped[c,s,fold]=np.bincount(index,weights=weights,minlength=25).reshape(5,5)
            for act,part in saved[saved.y==3].groupby('activity'):
                activities.append([c,s,fold,act,len(part),*(np.bincount(part.pred,minlength=5).tolist())])
            best_epoch=total=None
            if c!='G0':
                history=[json.loads(l) for l in (root/f'logs/{name}/{stem}.jsonl').read_text().splitlines()]
                traces=js(root/f'order_traces/{name}/{stem}.json')['epochs']
                result=js(root/f'results/{name}/{stem}.json')
                total=len(history);epochs+=total
                bad=0;best=-1
                for i,(h,e) in enumerate(zip(history,traces,strict=True),1):
                    assert bad<6 and h['epoch']==e['epoch']==i
                    assert e['actual_digest']==digest and e['actual_target_order']==order
                    score=h['val']['pooled']['macro_f1_fixed5']
                    if score>best+1e-5:best=score;best_epoch=i;bad=0
                    else:bad+=1
                    assert h['bad_epochs']==bad and h['best_epoch_so_far']==best_epoch
                assert (bad==6 or total==61) and total<=61 and best_epoch==result['best_epoch']
                check(f1(mat),best)
            logs.append([c,s,fold,n,err,flips,total,best_epoch])
            print('replay',*logs[-1],flush=True)
assert len(keysets[0].intersection(keysets[1]))==0
pd.DataFrame(logs,columns='model seed fold rows max_abs_error flips epochs best_epoch'.split()).to_csv(out/'replay.csv',index=False)
pd.DataFrame(activities,columns='model seed fold activity n to_normal to_scan to_dos to_bf to_web'.split()).to_csv(out/'bruteforce.csv',index=False)
pd.DataFrame(sensitivity,columns='seed fold label rows changed only_full_correct only_muted_correct'.split()).to_csv(out/'inference_only.csv',index=False)
rows=[]
for c in archs:
    for s in seeds:
        for scope in ['fold_a','fold_b','OOF']:
            def choose(data):
                return data[c,s,scope] if scope!='OOF' else data[c,s,'fold_a']+data[c,s,'fold_b']
            a=choose(mats)
            rec=a.diagonal()/a.sum(1)
            attack=1-a[1:,0].sum()/a[1:].sum()
            wrong=attack-a.diagonal()[1:].sum()/a[1:].sum()
            acc=a.trace()/a.sum()
            group=f1(choose(grouped))
            v=select(tab,c,s,scope)
            b=select(binary,c,s,scope)
            check(f1(a),v.macro_f1);check(acc,v.accuracy);check(group,select(grp,c,s,scope).group_weighted_macro_f1)
            check(rec[2],v.recall_DoS_DDoS);check(rec[3],v.recall_BruteForce)
            check(1-rec[0],b.normal_fp_rate);check(attack,b.anomaly_recall);check(wrong,b.type_confusion_rate)
            rows.append([c,s,scope,f1(a),acc,rec[2],rec[3],1-rec[0],attack,wrong,group])
report=pd.DataFrame(rows,columns='model seed scope f1 accuracy dos brute_force normal_fp attack_recall wrong_type group_f1'.split())
report.to_csv(out/'metrics.csv',index=False)
print(report.groupby(['model','scope']).mean().drop(columns='seed').to_string())
print('PASS',len(logs),'checkpoints',sum(a[3] for a in logs),'rows',epochs,'new epochs')
