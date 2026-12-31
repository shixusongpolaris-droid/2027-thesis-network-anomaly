"""From project root run .venv/bin/python -B results/audit_120/replay.py.
No training. G1 uses the project factory. No-graph uses only six tensors and torch functional ops.
"""
import sys, json, hashlib, pickle
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
sys.path.insert(0,str(Path.cwd()))
from scripts.p2 import m3_train as old, models
out=Path(__file__).parent
r=Path('results/p2/m4b_nograph_20261231_0930')
prev=r.parent/'m4b_20261230_1930'
m=r.parent/'m3_20261230_1400'
def js(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for d,man in [(m,'checksums.txt'),(m/'prepared','prepared_checksums.txt'),(prev,'checksums.txt'),(r,'checksums.txt'),(r.parent/'m4a_20261230_1640','checksums.txt'),(out.parent/'audit_118','checksums.txt'),(out.parent/'audit_119','post_audit_checksums.txt')]:
    lines=(d/man).read_text().splitlines()
    for line in lines:
        expected,name=line.split(maxsplit=1)
        assert sha(d/name)==expected,name
    print('hash',d,len(lines),sha(d/man))
for phase in ['train','report']:
    files=js(r/f'snapshot_manifest_{phase}.json')['files']
    for name,a in files.items():
        assert sha(r/a['snapshot'])==a['sha256']==a['snapshot_sha256']
        if sha(Path(a['source']))!=a['sha256']: print('CURRENT DIFF',phase,name)
    print('snapshots',phase,len(files))
before={l.split(maxsplit=1)[1]:l.split()[0] for l in next((r/'arch/post_finalization_refresh').glob('old_checksums_*.txt')).read_text().splitlines()}
print('post-finalization differences', [p for p,h in before.items() if not (r/p).exists() or sha(r/p)!=h])
rm=js(r/'run_manifest.json')
assert sha(Path('configs/p2/m4b_nograph_protocol.yaml'))==sha(r/'config_snapshot.yaml')==rm['protocol_sha256']
console=(r/'arch/train_console.log').read_text()
assert console.index('2/6]')<console.index('pilot gate passed')<console.index('3/6]')
assert len(rm['tasks'])==6 and all(t['status']=='ok' and t['graph_calls_zero'] and t['first_real_training_batch_ok'] for t in rm['tasks'])
torch.set_num_threads(4)
torch.set_grad_enabled(False)
def build(c,seed):
    torch.manual_seed(seed)
    return models.build_model('configs/p2/architecture.yaml',metadata={'architecture':c,'dataset':'public_5class','flow_dim':99,'node_dims':{'flow':99,'host':2,'service':3}}).eval()
def pure(x,w,eps):
    z=F.elu(F.linear(x,w['flow_encoder.weight'],w['flow_encoder.bias']))
    h=F.layer_norm(z,(32,),w['norm.weight'],w['norm.bias'],eps)
    return F.linear(h,w['classifier.weight'],w['classifier.bias'])
def score(a):
    return (2*np.diag(a)/(a.sum(1)+a.sum(0))).mean()
file=lambda n:pd.read_csv(r/('m4b_nograph_'+n+'.csv'))
main=file('main_table'); group=file('group_equal'); same=file('same_key_2x2')
man=pd.read_csv(m/'prepared/oof_manifest.csv.gz').set_index(['session','record'])
assert len(man)==704192 and man.index.is_unique
seeds=[42,2027,3407]
cols=['p_'+v for v in old.mc.CLASSES]
cands=['G1','G1_no_graph']
results=[];logs=[];mats={};samekeys={};winrows=[]
for fold,n in [('fold_a',227699),('fold_b',476493)]:
    with (m/'prepared'/f'fold_{fold}_prepared.pkl').open('rb') as fh:data=pickle.load(fh)
    valid=sorted(data['graphs_val'],key=lambda g:g['target_order'])
    fit=sorted(data['graphs_fit'],key=lambda g:g['target_order'])
    digest=hashlib.sha256('\n'.join(g['window_key'] for g in fit).encode()).hexdigest()
    _,views,_=old.build_view_pair([],valid,old.mc.CANDIDATE_BY_ID['C4-zero-service-attrs'])
    keys=[];groups=[];windows=[]
    for g,v in zip(valid,views,strict=True):
        assert not torch.count_nonzero(v['x_dict']['service'])
        assert np.array_equal(v['x_dict']['flow'].numpy(),np.hstack((g['flow76_std'],g['temporal_std'])))
        j=np.flatnonzero(g['supervised'])
        keys.extend([g['flow_keys'][i] for i in j])
        groups.append(pd.DataFrame(dict(order=g['target_order'],src=g['src_idx'][j],dst=g['dst_idx'][j],svc=g['svc_idx'][j])))
        windows.extend([g['window_key']]*len(j))
    idx=pd.MultiIndex.from_tuples(keys,names=['session','record'])
    ref=man.loc[idx]
    assert len(ref)==n and idx.is_unique and (ref.fold==fold).all() and np.array_equal(ref.window_key,windows)
    y=ref.y.to_numpy(dtype=int)
    assert np.array_equal(y,np.concatenate([g['y'][g['supervised'].astype(bool)] for g in valid]))
    a=pd.concat(groups,ignore_index=True)
    weights=1/a.groupby(list(a),sort=False).order.transform('size').values
    for s in seeds:
        stem=f'{fold}_seed_{s}'
        ps=[]
        for c in cands:
            root=(prev if c=='G1' else r)/'arch'
            state=torch.load(root/f'checkpoints/{c}/{stem}.pt',map_location='cpu',weights_only=True)
            assert sum(v.numel() for v in state.values())==91109
            init=build(c,s)
            total=ep=0
            if c=='G1':
                init.load_state_dict(state,strict=True)
                probs=torch.cat([init(v['x_dict'],v['edge_index_dict'])[v['supervised']].softmax(1) for v in views]).numpy()
            else:
                baseline=build('G1',s).state_dict()
                assert not init.graph_branch
                active={k:v for k,v in state.items() if k.startswith(('norm.','classifier.','flow_encoder.'))}
                assert sum(v.numel() for v in active.values())==3429
                for key,v in init.state_dict().items():
                    assert torch.equal(v,baseline[key]),key
                    if key not in active:assert torch.equal(v,state[key]),key
                probs=torch.cat([pure(v['x_dict']['flow'],active,init.norm.eps)[v['supervised']].softmax(1) for v in views]).numpy()
                log=[json.loads(x) for x in (root/f'logs/{c}/{stem}.jsonl').read_text().splitlines()]
                tr=js(root/f'order_traces/{c}/{stem}.json')['epochs']
                result=js(root/f'results/{c}/{stem}.json')
                best=-1;bad=0;total=len(log)
                for i,(e,h) in enumerate(zip(tr,log,strict=True),1):
                    assert bad<6 and i==e['epoch']==h['epoch'] and e['actual_digest']==digest
                    assert e['actual_target_order']==[g['target_order'] for g in fit]
                    f=h['val']['pooled']['macro_f1_fixed5']
                    if f>best+1e-5:best=f;bad=0;ep=i
                    else:bad+=1
                    assert h['bad_epochs']==bad and h['best_epoch_so_far']==ep
                assert ep==result['best_epoch'] and total<=61 and (bad==6 or total==61)
            stored=pd.read_parquet(root/f'predictions/per_run/{c}/{stem}.parquet').set_index(['session','record'])
            assert len(stored)==n and stored.index.is_unique
            stored=stored.loc[idx]
            assert (stored.candidate==c).all() and (stored.seed==s).all()
            for field in ['window_key','fold','activity','capture_batch','y']+(['avail_window'] if c!='G1' else []):
                assert np.array_equal(stored[field],ref[field]),field
            err=float(abs(stored[cols].values-probs).max())
            pred=probs.argmax(1)
            flips=int((pred!=stored.pred.values).sum())
            assert err<=1e-5 and flips==0
            ps.append(pred)
            for w,wt in [('flow',None),('group',weights)]:
                mats[c,s,fold,w]=np.bincount(y*5+pred,weights=wt,minlength=25).reshape(5,5)
            if c!='G1':assert abs(score(mats[c,s,fold,'flow'])-best)<1e-10
            logs.append([c,s,fold,n,err,flips,ep,total]);print('replay',*logs[-1],flush=True)
        for i,cl in enumerate(old.mc.CLASSES):
            k=y==i
            pair=np.bincount(2*(ps[0][k]==i).astype(int)+(ps[1][k]==i).astype(int),minlength=4)
            samekeys[cl,s,fold]=pair
        w=pd.DataFrame(dict(window=windows,y=y,only_graph=(ps[0]==y)&(ps[1]!=y),only_flow=(ps[0]!=y)&(ps[1]==y),support=1))
        winrows.append(w.groupby(['window','y']).sum().reset_index().assign(seed=s,fold=fold))
pd.concat(winrows).to_csv(out/'window_pairs.csv',index=False)
pd.DataFrame(logs,columns='model seed fold n error flips best_epoch epochs'.split()).to_csv(out/'replay.csv',index=False)
for scope in ['fold_a','fold_b','OOF']:
    for s in seeds:
        for c in cands:
            def mat(w):
                if scope=='OOF':return mats[c,s,'fold_a',w]+mats[c,s,'fold_b',w]
                return mats[c,s,scope,w]
            a=mat('flow')
            rec=a.diagonal()/a.sum(1)
            atk=a[1:].sum()
            attack=1-a[1:,0].sum()/atk
            row=[score(a),a.trace()/a.sum(),attack,1-rec[0],attack-a.diagonal()[1:].sum()/atk,rec[2],rec[3]]
            names='macro_f1 accuracy anomaly_recall normal_misclassification_rate type_confusion_rate recall_DoS_DDoS recall_BruteForce'.split()
            def choose(table):return table[(table.architecture==c)&(table.seed==str(s))&(table.scope==scope)].iloc[0]
            np.testing.assert_allclose(row,choose(main)[names].to_numpy(dtype=float),atol=1e-10,rtol=0)
            assert abs(score(mat('group'))-choose(group).group_weighted_macro_f1)<1e-10
            results.append([c,s,scope,*row,score(mat('group'))])
        for cl in old.mc.CLASSES:
            pair=samekeys[cl,s,scope] if scope!='OOF' else samekeys[cl,s,'fold_a']+samekeys[cl,s,'fold_b']
            t=same[(same.true_class==cl)&(same.seed==str(s))&(same.scope==scope)]
            assert np.array_equal(t.iloc[0][['both_wrong','only_G1_no_graph_correct','only_G1_correct','both_correct']].values,pair)
df=pd.DataFrame(results,columns=['model','seed','scope',*names,'group_f1'])
df.to_csv(out/'metrics.csv',index=False)
print(df.groupby(['model','scope'])[names+['group_f1']].mean().to_string())
print('PASS',len(logs),'weights',sum(z[3] for z in logs),'rows',sum(z[-1] for z in logs),'new epochs')
