"""G3 paired development experiment. Run as a module from the repository root."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml

from scripts.p2 import m3_models as trainer, m3_train, m4b_arch as arch
from scripts.p2 import m4b_train_adapter as adapter, m4b_no_service_arch as views
from scripts.p2 import m4b_no_service_verify as verifier, models

PROTOCOL = Path('configs/p2/g3_122d.yaml')
CFG = yaml.safe_load(PROTOCOL.read_text())
ROOT = Path(CFG['output'])
P = Path(CFG['G1'])
REF = Path(CFG['reference'])
PREP = Path(CFG['prepared'])
FOLDS, SEEDS = CFG['folds'], CFG['seeds']
VIEW = SimpleNamespace(ARCH='G1', make_views=views.g1_full_views)
KEY = ['session', 'record']
CLASSES = ['Normal','Scan','DoS/DDoS','BruteForce','WebAttack']
PROBS = ['p_'+c for c in CLASSES]
sha = arch.sha256_file


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def load():
    torch.set_num_threads(4)
    data = m3_train.load_prepared_data(PREP.parent)
    man = data['oof_manifest'].sort_values('oof_order').reset_index(drop=True)
    require(len(man)==704192 and not man.duplicated(KEY).any(), 'OOF keys')
    return data, man


class Fusion(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        require(arm in CFG['arms'], 'invalid arm')
        self.arm = arm
        self.base = arch.build_model_for_architecture('G1', 99, seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 100000)
            # Distinct names prevent loading the wrong fusion checkpoint.
            self.add_module('gate' if arm=='A' else 'projection', nn.Linear(64,32))
        require(sum(p.numel() for p in self.parameters())==93189, 'parameter count')
        require(self.base.dropout==0.3 and self.base.attention_dropout==0.2, 'dropout')

    def head(self, h):
        return self.base.classifier(self.base.norm(h))

    def forward(self, x, edges, debug=False):
        b = self.base
        b._validate(x, edges)
        f = nn.functional.elu(b.flow_encoder(x['flow']))
        incoming = models.incoming_flow_mask(edges, models.G01_FLOW_INCOMING, len(f), f.device)
        h = f.clone()
        g, z = torch.zeros_like(f), torch.zeros_like(f)
        if incoming.any():
            g = b.graph_proj(b._graph_forward(x, edges)) * incoming[:,None]
            inputs = torch.cat([f[incoming], g[incoming]], dim=1)
            if self.arm == 'A':
                z[incoming] = torch.sigmoid(self.gate(inputs))
                h[incoming] = f[incoming] + z[incoming]*g[incoming]
            else:
                h[incoming] = self.projection(inputs)
        logits = self.head(h)
        return (logits, f, g, z, incoming) if debug else logits


def align(df, man):
    require(len(df)==len(man) and not df.duplicated(KEY).any(), 'key count')
    d = df.set_index(KEY).loc[pd.MultiIndex.from_frame(man[KEY])].reset_index()
    for c in ['y','window_key','activity','capture_batch','fold','avail_window','oof_order']:
        if c in d:
            np.testing.assert_array_equal(d[c], man[c])
    p = d[PROBS].to_numpy()
    require(np.isfinite(p).all() and p.min()>=0 and p.max()<=1 and
            np.abs(p.sum(1)-1).max()<1e-5 and (d.pred==p.argmax(1)).all(), 'probabilities')
    return d


def baseline(arm, seed):
    prefix = 'replay/g1_predictions/G1' if arm=='P' else 'predictions/G1_no_graph'
    return REF/'arch'/f'{prefix}_seed_{seed}_oof.parquet'


def check_cache():
    index = PREP/'prepared_checksums.txt'
    require(sha(index)==yaml.safe_load(Path(CFG['frozen_recipe']).read_text())['frozen_inputs']['m3']['prepared_checksums_sha256'], 'prepared index')
    for line in index.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(sha(PREP/name)==digest, name)


def preflight():
    check_cache()
    data, man = load()
    bound = adapter.current_bound(VIEW, data, FOLDS)
    parent = read(P/'run_manifest.json')
    for fold in FOLDS:
        require(bound['input_digests'][fold]==parent['input_digests']['G1|'+fold], 'G1 view digest')
        v = adapter.build_verified_views(VIEW, data, fold, bound)
        for split in ['fit','val']:
            graphs = v['views_'+split]
            require(all(set(g['edge_index_dict'])==set(arch.RELATIONS) and
                        g['x_dict']['flow'].shape[1]==99 and g['x_dict']['service'].count_nonzero()==0
                        for g in graphs), 'input recipe')
            export = arch.export_actual_batches(graphs, fold, split)
            orig = pd.read_parquet(P/f'arch/inputs/actual_batches_{fold}_{split}.parquet')
            pd.testing.assert_frame_equal(export,orig,check_dtype=False)
            require(not export.duplicated(KEY).any(), 'duplicate keys')
            for _, group in export.groupby('session'):
                require(pd.to_datetime(group.avail_window).is_monotonic_increasing, 'session time order')
            if split=='val':
                target = man[man.fold==fold]
                require(len(export)==len(target)==CFG['expected'][fold], 'validation size')
                left, right = export.set_index(KEY), target.set_index(KEY)
                for col in ['window_key','target_order','node_index','avail_window','y']:
                    np.testing.assert_array_equal(left.loc[right.index,col],right[col])
            else:
                fit_keys = pd.MultiIndex.from_frame(export[KEY])
        require(fit_keys.intersection(right.index).empty, 'train/validation overlap')
        print(fold, bound['input_digests'][fold], len(fit_keys), len(right), flush=True)
    for arm in ['P','N']:
        for seed in SEEDS:
            align(pd.read_parquet(baseline(arm,seed)),man)
    return bound


def decide(ab, ap, an):
    """Input deltas are paired arrays of three unrounded seed values."""
    primary, cost = [], []
    for d in (ab, ap):
        f = np.asarray(d['macro'])
        primary.append(bool(f.mean()>0 and (f>0).sum()>=2 and f.min()>=-.005
                            and np.mean(d['fold_macro'])>0))
        cost.append(bool(np.mean(d['fpr'])<=.005 and np.mean(d['recall'])>=-.01
                         and np.mean(d['type_error'])<=.01 and np.mean(d['accuracy'])>=-.005))
    acc = np.asarray(an['accuracy'])
    return dict(primary=primary, cost=cost, effective=all(primary), net=all(primary+cost),
                accuracy_goal=bool(acc.mean()>0 and (acc>0).sum()>=2 and np.mean(ap['accuracy'])>0))


def paths(arm, fold, seed):
    name = f'{fold}_seed_{seed}'
    return {k: ROOT/'arch'/folder/arm/(name+ext) for k,folder,ext in [
        ('weights','checkpoints','.pt'), ('pred','predictions/per_run','.parquet'),
        ('result','results','.json'), ('log','logs','.jsonl'), ('audit','audits','.json'),
        ('inputs','input_adapter','.json'), ('trace','order_traces','.json'),
        ('verified','verified','.json')]}


def freeze():
    require(not ROOT.exists(), 'run directory exists')
    bound = preflight()
    ROOT.mkdir()
    save(ROOT/'bound.json',bound)
    files = [PROTOCOL, Path(CFG['policy']), Path(CFG['frozen_recipe']), arch.ARCH_CONFIG.relative_to(Path.cwd()),
             Path('tests/p2/test_g3_122d.py'), *sorted(Path('scripts/p2').glob('*.py'))]
    for f in files:
        dest = ROOT/'snapshot'/f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f,dest)
    files += [Path(CFG['groups']), PREP/'prepared_checksums.txt', ROOT/'bound.json', P/'run_manifest.json',
              *sorted((P/'arch/checkpoints/G1').glob('*.pt')),
              *(baseline(a,s) for s in SEEDS for a in ['P','N'])]
    save(ROOT/'freeze.json',dict(created=time.strftime('%FT%T%z'),torch=torch.__version__,python=sys.version,
         hashes={str(f):sha(f) for f in files}, matrix=[[a,f,s] for s in SEEDS for a in CFG['arms'] for f in FOLDS]))
    print('freeze',sha(ROOT/'freeze.json'),flush=True)


def guard():
    for path,digest in read(ROOT/'freeze.json')['hashes'].items():
        require(sha(Path(path))==digest, 'frozen file changed: '+path)
    check_cache()


def task_key(arm,fold,seed):
    return '|'.join([sha(ROOT/'freeze.json'),arm,fold,str(seed)])


def train(arm, fold, seed, data, man):
    guard()
    ps = paths(arm,fold,seed)
    require(not any(p.exists() for p in ps.values()), 'refuse overwrite')
    task = dict(candidate=arm, fold=fold, seed=seed)
    print(time.strftime('%T'), 'start',task,flush=True)
    data.setdefault('candidates',{})[arm] = dict(CFG['candidate'],id=arm)
    audit = dict(task_key=task_key(arm,fold,seed),fold=fold,seed=seed,arm=arm,steps=0)
    def build(candidate,flow_dim,seed):
        require(flow_dim==99 and candidate==data['candidates'][arm], 'trainer candidate')
        model = Fusion(arm,seed)
        audit['rng'] = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        audit['initial_state'] = {k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest()
                                  for k,v in model.named_parameters()}
        return model

    class CheckedAdam(torch.optim.Adam):
        def step(self, *args, **kwargs):
            first = audit['steps']==0
            if first:
                audit['first_step'] = adapter.assert_first_step_inputs()
                require(audit['first_step'].get('checked'), 'no forward plan')
                params = self.param_groups[0]['params']
                names = list(audit['initial_state'])
                require(len(params)==len(names), 'optimizer size')
                audit['gradient_norms'] = {k:float(p.grad.norm()) if p.grad is not None else None
                                           for k,p in zip(names,params)}
                require(all(audit['gradient_norms'][k]>0 for k in [names[-2],'base.flow_encoder.weight',
                                                                   'base.graph_proj.weight']), 'first gradients')
                prior = params[-2].detach().clone()
            result = super().step(*args,**kwargs)
            audit['steps'] += 1
            if first:
                require(not torch.equal(params[-2].detach(),prior), 'fusion update')
            return result

    with patch.object(trainer,'make_model',build), patch.object(torch.optim,'Adam',CheckedAdam):
        res, inputs = adapter.verified_task(task, VIEW, data, CFG['recipe'], ROOT/'arch',
                                            read(ROOT/'bound.json'), ps['inputs'])
    audit.update(epochs_run=res['epochs_run'], **{k:inputs[k] for k in
                 ['order_evidence_version','actual_epochs_sha256','order_epoch_evidence_passed']})
    save(ps['audit'],audit)
    save(ps['trace'],dict(audit,actual_epochs=inputs['actual_epochs']))
    verify(arm,fold,seed,data,man,record=True)
    print(time.strftime('%T'),'verified',task,'epochs',res['epochs_run'],flush=True)


def reload_model(arm,fold,seed):
    model = Fusion(arm,seed)
    model.load_state_dict(torch.load(paths(arm,fold,seed)['weights'], map_location='cpu', weights_only=True))
    return model.eval()


def verify(arm,fold,seed,data,man,record=False):
    ps = paths(arm,fold,seed)
    v = adapter.build_verified_views(VIEW,data,fold,read(ROOT/'bound.json'))
    plan = adapter.expected_forward_plan(v['views_fit'])
    inp, audit, trace, res = [read(ps[k]) for k in ['inputs','audit','trace','result']]
    logs = [json.loads(s) for s in ps['log'].read_text().splitlines()]
    require(res['candidate']==arm and res['n_params']==93189 and res['epochs_run']==len(logs)
            and inp['input_digest']==v['combined_digest'] and inp['task']['candidate']==arm and
            audit['steps']==len(logs)*plan['n_train'], 'identity or step count')
    order = verifier.check_new_order(trace,audit,inp,plan,len(logs),fold,seed,task_key(arm,fold,seed))
    require(order['passed'],str(order))
    stop = verifier._early_stop_from_log(logs)
    require(stop['ok'] and stop['best_epoch']==res['best_epoch'] and len(logs)<=61 and
            (stop['bad_epochs_at_end']==6 or len(logs)==61), 'early stopping')
    for k,h in [('log',res['log_sha256']),('pred',res['predictions_sha256']),('weights',res['checkpoint']['sha256'])]:
        require(sha(ps[k])==h,'file '+k)
    sub = man[man.fold==fold]
    saved = align(pd.read_parquet(ps['pred']),sub)
    require((saved.seed==seed).all() and (saved.candidate==arm).all(), 'prediction identity')
    model = reload_model(arm,fold,seed)
    rep = trainer._eval_views(model,trainer._prepare_items(v['views_val'],'gat'),'gat')
    df = trainer._build_predictions(rep,fold,arm,seed,data['activity_vocab'],data['batch_vocab'])
    replay = align(df,sub)
    delta = float(np.abs(replay[PROBS].values-saved[PROBS].values).max())
    require(delta<=1e-5 and (replay.pred==saved.pred).all(), 'replay')
    cm = np.bincount(saved.y*5+saved.pred,minlength=25).reshape(5,5)
    f1 = (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
    require(abs(f1-stop['best_selector'])<1e-8,'selector score')
    hashes = {k:sha(f) for k,f in ps.items() if k!='verified'}
    if record:
        save(ps['verified'],dict(arm=arm,fold=fold,seed=seed,max_probability_delta=delta,flips=0,
             n=len(saved),epochs=len(logs),best_epoch=stop['best_epoch'],hashes=hashes,passed=True))
    else:
        require(hashes==read(ps['verified'])['hashes'],'task files changed')


def run(arm, phase):
    require(arm in CFG['arms'] and phase in ('pilot','rest'),'command')
    guard()
    if phase=='rest':
        for a in CFG['arms']:
            for f in FOLDS:
                paths_42 = paths(a,f,42)
                checked = read(paths_42['verified'])
                require(checked['passed'] and all(sha(paths_42[k])==h for k,h in checked['hashes'].items()),'pilot')
    data, man = load()
    for seed in (SEEDS[:1] if phase=='pilot' else SEEDS[1:]):
        for fold in FOLDS:
            train(arm,fold,seed,data,man)
    guard()


if __name__=='__main__':
    if sys.argv[1:]==['freeze']:
        freeze()
    else:
        run(*sys.argv[1:])
