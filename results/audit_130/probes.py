"""Exercise the actual 130 batch API on in-memory copies. No training."""
from pathlib import Path
from reference_guard import check_batch
import numpy as np
import torch
from scripts.p2 import sequence_130 as s, g3_122d as g
data,man=g.load()
raw=np.load('results/p2/sequence_129_20270101_0025/history_counts.npy')
bound=g.read(g.ROOT/'bound.json')
ref=g.read(Path('results/audit_129/expected.json'))['windows']
by={w:v.sort_values('node_index') for w,v in man.groupby('window_key')}
def get(fold,split):
    views=g.adapter.build_verified_views(g.VIEW,data,fold,bound)
    detail=bound['detail'][fold]
    order=s.ForwardOrder(fold,split,tuple(detail['target_orders_'+split]),tuple(detail['windows_'+split]))
    vv=views['views_'+split]
    result=[]
    for i in range(len(vv)):
        v=vv[i]
        item=g.trainer._prepare_items([v],'gat')[0]
        w=v['window_key']
        z=by[w]
        exp=ref[w]
        r=exp['first_row']
        b=s.build_window_binding(v,item,raw[r:r+exp['hosts']],exp,fold=fold,split=split,
            expected_components=detail['components_'+split][i],
            expected_keys_sha256=s.keys_digest(zip(z.session,z.record)),
            expected_y_sha256=s.sha256_int64(z.y.to_numpy()),
            oof_fold=z.fold.iloc[0],target_order=order.target_orders[i],order_index=i)
        result.append(b)
    assert len(check_batch(fold,split,bound,order,result))==len(vv)
    print('PASS full task-specific reference check',fold,split,len(vv))
    return order,result[:2]
get('fold_a','fit')
get('fold_b','val')
order,va=get('fold_a','val')
other,fit=get('fold_b','fit')
assert other.windows==order.windows and other.target_orders==order.target_orders
m=s.build_sequence_model('T',42)
calls=[]
m.register_forward_pre_hook(lambda m,args:calls.append(1))
def trial(name,bs,expected_reject=True):
    calls.clear()
    try:
        out=s.forward_sequence({'T':m},[b.item for b in bs],bs,order,return_logits=True)
    except s.InputBindingError as exc:
        print(name,'REJECT',exc.detector,'model entries',len(calls))
        assert not calls and expected_reject
        return
    print(name,'ACCEPT model entries',len(calls))
    assert not expected_reject
    return out['logits']
baseline=trial('clean',va,False)
c=s.clone_window_binding
b=c(va[0]); b.view['supervised'][0]=~b.view['supervised'][0]
trial('supervision', [b])
b=c(va[0]); edge=b.view['edge_index_dict'][('flow','to','host')]; ctx=np.flatnonzero(~b.view['supervised'].numpy());i=ctx[0];j=next(j for j in ctx if edge[1,i]!=edge[1,j])
edge[1,[i,j]]=edge[1,[j,i]]
trial('context swap',[b])
b=c(va[1]); b.history_raw[0,0]+=1
trial('second window history',[va[0],b])
trial('inversion',va[::-1])
b=c(va[0]); b.item['y'][0]=(b.item['y'][0]+1)%5
trial('label',[b])
b=c(va[0]); b.view['x_dict']['flow'][0,0]+=0.125
trial('features',[b])
b=c(va[0]); b.history_raw=b.history_raw.astype(float); b.history_raw[0,0]+=0.5
trial('noninteger count',[b])
b=c(va[0]); b.item['sup_idx']=b.item['sup_idx'].double()+0.5
trial('fractional supervision indices',[b],False)
bad=trial('fold_b fit bindings against fold_a val order',fit,False)
for a,b in zip(va,fit):
    k=(a.window_key,'T')
    print('same window',a.window_key,'different components',[i for i in a.expected_components if a.expected_components[i]!=b.expected_components[i]],'max logit diff',float((baseline[k]-bad[k]).abs().max()))
print('no parameter updates')

# Repeat the two extra cases against an independent, task-specific expectation.
def validate(bs,schedule=order):
    return check_batch('fold_a','val',bound,schedule,bs,complete=False)
assert len(validate(va))==2
fake=c(fit[0])
fake.fold='fold_a';fake.split='val'
frac=c(va[0]);frac.item['sup_idx']=frac.item['sup_idx'].double()+0.5
calls.clear()
for case,bs,schedule in [('wrong order metadata',fit,other),('wrong fold',fit,order),
                         ('wrong reference components',[fake],order),('fractional sup_idx',[frac],order)]:
    try: validate(bs,schedule)
    except s.InputBindingError as exc:
        print('additional reference check',case,'rejected',exc.detector,'entries',len(calls))
        assert not calls
    else: raise AssertionError(case)
print('Reference checks passed. This probe does not change the DS implementation.')
