"""Audit-only assertions supplementing 130. Caller supplies the intended task, never inferred from batch."""
import numpy as np
import torch
from scripts.p2 import sequence_130 as s
from scripts.p2 import m4b_train_adapter as adapter

def check_batch(task_fold,task_split,bound,order,bs,*,complete=True):
    """Apply on top of 130 in a read-only audit, including independent fold reference."""
    def need(ok,reason):
        if not ok: raise s.InputBindingError('audit_'+reason,reason)
    need(task_fold in ('fold_a','fold_b') and task_split in ('fit','val'),'task')
    frozen=bound['detail'][task_fold]
    windows=tuple(frozen['windows_'+task_split])
    targets=tuple(frozen['target_orders_'+task_split])
    components=frozen['components_'+task_split]
    need((order.fold,order.split)==(task_fold,task_split),'schedule')
    need(order.windows==windows and order.target_orders==targets,'window_list')
    ids=s.validate_forward_order([b.item for b in bs],bs,order,complete=complete)
    need(bool(ids),'empty')
    expected_fold=task_fold if task_split=='val' else {'fold_a':'fold_b','fold_b':'fold_a'}[task_fold]
    for i,b in zip(ids,bs):
        need((b.fold,b.split,b.oof_fold,b.order_index)==(task_fold,task_split,expected_fold,i),'scope')
        need(b.expected_components==components[i] and adapter.view_components(b.view)==components[i],'bound_view')
        for field in ['sup_idx','y']:
            t=b.item[field]
            need(torch.is_tensor(t) and t.dtype==torch.long and t.ndim==1,'dtype_'+field)
        need(b.view['supervised'].dtype==torch.bool,'mask')
        for field in ['local_index','global_index','sup_idx']:
            a=np.asarray(getattr(b,field))
            need(a.ndim==1 and a.dtype.kind in 'iu' and a.size>0 and int(a.min())>=0 and int(a.max())<2**31,'dtype_'+field)
    return s.validate_forward_batch([b.item for b in bs],bs,order,complete=complete)
