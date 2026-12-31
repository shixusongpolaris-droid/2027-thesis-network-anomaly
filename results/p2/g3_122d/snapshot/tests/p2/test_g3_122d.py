from unittest import TestCase, main
import torch
import numpy as np
from scripts.p2.g3_122d import Fusion, arch, SEEDS, decide


def graph():
    torch.manual_seed(7)
    x = dict(flow=torch.randn(4,99),host=torch.randn(4,2),service=torch.zeros(2,3))
    host = torch.tensor([[0,0,1,1,2,2],[0,1,1,0,2,3]])
    svc = torch.tensor([[0,1,2],[0,0,1]])
    edges = dict(zip(arch.RELATIONS,[host,svc,host.flip(0),svc.flip(0)]))
    return x,edges


class Candidate(TestCase):
    def test_common_init(self):
        for seed in SEEDS:
            ref = arch.build_model_for_architecture("G1",seed=seed)
            state = torch.get_rng_state()
            a, b = Fusion("A",seed),Fusion("B",seed)
            for m in [a,b]:
                self.assertEqual(sum(p.numel() for p in m.parameters()),93189)
                for k,t in ref.state_dict().items():
                    self.assertTrue(torch.equal(t,m.base.state_dict()[k]))
            self.assertTrue(torch.equal(state,torch.get_rng_state()))
            self.assertTrue(torch.equal(a.gate.weight,b.projection.weight))
            with self.assertRaises(RuntimeError):
                a.load_state_dict(b.state_dict())

    def test_formulas_and_gradients(self):
        x,e=graph()
        for arm in 'AB':
            m=Fusion(arm,42).eval()
            out,f,g,z,mask=m(x,e,True)
            ref=m.base(x,e,debug=True)
            self.assertEqual(mask.tolist(),[True,True,True,False])
            torch.testing.assert_close(f,ref['h_flow'])
            torch.testing.assert_close(g,ref['graph_proj'])
            inp=torch.cat([f,g],1)
            layer=m.gate if arm=='A' else m.projection
            raw=inp@layer.weight.T+layer.bias
            expected=f+torch.sigmoid(raw)*g if arm=='A' else raw
            torch.testing.assert_close(out,m.head(torch.where(mask[:,None],expected,f)))
            out.square().sum().backward()
            for weight in [layer.weight,m.base.graph_proj.weight,m.base.flow_encoder.weight]:
                self.assertGreater(float(weight.grad.norm()),0)
            x2={k:v.clone() for k,v in x.items()}
            x2['flow'][2]+=1
            torch.testing.assert_close(out[:2],m(x2,e)[:2])
            with self.assertRaises(ValueError):
                m(x,{k:v for k,v in e.items() if k!=arch.RELATIONS[2]})

    def test_empty_and_isolated(self):
        x,e=graph()
        for arm in "AB":
            m=Fusion(arm,42).eval()
            for n in [0,3]:
                empty={k:v[:n] for k,v in x.items()}
                out,f,g,z,mask=m(empty,{k:v[:,:0] for k,v in e.items()},True)
                self.assertFalse(bool(mask.any()))
                torch.testing.assert_close(out,m.head(f))

    def test_decisions(self):
        win=dict(macro=[.01,.02,-.005],accuracy=[.001,.002,.003],fold_macro=[.01]*3,
                 recall=[0]*3,fpr=[0]*3,type_error=[0]*3)
        self.assertTrue(decide(win,win,win)['net'])
        self.assertFalse(decide(dict(win,macro=[-.01]*3),win,win)['net'])
        self.assertFalse(decide(win,win,dict(accuracy=[.03,-.01,-.01]))['accuracy_goal'])
        self.assertFalse(decide(win,dict(win,fpr=[.006]*3),win)['net'])
        self.assertFalse(decide(dict(win,macro=[.01,.02,-.0051]),win,win)['effective'])

if __name__=='__main__':
    main()
