# -*- coding: utf-8 -*-
"""Strong baseline: XGBoost with flow + graph structural (+ temporal) features on CTU-13 pilot."""
import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from _paths import EXPERIMENTS
W=Path(EXPERIMENTS)/"CTU13_pilot"; OUT=W/"xgb_struct_results"; OUT.mkdir(parents=True,exist_ok=True)
X=np.load(W/"flow_features.npy"); S=np.load(W/"graph_structure_features.npy"); tf=pd.read_pickle(W/"temporal_features.pkl")
TCOLS=[c for c in tf.columns if c not in ("window","scenario")]; T=tf[TCOLS].to_numpy(np.float32,copy=True)
logc=[i for i,c in enumerate(TCOLS) if any(x in c for x in ["count","windows","extra_sum","streak"])]; T[:,logc]=np.log1p(np.maximum(T[:,logc],0))
meta=pd.read_parquet(W/"flow_meta.parquet"); y=meta.y.to_numpy(); split=meta.split.to_numpy()
tr=split=="train"; mu=T[tr].mean(0); sd=T[tr].std(0); sd[sd<1e-6]=1; T=np.clip((T-mu)/sd,-20,20).astype(np.float32)
def metrics(yy,p):
 pred=p>=.5; tn,fp,fn,tp=confusion_matrix(yy,pred,labels=[0,1]).ravel()
 return {"auroc":float(roc_auc_score(yy,p)),"average_precision":float(average_precision_score(yy,p)),"attack_recall":float(tp/max(tp+fn,1)),"false_positive_rate":float(fp/max(fp+tn,1)),"attack_precision":float(tp/max(tp+fp,1)),"attack_f1":float(2*tp/max(2*tp+fp+fn,1))}
variants={"struct_only":S,"flow_struct":np.hstack([X,S]),"flow_struct_temporal":np.hstack([X,S,T])}
allres={}
for vname,XX in variants.items():
    ps=[]; runs=[]
    for seed in [42,2027,3407]:
        dtr=xgb.DMatrix(XX[tr],label=y[tr]); dva=xgb.DMatrix(XX[split=="val"],label=y[split=="val"]); dte=xgb.DMatrix(XX[split=="test"],label=y[split=="test"])
        par={"objective":"binary:logistic","eval_metric":"auc","max_depth":7,"eta":.1,"subsample":.8,"colsample_bytree":.8,"tree_method":"hist","nthread":4,"seed":seed,"min_child_weight":2}
        b=xgb.train(par,dtr,num_boost_round=400,evals=[(dva,"val")],early_stopping_rounds=30,verbose_eval=False)
        pt=b.predict(dte,iteration_range=(0,b.best_iteration+1)); ps.append(pt); m=metrics(y[split=="test"],pt); runs.append({"seed":seed,"best_iteration":int(b.best_iteration),**m})
        print(vname,seed,"iter",b.best_iteration,{k:round(m[k],4) for k in ["auroc","average_precision","attack_recall","false_positive_rate","attack_f1"]},flush=True)
    ens=metrics(y[split=="test"],np.mean(ps,0)); allres[vname]={"runs":runs,"ensemble":ens}
    print("ENS",vname,{k:round(ens[k],4) for k in ["auroc","average_precision","attack_recall","false_positive_rate","attack_f1"]},flush=True)
with open(OUT/"xgb_struct_metrics.json","w") as f: json.dump(allres,f,indent=1)
pd.DataFrame([{"variant":v,"seed":r["seed"],"best_iteration":r["best_iteration"],"test_auroc":r["auroc"],"test_ap":r["average_precision"],"attack_recall":r["attack_recall"],"false_positive_rate":r["false_positive_rate"],"attack_f1":r["attack_f1"]} for v,d in allres.items() for r in d["runs"]]).to_csv(OUT/"xgb_struct_runs.csv",index=False)
pd.DataFrame([{"variant":v,**d["ensemble"]} for v,d in allres.items()]).to_csv(OUT/"xgb_struct_ensemble.csv",index=False)
print("saved",OUT,flush=True)
