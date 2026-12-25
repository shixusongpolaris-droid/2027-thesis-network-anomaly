# -*- coding: utf-8 -*-
"""CTU-13 cross-family pilot: XGBoost baseline on 58 flow features (no IP/port)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve
from _paths import EXPERIMENTS
W=Path(EXPERIMENTS)/"CTU13_pilot"; OUT=W/"xgb_results"; OUT.mkdir(parents=True,exist_ok=True)
X=np.load(W/"flow_features.npy"); meta=pd.read_parquet(W/"flow_meta.parquet");
y=meta.y.to_numpy(); split=meta.split.to_numpy(); feats=json.load(open(W/"feature_names.json"))
def metrics(y,p,th):
 pred=(p>=th).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
 return {"n":int(len(y)),"auroc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
 "attack_precision":float(tp/max(tp+fp,1)),"attack_recall":float(tp/max(tp+fn,1)),"attack_f1":float(2*tp/max(2*tp+fp+fn,1)),
 "false_positive_rate":float(fp/max(fp+tn,1)),"threshold":float(th),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
def bestth(y,p):
 pr,rc,th=precision_recall_curve(y,p); f1=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12); return float(th[int(np.argmax(f1))])
res={"seeds":[]}; probs=[]
for seed in [42,2027,3407]:
 dtr=xgb.DMatrix(X[split=="train"],label=y[split=="train"]); dva=xgb.DMatrix(X[split=="val"],label=y[split=="val"]); dte=xgb.DMatrix(X[split=="test"],label=y[split=="test"])
 par={"objective":"binary:logistic","eval_metric":"auc","max_depth":7,"eta":0.1,"subsample":0.8,"colsample_bytree":0.8,"tree_method":"hist","nthread":4,"seed":seed,"min_child_weight":2}
 b=xgb.train(par,dtr,num_boost_round=400,evals=[(dva,"val")],early_stopping_rounds=30,verbose_eval=False)
 pv=b.predict(dva,iteration_range=(0,b.best_iteration+1)); pt=b.predict(dte,iteration_range=(0,b.best_iteration+1)); th=bestth(y[split=="val"],pv)
 r={"seed":seed,"best_iteration":int(b.best_iteration),"test_default":metrics(y[split=="test"],pt,.5),"test_val_thr":metrics(y[split=="test"],pt,th)}
 res["seeds"].append(r); probs.append(pt); np.savez_compressed(OUT/f"preds_seed{seed}.npz",p_val=pv,p_test=pt)
 print("seed",seed,"iter",b.best_iteration,"auc",round(r["test_default"]["auroc"],4),"ap",round(r["test_default"]["average_precision"],4),"default rec",round(r["test_default"]["attack_recall"],4),"fpr",round(r["test_default"]["false_positive_rate"],6),"f1",round(r["test_default"]["attack_f1"],4),flush=True)
p=probs[0]; ptmean=np.mean(probs,0); th=bestth(y[split=="val"],np.mean([np.load(OUT/f"preds_seed{s}.npz")["p_val"] for s in [42,2027,3407]],0))
res["ensemble"]={"test_default":metrics(y[split=="test"],ptmean,.5),"test_val_thr":metrics(y[split=="test"],ptmean,th)}
print("ensemble", {k:round(res["ensemble"]["test_default"][k],5) for k in ["auroc","average_precision","attack_recall","false_positive_rate","attack_f1"]},flush=True)
with open(OUT/"metrics.json","w") as f: json.dump(res,f,indent=1)
