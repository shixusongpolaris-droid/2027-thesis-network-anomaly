# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, torch, xgboost as xgb
from pathlib import Path
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
from _paths import EXPERIMENTS

torch.manual_seed(42); np.random.seed(42)
WD = Path(EXPERIMENTS) / "window_graphs_7class"
s=torch.load(WD/'seven_window_graphs.pt',weights_only=False)
sp=pd.read_csv(WD/'window_split_7class.csv'); sp['window_1min']=pd.to_datetime(sp.window_1min)
m={str(r.window_1min):r.split for r in sp.itertuples()}
classes=['Normal','Scan','DoS','DDoS','BruteForce','WebAttack','Botnet']
rows=[]
# build per-flow structural features to test if topology alone has class signal
for gi,g in enumerate(s):
    N=int(g['flow'].num_nodes); H=int(g['host'].num_nodes); S=int(g['service'].num_nodes)
    he=g['flow','to','host'].edge_index.numpy(); se=g['flow','to','service'].edge_index.numpy()
    assert he.shape[1]==2*N and se.shape[1]==N, (N,he.shape,se.shape)
    si=he[1,:N]; di=he[1,N:]; svi=se[1,:N]  # destination host is second half; service first half
    if len(np.unique(si))<2: pass
    sf=np.bincount(si,minlength=H); df=np.bincount(di,minlength=H); svf=np.bincount(svi,minlength=S)
    htot=np.bincount(np.concatenate([si,di]),minlength=H)
    # group unique counts using dataframe of small ints (N up to 15000)
    tmp=pd.DataFrame({'si':si,'di':di,'svi':svi})
    gsrc=tmp.groupby('si').agg(src_unique_dst=('di','nunique'),src_unique_svc=('svi','nunique'))
    gdst=tmp.groupby('di').agg(dst_unique_src=('si','nunique'),dst_unique_svc=('svi','nunique'))
    gsvc=tmp.groupby('svi').agg(svc_unique_src=('si','nunique'),svc_unique_dst=('di','nunique'))
    X=np.column_stack([
      np.log1p(sf[si]),np.log1p(df[di]),np.log1p(svf[svi]),
      np.log1p(htot[si]),np.log1p(htot[di]),
      gsrc.loc[si,'src_unique_dst'].to_numpy(),gsrc.loc[si,'src_unique_svc'].to_numpy(),
      gdst.loc[di,'dst_unique_src'].to_numpy(),gdst.loc[di,'dst_unique_svc'].to_numpy(),
      gsvc.loc[svi,'svc_unique_src'].to_numpy(),gsvc.loc[svi,'svc_unique_dst'].to_numpy(),
      np.full(N,np.log1p(N)),np.full(N,np.log1p(H)),np.full(N,np.log1p(S)),
      (df[di]/np.maximum(sf[si],1)),(sf[si]/np.maximum(df[di],1)),
    ]).astype(np.float32)
    # add per-window rank-ish ratios
    row=pd.DataFrame(X)
    row['y']=g['flow'].y.numpy(); row['split']=m[str(g.window)]; row['window']=str(g.window)
    rows.append(row)
    if (gi+1)%50==0: print('built',gi+1,flush=True)
D=pd.concat(rows,ignore_index=True)
feat=[c for c in D.columns if c not in ['y','split','window']]
print('data',D.shape,'features',len(feat),'splits',D.split.value_counts().to_dict(),flush=True)
Xtr=D[D.split=='train'][feat].to_numpy(); ytr=D[D.split=='train'].y.to_numpy()
Xte=D[D.split=='test'][feat].to_numpy(); yte=D[D.split=='test'].y.to_numpy()
dtr=xgb.DMatrix(Xtr,label=ytr,nthread=4); dte=xgb.DMatrix(Xte,label=yte,nthread=4)
params={'objective':'multi:softprob','num_class':7,'eval_metric':'mlogloss','max_depth':6,'eta':.1,'subsample':.8,'colsample_bytree':.8,'min_child_weight':1,'lambda':1.,'tree_method':'hist','nthread':4,'seed':42}
b=xgb.train(params,dtr,num_boost_round=200)
p=b.predict(dte); pred=p.argmax(1)
pr,rc,f1,_=precision_recall_fscore_support(yte,pred,labels=list(range(7)),zero_division=0)
print('STRUCTURE-ONLY XGB test accuracy',accuracy_score(yte,pred),'macro_f1',f1_score(yte,pred,average='macro'))
for c,x in zip(classes,f1): print(c,round(x,4),end=' | ')
print('\nconfusion\n',confusion_matrix(yte,pred,labels=list(range(7))))
# baseline class shares
print('majority accuracy',max(np.bincount(yte,minlength=7))/len(yte))
D.to_pickle(WD/'graph_structure_features.pkl')
