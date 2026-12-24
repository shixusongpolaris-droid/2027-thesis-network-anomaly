import pandas as pd, numpy as np, xgboost as xgb
from sklearn.metrics import accuracy_score,f1_score
from pathlib import Path
from _paths import EXPERIMENTS
D=pd.read_pickle(Path(EXPERIMENTS)/'window_graphs_7class'/'graph_structure_features.pkl')
sets={
 'window_size_only':[11,12,13],
 'degrees_only':[0,1,2,3,4,14,15],
 'unique_counts_only':[5,6,7,8,9,10],
 'degrees_unique_no_window':[0,1,2,3,4,5,6,7,8,9,10,14,15],
 'all_structure':list(range(16)),
}
tr=D[D.split=='train']; te=D[D.split=='test']; ytr=tr.y.values; yte=te.y.values
for name,cols in sets.items():
 dtr=xgb.DMatrix(tr[cols].to_numpy(),label=ytr,nthread=4); dte=xgb.DMatrix(te[cols].to_numpy(),label=yte,nthread=4)
 p={'objective':'multi:softprob','num_class':7,'eval_metric':'mlogloss','max_depth':6,'eta':.1,'subsample':.8,'colsample_bytree':.8,'min_child_weight':1,'lambda':1.,'tree_method':'hist','nthread':4,'seed':42}
 b=xgb.train(p,dtr,num_boost_round=200); pr=b.predict(dte).argmax(1)
 print(name,'acc',round(accuracy_score(yte,pr),4),'macroF1',round(f1_score(yte,pr,average='macro'),4))
