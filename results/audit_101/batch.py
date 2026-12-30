import sys,json
sys.path.insert(0,'lab')
import live_monitor_multiclass as lm
import pandas as pd,numpy as np
d=pd.DataFrame(dict(window_1min=pd.date_range('2000-01-01',periods=64,freq='min'),src_ip='192.0.2.1',dst_ip='192.0.2.2',dst_port=80,protocol=6))
p=dict(mu=0.,sd=1.,log_cols=[i for i,c in enumerate(lm.TCOLS) if any(j in c for j in ('streak','windows','count','extra_sum'))])
_,a=lm.add_temporal_features_bounded(d[:60],d[60:],p)
b=lm.sequential_temporal_features(d,p).tail(4)
print(json.dumps({k:np.rint(np.expm1(x.ss_streak)).tolist() for k,x in [('batch',a),('single',b)]}))
