"""Reproduce missing split-count check in 938217d. Run at project root. Only writes temporary files."""
import shutil,subprocess,sys,tempfile
from pathlib import Path
import pandas as pd
src=Path("results/p2/m4b_no_service_20261231_1250")
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    dest=root/'fault'
    shutil.copytree(src,dest)
    f=dest/'m4b_no_service_error_decomposition.csv'
    df=pd.read_csv(f)
    assert len(df)==54 and df.loc[1,'true_class']=='Scan' and df.loc[1,'both_miss']==10
    df.loc[1,'both_miss']+=1
    df.to_csv(f,index=False)
    row=pd.read_csv(f).iloc[1]
    print('both_wrong',row.both_wrong,'sum of splits',sum(row[k] for k in
          ['both_miss','only_g1_miss','only_g1_no_service_miss','both_wrong_type']),flush=True)
    result=subprocess.run([sys.executable,'-B','scripts/p2/m4b_no_service_verify.py','--mode','review',
                           '--run-dir',str(dest),'--log-dir',str(root/'fault_logs')])
    print('review_rc',result.returncode)
    if result.returncode==0: raise SystemExit('FAIL: review accepted an inconsistent split')
