# -*- coding: utf-8 -*-
"""v2.1 candidate: v2 with high_count>=6 (same skip-1 warm-up, no extra skipped windows)."""
import json
from pathlib import Path
import numpy as np
LAB=Path('datasets/experiments/vm_lab')
j=json.loads((PATH if (PATH:=LAB/'v3_reset_replay.json').exists() else LAB/'v3_reset_replay.json').read_text())
sets={k:v['v2']['rows'][1:] for k,v in j.items()}; sets['new_machine6']=json.loads((LAB/'new_machine6_validation.json').read_text())['windows'][1:]
maxn={'c6':41,'c7':39,'c8':208,'new_machine2':60,'new_machine3':210,'new_machine4':57,'new_machine5':35,'new_machine6':66}
out={}; total=[0,0,0,0]
for k,rows in sets.items():
 rr=[]; y=[]; a=[]
 for r in rows:
  n=r['n']; frac=r['full_frac']; h=r.get('high_count',round(frac*n)); alert=((n>=40 and frac>=0.05 and h>=6) or n>2*maxn[k]); rr.append({'time':r['time'],'n':n,'attack':r['attack'],'full_frac':frac,'high_count':h,'alert':bool(alert)}); y.append(r['attack']); a.append(alert)
 tp=int(sum(x and yy for x,yy in zip(a,y))); fp=int(sum(x and not yy for x,yy in zip(a,y))); fn=int(sum((not x) and yy for x,yy in zip(a,y))); tn=int(sum((not x) and not yy for x,yy in zip(a,y))); out[k]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'rows':rr}; total=[total[0]+tp,total[1]+fp,total[2]+fn,total[3]+tn]
 print(k,tp,fp,fn,tn,[(r['time'],r['n'],r['full_frac'],r['high_count'],r['attack']) for r in rr if r['alert'] or r['attack']])
print('TOTAL',total); (LAB/'v21_highcount_eval.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
