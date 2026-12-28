# -*- coding: utf-8 -*-
import json
from pathlib import Path
R=Path('results/vm_multiclass_gnn.json'); OUT=Path('web/data/multiclass_dashboard.json'); OUT.parent.mkdir(parents=True,exist_ok=True)
j=json.loads(R.read_text())
classes=j['classes']; b=j['victim8_headline']; rows=j['models']['full']['models']['gat_temporal_hetero']['ensemble']['window_level']['rows']
flow=b['full']['gat']; cm=j['models']['full']['models']['gat_temporal_hetero']['ensemble']['flow_level']['combined']
out={
 'title':'VM 实验床 · 攻击类型识别',
 'subtitle':'时序异构图 GAT · Normal / Scan / DoS-DDoS / BruteForce 四分类',
 'test_label':'victim8 留出测试',
 'model':'时序异构图 GAT（flow/host/service 异构图，2 层 HeteroConv/GATConv，99 维 flow 特征）',
 'split':'训练：c6/c7/c8 + victim2–7（199 窗 / 58,303 flow）；测试：victim8（36 窗 / 5,825 flow）',
 'classes':classes,
 'budgets':{k:{'macro_f1':v['gat']['macro_f1'],'accuracy':v['gat']['accuracy'],'per_class_recall':v['gat']['per_class_recall'],'per_class_f1':v['gat']['per_class_f1'],'mlp99_macro_f1':v['mlp_99']['macro_f1'],'mlp76_macro_f1':v['mlp_76_flow_only']['macro_f1'],'labeled_counts':v['labeled_counts']} for k,v in b.items()},
 'flow_level':{'accuracy':flow['accuracy'],'macro_f1':flow['macro_f1'],'per_class':cm['per_class'],'confusion_matrix':cm['confusion_matrix']},
 'rows':rows,
 'attack_rows':[r for r in rows if r['capture']=='victim8_attack'],
 'normal_windows':{'n':sum(1 for r in rows if r['capture']=='victim8_normal_ext'),'false_alarms':sum(1 for r in rows if r['capture']=='victim8_normal_ext' and r['pred_window_type']!='Normal')},
 'note':'victim8 为留出目标（同 lab/day、3 个攻击窗口、17 条 Brute）；MLP-99 full 也达 0.9998，GAT 优势主要在 1% 标签的稀有类 Brute。'
}
OUT.write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf-8'); print('saved',OUT, 'rows',len(rows)); print(out['normal_windows']);
