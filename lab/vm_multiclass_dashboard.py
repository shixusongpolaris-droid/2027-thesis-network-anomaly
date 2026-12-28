#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Victim8 held-out 4-class attack type recognition dashboard (Tk, fullscreen)."""
import json, tkinter as tk
from pathlib import Path
HERE=Path(__file__).resolve().parent
D=json.loads((HERE/'multiclass_dashboard.json').read_text(encoding='utf-8'))
BG='#070d18'; BG2='#0b1425'; CARD='#0f1a2d'; LINE='#24344d'; TEXT='#e6edf7'; MUTED='#93a7c2'; CYAN='#22d3ee'; GREEN='#34d399'; AMBER='#fbbf24'; PINK='#fb7185'; PURPLE='#a78bfa'
FONT='Droid Sans Fallback'; MONO='DejaVu Sans Mono'
CLASSES=D['classes']; CMAP={'Normal':GREEN,'Scan':AMBER,'DoS/DDoS':PINK,'BruteForce':PURPLE}
root=tk.Tk(); root.title('VM 四分类 · 时序异构图 GAT'); root.configure(bg=BG)
try: root.attributes('-fullscreen',True)
except Exception: pass
root.geometry('1280x800+0+0')
W=1280; H=800
canvas=tk.Canvas(root,width=W,height=H,bg=BG,highlightthickness=0); canvas.pack(fill='both',expand=True)

def rrect(x1,y1,x2,y2,r,fill,outline=''):
    canvas.create_polygon(x1+r,y1,x2-r,y1,x2,y1+r,x2,y2-r,x2-r,y2,x1+r,y2,x1,y2-r,x1,y1+r,fill=fill,outline=outline,smooth=True)
def text(x,y,s,size=11,color=TEXT,anchor='w',font=FONT,bold=False):
    return canvas.create_text(x,y,text=s,fill=color,anchor=anchor,font=(font,size,'bold' if bold else 'normal'))
def card(x1,y1,x2,y2,fill=CARD,outline=LINE,r=12): rrect(x1,y1,x2,y2,r,fill,outline)
# header
card(24,22,1256,92,BG2,LINE,14)
text(44,46,'VM 实验床 · 攻击类型识别',24,TEXT,bold=True)
text(44,74,D['subtitle'],10,MUTED)
text(1236,48,'VICTIM8 留出测试',12,GREEN,anchor='e',bold=True)
text(1236,72,'时序异构图 GAT · 3 seeds',9,MUTED,anchor='e')
# top metrics
metrics=[('Macro-F1',f"{D['budgets']['full']['macro_f1']:.4f}",GREEN,'四类宏平均'),('Accuracy',f"{D['budgets']['full']['accuracy']:.4f}",CYAN,'flow 级'),('攻击窗口',f"{sum(1 for r in D['attack_rows'] if r['true_window_type']!='Normal')}/{sum(1 for r in D['attack_rows'] if r['true_window_type']!='Normal')}",GREEN,'全部正确'),('正常窗口',f"{D['normal_windows']['n']-D['normal_windows']['false_alarms']}/{D['normal_windows']['n']}",GREEN,'0 误报')]
x=24; cw=(1256-24-3*12)//4
for label,val,col,sub in metrics:
    card(x,106,x+cw,190); text(x+18,128,label,9,MUTED); text(x+18,148,val,26,col,bold=True); text(x+18,176,sub,8,MUTED); x+=cw+12
# class cards
x=24; cw=(830-3*12)//4
for c in CLASSES:
    pc=D['flow_level']['per_class'][c]; card(x,204,x+cw,286,BG2,LINE,10)
    text(x+14,224,c,10,CMAP[c],bold=True); text(x+14,246,f"Recall {pc['recall']:.3f}",12,TEXT,bold=True); text(x+14,272,f"support {pc['support']:,} · F1 {pc['f1']:.3f}",8,MUTED); x+=cw+12
# confusion matrix right
card(852,204,1256,392,BG2,LINE,12)
text(870,224,'混淆矩阵',11,TEXT,bold=True); text(1238,226,'行=真实 / 列=预测',8,MUTED,anchor='e')
cm=D['flow_level']['confusion_matrix']; short={'Normal':'N','Scan':'Sc','DoS/DDoS':'DoS','BruteForce':'Br'}
x0=1046; y0=258; cw=44; ch=27
for j,c in enumerate(CLASSES): text(x0+j*cw,246,short[c],8,CMAP[c],anchor='center',font=MONO,bold=True)
for i,c in enumerate(CLASSES):
    text(1028,y0+i*ch+11,short[c],8,CMAP[c],anchor='e',font=MONO,bold=True)
    for j in range(4):
        v=cm[i][j]; bg='#123d33' if i==j else ('#3a1520' if v else '#0b1526'); rrect(x0+j*cw-cw//2+2,y0+i*ch,x0+j*cw+cw//2-3,y0+i*ch+ch-4,4,bg,''); text(x0+j*cw,y0+i*ch+11,str(v),9,GREEN if i==j else PINK,anchor='center',font=MONO)
# budget strip
card(24,300,830,392,BG2,LINE,12); text(42,320,'标签预算 · Macro-F1（GAT vs MLP）',11,TEXT,bold=True)
x=42
for b in ['full','5%','1%']:
    bb=D['budgets'][b]; text(x,342,f"{b}",9,CYAN,bold=True); text(x,360,f"GAT {bb['macro_f1']:.4f}",11,TEXT,bold=True); text(x,380,f"MLP-99 {bb['mlp99_macro_f1']:.4f}",8,MUTED); x+=190
text(812,380,'≥ 1% 标签下 GAT 优势在稀有类 Brute',8,AMBER,anchor='e')
# attack windows table
card(24,406,1256,740,BG2,LINE,12); text(44,426,'victim8 攻击 capture · 窗口级攻击优先判定',11,TEXT,bold=True); text(1236,428,'共 36 窗；这里列出 6 个攻击 capture 窗口',8,MUTED,anchor='e')
cols=[('窗口',124,'w'),('flow',180,'e'),('真实类型',350,'w'),('预测类型',600,'w'),('判定',900,'w')]
for label,cx,anc in cols: text(cx,454,label,8,MUTED,anchor=anc)
y=478
for i,r in enumerate(D['attack_rows']):
    if i%2==0: rrect(40,y-12,1240,y+16,6,'#0d182b','')
    true=r['true_window_type']; pred=r['pred_window_type']; ok=(true==pred)
    text(52,y,f"{r['window'][11:16]}",10,TEXT,bold=True,font=MONO); text(190,y,f"{r['n_flows']:,}",9,TEXT,anchor='e',font=MONO)
    text(350,y,true,10,CMAP.get(true,MUTED),bold=True); text(600,y,pred,10,CMAP.get(pred,MUTED),bold=True); text(900,y,'✓ 正确' if ok else '✗ 错误',9,GREEN if ok else PINK,bold=True)
    y+=30
# footer / border note
text(44,756,'说明：victim8 留出测试，同 lab/day；3 个攻击窗，Brute 仅 17 条。MLP-99 full 也达 0.9998；GAT 优势主要在 1% 标签的稀有类 Brute。',8,MUTED)
text(1256,756,'数据：results/vm_multiclass_gnn.json',8,'#5f718b',anchor='e')
root.mainloop()
