# -*- coding: utf-8 -*-
"""Build the JSON consumed by the interactive multiclass web dashboard.

Includes one complete `budget_data` entry per label budget so the frontend can
switch full/5%/1% without re-fetching the large experiment JSON. The original
top-level `rows` / `flow_level` remain for backward compatibility with the Tk
dashboard and older scripts.
"""
import json
from pathlib import Path

R = Path("results/vm_multiclass_gnn.json")
OUT = Path("web/data/multiclass_dashboard.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
j = json.loads(R.read_text(encoding="utf-8"))
classes = j["classes"]
headline = j["victim8_headline"]

budget_data = {}
for budget in ("full", "5%", "1%"):
    ens = j["models"][budget]["models"]["gat_temporal_hetero"]["ensemble"]
    fl = ens["flow_level"]["combined"]
    wl = ens["window_level"]
    rows = wl["rows"]
    attack_rows = [r for r in rows if r["capture"] == "victim8_attack"]
    normal_ext = [r for r in rows if r["capture"] == "victim8_normal_ext"]
    attack_priority = wl["attack_priority"]
    budget_data[budget] = {
        "labeled_counts": headline[budget]["labeled_counts"],
        "flow_level": {
            "accuracy": fl["accuracy"],
            "macro_f1": fl["macro_f1"],
            "per_class": fl["per_class"],
            "confusion_matrix": fl["confusion_matrix"],
            "confusion_matrix_labels": fl["confusion_matrix_labels"],
        },
        "window_summary": {
            "accuracy": attack_priority["overall"]["accuracy"],
            "macro_f1": attack_priority["overall"]["macro_f1"],
            "attack_windows": attack_priority["attack_windows"],
            "n_normal_windows": attack_priority["n_normal_windows"],
            "n_normal_windows_false_alarm": attack_priority["n_normal_windows_false_alarm"],
        },
        "rows": rows,
        "attack_rows": attack_rows,
        "normal_windows": {
            "n": len(normal_ext),
            "false_alarms": sum(
                1 for r in normal_ext if r["pred_window_type"] != "Normal"
            ),
        },
        "gat_macro_f1": headline[budget]["gat"]["macro_f1"],
        "gat_accuracy": headline[budget]["gat"]["accuracy"],
        "per_class_recall": headline[budget]["gat"]["per_class_recall"],
        "mlp99_macro_f1": headline[budget]["mlp_99"]["macro_f1"],
        "mlp76_macro_f1": headline[budget]["mlp_76_flow_only"]["macro_f1"],
    }

full_rows = budget_data["full"]["rows"]
full_flow = budget_data["full"]["flow_level"]
out = {
    "title": "VM 实验床 · 攻击类型识别",
    "subtitle": "时序异构图 GAT · Normal / Scan / DoS-DDoS / BruteForce 四分类",
    "test_label": "victim8 留出测试",
    "model": "时序异构图 GAT（flow/host/service 异构图，2 层 HeteroConv/GATConv，99 维 flow 特征）",
    "split": "训练：c6/c7/c8 + victim2–7（199 窗 / 58,303 flow）；测试：victim8（36 窗 / 5,825 flow）",
    "classes": classes,
    "budgets": {
        k: {
            "macro_f1": v["gat_macro_f1"],
            "accuracy": v["gat_accuracy"],
            "per_class_recall": v["per_class_recall"],
            "per_class_f1": headline[k]["gat"]["per_class_f1"],
            "mlp99_macro_f1": v["mlp99_macro_f1"],
            "mlp76_macro_f1": v["mlp76_macro_f1"],
            "labeled_counts": v["labeled_counts"],
        }
        for k, v in budget_data.items()
    },
    "flow_level": full_flow,
    "rows": full_rows,
    "attack_rows": budget_data["full"]["attack_rows"],
    "normal_windows": budget_data["full"]["normal_windows"],
    "budget_data": budget_data,
    "note": "victim8 为留出目标（同 lab/day、3 个攻击窗口、17 条 Brute）；MLP-99 full 也达 0.9998，GAT 优势主要在 1% 标签的稀有类 Brute。",
}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", OUT, "rows", len(full_rows), "budgets", list(budget_data))
print("normal_windows", out["normal_windows"])
