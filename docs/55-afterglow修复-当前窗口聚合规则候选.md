# afterglow 修复候选：去掉 temporal-only 分支，用当前窗口聚合规则

> 2026-12-28 更新：该候选已在 victim4 盲测通过（3/3 攻击、0/2 正常窗口误报）；见 [victim4 盲测](56-新机器盲测-victim4-候选规则通过.md)。

日期：2026-12-27 00:14–00:20  
状态：**候选方案，尚未冻结；还没有在 victim4 上盲测。**

## 1. 改动

不再使用“full 99 维 AE + temporal-only 23 维 AE”的 OR 融合；改成：

1. 只保留 **full 99 维 AE**（CICIDS Normal + 目标 Normal 70% 训练，目标 Normal 30% 做阈值）；
2. 对每个窗口计算：
   - `thr_flow` = 目标 Normal calibration flow 分数的 99% 分位；
   - `n` = 当前窗口 flow 数；
   - `full_frac` = 当前窗口 inner `full_score > thr_flow` 的 flow 比例；
   - `max_normal_window_flows` = 训练正常窗口中最大 flow 数；
3. **告警规则（当前窗口聚合，不用历史-only 分支）**：

```
alert = (n >= 40 and full_frac >= 0.05)
        or (n > 2 * max_normal_window_flows)
```

4. 跳过第一个窗口（warm-up / 冷启动）；末尾不足 40 flow 的边界窗口不参与 full_frac 告警。

## 2. 为什么这么改

- temporal-only 分支的 23 维是**过去窗口计数**；攻击后这些计数仍然很高，导致 afterglow；
- 新规则只用**当前窗口**的 flow 分数分布（full_frac）和当前窗口流量规模（n）；攻击结束后当前窗口恢复正常，就不应再告警；
- c6 的 ab DoS（full-flow frac 只有 0.001）靠当前窗口 flow 数 3875 > 2×56 捕获；
- BruteForce 这种小流量攻击（17 条）靠 `full_frac` 捕获（c6 0.110、c7 0.169、victim2 0.169、victim3 0.076、c8 0.056）；
- 不依赖历史-only 分支，因此 afterglow 不应再出现。

## 3. 现有数据上的结果（跳过第一窗口后）

| 数据集 | max normal 窗 flow | TP/FP/FN/TN | 告警窗口 |
|---|---:|---:|---|
| c6（iperf3 + ab） | 56 | **3/0/0/2** | 20:49 Scan / 20:50 Brute / 20:51 DoS |
| c7（iperf3 + slowhttptest） | 54 | **3/0/0/3** | 20:55 / 20:56 / 20:57 |
| c8（HTTP80/8080 + ab） | 288 | **3/0/0/1** | 21:02 / 21:03 / 21:04 |
| new_machine2 | 60 | **3/0/0/2** | 22:30 / 22:31 / 22:32 |
| new_machine3（victim3） | 210 | **3/0/0/3** | 23:10 / 23:11 / 23:12 |

- **victim3 的 23:13/23:14 normal afterglow 消失**（full_frac=0；23:14 只有 4 flow，被 n>=40 排除）；
- **victim3 的 23:08 冷启动窗口**被 warm-up 跳过；
- 所有 5 个数据集 3/3 攻击窗口检出，0 误报；
- 不依赖攻击标签。

## 4. 关键数值

各攻击窗口的 `full_frac`：

| 数据集 | Scan | Brute | DoS |
|---|---:|---:|---:|
| c6 | 0.955 | 0.110 | 0.001（靠 n=3875 捕获） |
| c7 | 0.950 | 0.169 | 0.678 |
| c8 | 0.780 | 0.056 | 0.954 |
| new_machine2 | 0.945 | 0.169 | 0.664 |
| new_machine3 | 0.745 | 0.076 | 0.948 |

注意：c8 Brute 的 full_frac 0.056 离阈值 0.05 很近；c6 正常窗 20:52 的 full_frac 0.042 也离阈值较近；规则还需要新数据验证。

## 5. 还没做什么 / 边界

- 这个规则是看了 c6/c7/c8/victim2/victim3 的失败后选的；**victim3 已用于诊断**，不能算盲测；
- **还需要 victim4 新机器盲测**（新的正常背景/攻击工具）才能说“修好了”；
- `0.05`、`n>=40`、`2×max_normal` 都是当前设计；还没在更大/更长正常流量上验证稳定性；
- 之前尝试的 `current_only` / `current_burst` 分支对 victim3 会出现冷启动误报（23:08/09）和末尾 4 flow 误报（23:14）；这就是为什么采用上面的窗口聚合规则；
- 实时看板还没切到这个新规则；验证通过后再接。

## 6. 文件

- 诊断：`lab/current_window_branch.py`、`lab/current_window_variants.py`、`lab/current_plus_full_topk.py`
- 规则评估：`lab/aggregation_rule_eval.py`
- 结果：`results/aggregation_rule_eval.json`
