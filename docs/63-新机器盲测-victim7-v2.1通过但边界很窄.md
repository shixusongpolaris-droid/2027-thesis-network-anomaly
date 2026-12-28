# victim7 盲测 v2.1（high_count≥6）：通过，但边界很窄

日期：2026-12-28 13:24–13:41  
目的：不增加跳窗，只把 v2 的 high_count 门槛由 4 提到 6，验证 victim6 的 13:12 误报是否消失，并用新 victim7 盲测。

## 1. v2.1 规则

```
alert = (n >= 40 and full_frac >= 0.05 and high_count >= 6)
        or (n > 2 * max_normal_window_flows)
```

- 仍然只跳过最初的 **1 个 warm-up 窗口**；没有 skip2，没有多跳窗；
- high_count 从 4 变成 6（victim6 的 13:12 是 high=5；victim6 攻击 min high=6）；
- 在 8 个已有数据集（c6/c7/c8/victim2–6）上：**24 TP / 0 FP / 0 FN**（victim5 的 Brute high_count 正好=6，所以还能检出）。

## 2. victim7 环境

- **lab-victim7**：MAC `...6B:61`，IP **192.168.64.15**（clone 自 lab-victim3）
- **lab-normal7**：MAC `...6B:62`，IP **192.168.64.16**
- 高正常背景：HTTP 80 + 8080 + iperf3 1.5M + benign SSH（`normal14_loop.sh`）；
- DoS：**hping3 SYN flood**（与 victim6 的 slowhttptest 不同）；
- 正常 10 分钟：11 窗、732 flow；7 窗 474 训练、4 窗 258 校准；
- 正常窗口流量：**60–76 flow**（首窗 33、尾窗 46），比 victim6 更符合高正常流量目标；
- 阈值 0.0324213（cal FPR 1.16%）；`max_normal_window_flows = 76`。

## 3. 结果

| 窗口 | 阶段（核对） | n | full_frac | high_count | v2.1 告警 |
|---|---|---:|---:|---:|:---:|
| 13:35 | Normal（warm-up，跳过） | 78 | 0.0769 | **6** | （跳过；**若不跳过会告警**） |
| 13:36 | **Scan** | 1,100 | 0.9318 | 1,025 | **是** |
| 13:37 | **BruteForce** | 83 | 0.0964 | 8 | **是** |
| 13:38 | **DoS（hping3）** | 3,071 | 0.9769 | 3,000 | **是** |
| 13:39 | Normal | 76 | 0.0263 | 2 | 否 |

- 跳过首窗：**3 TP / 0 FP / 0 FN / 1 TN**；
- 3/3 攻击窗口；正常窗 13:39 无误报；
- flow recall 0.9978；Scan 1.0、DoS 1.0、Brute 0.4706（窗口由 high_count=8 触发）。

## 4. 重要限制

1. **仍然依赖最初的 1 个 warm-up 窗口**：13:35 是正常窗口，n=78、full_frac=.0769、high_count=6；如果不跳过，v2.1 会误报。
   - 用户指出“跳过窗口总会有漏检”，这一点成立：初始 warm-up 若正好包含攻击，也会漏；
   - 但实时基线系统无法连冷启动首窗都直接判；当前只能保留最小 1 窗 warm-up，不能声称不需要 warm-up。
2. **high_count≥6 的边界很窄**：
   - victim7 warm-up 正常窗 high_count=6，与攻击最小值相同；
   - victim5 Brute high_count=6，刚好在阈值上；
   - 正常最大（非 warmup）high_count=5（victim6 13:12）；
   - 阈值 6 只是“正常最大 + 1”，余量为 1；若正常窗出现 6 条超阈值 flow，就会误报；若攻击 brute high_count=5，会漏报。
3. victim6 的 13:12 误报被压住；victim5 仍能检出；但这不能说明规则已稳。
4. 仍需要更大正常样本/更长正常流量；固定 0.05 / 6 仍可能过拟合已有数据。

## 5. 当前结论

- **v2.1 在 victim7 上盲测通过（3/0/0/1），但边界很窄，不冻结**；
- 相比 skip2，v2.1 没有增加跳窗；只保留初始 1 个 warm-up；
- 当前 9 个数据集（c6/c7/c8/victim2–7）累计：**27 TP / 0 FP / 0 FN**；
- 下一步建议：
  1. 用更长正常流量/更多正常窗验证 high_count 分布，给出更稳的阈值或窗口级校准；
  2. 或换用 top-k/超额分数等更连续的聚合，避免“5 vs 6”这种 1 条边界；
  3. 再决定是否冻结。

## 6. 文件

- 编排：`lab/run_newmachine7_normal.py`、`lab/run_newmachine7_attack.py`、`lab/analyze_new_machine7.py`
- 评估：`lab/new_machine7_candidate_eval_v21.py`
- 正常背景：`lab/normal14_loop.sh`
- 结果：`results/new_machine7_validation.json`、`results/v21_highcount_eval.json`
