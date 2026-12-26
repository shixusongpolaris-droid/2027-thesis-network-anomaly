# 新正常背景与新攻击工具验证（campaign6/7/8）

> 后续：docs/52 用 full+temporal 两分支 OR 融合解决了 c6 的 ab 漏报；见 [三方向对比](52-c6批量正常背景三方向对比-加正常-去吞吐-少量标签.md)。

日期：2026-12-26 20:48–21:06  
目标：验证 docs/46 的“CICIDS Normal + 目标 Normal 的 AE”在**换正常背景 / 换攻击工具**后是否还成立。

## 1. 新 campaign 设计

前五个 campaign 的正常背景是：lab-normal 持续 curl 到 victim 的 80 端口。

### campaign6：新正常背景 + 旧 ab DoS

- 正常背景：
  - HTTP 80（`/?p=...`）
  - HTTP 8080（`/static*.html`）
  - **iperf3 5201**（每 5 轮一次，限速 1M，1 秒）
- 攻击：Scan / BruteForce（同前） / **ab HTTP flood**（同 c2–c4）
- 结果：5,130 flow；Normal 266 / Scan 1,024 / DoS 3,823 / Brute 17

### campaign7：同一新背景 + 新工具 slowhttptest

- 正常背景同 c6（HTTP 80 + 8080 + iperf3）；
- DoS 改为 **slowhttptest**（`-B`，慢速 POST body，100 连接，约 17 秒）；
- 结果：1,425 flow；Normal 280 / Scan 1,024 / DoS 104 / Brute 17

### campaign8：去掉 iperf 的新背景 + 旧 ab DoS

- 正常背景：HTTP 80 + HTTP 8080，**不加 iperf3**；
- 攻击同 c6（Scan / Brute / ab HTTP flood）；
- 结果：5,446 flow；Normal 1,219 / Scan 1,024 / DoS 3,186 / Brute 17

## 2. 评估协议

与 docs/46 完全一致：

- 训练 = CICIDS2017 Normal 30,000 + 目标 campaign Normal 的 70%；
- 目标 campaign Normal 的 30% 留出，只用于阈值（99% 分位）；
- 攻击 flow 完全不参与训练和阈值，只用于最后算 AUROC/AP/Recall；
- 99 维 Autoencoder，3 seeds 平均。

## 3. 结果

| campaign | 背景 | DoS 工具 | AUROC | AP | Recall@FPR1% |
|---|---|---|---:|---:|---:|
| c6 | HTTP80+8080+iperf3 | ab HTTP flood | 0.8820 | 0.9876 | 0.2126 |
| c7 | HTTP80+8080+iperf3 | slowhttptest（慢 POST） | **0.9983** | **0.9996** | **0.9921** |
| c8 | HTTP80+8080（无 iperf3） | ab HTTP flood | **0.9995** | **0.9998** | **1.0000** |

### 分攻击类 Recall@目标FPR1%

| campaign | Scan | DoS/DDoS | BruteForce |
|---|---:|---:|---:|
| c6 | 1.000 | **0.001** | 0.471 |
| c7 | 1.000 | **0.971** | 0.647 |
| c8 | 1.000 | **1.000** | 1.000 |

## 4. 结论

1. **新攻击工具不是主要障碍**：c7 在同样新背景下，slowhttptest 的 104 条 DoS 有 97.1% 被检出；Scan 1.0。
2. **正常背景里的 bulk 流量是主要障碍**：c6 加入 iperf3 后，ab HTTP flood 几乎全漏（Recall 0.001）；即使 c6 的 AUROC 还有 0.882，目标正常阈值下也无法召回。
3. **去掉 iperf3，只加 8080 HTTP 服务**：c8 恢复为全部 1.0；说明不是“所有新背景都失败”，而是 **高吞吐正常流（iperf3）把 ab flood 误当正常**。
4. c6/c7 的 BruteForce Recall 只有 0.47/0.65，说明新背景对 Brute 也有影响；但只 17 条，样本少，不宜过度解读。
5. 这修正了 docs/46 的乐观程度：
   - 原结论只适用于“老正常背景”；
   - 新正常背景里如果有大流量/多样服务，AE 会把某些攻击当成正常；
   - **不能再说“只用正常流量就一定行”**。

## 5. 下一步

- 这是一个有价值的负结果：说明**正常流量本身的多样性**是异常检测迁移的主要难点；
- 若要继续，应该：
  1. 在训练正常基線里加入更多**多样化正常流量**（如 iperf、多服务、多主机），看能否把 ab flood 重新拉开；
  2. 或加入少量**攻击标签**做监督/半监督，辅助异常检测；
  3. 或改用对“大流量正常”更稳健的特征（例如只看控制面/时序结构，不看吞吐）；
  4. 再测 c7 的慢 POST 与 c8 的 ab，不要只用单一背景。

## 6. 文件

- 脚本：`lab/run_campaign6.py`、`lab/run_campaign7.py`、`lab/run_campaign8.py`、`lab/normal6_loop.sh`、`lab/normal7_loop.sh`、`lab/normal8_loop.sh`、`lab/cicids_plus_target_normal_ae_new.py`
- 结果：`results/cicids_plus_target_normal_ae_c6_metrics.json`、`..._c7_metrics.json`、`..._c8_metrics.json`
