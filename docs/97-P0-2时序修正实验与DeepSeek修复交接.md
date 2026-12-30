# 97｜P0-2 时序修正实验与 DeepSeek 修复交接

2026-12-29 · 本机仓库 `/Users/polaris/项目/2027-thesis-network-anomaly` · 前置记录见 [95 号方案](95-审计复核与整改执行方案.md) 和 [96 号验收](96-P0-1活动留出预处理修复与验收.md)。

## 一、给接手者的任务

**今晚先查清两件事。为什么 FTP 训练后几乎识别不了 SSH？为什么随机种子 3407 将全部 128,027 条 DoS/DDoS 测试流判为 Normal？** 先做数据和代码核查，再做单变量修复。每个判断都要附可复查的证据。可以得出“尚无证据支持改模型”的结论。不要按测试集最高分挑模型。

- 已完成 P0-1 的训练集独立拟合、P0-2 的活动窗口时段修正、固定权重对照和三套划分的 18 次训练。无需重新做全部基础实验。
- 保留当前工作区。部分脚本、结果和文档尚未提交，仅从 Git HEAD 恢复会丢失本轮工作。不要清理未跟踪文件、重置工作区或覆盖基线。大型产物受 Git 忽略规则影响，提交代码不等于备份权重。
- 只处理 CICIDS2017 五分类离线实验。虚拟机、15 秒服务、网页及 P0-3 在线特征对齐均不在此次修复范围。
- 新增代码建议放在 `scripts/_activity_repair*.py`，输出写入 `results/activity_repair/<run_id>/`，使用独立目录并拒绝覆盖已有运行。新增 `docs/98-活动留出修复记录.md`。保留 97 号原文供明天核对。

## 二、P0-2 已经验证了什么

### 时间依据及边界

根据 [UNB/CIC 官方实验日程](https://www.unb.ca/cic/datasets/ids-2017.html)，周二上午进行 FTP 活动，下午进行 SSH 活动。周五扫描和 DDoS 也在下午。对照原始 CSV 的文件名及时间范围，按来源和时段修正了 **99 个窗口、305,342 条流**。另外 185 窗保持原值。见 [映射表](../results/activity_clock/time_map.csv) 与 [实现](../scripts/_activity_clock.py)。

| 已入选的记录 | CSV 解析时间 | 采用时间 |
|---|---|---|
| 周二 SSH | 02:09–03:11 | 14:09–15:11 |
| 周二 FTP | 09:19–10:20 | 保持不变 |
| 周五扫描 | 01:55–03:23 | 13:55–15:23 |
| 周五 DDoS | 03:56–04:16 | 15:56–16:16 |

仅处理活动留出的 284 个窗口。上午下午消歧有日程支持，本机没有同源 PCAP 逐包确认。保留分钟偏差，不强行对齐官方活动边界。未改动全量原始 CSV，也不能把这条规则直接推广到其他日期的所有记录。遇到规则未覆盖的时间，脚本会停止。映射表中的 split 是原划分，训练时以各协议自己的 split_manifest.csv 为准。

### 实验一：仅修时间，冻结样本、分区、顺序和模型权重

重新计算因果历史、图与归一化参数。[输入指纹](../results/activity_clock/fixed.json)全部一致。静态和时序 GAT 各三个种子分别对同一批 298,192 条测试流推理，六组均为 **0 次类别翻转，最大概率绝对差 0**。见 [逐组对照](../results/activity_clock/paired.json)。

原因是原划分已隔离历史分段，本次整段平移保留相邻窗口间隔，输入也未包含绝对小时。该结论只适用于这套特征、分段和冻结权重。

### 实验二：按修正时间重排活动后独立拟合并训练

使用相同的种子 42、2027、3407。两版都采用 P0-1 训练集独立拟合。对有两个活动段的类型，在第一段内按 85% 切训练和验证，第二段测试。其他类型按活动顺序留出末两段。BruteForce 从旧版 SSH 训练、FTP 测试，变成 FTP 训练、SSH 测试。

| 协议 | 训练 / 验证 / 测试窗 | 测试流 | 静态 Accuracy / Macro-F1 | 时序 Accuracy / Macro-F1 |
|---|---|---:|---:|---:|
| [原活动顺序](../results/activity_v2/activity_holdout_metrics.json) | 136 / 43 / 105 | 298,192 | 54.14% / 0.5273 | 76.00% / 0.6334 |
| [修正后类内前向](../results/activity_clock/activity/activity_holdout_metrics.json) | 135 / 43 / 106 | 280,401 | 52.06% / 0.4759 | 80.37% / 0.6322 |

**重训后结果改变。** 时序模型的平均准确率增加约 4.37 个百分点，Macro-F1 略降。两组测试分母不同，不能声称时间修正本身提高了精度。修正后有 83 个测试窗早于全局最后一个训练窗，论文须写“按主导类的活动留出”。

| 时序 GAT 种子 | 修正后准确率 | Macro-F1 | BruteForce 命中 / 5,897 | DoS/DDoS 命中 / 128,027 |
|---|---:|---:|---:|---:|
| 42 | 96.86% | 0.7566 | 0 | 125,586 |
| 2027 | 92.02% | 0.6019 | 76 | 111,507 |
| 3407 | 52.23% | 0.5382 | 76 | 0 |

BruteForce 平均召回约 0.86%。时序准确率样本标准差为 24.49 个百分点。即使最高准确率达到 96.86%，该次运行也漏掉全部 BruteForce。

进一步对齐 [共同测试集](../results/activity_clock/common.json) 的原文件、记录序号、流位置和标签，43 窗共 207,186 条流。三个种子下时序模型分别改变 56,472、125,716、124,599 条预测。共同部分不含 BruteForce，无法用它验证 SSH 改进。完整数据见 [comparison.csv](../results/activity_clock/comparison.csv)。

### 实验三：严格按日期前向的压力测试

周二、周三训练，周四验证，周五测试，分别 190、58、36 窗。已验证训练末端早于验证起点，验证末端早于测试起点。训练缺 Scan、WebAttack，验证只有 Normal 和 WebAttack，测试只有 Normal、Scan、DoS/DDoS。时序模型平均 Accuracy 83.40%，36,269 条 Scan 在三个种子下召回均为 0。

[跨日结果](../results/activity_clock/global/activity_holdout_metrics.json)中，固定五类、缺失类计零的平均 Macro-F1 为 0.3574，仅对真实出现的三个类别计算为 0.5957。旧字段 macro_f1 使用真值和预测类别并集，可能随模型改变。比较时统一用 comparison.csv 中的 macro_present 或 macro_fixed5，列明分母。跨日结果单列，不能与五类齐全的活动留出直接排名。

## 三、今晚的执行顺序

### 1. 先验证基线，避免把旧结果当成修复结果

项目根目录执行下列只读核验。若缺文件，记录缺失路径和原因。不要从其他机器的旧目录拼接结果。

```bash
.venv/bin/python -B - <<'PY'
from pathlib import Path
import hashlib, json
manifest = Path("results/activity_clock/baseline_sha256.json")
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
assert sha(manifest) == "74597791a11c7d60dd9c63352974b09a44967b3d69f73079c14a06298daf9e8e"
items = json.loads(manifest.read_text())
bad = [name for name, expected in items.items()
       if not Path(name).is_file() or sha(Path(name)) != expected]
print(len(items), "checked", bad)
assert not bad
PY
```

[基线清单](../results/activity_clock/baseline_sha256.json)覆盖 53 个文件。原始数据哈希另见 [拟合记录](../results/activity_clock/activity/fit_scope.json)。[训练入口](../scripts/_eval_activity_holdout.py)现在默认 activity，原顺序需显式传 --protocol original。该脚本在导入时会解析参数和运行，**不要直接 import 或在原目录启动正式训练**。正式训练会覆盖该协议的权重和指标。若需要共用模型定义，提取到新模块并核对加载原权重的概率一致性。

### 2. 优先排查数据和输入

| 核查点 | 具体操作 | 交付与通过条件 |
|---|---|---|
| 行与标签 | 从 activity/rows.csv.gz 用 file、record 回查原始标签，按窗口和 flow_index 与图 y 对齐。检查 FTP、SSH 各自的分区和支持数。 | row_audit.csv，重复 ID、错行、标签错配均为 0，异常先于模型改动解决。 |
| 特征与历史 | 抽查每段首窗、次窗和跨分区边界。检查 76+23 列顺序、训练拟合范围、极端值及裁剪比例。 | feature_audit.json。首窗历史计数为 0，当前及未来行不能改变既有历史，特征无 NaN/Inf。 |
| 模型输入 | 确认标签、主导类、分区、文件名和活动编号未直接作为输入。记录依赖主导类重置历史的局限，另测按采集文件与分区重置的可部署版本。 | 清单列出改动的变量及影响。保留当前基线，避免混入同一次模型消融。 |
| 预测复现 | 用原权重逐窗回放，分别核对 3 个时序种子的五类混淆矩阵。按活动统计每窗类别、误判去向、真实类概率及预测置信度。 | baseline_replay.json 和 window_errors.csv。原矩阵逐格一致后再解释故障。 |

### 3. 按证据选择修复分支

1. **BruteForce 泛化。** 检查训练和验证是否都来自 FTP，测试是否来自 SSH。对比源与目的服务、流量统计、历史特征的分布。用验证集做服务特征消融和流级 MLP 对照，确认是否过度依赖服务信息。不能把 SSH 测试流移回训练，不能用端口直接替代标签。若没有独立 SSH 验证样本，明确记录跨协议泛化仍缺证据。
2. **种子不稳定。** 固定同一份图、初始化种子、优化器和早停条件。先复现按时间逐窗训练的基线，再单独尝试每轮按种子打乱训练图顺序。历史先按时间构建并冻结，只打乱训练图迭代次序。每轮保存验证集分类型召回、Macro-F1、损失、最佳轮次、停止原因。检查验证 DoS 与测试 DDoS 的子类型差异。不要因 3407 表现差而删除该种子。
3. **评估口径。** 固定类别顺序 Normal、Scan、DoS/DDoS、BruteForce、WebAttack。输出每类支持数、召回、精确率、F1 和混淆矩阵。缺失真实类别的召回写为 NA。按测试真实出现类及固定五类分别报告 Macro-F1。保留旧字段作为兼容信息，注明计算方式。
4. **控制试验次数。** 先写 protocol.json 冻结候选、种子、预算和选择规则。今晚优先完成基线复现及训练顺序单因素对照。其余消融可以标待办。用验证集选方案，最后统一运行一次测试。已观察过的测试集只作为回归证据，新泛化结论需要独立活动。没有改善就记录负结果，保留基线。

## 四、明天的核验清单

- [ ] 98 号文档列明实际修改文件、运行命令、环境版本、输出目录、失败记录和未完成项。提供基线清单的核验输出。
- [ ] 交付 protocol.json、数据核查表、原始逐种子复现矩阵、逐轮验证日志、候选权重和 SHA-256、逐类指标及汇总对照 CSV。
- [ ] 预处理发生改变时，重新执行验证集与测试集分别扰动的隔离测试。若只改训练顺序，确认输入图、划分与拟合参数哈希不变。
- [ ] 同样本核对 106 窗、280,401 条测试流，重点列出每个种子的 BruteForce 命中数和 DoS/DDoS 召回。比较三种子均值、样本标准差及最差种子。只报最佳分视为证据不足。
- [ ] 区分工程修复和模型收益。程序通过只表示结果可复现。只有验证集证据、类别表现和稳定性都支持时才推荐替换。未完成训练或无法复现时明确标记，禁止补写推测数值。

## 附录｜本轮实验复现顺序

以下命令会重建或覆盖同名产物，仅供在隔离副本中从零复现。今晚已有基线时直接执行第三节核验。主环境需能访问原始数据、清洗元数据及原活动划分。固定时间配对和共同测试对照依赖对应权重。

```bash
.venv/bin/python -B scripts/_build_activity_v2.py
.venv/bin/python -B scripts/_eval_activity_holdout.py --protocol original
.venv/bin/python -B scripts/_activity_clock.py
.venv/bin/python -B scripts/_eval_activity_holdout.py --protocol paired
.venv/bin/python -B scripts/_eval_activity_holdout.py --protocol activity
.venv/bin/python -B scripts/_eval_activity_holdout.py --protocol global
.venv/bin/python -B scripts/_eval_activity_holdout.py --protocol common
.venv/bin/python -B scripts/_audit_activity_clock.py
```
