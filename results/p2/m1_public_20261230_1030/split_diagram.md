# CICIDS2017 五分类活动留出切分图（冻结，M1）

时间已按 `results/activity_clock/time_map.csv` 校正：99/284 窗 +12h（周二 SSH、周五下午 Scan/DDoS），
185 窗不变；校正依据为官方日程，不是逐包确认。每行一个窗口段；同批（capture batch）按“同主导类+同文件+相邻间隔≤5min”定义，**忽略 split**。

```text
[BruteForce]
  cb01 Tuesday                      07-04 09:19→07-04 10:20 (raw)  corrected 07-04 09:19→07-04 10:20   62 windows  train:52w val:10w
  cb02 Tuesday                      07-04 02:09→07-04 03:11 (raw)  corrected 07-04 14:09→07-04 15:11   63 windows  test:63w

[DoS/DDoS]
  cb03 Wednesday                    07-05 09:48→07-05 10:37 (raw)  corrected 07-05 09:48→07-05 10:37   41 windows  train:41w
  cb04 Wednesday                    07-05 10:46→07-05 11:19 (raw)  corrected 07-05 10:46→07-05 11:19   24 windows  val:24w
  cb12 Friday-Afternoon-DDos        07-07 03:56→07-07 04:16 (raw)  corrected 07-07 15:56→07-07 16:16   21 windows  test:21w

[Scan]
  cb07 Friday-Afternoon-PortScan    07-07 01:55→07-07 02:00 (raw)  corrected 07-07 13:55→07-07 14:00    5 windows  train:5w
  cb08 Friday-Afternoon-PortScan    07-07 02:14→07-07 02:15 (raw)  corrected 07-07 14:14→07-07 14:15    2 windows  train:2w
  cb09 Friday-Afternoon-PortScan    07-07 02:51→07-07 02:56 (raw)  corrected 07-07 14:51→07-07 14:56    3 windows  train:3w
  cb10 Friday-Afternoon-PortScan    07-07 03:08→07-07 03:10 (raw)  corrected 07-07 15:08→07-07 15:10    3 windows  val:3w
  cb11 Friday-Afternoon-PortScan    07-07 03:22→07-07 03:23 (raw)  corrected 07-07 15:22→07-07 15:23    2 windows  test:2w

[WebAttack]
  cb05 Thursday-Morning-WebAttacks  07-06 09:22→07-06 09:59 (raw)  corrected 07-06 09:22→07-06 09:59   38 windows  train:32w val:6w
  cb06 Thursday-Morning-WebAttacks  07-06 10:16→07-06 10:35 (raw)  corrected 07-06 10:16→07-06 10:35   20 windows  test:20w

Segments (history resets; no segment crosses a split):
  seg01 BruteForce train Tuesday                      07-04 09:19→07-04 10:10   52w/  81937 flows  span=52m missing=0m reset=first_segment
  seg02 BruteForce val   Tuesday                      07-04 10:11→07-04 10:20   10w/   9069 flows  span=10m missing=0m reset=split_change
  seg03 BruteForce test  Tuesday                      07-04 14:09→07-04 15:11   63w/  73215 flows  span=63m missing=0m reset=split_change+gap_gt_5min
  seg04 DoS/DDoS   train Wednesday                    07-05 09:48→07-05 10:37   41w/  58951 flows  span=50m missing=9m reset=file_change+dominant_change+split_change+gap_gt_5min
  seg05 DoS/DDoS   val   Wednesday                    07-05 10:46→07-05 11:19   24w/ 191318 flows  span=34m missing=10m reset=split_change+gap_gt_5min
  seg06 WebAttack  train Thursday-Morning-WebAttacks  07-06 09:22→07-06 09:53   32w/  36552 flows  span=32m missing=0m reset=file_change+dominant_change+split_change+gap_gt_5min
  seg07 WebAttack  val   Thursday-Morning-WebAttacks  07-06 09:54→07-06 09:59    6w/   6818 flows  span=6m missing=0m reset=split_change
  seg08 WebAttack  test  Thursday-Morning-WebAttacks  07-06 10:16→07-06 10:35   20w/  14751 flows  span=20m missing=0m reset=split_change+gap_gt_5min
  seg09 Scan       train Friday-Afternoon-PortScan    07-07 13:55→07-07 14:00    5w/   4896 flows  span=6m missing=1m reset=file_change+dominant_change+split_change+gap_gt_5min
  seg10 Scan       train Friday-Afternoon-PortScan    07-07 14:14→07-07 14:15    2w/   1977 flows  span=2m missing=0m reset=gap_gt_5min
  seg11 Scan       train Friday-Afternoon-PortScan    07-07 14:51→07-07 14:56    3w/  17407 flows  span=6m missing=3m reset=gap_gt_5min
  seg12 Scan       val   Friday-Afternoon-PortScan    07-07 15:08→07-07 15:10    3w/  15412 flows  span=3m missing=0m reset=split_change+gap_gt_5min
  seg13 Scan       test  Friday-Afternoon-PortScan    07-07 15:22→07-07 15:23    2w/  12320 flows  span=2m missing=0m reset=split_change+gap_gt_5min
  seg14 DoS/DDoS   test  Friday-Afternoon-DDos        07-07 15:56→07-07 16:16   21w/ 180115 flows  span=21m missing=0m reset=file_change+dominant_change+gap_gt_5min
```

读法：`cb` = capture batch（独立采集批次近似）；`seg` = 历史分段，分段内历史只读更早的已选窗口。
当前 activity split 的 train/val/test 来自同一 5 天 8 个原始 CSV；`dominant_6` 由标签决定，
因此分段与历史边界包含标签驱动成分（见 leakage_checks.json / report.md）。
