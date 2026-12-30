# P2 M3 SYNTHETIC SMOKE (NOT M3 EVIDENCE)｜m3_smoke_20261230_smoke_full

- generated_at: 2026-12-30T13:09:15+08:00
- mode: `smoke`
- **本报告为合成小张量 smoke 测试，不是 M3 正式结果，不得引用为模型性能证据。**
- OOF manifest: 288 flows; by fold: fold_a=144, fold_b=144
- OOF supports: Normal=72, Scan=60, DoS/DDoS=60, BruteForce=48, WebAttack=48

## 1. Selection (pre-registered rule)

- winner: **C0-XGB99**; eligible: 15; ineligible: 0
- rule: mean OOF fixed5 Macro-F1 desc; worst-seed fixed5 Macro-F1 desc; inference seconds/1000 OOF flows asc; trainable params asc; candidate id asc

## 2. Main candidate table (pooled OOF, 3 seeds unless smoke)

| candidate | mean Macro-F1 | std | worst | mean acc | DoS recall mean | BF recall mean | zero-recall seeds | cost ms/1000 flows | eligible |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| C0-GAT | 0.210169 | 0.008167 | 0.204394 | 0.243056 | 0.175000 | 0.104167 | 0 | 75.1900 | yes |
| C0-XGB99 | 0.650232 | 0.065055 | 0.604231 | 0.656250 | 0.708333 | 0.520833 | 0 | 1.5915 | yes |
| C0-MLP99 | 0.458475 | 0.044042 | 0.427332 | 0.461806 | 0.400000 | 0.427083 | 0 | 1.9091 | yes |
| C0-GAT76 | 0.255367 | 0.002498 | 0.253601 | 0.276042 | 0.333333 | 0.135417 | 0 | 72.8247 | yes |
| C0-MLP76 | 0.518288 | 0.000269 | 0.518098 | 0.532986 | 0.475000 | 0.354167 | 0 | 2.0650 | yes |
| C1-shuffle | 0.239309 | 0.007231 | 0.234196 | 0.250000 | 0.266667 | 0.197917 | 0 | 78.7101 | yes |
| C2-activity-equal | 0.178116 | 0.009623 | 0.171311 | 0.210069 | 0.450000 | 0.343750 | 0 | 71.1817 | yes |
| C2-class-weight | 0.233508 | 0.012499 | 0.224670 | 0.241319 | 0.383333 | 0.187500 | 0 | 71.9895 | yes |
| C3-grouped-val-selector | 0.212371 | 0.011282 | 0.204394 | 0.243056 | 0.191667 | 0.104167 | 0 | 72.0173 | yes |
| C4-hide-port | 0.215532 | 0.021796 | 0.200119 | 0.241319 | 0.200000 | 0.177083 | 0 | 71.9021 | yes |
| C4-zero-service-attrs | 0.212325 | 0.015374 | 0.201454 | 0.243056 | 0.250000 | 0.135417 | 0 | 69.4046 | yes |
| C4-service-bucket | 0.192999 | 0.005185 | 0.189333 | 0.220486 | 0.175000 | 0.135417 | 0 | 68.7317 | yes |
| C5-no-service-history | 0.211441 | 0.010121 | 0.204284 | 0.229167 | 0.483333 | 0.125000 | 0 | 71.8062 | yes |
| C5-host-only | 0.226727 | 0.011106 | 0.218874 | 0.267361 | 0.216667 | 0.208333 | 0 | 71.5079 | yes |
| C5-host-addback | 0.221643 | 0.028776 | 0.201296 | 0.239583 | 0.308333 | 0.114583 | 0 | 78.7615 | yes |

## 3. Per-fold Macro-F1 by candidate/seed

| candidate | seed | fold_a | fold_b |
|---|---:|---:|---:|
| C0-GAT | 42 | 0.197308 | 0.212600 |
| C0-GAT | 2027 | 0.180915 | 0.206116 |
| C0-XGB99 | 42 | 0.716748 | 0.665617 |
| C0-XGB99 | 2027 | 0.637810 | 0.566705 |
| C0-MLP99 | 42 | 0.465159 | 0.376306 |
| C0-MLP99 | 2027 | 0.503412 | 0.483511 |
| C0-GAT76 | 42 | 0.192457 | 0.289174 |
| C0-GAT76 | 2027 | 0.226329 | 0.263112 |
| C0-MLP76 | 42 | 0.497476 | 0.526023 |
| C0-MLP76 | 2027 | 0.489562 | 0.542508 |
| C1-shuffle | 42 | 0.222593 | 0.246956 |
| C1-shuffle | 2027 | 0.187316 | 0.270283 |
| C2-activity-equal | 42 | 0.143642 | 0.187925 |
| C2-activity-equal | 2027 | 0.169020 | 0.189469 |
| C2-class-weight | 42 | 0.194158 | 0.231958 |
| C2-class-weight | 2027 | 0.210516 | 0.268971 |
| C3-grouped-val-selector | 42 | 0.192869 | 0.212600 |
| C3-grouped-val-selector | 2027 | 0.180915 | 0.206116 |
| C4-hide-port | 42 | 0.215258 | 0.223252 |
| C4-hide-port | 2027 | 0.186487 | 0.187037 |
| C4-zero-service-attrs | 42 | 0.210379 | 0.216309 |
| C4-zero-service-attrs | 2027 | 0.191077 | 0.186125 |
| C4-service-bucket | 42 | 0.169218 | 0.216440 |
| C4-service-bucket | 2027 | 0.200617 | 0.168029 |
| C5-no-service-history | 42 | 0.187439 | 0.221720 |
| C5-no-service-history | 2027 | 0.183238 | 0.244560 |
| C5-host-only | 42 | 0.208497 | 0.250328 |
| C5-host-only | 2027 | 0.227642 | 0.181346 |
| C5-host-addback | 42 | 0.174115 | 0.206904 |
| C5-host-addback | 2027 | 0.253023 | 0.228871 |

## 4. Per-class OOF metrics (mean over seeds)

| candidate | class | support | precision | recall | F1 |
|---|---|---:|---:|---:|---:|
| C0-GAT | Normal | 72 | 0.264831 | 0.493056 | 0.343327 |
| C0-GAT | Scan | 60 | 0.259048 | 0.241667 | 0.249224 |
| C0-GAT | DoS/DDoS | 60 | 0.255163 | 0.175000 | 0.189243 |
| C0-GAT | BruteForce | 48 | 0.217391 | 0.104167 | 0.140845 |
| C0-GAT | WebAttack | 48 | 0.210240 | 0.093750 | 0.128205 |
| C0-XGB99 | Normal | 72 | 0.635285 | 0.701389 | 0.666696 |
| C0-XGB99 | Scan | 60 | 0.664062 | 0.708333 | 0.685484 |
| C0-XGB99 | DoS/DDoS | 60 | 0.652807 | 0.708333 | 0.679278 |
| C0-XGB99 | BruteForce | 48 | 0.701908 | 0.520833 | 0.597704 |
| C0-XGB99 | WebAttack | 48 | 0.654645 | 0.593750 | 0.621999 |
| C0-MLP99 | Normal | 72 | 0.472588 | 0.486111 | 0.479167 |
| C0-MLP99 | Scan | 60 | 0.503497 | 0.550000 | 0.525714 |
| C0-MLP99 | DoS/DDoS | 60 | 0.406410 | 0.400000 | 0.395652 |
| C0-MLP99 | BruteForce | 48 | 0.425499 | 0.427083 | 0.424021 |
| C0-MLP99 | WebAttack | 48 | 0.526495 | 0.427083 | 0.467819 |
| C0-GAT76 | Normal | 72 | 0.297980 | 0.326389 | 0.307602 |
| C0-GAT76 | Scan | 60 | 0.295491 | 0.391667 | 0.336845 |
| C0-GAT76 | DoS/DDoS | 60 | 0.289830 | 0.333333 | 0.308255 |
| C0-GAT76 | BruteForce | 48 | 0.220690 | 0.135417 | 0.167832 |
| C0-GAT76 | WebAttack | 48 | 0.217445 | 0.125000 | 0.156303 |
| C0-MLP76 | Normal | 72 | 0.552855 | 0.618056 | 0.583634 |
| C0-MLP76 | Scan | 60 | 0.547880 | 0.675000 | 0.604724 |
| C0-MLP76 | DoS/DDoS | 60 | 0.532867 | 0.475000 | 0.502174 |
| C0-MLP76 | BruteForce | 48 | 0.489020 | 0.354167 | 0.410294 |
| C0-MLP76 | WebAttack | 48 | 0.503391 | 0.479167 | 0.490614 |
| C1-shuffle | Normal | 72 | 0.276962 | 0.319444 | 0.291579 |
| C1-shuffle | Scan | 60 | 0.233835 | 0.241667 | 0.236573 |
| C1-shuffle | DoS/DDoS | 60 | 0.255888 | 0.266667 | 0.261162 |
| C1-shuffle | BruteForce | 48 | 0.223718 | 0.197917 | 0.201451 |
| C1-shuffle | WebAttack | 48 | 0.245000 | 0.187500 | 0.205782 |
| C2-activity-equal | Normal | 72 | 0.125000 | 0.006944 | 0.013158 |
| C2-activity-equal | Scan | 60 | 0.218487 | 0.066667 | 0.101972 |
| C2-activity-equal | DoS/DDoS | 60 | 0.241778 | 0.450000 | 0.303079 |
| C2-activity-equal | BruteForce | 48 | 0.215426 | 0.343750 | 0.262575 |
| C2-activity-equal | WebAttack | 48 | 0.191163 | 0.260417 | 0.209795 |
| C2-class-weight | Normal | 72 | 0.278638 | 0.173611 | 0.210619 |
| C2-class-weight | Scan | 60 | 0.262931 | 0.208333 | 0.222700 |
| C2-class-weight | DoS/DDoS | 60 | 0.227616 | 0.383333 | 0.284424 |
| C2-class-weight | BruteForce | 48 | 0.223214 | 0.187500 | 0.197874 |
| C2-class-weight | WebAttack | 48 | 0.244508 | 0.260417 | 0.251922 |
| C3-grouped-val-selector | Normal | 72 | 0.262255 | 0.458333 | 0.330562 |
| C3-grouped-val-selector | Scan | 60 | 0.268170 | 0.266667 | 0.267250 |
| C3-grouped-val-selector | DoS/DDoS | 60 | 0.263199 | 0.191667 | 0.200552 |
| C3-grouped-val-selector | BruteForce | 48 | 0.194099 | 0.104167 | 0.135285 |
| C3-grouped-val-selector | WebAttack | 48 | 0.210240 | 0.093750 | 0.128205 |
| C4-hide-port | Normal | 72 | 0.284804 | 0.423611 | 0.340466 |
| C4-hide-port | Scan | 60 | 0.255141 | 0.258333 | 0.256294 |
| C4-hide-port | DoS/DDoS | 60 | 0.212406 | 0.200000 | 0.206012 |
| C4-hide-port | BruteForce | 48 | 0.211153 | 0.177083 | 0.192506 |
| C4-hide-port | WebAttack | 48 | 0.131183 | 0.062500 | 0.082379 |
| C4-zero-service-attrs | Normal | 72 | 0.269000 | 0.416667 | 0.325965 |
| C4-zero-service-attrs | Scan | 60 | 0.259143 | 0.266667 | 0.262577 |
| C4-zero-service-attrs | DoS/DDoS | 60 | 0.205991 | 0.250000 | 0.220844 |
| C4-zero-service-attrs | BruteForce | 48 | 0.242690 | 0.135417 | 0.169865 |
| C4-zero-service-attrs | WebAttack | 48 | 0.205357 | 0.052083 | 0.082373 |
| C4-service-bucket | Normal | 72 | 0.263134 | 0.347222 | 0.297047 |
| C4-service-bucket | Scan | 60 | 0.177281 | 0.241667 | 0.201416 |
| C4-service-bucket | DoS/DDoS | 60 | 0.251695 | 0.175000 | 0.200840 |
| C4-service-bucket | BruteForce | 48 | 0.285539 | 0.135417 | 0.154582 |
| C4-service-bucket | WebAttack | 48 | 0.089744 | 0.145833 | 0.111111 |
| C5-no-service-history | Normal | 72 | 0.231952 | 0.194444 | 0.210967 |
| C5-no-service-history | Scan | 60 | 0.200980 | 0.141667 | 0.164558 |
| C5-no-service-history | DoS/DDoS | 60 | 0.223747 | 0.483333 | 0.305494 |
| C5-no-service-history | BruteForce | 48 | 0.248377 | 0.125000 | 0.165789 |
| C5-no-service-history | WebAttack | 48 | 0.272894 | 0.177083 | 0.210395 |
| C5-host-only | Normal | 72 | 0.263478 | 0.479167 | 0.338633 |
| C5-host-only | Scan | 60 | 0.291153 | 0.291667 | 0.287246 |
| C5-host-only | DoS/DDoS | 60 | 0.267943 | 0.216667 | 0.220230 |
| C5-host-only | BruteForce | 48 | 0.273438 | 0.208333 | 0.212054 |
| C5-host-only | WebAttack | 48 | 0.400000 | 0.041667 | 0.075472 |
| C5-host-addback | Normal | 72 | 0.272933 | 0.298611 | 0.283793 |
| C5-host-addback | Scan | 60 | 0.194410 | 0.266667 | 0.223887 |
| C5-host-addback | DoS/DDoS | 60 | 0.228542 | 0.308333 | 0.261837 |
| C5-host-addback | BruteForce | 48 | 0.260989 | 0.114583 | 0.156495 |
| C5-host-addback | WebAttack | 48 | 0.344720 | 0.156250 | 0.182205 |

## 5. Selection details (eligibility / ranking)

| rank | candidate | eligible | mean Macro-F1 | worst seed | DoS recall mean | BF recall mean | cost ms/1000 | reasons |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | C0-XGB99 | yes | 0.650232 | 0.604231 | 0.708333 | 0.520833 | 1.5915 | |
| 2 | C0-MLP76 | yes | 0.518288 | 0.518098 | 0.475000 | 0.354167 | 2.0650 | |
| 3 | C0-MLP99 | yes | 0.458475 | 0.427332 | 0.400000 | 0.427083 | 1.9091 | |
| 4 | C0-GAT76 | yes | 0.255367 | 0.253601 | 0.333333 | 0.135417 | 72.8247 | |
| 5 | C1-shuffle | yes | 0.239309 | 0.234196 | 0.266667 | 0.197917 | 78.7101 | |
| 6 | C2-class-weight | yes | 0.233508 | 0.224670 | 0.383333 | 0.187500 | 71.9895 | |
| 7 | C5-host-only | yes | 0.226727 | 0.218874 | 0.216667 | 0.208333 | 71.5079 | |
| 8 | C5-host-addback | yes | 0.221643 | 0.201296 | 0.308333 | 0.114583 | 78.7615 | |
| 9 | C4-hide-port | yes | 0.215532 | 0.200119 | 0.200000 | 0.177083 | 71.9021 | |
| 10 | C3-grouped-val-selector | yes | 0.212371 | 0.204394 | 0.191667 | 0.104167 | 72.0173 | |
| 11 | C4-zero-service-attrs | yes | 0.212325 | 0.201454 | 0.250000 | 0.135417 | 69.4046 | |
| 12 | C5-no-service-history | yes | 0.211441 | 0.204284 | 0.483333 | 0.125000 | 71.8062 | |
| 13 | C0-GAT | yes | 0.210169 | 0.204394 | 0.175000 | 0.104167 | 75.1900 | |
| 14 | C4-service-bucket | yes | 0.192999 | 0.189333 | 0.175000 | 0.135417 | 68.7317 | |
| 15 | C2-activity-equal | yes | 0.178116 | 0.171311 | 0.450000 | 0.343750 | 71.1817 | |

## 6. Validation grouped selector / DoS collapse (selected run diagnostics)

Per-epoch logs (including per-class recall/pred share/support and gradient contributions) are in `logs/<candidate>/<fold>_seed_<seed>.jsonl` (e.g. `fold_a_seed_42.jsonl`); per-run summaries in `results/<candidate>/...json` contain `dos_collapse`.

| candidate | flow_dim | loss | selector | order | bucket nodes (orig→bucket) | DoS collapse onset | grouped best epoch (fold_a/fold_b, seed 42) |
|---|---:|---|---|---|---|---|---|
| C0-GAT | 99 | ce | pooled | fixed |  | none | 7/3 |
| C0-XGB99 | 99 | ce | pooled | fixed |  | none | 12/23 |
| C0-MLP99 | 99 | ce | pooled | fixed |  | none | 5/4 |
| C0-GAT76 | 76 | ce | pooled | fixed |  | none | 6/7 |
| C0-MLP76 | 76 | ce | pooled | fixed |  | none | 5/5 |
| C1-shuffle | 99 | ce | pooled | shuffle |  | none | 4/3 |
| C2-activity-equal | 99 | activity_equal | pooled | fixed |  | none | 1/3 |
| C2-class-weight | 99 | class_weight | pooled | fixed |  | none | 5/3 |
| C3-grouped-val-selector | 99 | ce | grouped | fixed |  | none | 8/3 |
| C4-hide-port | 99 | ce | pooled | fixed |  | none | 8/7 |
| C4-zero-service-attrs | 99 | ce | pooled | fixed |  | none | 8/2 |
| C4-service-bucket | 99 | ce | pooled | fixed | 36→12 | none | 1/6 |
| C5-no-service-history | 84 | ce | pooled | fixed |  | none | 1/4 |
| C5-host-only | 78 | ce | pooled | fixed |  | none | 2/8 |
| C5-host-addback | 86 | ce | pooled | fixed |  | none | 4/5 |

- C2 details: `gradient_contributions.csv` and `extreme_graph_impact.csv` (C0-GAT, C2-activity-equal, C2-class-weight; every epoch; per-class and per-activity loss/gradient-mass shares; extreme-large graphs defined as n_supervised >= 10,000, plus top-1/top-5 by n_supervised). Class weights are recorded in each C2-class-weight run JSON (`class_weights`).
- C3 details: per-epoch pooled and grouped validation metrics, per-class recall/precision/F1/support/pred share are in the JSONL logs; `best_epoch_pooled_selector`, `best_epoch_grouped_selector` and `dos_collapse` are in each C3 run JSON.
- C4/C5 details: `bucket_summary` is in C4-service-bucket run JSON; C4 hide-port/zero-service-attrs change only the service attribute columns and keep edges/history; C5 flow dims are in the table above; host behavior fit mean/scale are in prepared manifests and C5 feature metadata is dumped by prepare (`host_behavior_meta.json`).

## 7. Failures

- none

## 8. Evidence boundary

- forbidden claim: independent validation success
- forbidden claim: sealed test performance
- forbidden claim: cross-service / cross-host generalisation
- forbidden claim: online real-time detection performance on public CICIDS2017 (minute_start is an assumption)
- No independent final-eval data; M5 blocked. Old frozen test is absorbed into development folds.
- This smoke report is synthetic plumbing verification only.
