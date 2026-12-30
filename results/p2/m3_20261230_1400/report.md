# P2 M3 C0-C5 stability development report｜m3_20261230_1400

- generated_at: 2026-12-30T14:42:57+08:00
- mode: `formal`
- OOF manifest: 704,192 flows; by fold: fold_a=227,699, fold_b=476,493
- OOF supports: Normal=347,698, Scan=36,269, DoS/DDoS=304,275, BruteForce=13,833, WebAttack=2,117
- OOF decision: strict v2 fold-epoch manifest = 704,192 keys (old frozen 704,738 - 546 cross-fold lost; intersection with v1 canonical 703,736 = 703,667; +525 old-frozen Normal re-admitted intra-fold). No future change.
- Development only: 2 folds, shared sessions/hosts, weak labels, minute_start simulated availability; no independent final evaluation; old frozen test absorbed into development folds.
- Candidate matrix: 15 candidates; C0-GAT parent for C1-C5 one-factor changes; 2 folds x 3 seeds = 90 runs; CPU only; 3 workers x 4 threads.

## 1. Selection (pre-registered rule)

- winner: **C4-zero-service-attrs**; eligible: 3; ineligible: 12
- lenient diagnostic (mean/OOF recall >0 and >= C0-GAT, no per-seed zero guard): winner C4-zero-service-attrs; lenient-eligible: 3. Diagnostic only; not promoted if strict eligibility is empty.
- rule: mean OOF fixed5 Macro-F1 desc; worst-seed fixed5 Macro-F1 desc; inference seconds/1000 OOF flows asc; trainable params asc; candidate id asc

## 2. Main candidate table (pooled OOF, 3 seeds unless smoke)

| candidate | mean Macro-F1 | std | worst | mean acc | DoS recall mean | BF recall mean | zero-recall seeds | cost ms/1000 flows | eligible |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| C0-GAT | 0.792089 | 0.105028 | 0.710969 | 0.778118 | 0.518279 | 0.508133 | 0 | 4.3927 | yes |
| C0-XGB99 | 0.555245 | 0.100142 | 0.491773 | 0.759641 | 0.503901 | 0.116822 | 0 | 0.4014 | no |
| C0-MLP99 | 0.731162 | 0.024041 | 0.708197 | 0.948058 | 0.954570 | 0.486445 | 0 | 0.2148 | no |
| C0-GAT76 | 0.526429 | 0.088385 | 0.464824 | 0.603845 | 0.148524 | 0.001880 | BruteForce:2 | 4.1880 | no |
| C0-MLP76 | 0.461131 | 0.010741 | 0.454887 | 0.535197 | 0.064319 | 0.000000 | BruteForce:3 | 0.2069 | no |
| C1-shuffle | 0.791005 | 0.102593 | 0.672544 | 0.713687 | 0.355368 | 0.790597 | 0 | 4.1828 | no |
| C2-activity-equal | 0.810142 | 0.057569 | 0.761490 | 0.844410 | 0.699550 | 0.615677 | 0 | 4.1998 | yes |
| C2-class-weight | 0.736738 | 0.185163 | 0.524182 | 0.790689 | 0.573314 | 0.450083 | 0 | 3.8953 | no |
| C3-grouped-val-selector | 0.669817 | 0.228010 | 0.457375 | 0.753896 | 0.466032 | 0.418902 | 0 | 3.7251 | no |
| C4-hide-port | 0.776186 | 0.106050 | 0.656495 | 0.841739 | 0.676336 | 0.373599 | 0 | 4.1509 | no |
| C4-zero-service-attrs | 0.844029 | 0.077508 | 0.759103 | 0.891696 | 0.782222 | 0.537603 | 0 | 3.9499 | yes |
| C4-service-bucket | 0.597793 | 0.099162 | 0.517031 | 0.699978 | 0.388196 | 0.048820 | BruteForce:1 | 4.4109 | no |
| C5-no-service-history | 0.637803 | 0.137989 | 0.510782 | 0.626728 | 0.186385 | 0.321791 | BruteForce:1 | 3.8248 | no |
| C5-host-only | 0.501870 | 0.012251 | 0.493845 | 0.546437 | 0.014283 | 0.003759 | BruteForce:1 | 3.5204 | no |
| C5-host-addback | 0.672354 | 0.033459 | 0.651964 | 0.565858 | 0.018426 | 0.643437 | 0 | 3.2950 | no |

## 3. Per-fold Macro-F1 by candidate/seed

| candidate | seed | fold_a | fold_b |
|---|---:|---:|---:|
| C0-GAT | 42 | 0.663723 | 0.637649 |
| C0-GAT | 2027 | 0.778323 | 0.832275 |
| C0-GAT | 3407 | 0.769013 | 0.594970 |
| C0-XGB99 | 42 | 0.514253 | 0.545769 |
| C0-XGB99 | 2027 | 0.559862 | 0.431248 |
| C0-XGB99 | 3407 | 0.563850 | 0.690368 |
| C0-MLP99 | 42 | 0.818088 | 0.626324 |
| C0-MLP99 | 2027 | 0.743486 | 0.649092 |
| C0-MLP99 | 3407 | 0.813937 | 0.640935 |
| C0-GAT76 | 42 | 0.538143 | 0.473091 |
| C0-GAT76 | 2027 | 0.574259 | 0.512408 |
| C0-GAT76 | 3407 | 0.533523 | 0.624831 |
| C0-MLP76 | 42 | 0.509895 | 0.467140 |
| C0-MLP76 | 2027 | 0.574209 | 0.421766 |
| C0-MLP76 | 3407 | 0.573331 | 0.420162 |
| C1-shuffle | 42 | 0.750892 | 0.645305 |
| C1-shuffle | 2027 | 0.815183 | 0.811276 |
| C1-shuffle | 3407 | 0.800893 | 0.834118 |
| C2-activity-equal | 42 | 0.764419 | 0.654555 |
| C2-activity-equal | 2027 | 0.773798 | 0.744867 |
| C2-activity-equal | 3407 | 0.726392 | 0.732129 |
| C2-class-weight | 42 | 0.756086 | 0.685587 |
| C2-class-weight | 2027 | 0.748353 | 0.758003 |
| C2-class-weight | 3407 | 0.557204 | 0.460624 |
| C3-grouped-val-selector | 42 | 0.639832 | 0.637649 |
| C3-grouped-val-selector | 2027 | 0.778323 | 0.832275 |
| C3-grouped-val-selector | 3407 | 0.753422 | 0.380629 |
| C4-hide-port | 42 | 0.654879 | 0.808010 |
| C4-hide-port | 2027 | 0.691788 | 0.802724 |
| C4-hide-port | 3407 | 0.702597 | 0.552746 |
| C4-zero-service-attrs | 42 | 0.746783 | 0.616075 |
| C4-zero-service-attrs | 2027 | 0.754484 | 0.826002 |
| C4-zero-service-attrs | 3407 | 0.766791 | 0.759834 |
| C4-service-bucket | 42 | 0.619123 | 0.552369 |
| C4-service-bucket | 2027 | 0.580760 | 0.758282 |
| C4-service-bucket | 3407 | 0.559296 | 0.498185 |
| C5-no-service-history | 42 | 0.620289 | 0.512198 |
| C5-no-service-history | 2027 | 0.744263 | 0.649260 |
| C5-no-service-history | 3407 | 0.653613 | 0.572278 |
| C5-host-only | 42 | 0.534504 | 0.502934 |
| C5-host-only | 2027 | 0.575243 | 0.509704 |
| C5-host-only | 3407 | 0.591390 | 0.508404 |
| C5-host-addback | 42 | 0.862526 | 0.474829 |
| C5-host-addback | 2027 | 0.787686 | 0.469370 |
| C5-host-addback | 3407 | 0.784890 | 0.641942 |

## 4. Per-class OOF metrics (mean over seeds)

| candidate | class | support | precision | recall | F1 |
|---|---|---:|---:|---:|---:|
| C0-GAT | Normal | 347698 | 0.715227 | 0.998777 | 0.826509 |
| C0-GAT | Scan | 36269 | 0.979317 | 0.937872 | 0.957892 |
| C0-GAT | DoS/DDoS | 304275 | 0.999323 | 0.518279 | 0.643139 |
| C0-GAT | BruteForce | 13833 | 0.924787 | 0.508133 | 0.638971 |
| C0-GAT | WebAttack | 2117 | 0.877831 | 0.910723 | 0.893935 |
| C0-XGB99 | Normal | 347698 | 0.850168 | 0.999880 | 0.916246 |
| C0-XGB99 | Scan | 36269 | 0.316775 | 0.859173 | 0.432041 |
| C0-XGB99 | DoS/DDoS | 304275 | 0.997258 | 0.503901 | 0.669173 |
| C0-XGB99 | BruteForce | 13833 | 0.543452 | 0.116822 | 0.167568 |
| C0-XGB99 | WebAttack | 2117 | 0.757909 | 0.555188 | 0.591196 |
| C0-MLP99 | Normal | 347698 | 0.968617 | 0.957364 | 0.962756 |
| C0-MLP99 | Scan | 36269 | 0.720661 | 0.990966 | 0.830022 |
| C0-MLP99 | DoS/DDoS | 304275 | 0.997110 | 0.954570 | 0.975256 |
| C0-MLP99 | BruteForce | 13833 | 0.713033 | 0.486445 | 0.569436 |
| C0-MLP99 | WebAttack | 2117 | 0.201242 | 0.764919 | 0.318342 |
| C0-GAT76 | Normal | 347698 | 0.560196 | 0.997654 | 0.715922 |
| C0-GAT76 | Scan | 36269 | 0.986171 | 0.871892 | 0.925486 |
| C0-GAT76 | DoS/DDoS | 304275 | 0.981876 | 0.148524 | 0.215439 |
| C0-GAT76 | BruteForce | 13833 | 0.325000 | 0.001880 | 0.003738 |
| C0-GAT76 | WebAttack | 2117 | 0.904490 | 0.708550 | 0.771559 |
| C0-MLP76 | Normal | 347698 | 0.518720 | 0.920936 | 0.663332 |
| C0-MLP76 | Scan | 36269 | 0.913888 | 0.972318 | 0.941623 |
| C0-MLP76 | DoS/DDoS | 304275 | 0.377169 | 0.064319 | 0.106233 |
| C0-MLP76 | BruteForce | 13833 | 0.000000 | 0.000000 | 0.000000 |
| C0-MLP76 | WebAttack | 2117 | 0.451978 | 0.868367 | 0.594468 |
| C1-shuffle | Normal | 347698 | 0.645985 | 0.995951 | 0.780454 |
| C1-shuffle | Scan | 36269 | 0.963244 | 0.978393 | 0.970706 |
| C1-shuffle | DoS/DDoS | 304275 | 0.993383 | 0.355368 | 0.470037 |
| C1-shuffle | BruteForce | 13833 | 0.970110 | 0.790597 | 0.866387 |
| C1-shuffle | WebAttack | 2117 | 0.926645 | 0.817667 | 0.867438 |
| C2-activity-equal | Normal | 347698 | 0.808153 | 0.968855 | 0.871171 |
| C2-activity-equal | Scan | 36269 | 0.883467 | 0.949029 | 0.910694 |
| C2-activity-equal | DoS/DDoS | 304275 | 0.987034 | 0.699550 | 0.782671 |
| C2-activity-equal | BruteForce | 13833 | 0.848396 | 0.615677 | 0.701411 |
| C2-activity-equal | WebAttack | 2117 | 0.692551 | 0.928200 | 0.784762 |
| C2-class-weight | Normal | 347698 | 0.724923 | 0.980330 | 0.829702 |
| C2-class-weight | Scan | 36269 | 0.913976 | 0.919803 | 0.914937 |
| C2-class-weight | DoS/DDoS | 304275 | 0.993316 | 0.573314 | 0.701752 |
| C2-class-weight | BruteForce | 13833 | 0.746413 | 0.450083 | 0.559521 |
| C2-class-weight | WebAttack | 2117 | 0.580721 | 0.900646 | 0.677775 |
| C3-grouped-val-selector | Normal | 347698 | 0.753330 | 0.995006 | 0.852866 |
| C3-grouped-val-selector | Scan | 36269 | 0.934270 | 0.975774 | 0.953581 |
| C3-grouped-val-selector | DoS/DDoS | 304275 | 0.999135 | 0.466032 | 0.568877 |
| C3-grouped-val-selector | BruteForce | 13833 | 0.595584 | 0.418902 | 0.392604 |
| C3-grouped-val-selector | WebAttack | 2117 | 0.527687 | 0.915919 | 0.581155 |
| C4-hide-port | Normal | 347698 | 0.801187 | 0.993401 | 0.876937 |
| C4-hide-port | Scan | 36269 | 0.955964 | 0.956951 | 0.955451 |
| C4-hide-port | DoS/DDoS | 304275 | 0.994331 | 0.676336 | 0.739855 |
| C4-hide-port | BruteForce | 13833 | 0.999336 | 0.373599 | 0.530438 |
| C4-hide-port | WebAttack | 2117 | 0.768637 | 0.790899 | 0.778249 |
| C4-zero-service-attrs | Normal | 347698 | 0.852616 | 0.991467 | 0.910283 |
| C4-zero-service-attrs | Scan | 36269 | 0.923748 | 0.992528 | 0.955840 |
| C4-zero-service-attrs | DoS/DDoS | 304275 | 0.997161 | 0.782222 | 0.852509 |
| C4-zero-service-attrs | BruteForce | 13833 | 0.998672 | 0.537603 | 0.698031 |
| C4-zero-service-attrs | WebAttack | 2117 | 0.782790 | 0.826012 | 0.803485 |
| C4-service-bucket | Normal | 347698 | 0.661650 | 0.974874 | 0.776908 |
| C4-service-bucket | Scan | 36269 | 0.819716 | 0.921935 | 0.864253 |
| C4-service-bucket | DoS/DDoS | 304275 | 0.997485 | 0.388196 | 0.458869 |
| C4-service-bucket | BruteForce | 13833 | 0.554190 | 0.048820 | 0.086544 |
| C4-service-bucket | WebAttack | 2117 | 0.808122 | 0.815147 | 0.802388 |
| C5-no-service-history | Normal | 347698 | 0.579568 | 0.997066 | 0.730837 |
| C5-no-service-history | Scan | 36269 | 0.953681 | 0.875854 | 0.911978 |
| C5-no-service-history | DoS/DDoS | 304275 | 0.980996 | 0.186385 | 0.267512 |
| C5-no-service-history | BruteForce | 13833 | 0.656729 | 0.321791 | 0.431841 |
| C5-no-service-history | WebAttack | 2117 | 0.907324 | 0.816564 | 0.846846 |
| C5-host-only | Normal | 347698 | 0.521881 | 0.998255 | 0.685420 |
| C5-host-only | Scan | 36269 | 0.990810 | 0.866966 | 0.924657 |
| C5-host-only | DoS/DDoS | 304275 | 0.877085 | 0.014283 | 0.027731 |
| C5-host-only | BruteForce | 13833 | 0.050268 | 0.003759 | 0.006995 |
| C5-host-only | WebAttack | 2117 | 0.856993 | 0.880019 | 0.864546 |
| C5-host-addback | Normal | 347698 | 0.534311 | 0.998948 | 0.696217 |
| C5-host-addback | Scan | 36269 | 0.935125 | 0.957034 | 0.945091 |
| C5-host-addback | DoS/DDoS | 304275 | 0.990976 | 0.018426 | 0.035915 |
| C5-host-addback | BruteForce | 13833 | 0.970434 | 0.643437 | 0.764886 |
| C5-host-addback | WebAttack | 2117 | 0.932550 | 0.907889 | 0.919662 |

## 5. Selection details (eligibility / ranking)

| rank | candidate | eligible | mean Macro-F1 | worst seed | DoS recall mean | BF recall mean | cost ms/1000 | reasons |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | C4-zero-service-attrs | yes | 0.844029 | 0.759103 | 0.782222 | 0.537603 | 3.9499 | |
| 2 | C2-activity-equal | yes | 0.810142 | 0.761490 | 0.699550 | 0.615677 | 4.1998 | |
| 3 | C0-GAT | yes | 0.792089 | 0.710969 | 0.518279 | 0.508133 | 4.3927 | |
| - | C1-shuffle | no | 0.791005 | 0.672544 | 0.355368 | 0.790597 | 4.1828 | DoS/DDoS: mean recall 0.3553682250157478 below C0-GAT 0.518278969134281 |
| - | C4-hide-port | no | 0.776186 | 0.656495 | 0.676336 | 0.373599 | 4.1509 | BruteForce: mean recall 0.3735993638400925 below C0-GAT 0.5081327260897853 |
| - | C2-class-weight | no | 0.736738 | 0.524182 | 0.573314 | 0.450083 | 3.8953 | BruteForce: mean recall 0.4500831345333622 below C0-GAT 0.5081327260897853 |
| - | C0-MLP99 | no | 0.731162 | 0.708197 | 0.954570 | 0.486445 | 0.2148 | BruteForce: mean recall 0.4864454565170245 below C0-GAT 0.5081327260897853 |
| - | C5-host-addback | no | 0.672354 | 0.651964 | 0.018426 | 0.643437 | 3.2950 | DoS/DDoS: mean recall 0.018426313915591706 below C0-GAT 0.518278969134281 |
| - | C3-grouped-val-selector | no | 0.669817 | 0.457375 | 0.466032 | 0.418902 | 3.7251 | DoS/DDoS: mean recall 0.466032372031879 below C0-GAT 0.518278969134281; BruteForce: mean recall 0.4189016602809706 below C0-GAT 0.5081327260897853 |
| - | C5-no-service-history | no | 0.637803 | 0.510782 | 0.186385 | 0.321791 | 3.8248 | DoS/DDoS: mean recall 0.18638512310683866 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.3217908865273862 below C0-GAT 0.5081327260897853 |
| - | C4-service-bucket | no | 0.597793 | 0.517031 | 0.388196 | 0.048820 | 4.4109 | DoS/DDoS: mean recall 0.38819598499164676 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.04882045350490374 below C0-GAT 0.5081327260897853 |
| - | C0-XGB99 | no | 0.555245 | 0.491773 | 0.503901 | 0.116822 | 0.4014 | DoS/DDoS: mean recall 0.5039005285788624 below C0-GAT 0.518278969134281; BruteForce: mean recall 0.11682209209860478 below C0-GAT 0.5081327260897853 |
| - | C0-GAT76 | no | 0.526429 | 0.464824 | 0.148524 | 0.001880 | 4.1880 | DoS/DDoS: mean recall 0.14852353956125217 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.0018795633629726017 below C0-GAT 0.5081327260897853 |
| - | C5-host-only | no | 0.501870 | 0.493845 | 0.014283 | 0.003759 | 3.5204 | DoS/DDoS: mean recall 0.014283132035165557 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.0037591267259452035 below C0-GAT 0.5081327260897853 |
| - | C0-MLP76 | no | 0.461131 | 0.454887 | 0.064319 | 0.000000 | 0.2069 | DoS/DDoS: mean recall 0.06431900966778954 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.0 below C0-GAT 0.5081327260897853 |

## 6. Validation grouped selector / DoS collapse (selected run diagnostics)

Per-epoch logs (including per-class recall/pred share/support and gradient contributions) are in `logs/<candidate>/<fold>_seed_<seed>.jsonl` (e.g. `fold_a_seed_42.jsonl`); per-run summaries in `results/<candidate>/...json` contain `dos_collapse`.

| candidate | flow_dim | loss | selector | order | bucket nodes (orig→bucket) | DoS collapse onset (fold_a) | best epoch (fold_a/fold_b, seed 42; grouped if C3 else pooled; XGB round+1) |
|---|---:|---|---|---|---|---|---|
| C0-GAT | 99 | ce | pooled | fixed |  | none | 4/13 |
| C0-XGB99 | 99 | ce | pooled | fixed |  | none | 6/11 |
| C0-MLP99 | 99 | ce | pooled | fixed |  | none | 15/14 |
| C0-GAT76 | 76 | ce | pooled | fixed |  | 3 | 4/5 |
| C0-MLP76 | 76 | ce | pooled | fixed |  | none | 6/21 |
| C1-shuffle | 99 | ce | pooled | shuffle |  | 2 | 1/3 |
| C2-activity-equal | 99 | activity_equal | pooled | fixed |  | 15 | 9/9 |
| C2-class-weight | 99 | class_weight | pooled | fixed |  | none | 17/27 |
| C3-grouped-val-selector | 99 | ce | grouped | fixed |  | none | 5/13 |
| C4-hide-port | 99 | ce | pooled | fixed |  | 3 | 5/13 |
| C4-zero-service-attrs | 99 | ce | pooled | fixed |  | 2 | 4/10 |
| C4-service-bucket | 99 | ce | pooled | fixed | 101901→1579 | 4 | 6/9 |
| C5-no-service-history | 84 | ce | pooled | fixed |  | none | 10/5 |
| C5-host-only | 78 | ce | pooled | fixed |  | 2 | 7/9 |
| C5-host-addback | 86 | ce | pooled | fixed |  | 2 | 9/10 |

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
