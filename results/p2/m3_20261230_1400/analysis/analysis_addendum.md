# M3 companion analysis addendum｜m3_20261230_1400

- Generated after formal run; does NOT alter frozen primary ranking (strict rule). 113/final selection must use strict ranking.
- Strict rule: support>0 for DoS/DDoS & BruteForce; no seed with zero OOF recall for either; mean OOF recall each >= C0-GAT. Lenient view is diagnostic only.
- OOF manifest: 704,192; supports: Normal=347698, Scan=36269, DoS/DDoS=304275, BruteForce=13833, WebAttack=2117
- Fold A/B activity coverage (raw activity labels):

| fold | class | activity | support | batches |
|---|---|---|---:|---|
| fold_a | BruteForce | FTP-Patator | 7936 | cb01 |
| fold_a | DoS/DDoS | DoS Slowhttptest | 5498 | cb03 |
| fold_a | DoS/DDoS | DoS slowloris | 5788 | cb03 |
| fold_a | Normal | BENIGN | 181904 | cb01,cb03,cb05,cb07,cb09,cb11 |
| fold_a | Scan | PortScan | 25099 | cb07,cb09,cb11 |
| fold_a | WebAttack | Web Attack - Brute Force | 1474 | cb05 |
| fold_b | BruteForce | SSH-Patator | 5897 | cb02 |
| fold_b | DoS/DDoS | DDoS | 128027 | cb12 |
| fold_b | DoS/DDoS | DoS GoldenEye | 10293 | cb04 |
| fold_b | DoS/DDoS | DoS Hulk | 154669 | cb04 |
| fold_b | Normal | BENIGN | 165794 | cb02,cb04,cb06,cb08,cb10,cb12 |
| fold_b | Scan | PortScan | 11170 | cb08,cb10 |
| fold_b | WebAttack | Web Attack - XSS | 643 | cb06 |

## 1. Strict vs lenient selection (separate views)

- Strict primary winner: **C4-zero-service-attrs** (eligible 3 / 15).
- Lenient diagnostic winner: **C4-zero-service-attrs** (diagnostic only; not primary/promotable).

| view | rank | candidate | eligible | mean Macro-F1 | worst seed | DoS recall | BF recall | zero-recall seeds (DoS/BF) | reasons |
|---|---:|---|---|---:|---:|---:|---:|---|---|
| strict_primary | 1 | C4-zero-service-attrs | True | 0.844029 | 0.759103 | 0.782222 | 0.537603 | / |  |
| strict_primary | 2 | C2-activity-equal | True | 0.810142 | 0.761490 | 0.699550 | 0.615677 | / |  |
| strict_primary | 3 | C0-GAT | True | 0.792089 | 0.710969 | 0.518279 | 0.508133 | / |  |
| strict_primary | None | C1-shuffle | False | 0.791005 | 0.672544 | 0.355368 | 0.790597 | / | DoS/DDoS: mean recall 0.3553682250157478 below C0-GAT 0.518278969134281 |
| strict_primary | None | C4-hide-port | False | 0.776186 | 0.656495 | 0.676336 | 0.373599 | / | BruteForce: mean recall 0.3735993638400925 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C2-class-weight | False | 0.736738 | 0.524182 | 0.573314 | 0.450083 | / | BruteForce: mean recall 0.4500831345333622 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C0-MLP99 | False | 0.731162 | 0.708197 | 0.954570 | 0.486445 | / | BruteForce: mean recall 0.4864454565170245 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C5-host-addback | False | 0.672354 | 0.651964 | 0.018426 | 0.643437 | / | DoS/DDoS: mean recall 0.018426313915591706 below C0-GAT 0.518278969134281 |
| strict_primary | None | C3-grouped-val-selector | False | 0.669817 | 0.457375 | 0.466032 | 0.418902 | / | DoS/DDoS: mean recall 0.466032372031879 below C0-GAT 0.518278969134281; BruteForce: mean recall 0.4189016602809706 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C5-no-service-history | False | 0.637803 | 0.510782 | 0.186385 | 0.321791 | /42 | DoS/DDoS: mean recall 0.18638512310683866 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.3217908865273862 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C4-service-bucket | False | 0.597793 | 0.517031 | 0.388196 | 0.048820 | /3407 | DoS/DDoS: mean recall 0.38819598499164676 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.04882045350490374 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C0-XGB99 | False | 0.555245 | 0.491773 | 0.503901 | 0.116822 | / | DoS/DDoS: mean recall 0.5039005285788624 below C0-GAT 0.518278969134281; BruteForce: mean recall 0.11682209209860478 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C0-GAT76 | False | 0.526429 | 0.464824 | 0.148524 | 0.001880 | /42;3407 | DoS/DDoS: mean recall 0.14852353956125217 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.0018795633629726017 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C5-host-only | False | 0.501870 | 0.493845 | 0.014283 | 0.003759 | /42 | DoS/DDoS: mean recall 0.014283132035165557 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.0037591267259452035 below C0-GAT 0.5081327260897853 |
| strict_primary | None | C0-MLP76 | False | 0.461131 | 0.454887 | 0.064319 | 0.000000 | /42;2027;3407 | DoS/DDoS: mean recall 0.06431900966778954 below C0-GAT 0.518278969134281; BruteForce: zero recall in at least one seed; BruteForce: mean recall 0.0 below C0-GAT 0.5081327260897853 |
| lenient_diagnostic_only | 1 | C4-zero-service-attrs | True | 0.844029 | 0.759103 | 0.782222 | 0.537603 | / |  |
| lenient_diagnostic_only | 2 | C2-activity-equal | True | 0.810142 | 0.761490 | 0.699550 | 0.615677 | / |  |
| lenient_diagnostic_only | 3 | C0-GAT | True | 0.792089 | 0.710969 | 0.518279 | 0.508133 | / |  |

## 2. Per-seed worst-fold summary

| candidate | seed | fold_a Macro-F1 | fold_b Macro-F1 | worst-fold Macro-F1 | worst fold | OOF Macro-F1 | OOF worst-class recall |
|---|---:|---:|---:|---:|---|---:|---:|
| C0-GAT | 42 | 0.663723 | 0.637649 | 0.637649 | fold_b | 0.710969 | 0.318152 |
| C0-GAT | 2027 | 0.778323 | 0.832275 | 0.778323 | fold_a | 0.910723 | 0.646064 |
| C0-GAT | 3407 | 0.769013 | 0.594970 | 0.594970 | fold_b | 0.754575 | 0.279865 |
| C0-XGB99 | 42 | 0.514253 | 0.545769 | 0.514253 | fold_a | 0.503273 | 0.001446 |
| C0-XGB99 | 2027 | 0.559862 | 0.431248 | 0.431248 | fold_b | 0.491773 | 0.001663 |
| C0-XGB99 | 3407 | 0.563850 | 0.690368 | 0.563850 | fold_a | 0.670689 | 0.347358 |
| C0-MLP99 | 42 | 0.818088 | 0.626324 | 0.626324 | fold_b | 0.729139 | 0.473216 |
| C0-MLP99 | 2027 | 0.743486 | 0.649092 | 0.649092 | fold_b | 0.708197 | 0.472566 |
| C0-MLP99 | 3407 | 0.813937 | 0.640935 | 0.640935 | fold_b | 0.756151 | 0.513555 |
| C0-GAT76 | 42 | 0.538143 | 0.473091 | 0.473091 | fold_b | 0.464824 | 0.000000 |
| C0-GAT76 | 2027 | 0.574259 | 0.512408 | 0.512408 | fold_b | 0.486765 | 0.005639 |
| C0-GAT76 | 3407 | 0.533523 | 0.624831 | 0.533523 | fold_a | 0.627697 | 0.000000 |
| C0-MLP76 | 42 | 0.509895 | 0.467140 | 0.467140 | fold_b | 0.473534 | 0.000000 |
| C0-MLP76 | 2027 | 0.574209 | 0.421766 | 0.421766 | fold_b | 0.454887 | 0.000000 |
| C0-MLP76 | 3407 | 0.573331 | 0.420162 | 0.420162 | fold_b | 0.454972 | 0.000000 |
| C1-shuffle | 42 | 0.750892 | 0.645305 | 0.645305 | fold_b | 0.672544 | 0.023991 |
| C1-shuffle | 2027 | 0.815183 | 0.811276 | 0.811276 | fold_b | 0.851103 | 0.589611 |
| C1-shuffle | 3407 | 0.800893 | 0.834118 | 0.800893 | fold_a | 0.849367 | 0.452502 |
| C2-activity-equal | 42 | 0.764419 | 0.654555 | 0.654555 | fold_b | 0.761490 | 0.328706 |
| C2-activity-equal | 2027 | 0.773798 | 0.744867 | 0.744867 | fold_b | 0.873696 | 0.638473 |
| C2-activity-equal | 3407 | 0.726392 | 0.732129 | 0.726392 | fold_a | 0.795238 | 0.613967 |
| C2-class-weight | 42 | 0.756086 | 0.685587 | 0.685587 | fold_b | 0.823003 | 0.557167 |
| C2-class-weight | 2027 | 0.748353 | 0.758003 | 0.748353 | fold_a | 0.863027 | 0.655751 |
| C2-class-weight | 3407 | 0.557204 | 0.460624 | 0.460624 | fold_b | 0.524182 | 0.132509 |
| C3-grouped-val-selector | 42 | 0.639832 | 0.637649 | 0.637649 | fold_b | 0.641354 | 0.070050 |
| C3-grouped-val-selector | 2027 | 0.778323 | 0.832275 | 0.778323 | fold_a | 0.910723 | 0.646064 |
| C3-grouped-val-selector | 3407 | 0.753422 | 0.380629 | 0.380629 | fold_b | 0.457375 | 0.114686 |
| C4-hide-port | 42 | 0.654879 | 0.808010 | 0.654879 | fold_a | 0.813625 | 0.336080 |
| C4-hide-port | 2027 | 0.691788 | 0.802724 | 0.691788 | fold_a | 0.858438 | 0.552809 |
| C4-hide-port | 3407 | 0.702597 | 0.552746 | 0.552746 | fold_b | 0.656495 | 0.181865 |
| C4-zero-service-attrs | 42 | 0.746783 | 0.616075 | 0.616075 | fold_b | 0.759103 | 0.435616 |
| C4-zero-service-attrs | 2027 | 0.754484 | 0.826002 | 0.754484 | fold_a | 0.910950 | 0.584761 |
| C4-zero-service-attrs | 3407 | 0.766791 | 0.759834 | 0.759834 | fold_b | 0.862035 | 0.541170 |
| C4-service-bucket | 42 | 0.619123 | 0.552369 | 0.552369 | fold_b | 0.567878 | 0.012795 |
| C4-service-bucket | 2027 | 0.580760 | 0.758282 | 0.580760 | fold_a | 0.708468 | 0.133666 |
| C4-service-bucket | 3407 | 0.559296 | 0.498185 | 0.498185 | fold_b | 0.517031 | 0.000000 |
| C5-no-service-history | 42 | 0.620289 | 0.512198 | 0.512198 | fold_b | 0.510782 | 0.000000 |
| C5-no-service-history | 2027 | 0.744263 | 0.649260 | 0.649260 | fold_b | 0.784622 | 0.470673 |
| C5-no-service-history | 3407 | 0.653613 | 0.572278 | 0.572278 | fold_b | 0.618004 | 0.054516 |
| C5-host-only | 42 | 0.534504 | 0.502934 | 0.502934 | fold_b | 0.493845 | 0.000000 |
| C5-host-only | 2027 | 0.575243 | 0.509704 | 0.509704 | fold_b | 0.495793 | 0.005639 |
| C5-host-only | 3407 | 0.591390 | 0.508404 | 0.508404 | fold_b | 0.515972 | 0.005639 |
| C5-host-addback | 42 | 0.862526 | 0.474829 | 0.474829 | fold_b | 0.651964 | 0.024146 |
| C5-host-addback | 2027 | 0.787686 | 0.469370 | 0.469370 | fold_b | 0.654129 | 0.002117 |
| C5-host-addback | 3407 | 0.784890 | 0.641942 | 0.641942 | fold_b | 0.710969 | 0.029017 |

## 3. DoS/DDoS + BruteForce per-fold / OOF analysis (incl. 112A A/B warning)

112A warning: fold_a DoS/DDoS is all-miss (recall 0) while fold_b is all/mostly hit can still produce a high pooled OOF recall, because fold_b has ~96.3% of DoS/DDoS support (fold_a ~3.7%). Pooled recall then equals fold_b support share × fold_b recall when fold_a recall = 0. Similarly BF: fold_a val = FTP-Patator, fold_b val = SSH-Patator (different raw activities), so a high pooled BF recall can hide complete miss on one service/activity.

| candidate | seed | class | A recall | B recall | OOF recall | A miss | B miss | OOF miss | A/B pooled warning | B share of support |
|---|---:|---|---:|---:|---:|---|---|---|---|---:|
| C0-GAT | 42 | DoS/DDoS | 0.000000 | 0.389673 | 0.375220 | True | False | False | True | 0.9629 |
| C0-GAT | 42 | BruteForce | 0.544733 | 0.013227 | 0.318152 | False | False | False | False | 0.4263 |
| C0-GAT | 2027 | DoS/DDoS | 0.057062 | 0.932212 | 0.899752 | False | False | False | False | 0.9629 |
| C0-GAT | 2027 | BruteForce | 1.000000 | 0.169747 | 0.646064 | False | False | False | False | 0.4263 |
| C0-GAT | 3407 | DoS/DDoS | 0.032164 | 0.289407 | 0.279865 | False | False | False | False | 0.9629 |
| C0-GAT | 3407 | BruteForce | 0.976436 | 0.000000 | 0.560182 | False | True | False | False | 0.4263 |
| C0-XGB99 | 42 | DoS/DDoS | 0.278752 | 0.506865 | 0.498404 | False | False | False | False | 0.9629 |
| C0-XGB99 | 42 | BruteForce | 0.000756 | 0.002374 | 0.001446 | False | False | False | False | 0.4263 |
| C0-XGB99 | 2027 | DoS/DDoS | 0.099681 | 0.491930 | 0.477381 | False | False | False | False | 0.9629 |
| C0-XGB99 | 2027 | BruteForce | 0.000756 | 0.002883 | 0.001663 | False | False | False | False | 0.4263 |
| C0-XGB99 | 3407 | DoS/DDoS | 0.081340 | 0.553427 | 0.535917 | False | False | False | False | 0.9629 |
| C0-XGB99 | 3407 | BruteForce | 0.260837 | 0.463795 | 0.347358 | False | False | False | False | 0.4263 |
| C0-MLP99 | 42 | DoS/DDoS | 0.656566 | 0.933622 | 0.923346 | False | False | False | False | 0.9629 |
| C0-MLP99 | 42 | BruteForce | 0.776084 | 0.065627 | 0.473216 | False | False | False | False | 0.4263 |
| C0-MLP99 | 2027 | DoS/DDoS | 0.613858 | 0.983638 | 0.969922 | False | False | False | False | 0.9629 |
| C0-MLP99 | 2027 | BruteForce | 0.769279 | 0.073258 | 0.472566 | False | False | False | False | 0.4263 |
| C0-MLP99 | 3407 | DoS/DDoS | 0.590555 | 0.985075 | 0.970441 | False | False | False | False | 0.9629 |
| C0-MLP99 | 3407 | BruteForce | 0.863911 | 0.042055 | 0.513555 | False | False | False | False | 0.4263 |
| C0-GAT76 | 42 | DoS/DDoS | 0.132199 | 0.000000 | 0.004903 | False | True | False | False | 0.9629 |
| C0-GAT76 | 42 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C0-GAT76 | 2027 | DoS/DDoS | 0.259791 | 0.017468 | 0.026456 | False | False | False | False | 0.9629 |
| C0-GAT76 | 2027 | BruteForce | 0.000000 | 0.013227 | 0.005639 | True | False | False | True | 0.4263 |
| C0-GAT76 | 3407 | DoS/DDoS | 0.000000 | 0.430166 | 0.414211 | True | False | False | True | 0.9629 |
| C0-GAT76 | 3407 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C0-MLP76 | 42 | DoS/DDoS | 0.524898 | 0.129544 | 0.144208 | False | False | False | False | 0.9629 |
| C0-MLP76 | 42 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C0-MLP76 | 2027 | DoS/DDoS | 0.623339 | 0.000000 | 0.023121 | False | True | False | False | 0.9629 |
| C0-MLP76 | 2027 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C0-MLP76 | 3407 | DoS/DDoS | 0.680223 | 0.000413 | 0.025628 | False | False | False | False | 0.9629 |
| C0-MLP76 | 3407 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C1-shuffle | 42 | DoS/DDoS | 0.141060 | 0.019482 | 0.023991 | False | False | False | False | 0.9629 |
| C1-shuffle | 42 | BruteForce | 0.498236 | 0.851619 | 0.648883 | False | False | False | False | 0.4263 |
| C1-shuffle | 2027 | DoS/DDoS | 0.240121 | 0.603074 | 0.589611 | False | False | False | False | 0.9629 |
| C1-shuffle | 2027 | BruteForce | 0.895665 | 0.819908 | 0.863370 | False | False | False | False | 0.4263 |
| C1-shuffle | 3407 | DoS/DDoS | 0.123427 | 0.465178 | 0.452502 | False | False | False | False | 0.9629 |
| C1-shuffle | 3407 | BruteForce | 0.927167 | 0.768526 | 0.859539 | False | False | False | False | 0.4263 |
| C2-activity-equal | 42 | DoS/DDoS | 0.076909 | 0.338405 | 0.328706 | False | False | False | False | 0.9629 |
| C2-activity-equal | 42 | BruteForce | 0.942792 | 0.125996 | 0.594593 | False | False | False | False | 0.4263 |
| C2-activity-equal | 2027 | DoS/DDoS | 0.000000 | 0.818382 | 0.788027 | True | False | False | True | 0.9629 |
| C2-activity-equal | 2027 | BruteForce | 0.944304 | 0.226895 | 0.638473 | False | False | False | False | 0.4263 |
| C2-activity-equal | 3407 | DoS/DDoS | 0.689084 | 0.993198 | 0.981918 | False | False | False | False | 0.9629 |
| C2-activity-equal | 3407 | BruteForce | 1.000000 | 0.094455 | 0.613967 | False | False | False | False | 0.4263 |
| C2-class-weight | 42 | DoS/DDoS | 0.000000 | 0.578629 | 0.557167 | True | False | False | True | 0.9629 |
| C2-class-weight | 42 | BruteForce | 0.927167 | 0.070544 | 0.561989 | False | False | False | False | 0.4263 |
| C2-class-weight | 2027 | DoS/DDoS | 0.000000 | 0.884286 | 0.851486 | True | False | False | True | 0.9629 |
| C2-class-weight | 2027 | BruteForce | 0.927167 | 0.290487 | 0.655751 | False | False | False | False | 0.4263 |
| C2-class-weight | 3407 | DoS/DDoS | 0.000000 | 0.323278 | 0.311287 | True | False | False | True | 0.9629 |
| C2-class-weight | 3407 | BruteForce | 0.221144 | 0.013227 | 0.132509 | False | False | False | False | 0.4263 |
| C3-grouped-val-selector | 42 | DoS/DDoS | 0.227539 | 0.389673 | 0.383660 | False | False | False | False | 0.9629 |
| C3-grouped-val-selector | 42 | BruteForce | 0.112273 | 0.013227 | 0.070050 | False | False | False | False | 0.4263 |
| C3-grouped-val-selector | 2027 | DoS/DDoS | 0.057062 | 0.932212 | 0.899752 | False | False | False | False | 0.9629 |
| C3-grouped-val-selector | 2027 | BruteForce | 1.000000 | 0.169747 | 0.646064 | False | False | False | False | 0.4263 |
| C3-grouped-val-selector | 3407 | DoS/DDoS | 0.091795 | 0.115567 | 0.114686 | False | False | False | False | 0.9629 |
| C3-grouped-val-selector | 3407 | BruteForce | 0.861013 | 0.109378 | 0.540591 | False | False | False | False | 0.4263 |
| C4-hide-port | 42 | DoS/DDoS | 0.057062 | 0.922898 | 0.890783 | False | False | False | False | 0.9629 |
| C4-hide-port | 42 | BruteForce | 0.369834 | 0.290656 | 0.336080 | False | False | False | False | 0.4263 |
| C4-hide-port | 2027 | DoS/DDoS | 0.000000 | 0.993198 | 0.956359 | True | False | False | True | 0.9629 |
| C4-hide-port | 2027 | BruteForce | 0.894909 | 0.092420 | 0.552809 | False | False | False | False | 0.4263 |
| C4-hide-port | 3407 | DoS/DDoS | 0.057062 | 0.186673 | 0.181865 | False | False | False | False | 0.9629 |
| C4-hide-port | 3407 | BruteForce | 0.404234 | 0.000000 | 0.231909 | False | True | False | False | 0.4263 |
| C4-zero-service-attrs | 42 | DoS/DDoS | 0.057062 | 0.450198 | 0.435616 | False | False | False | False | 0.9629 |
| C4-zero-service-attrs | 42 | BruteForce | 0.811618 | 0.049856 | 0.486879 | False | False | False | False | 0.4263 |
| C4-zero-service-attrs | 2027 | DoS/DDoS | 0.000000 | 0.988597 | 0.951928 | True | False | False | True | 0.9629 |
| C4-zero-service-attrs | 2027 | BruteForce | 0.927167 | 0.123961 | 0.584761 | False | False | False | False | 0.4263 |
| C4-zero-service-attrs | 3407 | DoS/DDoS | 0.225944 | 0.987365 | 0.959123 | False | False | False | False | 0.9629 |
| C4-zero-service-attrs | 3407 | BruteForce | 0.943296 | 0.000000 | 0.541170 | False | True | False | False | 0.4263 |
| C4-service-bucket | 42 | DoS/DDoS | 0.332004 | 0.260075 | 0.262743 | False | False | False | False | 0.9629 |
| C4-service-bucket | 42 | BruteForce | 0.000000 | 0.030015 | 0.012795 | True | False | False | True | 0.4263 |
| C4-service-bucket | 2027 | DoS/DDoS | 0.240741 | 0.916813 | 0.891736 | False | False | False | False | 0.9629 |
| C4-service-bucket | 2027 | BruteForce | 0.148564 | 0.113617 | 0.133666 | False | False | False | False | 0.4263 |
| C4-service-bucket | 3407 | DoS/DDoS | 0.000000 | 0.010499 | 0.010109 | True | False | False | True | 0.9629 |
| C4-service-bucket | 3407 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C5-no-service-history | 42 | DoS/DDoS | 0.290714 | 0.024076 | 0.033966 | False | False | False | False | 0.9629 |
| C5-no-service-history | 42 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C5-no-service-history | 2027 | DoS/DDoS | 0.032164 | 0.487564 | 0.470673 | False | False | False | False | 0.9629 |
| C5-no-service-history | 2027 | BruteForce | 0.879914 | 0.000000 | 0.504807 | False | True | False | False | 0.4263 |
| C5-no-service-history | 3407 | DoS/DDoS | 0.000000 | 0.056616 | 0.054516 | True | False | False | True | 0.9629 |
| C5-no-service-history | 3407 | BruteForce | 0.698463 | 0.140410 | 0.460565 | False | False | False | False | 0.4263 |
| C5-host-only | 42 | DoS/DDoS | 0.019670 | 0.000689 | 0.001393 | False | False | False | False | 0.9629 |
| C5-host-only | 42 | BruteForce | 0.000000 | 0.000000 | 0.000000 | True | True | True | False | 0.4263 |
| C5-host-only | 2027 | DoS/DDoS | 0.148325 | 0.000689 | 0.006165 | False | False | False | False | 0.9629 |
| C5-host-only | 2027 | BruteForce | 0.000000 | 0.013227 | 0.005639 | True | False | False | True | 0.4263 |
| C5-host-only | 3407 | DoS/DDoS | 0.148325 | 0.030936 | 0.035290 | False | False | False | False | 0.9629 |
| C5-host-only | 3407 | BruteForce | 0.000000 | 0.013227 | 0.005639 | True | False | False | True | 0.4263 |
| C5-host-addback | 42 | DoS/DDoS | 0.391281 | 0.010004 | 0.024146 | False | False | False | False | 0.9629 |
| C5-host-addback | 42 | BruteForce | 0.942792 | 0.000000 | 0.540881 | False | True | False | False | 0.4263 |
| C5-host-addback | 2027 | DoS/DDoS | 0.057062 | 0.000000 | 0.002117 | False | True | False | False | 0.9629 |
| C5-host-addback | 2027 | BruteForce | 0.976436 | 0.000000 | 0.560182 | False | True | False | False | 0.4263 |
| C5-host-addback | 3407 | DoS/DDoS | 0.030923 | 0.028943 | 0.029017 | False | False | False | False | 0.9629 |
| C5-host-addback | 3407 | BruteForce | 0.959425 | 0.654061 | 0.829249 | False | False | False | False | 0.4263 |

## 4. Whole-class miss flags (per seed/fold/OOF)

### scope=fold_a
- whole-class miss counts by class: Normal=0, Scan=0, DoS/DDoS=10, BruteForce=12, WebAttack=0
- DoS/DDoS whole-class misses: C0-GAT/42, C0-GAT76/3407, C2-activity-equal/2027, C2-class-weight/42, C2-class-weight/2027, C2-class-weight/3407, C4-hide-port/2027, C4-zero-service-attrs/2027, C4-service-bucket/3407, C5-no-service-history/3407
- BruteForce whole-class misses: C0-GAT76/42, C0-GAT76/2027, C0-GAT76/3407, C0-MLP76/42, C0-MLP76/2027, C0-MLP76/3407, C4-service-bucket/42, C4-service-bucket/3407, C5-no-service-history/42, C5-host-only/42, C5-host-only/2027, C5-host-only/3407

### scope=fold_b
- whole-class miss counts by class: Normal=0, Scan=0, DoS/DDoS=3, BruteForce=14, WebAttack=0
- DoS/DDoS whole-class misses: C0-GAT76/42, C0-MLP76/2027, C5-host-addback/2027
- BruteForce whole-class misses: C0-GAT/3407, C0-GAT76/42, C0-GAT76/3407, C0-MLP76/42, C0-MLP76/2027, C0-MLP76/3407, C4-hide-port/3407, C4-zero-service-attrs/3407, C4-service-bucket/3407, C5-no-service-history/42, C5-no-service-history/2027, C5-host-only/42, C5-host-addback/42, C5-host-addback/2027

### scope=OOF
- whole-class miss counts by class: Normal=0, Scan=0, DoS/DDoS=0, BruteForce=8, WebAttack=0
- DoS/DDoS whole-class misses: none
- BruteForce whole-class misses: C0-GAT76/42, C0-GAT76/3407, C0-MLP76/42, C0-MLP76/2027, C0-MLP76/3407, C4-service-bucket/3407, C5-no-service-history/42, C5-host-only/42

## 5. OOF verification

- models/seeds checked: 45 / 45; all_passed=True; every OOF row count = 704,192, keys/y/fold match manifest, finite 5-class probs, pred=argmax, identical supports (see oof_verification.json).

Full per-seed × per-fold × per-class precision/recall/F1/support: `per_seed_fold_class_metrics.csv`; whole-class miss flags: `class_miss_flags.csv`; DoS/BF: `dos_bf_analysis.csv`; activity coverage: `activity_coverage_by_fold.csv`; status: `run_status.csv`.

Evidence boundary: development 2-fold batch-grouped OOF only; no old sealed test; no independent final evaluation; no G1/G2 claim.
