# G3 prereg / 122B corrected-conclusion evidence (read-only recomputation)

`compute_evidence.py` recomputes from frozen 121 predictions/tables (copied unchanged
into the revision dir):
- three-seed OOF per-class precision/recall/F1 (`five_class_means.csv`);
- G1 − G1_no_graph Macro-F1 per-class F1/5 decomposition (WebAttack +7.0022 pp, Normal
  −0.1745, Scan −1.4499, DoS/DDoS −0.3165, BruteForce −3.2456; exact sum +0.018157);
- key subgroups: WebAttack precision, BruteForce recall, A-fold DoS recall, B-fold SSH recall,
  fold-equal / group-equal Macro-F1, accuracies;
- bidirectional cell counts (`bidirectional_cells.csv`) using the 122A definition (same
  seed×fold cell, each arm has ≥1 only-that-arm-correct row): G1 vs G1_no_graph overall /
  ALL_ATTACK 6/6; per class Normal 6/6, Scan 4/6, DoS/DDoS 6/6, BruteForce 4/6, WebAttack 5/6;
  one-sided example 2027/A BruteForce G1-only 0 vs no_graph-only 6,091;
- four-way both-wrong correction: both-miss 11,571.33 (largest), G1-miss/no-service-wrong-type
  3,775.33, reverse 770.00, both-wrong-type 1,918.33, attack total 18,035.00.

No training; source frozen predictions are unchanged. `checksums.txt` covers this directory.
