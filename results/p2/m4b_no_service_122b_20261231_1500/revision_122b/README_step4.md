# 122B Step 4 — errata report and G3 preregistration draft

- `docs/122B-G1服务拓扑消融勘误与G3前置修订报告.md`: full errata (P1/P2 fixes, corrected
  conclusions, evidence, frozen-artifact status).
- `docs/122B-G3正式实验预登记草案.md`: one formal G3 preregistration draft (two arms:
  residual gating `f+z*g` and concat projection `Linear(64,32)([f,g])`; original guide
  weighted fusion `z*f+(1-z)*g` described as alternative only; 12 future runs; proposed
  success/cost criteria; not implemented/trained in 122B).
- `g3_prereg_evidence/`: read-only recomputation of corrected numbers and bidirectional cells.
- `step4_summary.json`: step-4 evidence summary and file hashes. Original 121 RUN unchanged;
  docs/122 and docs/122A untouched; no formal training; no G3 implementation/training.
