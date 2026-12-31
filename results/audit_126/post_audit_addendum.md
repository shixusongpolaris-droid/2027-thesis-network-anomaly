# Audit 126 — targeted post-audit addendum (final docs/126 binding)

Audit directory: `results/audit_126/` (exclusive write scope; no files edited outside it).  
Auditor: independent verifier `p2-verifier` (delegated by lead). Addendum window: 2026-12-31 23:22–23:23 (Asia/Shanghai).  
Scope: the initial audit returned **PASS — 20 PASS / 0 FAIL / 1 WARN** (exit 0, 39.8 s) on final `results/p2/g3_cap_126_20261231_2340/` (results/script/tests/config). The lead then edited **only `docs/126-G3相对残差约束双折诊断.md`** to fix the final path/versions (2340; 2330 in process history) and add the audit PASS block. This addendum binds the final docs/126 SHA-256, audits the updated report's required content/constraints/errata/audit block, and confirms 2340, inputs, old artifacts and initial audit files are byte-identical. **0 new training; no search; nothing else changed.**

## 1. Verdict

**PASS — 5 PASS / 0 FAIL** (exit 0; addendum script 3.2 s). Targeted: 2340 is byte-identical to the initial audit, so the full 20-check verification (including six-weight replay) was not rerun; docs/hash/content/state-binding checks were rerun.

## 2. Bound hashes

| object | SHA-256 | notes |
|---|---|---|
| **docs/126 (final)** | `4f64c990517faa297cdd88f3e67523e6833a68f8c22b57bb6318d0553fcab54f` | 213 lines, 30,540 B, 41 local links / 0 broken; supersedes earlier final `912b0361…` and audit-time draft `5d71da77…` |
| 2340 `checksums.txt` / `manifest.json` / `preregistration.json` | `e88ea4c2…` **28/28 OK** / `2404bdb0…` / `367d5243…` | 27 outputs; first_replay_at 23:14:32; prereg created 23:14:25; unchanged |
| claims / decision / window_ranges / paired_counts | `3fedb613…` / `1602a882…` / `4e39c862…` / `c16e2d9e…` | unchanged |
| config / script / tests | `52f6c6dc…` / `a3b504f5…` / `ce6ba82b…` | unchanged |
| six input manifests | g3_122d 198/198 (`e1641a13…`), audit_122D 47/47 (`0c7dbf85…`), g3_miss_124 14/14 (`4f340171…`), audit_124 5/5 (`cded7e6b…`), audit_124A 11/11 (`4d7747d1…`), audit_124 post 10/10 (`bb985a1a…`) | unchanged |
| docs 125 / 124A / 124 | `a2e2d495…` / `3fe5c6ce…` / `4aaebdae…` | unchanged |
| old artifacts | 121 RUN 252/252, 122B REV 299/299, audit_122B 4/4 | unchanged |
| initial audit files | `f06e436c…` / `47e8e0fc…` / `767d633c…` / `d46c4649…` / `e0cdb53a…` / `cb3f76da…` / `0ddedb60…` | verify.py / check.log / check.json / tests.log / report.md / manifest.json / checksums.txt — byte-identical; 6/6 OK; `_run/` log unchanged |

## 3. Checks (5/5 PASS)

1. **`docs126_final_hash_links`** — final docs/126 = `4f64c990…`, 213 lines, 30,540 B, 41 local links all resolve; audit-time draft `5d71da77…` and earlier final `912b0361…` recorded; the stated audit-status/path/version edit only; 2340 unchanged.
2. **`docs126_required_content`** — final text verified:
   - **Front page A/C table with sources/claims:** OOF Macro-F1 86.04%→86.74% (**+0.70 pp**; R01 fails on worst seed); **2027 87.43%→86.75% (−0.678 pp; F18)**; accuracy 93.83%→95.45% (+1.62), recall 88.85%→92.19% (+3.33), normal FP 0.22%→0.30% (+0.083), type confusion 0.83%→0.88% (+0.050); WebAttack 64.70%→63.98% (−0.72), BruteForce 79.49%→80.23% (+0.74); trigger 60.94% (1,287,367/2,112,576, flips 39,186); 3407 key2 29,472→9,626, 18-win 56,904→28,943, normal 50→51, key2 normal 0→0, mean 18-win flow 14.85%→8.58%; each row cites `claims.csv` F/R IDs and source table/filter.
   - **Three questions:** which flows trigger (60.94% overall, mainly Normal & DoS/DDoS; low Scan/WebAttack); FP/class costs (2027 normal FP 925→1,999, WebAttack F1 −2.93 pp, Macro −0.678; aggregate costs within limits); further-research condition **false** → **stop**, no training.
   - **Technical/experimental/training split:** technical validation passed (self-check + independent audit); experimental performance “不通过” with only macro failing (worst 2027 −0.678 < −0.50; mean +0.700, 2/3 positive, fold_equal +0.359); all other rule groups pass; training authorization **none** (“训练授权：无”), no training, wait for GPT, stop after 126.
   - **124 errata appendix:** original position/old wording/corrected value/source for all three — recall direction (§5.2 old line 243; Δrecall=C−A ≥ −1.00 pp; −0.80 passes, −1.20 fails); single-window vs pooled ratio medians (10:59 2.066/1.057; 11:00 1.719/0.864; **pooled 1.720/0.946**, 29,439/150; not average); Normal margin (key2 −12.171→+1.761; 18-win −7.145→−0.824 still negative; only key2 crosses zero); sources 124A / flow_diagnostics / errata_checks.json.
   - **124A halving:** explicitly fold_b-only background reference, not used to select inference mode, not a uniform 0.5 scaling; fixed_weights.csv/class_scores.csv referenced.
   - **Process versions:** Appendix B + §3.3 list 2255/2305/2310/2315 failures, 2320/2325/2330 superseded with reasons, **2340 final**; preservation (failure.json/superseded.json); “最终结论只使用 **2340**”; no pending wording; no overclaim.
   - **Audit block:** front page and §7 state **20 PASS / 0 FAIL / 1 WARN**, exit 0, verifier **39.8 s**, independent replay of six weights (A/C max diff 0.0, flips 0), 2,112,576-row cap invariants, tables 66/330/1,650/108/156/426/20/34, independent rules (only macro worst seed fails), 124 errata recomputation, 25/25 tests + independent negatives, 0 training; artifact hashes **f06e436c / 47e8e0fc / 767d633c / d46c4649 / e0cdb53a / cb3f76da / 0ddedb60**; **R12 WARN noted** (detail null; normal_cost in decision.json & F12/F13; non-blocking); `post_audit_*` reference; pending wording removed.
   - **Numbers/hashes:** all 23 cited hash tokens resolve; all curated cited numbers match independently verified 2340 values (four-cell tables 42/2027/3407 + means; 2027 class F1 77.31→74.37 & 97.85→97.34; trigger rates by class; s quantiles 0.133/0.508/0.930, trigger miss 87,351→51,703, FP 613→1,482; key2 trigger rates 94.31/94.18/97.99%; range means); no overclaim.
3. **`original_audit_artifacts_preserved`** — 8 initial audit files byte-identical; initial checksums 6/6 OK; addendum adds only `post_audit_*`.
4. **`subject_and_others_unchanged`** — 2340 28/28 (`e88ea4c2…`), manifest `2404bdb0…`, prereg `367d5243…`, claims `3fedb613…`, decision `1602a882…`, ranges `4e39c862…`, paired `c16e2d9e…`, config/script/tests unchanged; six input manifests 198/47/14/5/11/10; docs 125/124A/124 unchanged; 121 RUN 252/252, 122B REV 299/299, audit_122B 4/4.
5. **`only_docs126_changed`** — HEAD `2a36e4e`; no tracked modifications; untracked set exactly expected (124A/125/126 docs, config, audit_124A, seven earlier + final 2340 dirs, cap script/tests, audit_126); docs/126 `5d71da77…` → `912b0361…` → `4f64c990…` is the sole changed document.

## 4. Caveats

- The audit-time docs/126 draft and earlier final `912b0361…` were not retained (only hashes/sizes); “only the stated edits” is established by hash/byte/link/token/content checks, byte-identical non-doc artifacts and the lead's statement — not a line-by-line diff.
- Targeted addendum only (2340 byte-identical → full replay/recomputation not rerun); numeric checking is a curated set of the report's cited critical values; the substantive basis remains the initial 20-PASS audit.
- Initial WARN (R12 detail null) was acknowledged in the final report; it remains non-blocking and unchanged.
- No training, no kappa/threshold search, no writes outside `results/audit_126/`.

## 5. Addendum artifacts & reproduction

| file | SHA-256 |
|---|---|
| `post_audit_addendum.py` | `ea6ba002ce55e81f8eceb47e315d11ad6b4f8d16039427371521c25905b1498f` |
| `post_audit_addendum.md` | self — see `post_audit_checksums.txt` |
| `post_audit_verification.json` | `27bd990896e8e90454638872e8ce7fd844b77b6cf3f2037ad7ae746bddd3dccc` |
| `post_audit_targeted.log` | `60c73fec34dc11ea433039d8bcbddb0945d8acbce1778cffeb5c85e1491449b4` |
| `post_audit_checksums.txt` | covers the seven initial audit files (`verify.py`, `check.log`, `check.json`, `tests.log`, `report.md`, `manifest.json`, `checksums.txt`) + `post_audit_addendum.py`, `post_audit_addendum.md`, `post_audit_verification.json`, `post_audit_targeted.log` (11 files; not self) |

```bash
.venv/bin/python -B results/audit_126/post_audit_addendum.py
```
