# Audit 124 — targeted post-audit addendum (final docs/124 binding)

Audit directory: `results/audit_124/` (exclusive write scope; no files edited outside it).  
Auditor: independent verifier `p2-verifier` (delegated by lead). Addendum window: 2026-12-31 21:25–21:27 (Asia/Shanghai).  
Scope: the initial audit (21:04–21:24) returned **PASS — 16 PASS / 0 FAIL** (exit 0, 151.5 s) on the frozen 2130 results/script/tests. The lead then edited **only `docs/124-G3集中漏检诊断与下一轮建议.md`** to add the initial audit PASS status (front page + §6) and audit artifact hashes; results, script, tests and frozen inputs were not changed. This addendum binds the final docs/124 SHA-256, audits the updated report's required statements/constraints/numbers, and confirms nothing else changed. **No new training; 2130, 122D, old artifacts and the original audit artifacts are byte-identical.**

## 1. Verdict

**PASS — 5 PASS / 0 FAIL** (exit 0; addendum script 2.8 s). Targeted: the subject 2130 directory is byte-identical to the initial audit, so the full 16-check verification (including independent replay) was not rerun; docs/hash/content/state-binding checks were rerun.

## 2. Bound hashes

| object | SHA-256 | notes |
|---|---|---|
| **docs/124 (final, audit-status update)** | `4aaebdae20801ab7565c1cc42c916ec1312ca39b8c653f1ca7938db4ae463d21` | 271 lines, 34,689 B, 24 local links / 0 broken |
| docs/124 (audit-time draft) | `61736b35df1c597b469987a6450749ef4f9ffd7b0c02b27d4e4f829a947ea4d8` | 269 lines, 33,458 B; superseded only by the audit-status edit |
| 2130 `checksums.txt` / `manifest.json` | `4f340171…` **14/14 OK** (15 files) / `12155782…` | unchanged; byte-identical to initial audit |
| diagnosis script / tests | `f805f39a…` / `e7277d39…` | unchanged |
| g3_122d `checksums.txt` / audit_122D `checksums.txt` | `e1641a13…` **198/198 OK** / `0c7dbf85…` **47/47 OK** | unchanged |
| original 121 RUN / 122B REV / audit_122B | `0f6de3e2…` 252/252 / `6caac0d9…` 299/299 / `eab6245e…` 4/4 | unchanged |
| docs 122 / 122A / 122B / G3 draft / 122C / 122D / 123 | `a8abfeb0…` / `3ef01ee1…` / `c151976b…` / `6e1e1935…` / `0c83cf41…` / `0ae7134a…` / `07d6b87e…` | unchanged |
| initial audit artifacts | `a421c46d…` / `b62ddd1b…` / `3fef0c43…` / `c5402782…` / `a4a3f228…` / `cded7e6b…` | verify.py / check.log / check.json / report.md / manifest.json / checksums.txt — byte-identical; 5/5 OK; `_run/` logs unchanged |

## 3. Checks (5/5 PASS)

1. **`docs124_final_hash_links`** — final docs/124 = `4aaebdae…`, 271 lines, 34,689 B, 24 local links all resolve; the audit-time draft `61736b35…` (269 lines, 33,458 B) is superseded only by the stated audit-status edit; 2130 unchanged.
2. **`docs124_required_content`** — verified against the final text:
   - **Front page (a):** loss concentrates in the 18 fold_b DoS Hulk windows, especially 3407's two key windows (29,472 misses; **51.8%** of that seed's Hulk misses / new misses; **19.15%** of Hulk support; 3407 18-window flow/window miss rates **36.79% / 25.06%**, A0 only 34 misses); residual gives clear FP benefit and miss cost (OOF mean **−22,227 FP**, 22,991.7→764.3, **+30,433 misses**, 9,305→39,737.7; type confusion 34,455.3→2,943); **one single-factor follow-up is worth doing but not now** (“值得做且只建议做一个单因素对照 … 现在不实施”).
   - **Constraints (c):** “不建议把 z 全关” present and every mention of “把 z 全关” is negated (no positive z-all-off proposal); “A0 不能代替 N / A1 不能代替 P”, “不是独立无图 N”, “不是完整图 G1/P”, “A0 不等于 N、A1 不等于 P”; fixed-weight limits (“固定权重干预只能描述融合步骤，不能单独证明训练因果”, “固定权重回放无法 … 因果区分”).
   - **One follow-up (c):** “唯一建议的后续对照”, “只做下面一个对照”, “不并行加 B/P/N 新臂”, “不搜索多个 α”, “A_0.5 是研究对照，不是替代 G1 的候选”; comparator/fixed conditions/primary metric/mechanism+cost gates/stop rule all present (A_0.5 = same recipe with `0.5·z⊙g` vs frozen A; 6 new runs; OOF Macro-F1 primary; 3407 key2 Hulk flow miss <50% vs 99.49% and 18-window <20% vs 36.79%; 122C paired/cost limits; stop on any failed gate, no 0.25/0.75 trial, no threshold tuning).
   - **Wait/no training (c):** waits for GPT review + user authorization (“等 GPT 复核和用户授权”), “本轮不实现、不训练”, “新增训练 0 次”, “训练次数为 0”, “完成 124 后停止”.
   - **Audit block (a):** front page and §6 state `audit_124` **16 PASS / 0 FAIL / 0 INFO / 0 WARN**, exit 0, verifier 151.5 s, independent replay of 3 weights (A/A0 max prob diff 0.0, flips 0, ties 0, no-incoming 0), 21 aligned tables, flow_diagnostics 1,429,479×57 zero-diff, 12,069 / 20+426 / 4,060 / 5,984 / 8 rows, tests 9/9, 122D recovery 3/3, independent negatives 12/12, 0 training, inputs 198/47 before/after; artifact hashes a421c46d / b62ddd1b / 3fef0c43 / c5402782 / a4a3f228 / cded7e6b; `post_audit_*` reference present; pending wording removed (no “待独立复核/待审交付/复核通过前”).
   - **Numbers (d):** all 16 cited hash tokens resolve to actual bound objects; curated cited numbers (four-cell tables incl. 328,162/20,005/181/8,146, 320,434/481/26,663/120, 287,966/19,190/3,523, 139,431/21/26,258/84; 422→2,162, 330→9,856, 34→56,904, 29,622, 3,004, 154,669, 18,158, 156,030; 1,429,479, 18,431/18,001, 12,137/11,887, 19,499/13,127; 17,764, 0.403, 2.066, 1.057, 13.592, 14.384, 11,675, 1.719, 13.571, 0.000005, 0.847705; 86.04/88.85/69.34/80.53/80.76/6.61/9.67/99.49%; 4,196/1,841; 4f340171/12155782) were all matched against independently recomputed 2130 values; no overclaim wording found (no “已通过采用标准/已替换 G1/已上线” etc.).
3. **`original_audit_artifacts_preserved`** — the 6 initial audit artifacts and both `_run/` test logs are byte-identical; initial `checksums.txt` 5/5 OK; addendum adds only `post_audit_*` files.
4. **`subject_and_others_unchanged`** — 2130 14/14 (`4f340171…`), manifest `12155782…`, 15 files, script `f805f39a…`, tests `e7277d39…`; 122D 198/198 (`e1641a13…`), audit_122D 47/47 (`0c7dbf85…`), 121 RUN 252/252, 122B REV 299/299, audit_122B 4/4; docs 122/122A/122B/G3 draft/122C/122D/123 unchanged.
5. **`only_docs124_changed`** — git HEAD `54286f8`; only the four known 122D-recovery m4b scripts are tracked modifications; untracked set is exactly the expected 122C/122D/123/124 docs, config, 122D/g3 scripts+tests, 2130 dir and audit_122C/122D/124 dirs; docs/124 `61736b35…` → `4aaebdae…` is the sole changed document; no other changes.

## 4. Caveats

- The audit-time docs/124 draft copy was not retained (only its SHA-256 and size); “only the stated audit-status regions changed” is established by the hash/byte/link/token/content checks above, the byte-identical non-doc artifacts, and the lead's statement — not by a line-by-line text diff.
- This is a targeted addendum for the document; the substantive verification basis remains the initial audit's 16 PASS (frozen 2130 outputs/script/tests), which was not rerun because 2130 is byte-identical.
- Numeric checking of the report is a curated set of the document's cited acceptance/critical values against the delivered tables and the initial audit's independent recomputation; it is not a proof of every sentence.
- No new training, no threshold search, no writes outside `results/audit_124/`.

## 5. Addendum artifacts & reproduction

| file | SHA-256 |
|---|---|
| `post_audit_addendum.py` | `29a03b52a38dc82d4b7bf381fd46584e3518026fe3077f2248c639523f86debf` |
| `post_audit_addendum.md` | self — see `post_audit_checksums.txt` |
| `post_audit_verification.json` | `e456bec6a76dbae786ae722a42a1cc399aff2f1609627b8f254a10588de0db5c` |
| `post_audit_targeted.log` | `831e6c01c4ffa4496c03c26bfab1228ca358a970dbf485a9ce6439769a5db652` |
| `post_audit_checksums.txt` | covers the six initial audit files (`verify.py`, `check.log`, `check.json`, `report.md`, `manifest.json`, `checksums.txt`) + `post_audit_addendum.py`, `post_audit_addendum.md`, `post_audit_verification.json`, `post_audit_targeted.log` (10 files; not self) |

Run from the project root:

```bash
.venv/bin/python -B results/audit_124/post_audit_addendum.py
```

The initial audit's `checksums.txt` remains valid for its five artifacts; `post_audit_checksums.txt` extends coverage to the addendum files.
