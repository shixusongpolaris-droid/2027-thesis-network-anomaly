# Post-audit addendum (rev 2) — final-state binding (docs/113 + 113_m3_manifest)

Addendum to the PASS audit in this directory (75 PASS / 0 FAIL / 1 WARN, 286.1 s; exit 0), generated 2026-12-30T15:18:19+0800.

## Why an addendum instead of editing the PASS artifacts

After PASS, lead updated **only audit-status text** in docs/113 and audit fields in `results/p2/113_m3_manifest.json` (rev 1: docs aa68274f→890e9a11, manifest 70ff3b7a→faef2af3), then fixed the one editorial note (§11 "65 个本地链接"→"66 个本地链接"; rev 2: docs 890e9a11→8e99c76d, manifest faef2af3→d5337056). The updated consolidated manifest pins all 8 PASS audit artifacts by SHA-256 (`verify.py`, `check.txt`, `report.md`, `manifest.json`, `checksums.txt`, `guard_fold_analysis.csv`, `tests_m3.log`, `tests_discover.log`). Editing any of them would invalidate that binding, so they were preserved **byte-identical** (8/8 match the manifest) and this addendum binds the final documentation state instead.

## Final hash bindings

| item | SHA-256 |
|---|---|
| docs/113 `docs/113-M3稳定性训练报告.md` (final, 458 lines, 56,341 bytes, 66 links / 0 broken, "66 个本地链接") | `8e99c76d126975c3b286c7b577f1ce40ee996df4fc3232f963f34072d6638bf7` |
| docs/113 at addendum rev 1 | `890e9a11f65da97eb4ac2e318f2551f03fb5dd48421d416efc6d6e2eed081989` |
| docs/113 at PASS audit time | `aa68274fd915c899c005205ff979b1d199d3c8e6888157b30062b62ca89aea35` |
| `results/p2/113_m3_manifest.json` (final, 36 artifact entries) | `d5337056251ac77099130f27c877d09b8fddde4a63d3a6b39df8053fb7a414ba` |
| consolidated manifest at addendum rev 1 | `faef2af34ffeb7cb54ac2194cee6a175a26ca7fbf66d388fdc09011056b4ae92` |
| consolidated manifest at PASS audit time | `70ff3b7ad7bc36886dcabc364e341fa2dace96883d3daceeed0fe2105b33cc1f` |
| run checksums `results/p2/m3_20261230_1400/checksums.txt` | `8863527d13e2ef27fad0b44fd5d69092f17e745ab9230576bbc34ded654c0c51` |
| frozen `scripts/p2/m3_train.py` | `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` |
| run dir | 450 files / 449 hashed (unchanged) |

## Targeted re-verification result

Frozen `verify.py` was imported read-only with only the docs/manifest hash constants overridden; all non-test sections were run against the updated docs/113 and manifest, with section writes redirected to a temporary directory.

- Non-test checks: **73 PASS, 0 FAIL, 1 WARN** (elapsed 109.3 s). The single WARN is the same documented malformed-backup WARN. All docs content predicates and all docs numeric tables pass.
- Tests are inherited from the frozen PASS run (34 M3 tests OK, 11.9 s; 163 full p2 discover OK, 167.4 s): no code, tests, docs numeric tables, run artifacts, predictions or analysis changed, and the PASS logs remain pinned.
- Pinned PASS audit artifacts: unchanged during this addendum; **8/8 match the updated consolidated manifest's artifact hashes**. Original PASS audit checksums remain 7/7 OK and were not rewritten.
- Consolidated manifest verified end-to-end: scope, 7 frozen code hashes, helper hashes, 36 artifact SHA-256+bytes (incl. docs 113/112A/112, run files, analysis, and the 8 PASS audit artifacts), docs/113 hash consistent in `docs` and `artifact_hashes`, audit `PASS` fields, selection/guard fields, boundaries, checksum-incident record.
- Run dir unchanged: 450 regular files / 449 hashed / 449 checksums OK; `m3_train.py` = `52af8e4166d711be7a71341c05648e8afbf0d84f54cb07376c768977362134f5` = manifest code hash; run manifest hash `ba9510a2c6665cb6bc549435ae55ee2ab4356b9746458ba4532a69879035e2b1`.
- Previous addendum (rev 1) artifacts were superseded by this rev 2; their exact files are archived under `archive/rev1/` (md `dac821e6…`, json `47d448e6…`, log `ed370e0d…`) and their hashes are recorded in `post_audit_verification.json` (`previous_addendum_artifact_hashes`).
- `post_audit_checksums.txt` lists SHA-256 hashes for this rev 2 addendum set and the archived rev 1 copies (separate from the frozen PASS `checksums.txt`, which remains 7/7 OK).

## docs/113 update assessment

- Added audit-status text is present in the header blockquote, §0 rows, §10 and §11: PASS, 75 PASS / 0 FAIL / 1 WARN, 286.1 s, 34 M3 + 163 discover tests, 7/7 audit checksums, WARN malformed backup; no "pending/进行中" audit mentions remain.
- **All docs/113 numeric tables still match independent recomputation** (main 15-candidate table, eligible/ineligible, §4.1 + Appendix A 45 rows, winner 3×2×5 recall/precision, §5.1 + Appendix C 39 events + Appendix D 8, §5.2 14-row 112A, §6.2 means). Table digest: `1fde2566fb02e21e445669a6461bb4276aaf2e41b60f0a698b978a650ff0166c` (tables=17, numeric cells=1022) — **identical to addendum rev 1** (`1fde2566fb02e21e445669a6461bb4276aaf2e41b60f0a698b978a650ff0166c`), so the numeric tables did not change.
- **All content predicates still pass** (winner/OOF/fold/support numbers, per-seed×fold guard/worst-fold/whole-class-miss, 112A pooled warning, A/B coverage, limitations, no G1/G2 or independent-validation claims, old-test absorption, no old-test tuning, no placeholders).
- **Rev 2 editorial fix confirmed**: §11 now says "66 个本地链接"; stale "65 个本地链接" is absent; links 66/66 resolve; docs bytes (56,341), lines (458) and link count (66) are identical to rev 1, consistent with the single "65"→"66" character change. All earlier numeric/table evidence remains valid.
- Caveat: a byte-level diff against the previous docs copies is not available (the auditor did not keep copies); the conclusion rests on all numeric tables/predicates passing, identical table digest/bytes/lines/links to rev 1, removal of the stale "65" text, and direct inspection of the updated regions.

## Addendum artifacts (outside the frozen 7/7 PASS checksums)

- `post_audit_addendum.py` (this targeted verifier)
- `post_audit_targeted.log` — full targeted check output
- `post_audit_verification.json` — machine-readable evidence (bindings, check summary, pinned artifact hashes, docs table digest)
- `post_audit_addendum.md` — this file

No edits were made outside `results/audit_113/`; the run directory, docs/113 and the consolidated manifest were not modified by the auditor.
