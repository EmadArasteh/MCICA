# Phase 2 Readiness Audit — 2026-06-19

> Historical snapshot. Gate E–J failures recorded below were subsequently
> resolved in code. Current authority:
> `../../REQUIREMENTS_CHECKLIST.md` and
> `Phase2_Gates_E_to_J_Code_Readiness_20260620.md`.

Audit timestamp: `2026-06-19T05:58:56-07:00`

## Verified data state

- Subjects: `151526` high motion; `792564` mid/near-median reference.
- Archives: 10 ZIPs + 10 BALSA MD5 sidecars.
- Integrity: 10 MD5 PASS, 0 FAIL.
- Historical eight-archive SHA-256 inventory: preserved and valid.
- Complete ten-archive SHA-256 inventory:
  `/scratch/earasteh/Datasets/HCP_YA_2025/checksums/HCP_YA_2025_selected_subject_archives_complete.sha256`;
  10/10 valid.
- Original extraction: complete, zero archive-layout conflicts.
- StructuralRecommended merge: 189 new files per subject, zero conflicts.
- Subject roots: both present; no partial extraction directories.
- Strict core validator: 42 PASS, 0 MISSING, 0 FAIL, exit 0.
- Supplemental all-run audit: 8/8 run units pass raw/SBRef/field-map header
  and official movement-file checks.

`StructuralExtended` and `StructuralRecommended` are complementary.
StructuralRecommended supplied the 14 core structural paths missing after the
initial extraction.

The earlier `28 PASS / 14 MISSING` state is reconstructable from the
42-check validator design plus the two merge manifests, which record all seven
required missing paths per subject as `NEW`. Both `set -e` validation jobs end
before their success footer, confirming their nonzero validation stage; the
extraction log separately records extraction itself as PASS.

## Runtime and GDC

- QuNex 1.4.3 runtime, image/wrapper hashes, embedded versions, FIX/PyFIX,
  and read-only FreeSurfer license bind: PASS.
- Required override: `FSL_FIXDIR=/opt/fsl/fsl/bin`.
- **NO-GDC SENSITIVITY / NON-PARITY**: explicitly resolves and is authorized
  for development.
- **HCP-PARITY / GDC-ENABLED**: fails closed because authorized
  `coeff_SC72C_Skyra.grad` is absent.

## Readiness gates

| Gate | Status |
|---|---|
| A — archives | PASS |
| B — extraction/ingestion/subject validation | PASS |
| C — QuNex runtime/license | PASS |
| D — explicit GDC policy | PASS |
| E — project-owned HCP-style baseline wrapper | **FAIL — first failed gate** |
| F — Dynamic Method B | PASS at synthetic/method level only |
| G — Dynamic-to-HCP/FSL matrix adapter | FAIL |
| H — frozen initializer | FAIL |
| I — comparison harness/one-resampling integration | FAIL |
| J — executable metrics | FAIL |

## Safe checks

- Python tests: 19 passed.
- Python compilation: passed.
- Shell/Slurm syntax: passed.
- Host audit environment verification: passed.
- QuNex functional validation: passed.
- No production processing or full eight-run comparison was started.

## First next action

Implement and freeze the project-owned HCP-style SBRef motion-correction
wrapper, including exact method/reference/arguments, transform conventions,
isolated no-GDC outputs, and complete runtime/input/configuration provenance.
