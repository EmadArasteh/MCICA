# Gate H — Frozen Per-Volume Initializer

Date: `2026-06-19`

Status:

```text
PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
```

Real-data initializer execution:

```text
NOT YET AUTHORIZED
```

## Implemented

- Frozen project-owned YAML configuration.
- Physical Phase 1 principal-axes frame-to-run-specific-SBRef initializer.
- Persistent `[T,6]` voxel/degrees trajectory.
- Per-frame physical voxel, NIfTI/world, and FLIRT matrices through Gate G.
- Per-frame mask, displacement, axis-sign, success, fallback, and runtime
  diagnostics.
- Full source/configuration/workflow checksums and NIfTI geometry records.
- Atomic output creation, collision refusal, and output validation.
- Explicit execution guard for real HCP frames.

## Validation

| Check | Result |
|---|---|
| Focused Gate H tests | **PASS — 14 passed** |
| Exact eight-run input/dry-run discovery | **PASS — 8/8** |
| Identity known transform | **PASS** |
| Translation known transform | **PASS** |
| Rotation alignment improvement | **PASS** |
| Determinism | **PASS** |
| Non-finite/shape/bound failures | **PASS** |
| No fallback/no PCA-motion contract | **PASS** |
| Five-frame persistent synthetic smoke | **PASS** |
| Gate G matrix export compatibility | **PASS** |
| Collision refusal | **PASS** |
| Real-data execution guard | **PASS** |

Gate H does not claim real HCP motion accuracy. That assessment remains behind
the authorized Gate I Stage-1 smoke and Gate J metrics.

