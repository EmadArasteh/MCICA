# Gate G — Affine-Aware Transform Adapter

Date: `2026-06-19`

Status:

```text
PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
```

Real-data motion estimation or resampling:

```text
NOT RUN
```

## Implemented

- Frozen YAML transform contract.
- Project-owned conversion module.
- Dynamic `[T,6]` voxel/degrees to voxel, NIfTI/world, and FLIRT matrices.
- Gate E FLIRT to NIfTI/world conversion.
- Strict qform/sform, geometry, handedness, direction, and rigidity checks.
- Preservation of original Dynamic parameters and converted mm/rad
  diagnostics.
- Contiguous `MAT_0000...` export, full output checksums, provenance, output
  validation, atomic writes, and collision refusal.
- Read-only audit of all eight selected HCP raw/SBRef header pairs.
- Independent frozen-container Workbench conversion cross-check.

## Validation results

| Validation | Result |
|---|---|
| Gate G unit/integration tests | **PASS — 22 passed** |
| Full project Python tests | **PASS — 60 passed** |
| Python compilation | **PASS** |
| Eight-run HCP header geometry audit | **PASS — 8/8** |
| Identity and ± translation tests | **PASS** |
| X/Y/Z rotation and center tests | **PASS** |
| Transform/inverse and FLIRT/world round trips | **PASS** |
| Positive/negative determinant and LR handling | **PASS** |
| Invalid/non-rigid/anisotropic/sheared/mismatched failures | **PASS** |
| Dynamic export/provenance/output validation | **PASS** |
| Gate E FLIRT-series export/provenance/output validation | **PASS** |
| Collision refusal | **PASS** |
| Frozen QuNex Workbench cross-check | **PASS** |

The Workbench 2.1.0 cross-check used the checksum-verified QuNex 1.4.3 SIF and
opposite-handed source/reference synthetic images:

```text
Python versus Workbench FLIRT max absolute difference:
5.0461413820812595e-06

Python versus Workbench world max absolute difference:
1.4867815173680299e-05

Workbench world round trip versus input:
1.1920899999573464e-05
```

All values pass the `2e-5` absolute threshold, which covers float32 NIfTI
affine serialization and Workbench's ten-decimal ASCII output while remaining
below `0.00002 mm`.

## Evidence

- `HCP_validation/design/transform_interface_spec.md`
- `HCP_validation/design/mcica_code_audit.md`
- `HCP_validation/reports/gate_g_hcp_geometry_audit.json`
- `HCP_validation/reports/gate_g_workbench_crosscheck.json`
- `HCP_validation/tests/test_gate_g_transform_adapter.py`

Gate G authorizes transform conversion development only. It does not authorize
the Gate H initializer, Gate I resampling/comparison harness, a real-data
smoke, or the eight-run scientific comparison.

