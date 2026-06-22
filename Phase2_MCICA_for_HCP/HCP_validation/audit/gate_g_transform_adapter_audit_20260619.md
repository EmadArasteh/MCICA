# Gate G Transform Adapter Audit

Audit date: `2026-06-19`

Decision:

```text
Gate G: PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
First remaining failed gate: Gate H
```

## Frozen artifact checksums

```text
gate_g_transform_adapter.yaml
2ccee82837ae9022d78ab23765378f1a8f94d80f193cbfd03c7a4cc0047a0797

nifti_adapter.py
13970dcbd347581447bb409ae8280f0fdc2bade9b241f8a01e4a12305895c6cc

dynamic_adaptive_mcica/__init__.py
433a92eb8f2751b1f0f767ca4d5d602b4cb9e7b001af989ac211bf163d1f6319

gate_g_transform_adapter.py
ab226abfcbd9a6516a80f00ff5d89bcc9c0252d0b24df0b4464a4687b31bac9c

validate_gate_g_with_workbench.py
5c6a58d52934cf013ce22e7b951d2cf941b7f1479e787f1d831db83b206d3ce6

test_gate_g_transform_adapter.py
a9152c645aa26b9f35f14f310b52af8151769ce0cbe25573a52895f460c5b4cc

gate_g_hcp_geometry_audit.json
96e7e29e2e8c217c4fd925561618fa2a013263dc4c5a832f32c9f8cfe6367625

gate_g_workbench_crosscheck.json
aaa0a61d520dae73f49d3562af02685bd9317aca1385aef67b7337e366ea8e27

QuNex 1.4.3 SIF
af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34
```

## Acceptance evidence

- Common active source-to-SBRef NIfTI RAS+ world convention is explicit.
- Gate E FSL scaled-mm/fixed-handedness matrices are converted using source
  and reference geometry.
- Dynamic voxel/degrees matrices are converted without changing Method B.
- Actual selected HCP geometry passes 8/8.
- LR/determinant behavior is tested.
- Rigid and inverse round trips pass.
- Independent frozen-container Workbench conversion agrees within threshold.
- Output provenance, checksum validation, atomic creation, and collision
  refusal pass.
- Full project test suite passes: `60 passed`.
- Python compilation passes.

No frame was motion-corrected, no image was resampled, no Slurm job was
submitted, and no full HCP run or eight-run comparison was started.

