# Gate H Initializer Audit

Date: `2026-06-19`

Decision:

```text
Gate H: PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
First remaining failed gate: Gate I
Real-data initializer execution: NOT YET AUTHORIZED
```

## Scientific finding

Phase 1 Liao PCA weights are eigenimage coefficients and are not physical
motion parameters. The physical nearest-candidate seed used in old reports is
a heuristic projection from the PCA reconstruction. Gate H instead freezes
the preceding physical principal-axes gross alignment as the initializer.

## Frozen checksums

```text
phase1_principal_axes_to_sbref.yaml
df4982c74eb19b5acd02870242069d1c34facf2f2d2651107b4ea618c94737ab

initializer.py
628384e0180f7cec310c20cf4367ee8bfb460bce7d5041abae191e400b12bfe3

gate_h_initializer.py
7076713bff4337bdd7d050f6884d9dfc8f4833ddd605562a7789418f758890fc

test_gate_h_initializer.py
9c36f6f9f8a2f4fb666b8d148f7bb625d45a7f19100e0c050b4d6d01a8227521

gate_h_all_eight_dry_runs.json
d30e1772b8bcf9c0f4649cfc9cba3dcda631fcef0b1bb2b5a0d548b37037b21a

gate_h_synthetic_smoke.json
e49fda21503baef40c706114b91ab24da8d6fa139cbfa6d8d51bfdc8cc1a38d0

Phase 1 synthetic.py source
c9f570b25cf7d62b3d5c1425bdf2db0e4cc2004e4b78afd84832e7d70642eea1

Phase 1 baseline_mcica_liao.py source
f260ade4c6cbe635410a09d524c1a2a24ac525df4633960f5f0d072fdb1f2605
```

No real HCP frame was initialized, no corrected scientific image was
generated, and no Slurm job was submitted.

