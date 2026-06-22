# Step 7 Method B Provenance

Copied on 2026-06-18 from:

`/scratch/earasteh/MCICA/Phase1_Extended MCICA/Step7_new_methods_check`

Selected method identifier:

`adaptive_dynamic_mcica_B_confidence_adaptive`

Original source SHA-256:

- `adaptive_dynamic_mcica_b.py`:
  `ccf706249f5d8e3c94459b2e903ccc5d847efa32088cbbfa7369e28746e2d351`
- `dynamic_motion_utils.py`:
  `2f0b17f9eec9518545c83115e8c8c6820a23f7e35880b3486c8769649c7c89c5`
- upstream `direct_theta_refine.py`:
  `fd410ffd26cf10354a447acd62ba6eb42d9abb869d7aa75e34a0b754d2d8c291`

The `Code/` files in this provenance directory are untouched snapshots.
The importable Phase 2 package under `src/dynamic_adaptive_mcica/` changes
imports to be self-contained and adds a transform-only wrapper, tests, and
explicit metadata. It does not silently change Method B's adaptive-lambda or
trajectory-smoothing equations.

