# Remaining Open Questions

Updated: `2026-06-19`

## Resolved

- Gate E comparator: historical HCP-YA FLIRT-to-SBRef.
- Gate G common convention: active source-to-SBRef NIfTI RAS+ world matrix.
- Gate H initializer: physical Phase 1 principal-axes frame-to-SBRef estimate.
- PCA/eigenimage weights are not motion parameters.
- Final scientific resampling must occur once from original frames.

## Still open

1. Exact installed HCP transform composition and interpolation implementation
   for the isolated no-GDC Gate I harness.
2. Whether Stage-1 real HCP motion requires any predeclared initializer
   sensitivity after the primary method is assessed.
3. Exact metric thresholds and failure cutoffs to freeze in Gate J.
4. Real-data compute/memory requirements.
5. HCP-parity GDC behavior, blocked by the absent authorized Skyra
   coefficient file.

These questions do not reopen Gates E–H. They belong to Gates I/J or the
separate future GDC-parity branch.

