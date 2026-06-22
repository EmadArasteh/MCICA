# Gate H Initializer Decision

Date: `2026-06-19`

Selected method:

```text
phase1_principal_axes_to_run_specific_sbref_physical_initializer
```

Description:

> Physical principal-axes gross rigid initializer inherited from the Phase 1
> Liao basis construction, estimated independently per original raw frame
> against that run's own SBRef.

## Decision

The selected initializer is the physical principal-axes gross-alignment stage
that precedes the Phase 1 Liao candidate-pool/PCA construction.

It returns one physical active source-frame to SBRef transform:

```text
[tx_vox, ty_vox, tz_vox, rx_deg, ry_deg, rz_deg]
```

Adaptive Direct Refine consumes this trajectory and remains the Method B seed
refinement stage.

## Why the full Liao PCA output is not the initializer

The Phase 1 audit showed:

- PCA weights are coefficients on eigenimages, not rigid-motion parameters.
- The old Liao code obtains a physical seed only by finding the raw candidate
  transform whose resampled image is nearest to the PCA reconstruction.
- That nearest-candidate operation is a heuristic projection from an image
  reconstruction back into transform space.
- Running the full 375-image PCA pool and 600-step joint optimization for each
  of 1200 HCP frames would be a major unvalidated runtime burden.

Gate H therefore preserves the physical gross-alignment stage and excludes
PCA weights/reconstructions from the motion contract.

## Alternatives not selected

- Gate E FLIRT: not selected because it would seed Dynamic Method B with the
  primary comparator and change the interpretation to FLIRT-seeded Dynamic
  refinement.
- MCFLIRT: remains an unselected future sensitivity option.
- Identity: retained only as a possible explicit future sensitivity; there is
  no automatic identity fallback.
- Full Liao PCA nearest-candidate seed: not selected for the reasons above.

## Frozen behavior

- Run-specific SBRef only; no cross-run reference.
- Active source-frame to SBRef direction.
- Phase 1 pairwise intensity-mask policy.
- Absolute-intensity weighted centers and covariance axes.
- Right-handed principal-axis sign search.
- Fixed score sample size and random seed.
- Translation/rotation bounds matching the downstream Adaptive Direct Refine
  search range.
- Failure on non-finite input, geometry mismatch, non-rigid output, or bound
  exceedance.
- No clipping, no silent fallback, no corrected-image scientific output.

