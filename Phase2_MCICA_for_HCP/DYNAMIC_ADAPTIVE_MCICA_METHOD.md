# Dynamic Adaptive MCICA Used in Phase 2

## Selected Phase 1 method

The Phase 2 name **Dynamic Adaptive MCICA** refers specifically to the method
labelled **B adaptive weights** in Step 7:

`adaptive_dynamic_mcica_B_confidence_adaptive`

Original source:

`/scratch/earasteh/MCICA/Phase1_Extended MCICA/Step7_new_methods_check`

The untouched source files and selected real-subject evidence were copied to:

`provenance/step7_b_adaptive/`

The Phase 2 importable implementation is:

`src/dynamic_adaptive_mcica/`

## What the code actually does

The selected method is a confidence-adaptive temporal refinement of a rigid
six-parameter trajectory. It is not a joint optimizer over an ICA unmixing
matrix `W`, basis weights `p`, and rigid parameters `theta`.

Its processing chain is:

1. Obtain one initial six-parameter rigid estimate per volume.
2. Refine each estimate independently with Phase 1 **Adaptive Direct Refine**,
   minimizing masked mean-squared error to the reference mean.
3. Around every refined seed, estimate a local quadratic approximation to the
   normalized reference-image loss using finite differences.
4. Convert Euler rotations into rotation-vector coordinates and scale rotation
   into voxel-equivalent displacement using the 95th-percentile brain radius.
5. Compute seed badness:

   `q_t = normalized reference loss at the refined seed`

6. Min-max normalize `q_t` over time.
7. Set confidence-adaptive temporal penalties:

   - `lambda_velocity(t) = clip(0.05 * q_norm(t), 0.005, 0.15)`
   - `lambda_acceleration(t) = clip(0.02 * q_norm(t), 0.002, 0.08)`

8. Solve a sparse trajectory system with:

   - the local quadratic image-data term;
   - a seed-anchor penalty (`lambda_seed = 0.1`);
   - robust Huber-weighted velocity and acceleration penalties;
   - five IRLS iterations by default;
   - bounds of ±1 voxel translation and ±2 degrees rotation around each seed.

Poorly fitting seeds therefore receive stronger temporal regularization.

## Parameter and coordinate conventions

The copied Phase 1 implementation currently uses:

- arrays ordered `[T, X, Y, Z]`;
- translations in **voxels**;
- rotations in **degrees**;
- Euler composition `Rz @ Ry @ Rx`;
- rotation around the image-array center;
- SciPy `affine_transform` semantics for Phase 1 reconstruction.

These are not themselves FSL FLIRT or NIfTI-world matrices. Gate G now
implements and tests the affine-aware conversion while preserving these
original values.

The frozen Gate E historical baseline outputs FLIRT matrices with the
strictly FSL-coordinate contract:

```text
x_sbref_FSL = MAT_t × x_frame_FSL
```

Those matrices operate in FSL scaled-mm, fixed-handedness coordinates. They
are not directly NIfTI voxel-to-voxel or world-to-world affines. Gate G
converts both methods to:

```text
x_reference_world = W_t × x_source_world
```

where `W_t` is an active proper-rigid matrix in NIfTI RAS+ world
millimetres. The original Dynamic `[T,6]` voxel/degrees trajectory remains
stored alongside the converted matrices. Gate G performs no image
resampling.

## Phase 2 interface decision

For this selected method, the natural HCP interface is rigid-transform output:
one six-parameter estimate / 4×4 rigid transform per volume, followed by HCP's
single combined resampling operation.

The Step 7 Method B algorithm itself does not require a non-rigid corrected
image or PCA/eigenimage reconstruction. Corrected-image/deformation-field
interfaces belong to other MCICA variants and should not be attributed to
Method B without a separate algorithmic extension.

## Current runnable interface

After sourcing `HCP_validation/config/environment.sh`:

```python
from dynamic_adaptive_mcica import run_dynamic_adaptive_mcica_b

result = run_dynamic_adaptive_mcica_b(
    corrupted_4d,       # [T, X, Y, Z]
    reference_volumes,  # [R, X, Y, Z]
    brain_mask,         # [X, Y, Z]
    initial_params,     # [T, 6], voxels + degrees
)

rigid_params = result["params"]
```

The wrapper intentionally returns parameters without resampling the 4D data.

## Gradient-distortion correction is outside the MCICA estimator

Dynamic Adaptive MCICA estimates a per-frame rigid motion trajectory. It does
not estimate scanner gradient nonlinearity. Gradient-distortion correction
(GDC) is scanner-specific spatial calibration in the surrounding HCP
preprocessing transform chain.

The intended one-resampling composition is conceptually:

```text
GDC warp
+
per-frame rigid motion transform
+
EPI distortion correction
+
functional-to-structural transform
+
standard-space transform
```

The rigid-motion direction and NIfTI/FSL conversion are now frozen by Gate G.
Composition with GDC, EPI-distortion, functional-to-structural, and
standard-space transforms remains Gate I work. This document does not claim
that Gate G alone makes the rigid matrices interoperable with every later HCP
warp or authorizes resampling.

The explicit GDC policy is:

```text
if gdc_mode == "parity":
    require valid authorized coeff_SC72C_Skyra.grad
    G_gdc = construct_gradient_distortion_warp(...)
    hcp_parity = true
elif gdc_mode == "no-gdc-sensitivity":
    GradientDistortionCoeffs = "NONE"
    G_gdc = identity_warp
    hcp_parity = false
    scientific_label = "NO-GDC SENSITIVITY / NON-PARITY"
else:
    fail

for each time point t:
    M_t = dynamic_adaptive_mcica_motion_transform(t)
    T_t = compose(
        G_gdc,
        M_t,
        EPI_distortion,
        EPI_to_T1w,
        T1w_to_MNI
    )
    output_t = resample_original_frame_once(T_t)
```

In the no-GDC sensitivity branch, only the GDC warp is intentionally omitted;
the Dynamic Adaptive MCICA rigid estimator is unchanged. No-GDC output is not
a reproduction of official HCP minimal preprocessing and must carry the label
**NO-GDC SENSITIVITY / NON-PARITY**. The primary branch is
**HCP-PARITY / GDC-ENABLED** and fails closed unless the authorized Siemens
SC72 coefficient file is available and passes basic configuration checks.

Policy/configuration implementation:

```text
HCP_validation/config/gdc/hcp_fmrivolume_gdc_parity.yaml
HCP_validation/config/gdc/hcp_fmrivolume_no_gdc_sensitivity.yaml
HCP_validation/workflow/gdc_policy.py
```

## Required work before an HCP run

1. The upstream initializer is now frozen as the physical Phase 1
   principal-axes gross alignment from each frame to its run-specific SBRef.
   It saves parameters directly and does not infer motion from PCA weights or
   corrected images. Adaptive Direct Refine then produces the Method B seeds.
2. Convert voxel/degrees parameters to explicit source-to-reference
   world-coordinate matrices using each NIfTI affine and SBRef.
3. Validate identity, translations, rotations, inverse consistency, LR signs,
   and FSL compatibility.
4. Fit local quadratics and adaptive lambdas over consecutive HCP frames—not a
   sparse subset—because the temporal penalties require true temporal spacing.
5. Export convergence, losses, lambdas, bounds/fallback status, and runtime per
   volume.
6. Require explicit `parity` or `no-gdc-sensitivity` selection; never infer
   no-GDC from a missing coefficient file.
7. Preserve the selected GDC state, coefficient path/hash, parity flag,
   transform-chain configuration, and non-parity warning in every run
   manifest and report.

## Evidence limitations inherited from Step 7

- The Step 7 real-labelled test used a real BOLD base with imposed saved
  activation/corruption, not untouched HCP-like real motion.
- The saved motion was nearly independent over time
  (full-run mean absolute lag-1 autocorrelation approximately 0.036).
- Step 7 therefore demonstrated plumbing and output generation, not efficacy
  of temporal smoothing.
- The HCP study must judge efficacy using the frozen ICA/tissue metrics and
  signal-preservation guardrails defined in
  `Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md`.
