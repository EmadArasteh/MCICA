# Gate G Transform Interface Specification

Status: `FROZEN — IMPLEMENTED AND SYNTHETICALLY VALIDATED`

Date: `2026-06-19`

Gate G converts the frozen Dynamic Method B trajectory and Gate E FLIRT
matrices into one common representation. It does not estimate motion, modify
either estimator, compose later HCP transforms, or resample image data.

## Common representation

Every common matrix is an active source-frame to run-specific-SBRef transform
in NIfTI RAS+ world millimetres:

```text
x_reference_world = W_t × x_source_world
```

Positive world axes are right, anterior, and superior. `W_t` is a 4×4 proper
rigid homogeneous matrix. Gate G rejects scale, shear, reflection, singular
matrices, NaN, infinity, and an invalid homogeneous final row.

## Gate E FLIRT input

The Gate E contract remains:

```text
x_sbref_FSL = MAT_t × x_frame_FSL
```

`MAT_t` operates in FSL scaled-mm, fixed-handedness coordinates. It is not a
NIfTI voxel-to-voxel or world-to-world affine.

Let:

- `A_s` be the source voxel-index to NIfTI-world affine;
- `A_r` be the reference voxel-index to NIfTI-world affine;
- `S_s` be the source voxel-index to FSL scaled-mm matrix;
- `S_r` be the reference voxel-index to FSL scaled-mm matrix.

The implemented conversions are:

```text
W_t   = A_r × inverse(S_r) × MAT_t × S_s × inverse(A_s)

MAT_t = S_r × inverse(A_r) × W_t × A_s × inverse(S_s)
```

`S` contains voxel sizes on its diagonal. When the determinant of the NIfTI
voxel-to-world 3×3 matrix is positive, FSL enforces its fixed handedness by
reflecting X:

```text
x_FSL = (nx - 1 - x_voxel) × dx
```

When the determinant is negative, no additional X reflection is applied.

This follows the official FSL documentation:

- [FLIRT FAQ — matrix coordinates and handedness](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/faq.html)
- [FLIRT user guide](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/user_guide.html)

## Dynamic Method B input

The frozen input is `[T,6]`:

```text
[tx_vox, ty_vox, tz_vox, rx_deg, ry_deg, rz_deg]
```

The adapter preserves:

- translations in source-array voxels;
- rotations in degrees;
- Euler composition `Rz @ Ry @ Rx`;
- rotation center `(spatial_shape - 1) / 2`;
- active source-voxel to reference-voxel direction.

For the Dynamic voxel matrix `H_t`:

```text
x_reference_voxel = H_t × x_source_voxel
W_t = A_r × H_t × inverse(A_s)
```

Method B estimates transforms on one array grid. Therefore Gate G requires
the original frame and run-specific SBRef to have:

- identical spatial shape;
- matching selected NIfTI affine;
- orthogonal voxel axes without shear;
- isotropic voxel sizes.

These requirements are fail-closed. Gate G does not silently reinterpret a
voxel-axis rotation on an anisotropic, sheared, or mismatched grid.

## NIfTI affine policy

- Prefer a coded sform.
- If coded qform and sform both exist, require agreement within `0.0001`.
- Use the coded qform only when no coded sform exists.
- Fail if neither coded affine is valid.
- Fail on a singular or non-finite affine.

All eight selected HCP raw/SBRef pairs pass this policy. Their qforms and
sforms agree within tolerance, their raw and SBRef geometries match, their
voxel sizes are approximately 2 mm isotropic, and their affine determinants
are negative.

## Outputs

Dynamic conversion writes:

```text
voxel_matrices/MAT_0000...
world_matrices/MAT_0000...
flirt_matrices/MAT_0000...
motion_parameters.tsv
provenance.json
output_validation.json
```

Gate E FLIRT conversion writes:

```text
world_matrices/MAT_0000...
provenance.json
output_validation.json
```

`motion_parameters.tsv` preserves the original voxel/degree trajectory and
adds RAS-world diagnostic translations in millimetres and `Rz @ Ry @ Rx`
Euler rotations in radians. The matrices are authoritative; Euler columns are
diagnostics and are not FLIRT `avscale` parameters.

Outputs are collision-safe and created atomically. Matrix indices must be
contiguous from zero, checksums must validate, and every world matrix must
remain a proper rigid transform.

## Ownership boundary

Gate G performs no interpolation or image resampling. Gate I retains ownership
of transform composition and the one controlled final resampling from the
original raw frames.

