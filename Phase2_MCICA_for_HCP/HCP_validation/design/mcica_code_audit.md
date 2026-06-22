# Gate G Dynamic Method B Code Audit

Date: `2026-06-19`

## Frozen estimator behavior

The existing implementation in
`src/dynamic_adaptive_mcica/transforms.py` defines:

- active source-voxel to output/reference-voxel matrices;
- translation units in voxels;
- rotation units in degrees;
- Euler composition `Rz @ Ry @ Rx`;
- rotation around `(shape - 1) / 2`;
- matrix equation `x_out_voxel = H × x_in_voxel`.

`scipy.ndimage.affine_transform` receives the inverse mapping only at the
image-resampling boundary. That pull-resampling detail does not reverse the
meaning of the exported `H` matrix.

## Gate G change boundary

Gate G did not alter:

- `params_to_homogeneous`;
- `homogeneous_to_params`;
- the estimator objective;
- temporal regularization;
- initialization;
- parameter bounds;
- interpolation settings;
- Dynamic Method B output values.

The adapter was added in
`src/dynamic_adaptive_mcica/nifti_adapter.py`. It consumes the frozen output
and performs coordinate conversion only.

## Resolved scientific questions

1. Direction is source frame to that run's own SBRef.
2. The common convention is an active NIfTI RAS+ world matrix.
3. FSL matrices are converted with both source and reference image geometry.
4. FSL fixed-handedness X reflection is determinant-dependent.
5. Dynamic conversion requires the same isotropic, orthogonal source/SBRef
   grid on which the voxel-space estimator was defined.
6. Original Dynamic parameters are retained alongside converted matrices.
7. Gate G performs no resampling.

No remaining scientific ambiguity was discovered during implementation.

