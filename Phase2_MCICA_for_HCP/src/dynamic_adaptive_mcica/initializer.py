"""Frozen Phase 2 physical initializer for Dynamic Method B.

The initializer is the principal-axes gross rigid alignment used before the
Phase 1 Liao candidate-pool construction.  It estimates one active
source-frame to run-specific-SBRef transform in voxel coordinates and returns
physical ``[tx, ty, tz, rx, ry, rz]`` parameters.  It does not construct PCA
eigenimages, infer motion from PCA weights, or resample a scientific output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any

import numpy as np

from .nifti_adapter import TransformAdapterError, validate_rigid_world_matrix
from .transforms import homogeneous_to_params, params_to_homogeneous


class InitializerError(ValueError):
    """Fail-closed initializer input or estimation error."""


@dataclass(frozen=True)
class PrincipalAxesInitializerConfig:
    """Frozen settings inherited from the Phase 1 gross-alignment stage."""

    max_score_voxels: int = 6000
    random_seed: int = 17
    min_mask_voxels: int = 256
    primary_mask_percentile: float = 35.0
    fallback_mask_percentile: float = 20.0
    max_abs_translation_vox: float = 5.0
    max_abs_rotation_deg: float = 5.0

    def record(self) -> dict[str, Any]:
        return asdict(self)


def _validate_volume(volume: np.ndarray, *, label: str) -> np.ndarray:
    array = np.asarray(volume, dtype=np.float64)
    if array.ndim != 3:
        raise InitializerError(f"{label} must be a 3D array, got {array.shape}")
    if min(array.shape) < 2:
        raise InitializerError(f"{label} has an invalid spatial shape: {array.shape}")
    if not np.all(np.isfinite(array)):
        raise InitializerError(f"{label} contains NaN or infinity")
    return array


def build_pair_mask(
    moving: np.ndarray,
    fixed: np.ndarray,
    config: PrincipalAxesInitializerConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reproduce the Phase 1 pairwise intensity-mask policy."""

    cfg = config or PrincipalAxesInitializerConfig()
    source = _validate_volume(moving, label="moving frame")
    reference = _validate_volume(fixed, label="fixed SBRef")
    if source.shape != reference.shape:
        raise InitializerError(
            f"moving/fixed shapes differ: {source.shape} != {reference.shape}"
        )

    mean_image = 0.5 * (source + reference)
    finite = np.isfinite(mean_image)
    values = mean_image[finite]
    if values.size == 0:
        raise InitializerError("moving/fixed pair contains no finite voxels")

    primary_threshold = float(np.percentile(values, cfg.primary_mask_percentile))
    mask = finite & (mean_image > primary_threshold)
    policy = "primary_percentile"
    threshold = primary_threshold
    if int(np.count_nonzero(mask)) < int(cfg.min_mask_voxels):
        threshold = float(np.percentile(values, cfg.fallback_mask_percentile))
        mask = finite & (mean_image > threshold)
        policy = "fallback_percentile"
    if int(np.count_nonzero(mask)) < int(cfg.min_mask_voxels):
        mask = finite
        threshold = float("nan")
        policy = "all_finite"
    if int(np.count_nonzero(mask)) < 8:
        raise InitializerError("initializer mask contains fewer than eight voxels")
    return mask, {
        "mask_policy": policy,
        "mask_threshold": threshold,
        "mask_voxel_count": int(np.count_nonzero(mask)),
    }


def _principal_axes_features(
    volume: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    array = _validate_volume(volume, label="principal-axes volume")
    roi = np.asarray(mask, dtype=bool)
    if roi.shape != array.shape:
        raise InitializerError("principal-axes mask shape does not match volume")
    coordinates = np.argwhere(roi).astype(np.float64)
    if coordinates.shape[0] < 8:
        raise InitializerError("principal-axes mask contains fewer than eight voxels")

    weights = np.abs(array[roi]).reshape(-1)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    if not np.any(weights > 0):
        weights = np.ones_like(weights, dtype=np.float64)
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0:
        raise InitializerError("principal-axes weights are invalid")

    center = np.sum(coordinates * weights[:, None], axis=0) / weight_sum
    centered = coordinates - center[None, :]
    covariance = (centered * weights[:, None]).T @ centered / weight_sum
    covariance = covariance + 1e-6 * np.eye(3, dtype=np.float64)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    axes = eigenvectors[:, order]
    eigenvalues = eigenvalues[order]
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    return center, axes, eigenvalues


def _sample_coordinates(
    mask: np.ndarray,
    *,
    maximum: int,
    seed: int,
) -> np.ndarray:
    coordinates = np.argwhere(np.asarray(mask, dtype=bool)).astype(np.float64)
    if coordinates.shape[0] <= int(maximum):
        return coordinates
    rng = np.random.default_rng(int(seed))
    keep = np.sort(
        rng.choice(
            np.arange(coordinates.shape[0]),
            size=int(maximum),
            replace=False,
        )
    )
    return coordinates[keep]


def _estimate_rigid_from_features(
    moving_center: np.ndarray,
    moving_axes: np.ndarray,
    fixed_center: np.ndarray,
    fixed_axes: np.ndarray,
    sampled_coordinates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int, int]]:
    best_rotation = np.eye(3, dtype=np.float64)
    best_translation = np.zeros(3, dtype=np.float64)
    best_score = np.inf
    best_sign = (1, 1, 1)
    identity = np.eye(3, dtype=np.float64)

    sign_options = [
        (sx, sy, sz)
        for sx, sy, sz in product((-1, 1), repeat=3)
        if sx * sy * sz > 0
    ]
    coordinates = np.asarray(sampled_coordinates, dtype=np.float64)
    for signs in sign_options:
        sign_array = np.asarray(signs, dtype=np.float64)
        moving_oriented = moving_axes * sign_array[None, :]
        rotation = fixed_axes @ moving_oriented.T
        if np.linalg.det(rotation) < 0:
            continue
        translation = fixed_center - rotation @ moving_center
        displacement = (
            coordinates @ (rotation.T - identity)
        ) + translation[None, :]
        score = float(np.mean(np.linalg.norm(displacement, axis=1)))
        if score < best_score:
            best_score = score
            best_rotation = rotation
            best_translation = translation
            best_sign = signs
    if not np.isfinite(best_score):
        raise InitializerError("principal-axes sign search produced no valid rigid transform")
    return best_rotation, best_translation, best_score, best_sign


def estimate_principal_axes_initializer(
    moving: np.ndarray,
    fixed: np.ndarray,
    config: PrincipalAxesInitializerConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate one physical moving-frame -> fixed-SBRef rigid initializer."""

    cfg = config or PrincipalAxesInitializerConfig()
    source = _validate_volume(moving, label="moving frame")
    reference = _validate_volume(fixed, label="fixed SBRef")
    mask, mask_record = build_pair_mask(source, reference, cfg)
    moving_center, moving_axes, moving_eigenvalues = _principal_axes_features(
        source,
        mask,
    )
    fixed_center, fixed_axes, fixed_eigenvalues = _principal_axes_features(
        reference,
        mask,
    )
    sampled = _sample_coordinates(
        mask,
        maximum=cfg.max_score_voxels,
        seed=cfg.random_seed,
    )
    rotation, translation, score, signs = _estimate_rigid_from_features(
        moving_center,
        moving_axes,
        fixed_center,
        fixed_axes,
        sampled,
    )
    homogeneous = np.eye(4, dtype=np.float64)
    homogeneous[:3, :3] = rotation
    homogeneous[:3, 3] = translation
    try:
        validate_rigid_world_matrix(
            homogeneous,
            label="principal-axes voxel transform",
        )
    except TransformAdapterError as exc:
        raise InitializerError(str(exc)) from exc
    params = homogeneous_to_params(homogeneous, source.shape).astype(np.float64)
    if np.any(np.abs(params[:3]) > float(cfg.max_abs_translation_vox)):
        raise InitializerError(
            "principal-axes translation exceeds frozen initializer bound "
            f"{cfg.max_abs_translation_vox} voxels: {params[:3].tolist()}"
        )
    if np.any(np.abs(params[3:]) > float(cfg.max_abs_rotation_deg)):
        raise InitializerError(
            "principal-axes rotation exceeds frozen initializer bound "
            f"{cfg.max_abs_rotation_deg} degrees: {params[3:].tolist()}"
        )
    reconstructed = params_to_homogeneous(params, source.shape)
    if not np.allclose(reconstructed, homogeneous, atol=2e-5, rtol=0.0):
        raise InitializerError("initializer parameter/matrix reconstruction is inconsistent")

    record: dict[str, Any] = {
        **mask_record,
        "sampled_score_voxel_count": int(sampled.shape[0]),
        "mean_coordinate_displacement_vox": score,
        "axis_sign_choice": list(signs),
        "moving_weighted_center_vox": moving_center.tolist(),
        "fixed_weighted_center_vox": fixed_center.tolist(),
        "moving_principal_variances": moving_eigenvalues.tolist(),
        "fixed_principal_variances": fixed_eigenvalues.tolist(),
        "params": params.tolist(),
        "voxel_matrix": reconstructed.tolist(),
        "success": True,
        "fallback_used": False,
        "failure_reason": None,
    }
    return params.astype(np.float32), record


def initialize_trajectory(
    moving_4d: np.ndarray,
    fixed_sbref: np.ndarray,
    config: PrincipalAxesInitializerConfig | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Estimate one independent physical initializer for every time point."""

    data = np.asarray(moving_4d, dtype=np.float32)
    reference = _validate_volume(fixed_sbref, label="fixed SBRef").astype(np.float32)
    if data.ndim != 4:
        raise InitializerError(f"moving_4d must be [T,X,Y,Z], got {data.shape}")
    if data.shape[1:] != reference.shape:
        raise InitializerError(
            f"moving_4d/SBRef shapes differ: {data.shape[1:]} != {reference.shape}"
        )
    if data.shape[0] < 1:
        raise InitializerError("moving_4d contains no frames")
    params: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for index in range(data.shape[0]):
        estimate, record = estimate_principal_axes_initializer(
            data[index],
            reference,
            config,
        )
        params.append(estimate)
        records.append({"timepoint": index, **record})
    return np.stack(params, axis=0).astype(np.float32), records

