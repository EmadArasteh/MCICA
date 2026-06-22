"""Executable Phase 2 HCP comparison metrics and technical guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation


class MetricError(ValueError):
    """Visible metric input, definition, or missing-value error."""


def _finite_vector(values: np.ndarray, *, label: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size < 3:
        raise MetricError(f"{label} must contain at least three values")
    if not np.all(np.isfinite(vector)):
        raise MetricError(f"{label} contains NaN or infinity")
    return vector


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    first = _finite_vector(a, label="first correlation vector")
    second = _finite_vector(b, label="second correlation vector")
    if first.size != second.size:
        raise MetricError(
            f"correlation vectors differ in length: {first.size} != {second.size}"
        )
    first = first - np.mean(first)
    second = second - np.mean(second)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-12:
        raise MetricError("correlation is undefined for a constant vector")
    return float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))


def lagged_absolute_correlations(
    component_timecourse: np.ndarray,
    reference_fd: np.ndarray,
    lags: Iterable[int] = (-1, 0, 1),
) -> dict[str, Any]:
    """Compute |corr(a(t), FD(t+lag))| using pairwise complete fixed shifts."""

    timecourse = _finite_vector(component_timecourse, label="component timecourse")
    fd = _finite_vector(reference_fd, label="reference FD")
    if timecourse.size != fd.size:
        raise MetricError(
            f"component/FD lengths differ: {timecourse.size} != {fd.size}"
        )
    values: dict[int, float] = {}
    for lag_value in lags:
        lag = int(lag_value)
        if abs(lag) >= timecourse.size - 2:
            raise MetricError(f"lag {lag} leaves fewer than three paired values")
        if lag > 0:
            first, second = timecourse[:-lag], fd[lag:]
        elif lag < 0:
            first, second = timecourse[-lag:], fd[:lag]
        else:
            first, second = timecourse, fd
        values[lag] = abs(correlation(first, second))
    return {
        "r_fd_abs": values.get(0),
        "r_fd_lagged_max_abs": max(values.values()),
        "r_fd_by_lag": {str(key): value for key, value in values.items()},
    }


def weighted_overlap(component_map: np.ndarray, weights: np.ndarray) -> float:
    spatial = np.asarray(component_map, dtype=np.float64)
    probability = np.asarray(weights, dtype=np.float64)
    if spatial.shape != probability.shape:
        raise MetricError(
            f"component/weight shapes differ: {spatial.shape} != {probability.shape}"
        )
    if not np.all(np.isfinite(spatial)) or not np.all(np.isfinite(probability)):
        raise MetricError("component map or weights contain NaN or infinity")
    if np.any(probability < 0):
        raise MetricError("tissue/edge weights must be nonnegative")
    denominator = float(np.sum(np.abs(spatial)))
    if denominator <= 1e-12:
        raise MetricError("component map has zero absolute mass")
    return float(np.sum(np.abs(spatial) * probability) / denominator)


def make_edge_mask(brain_mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    mask = np.asarray(brain_mask, dtype=bool)
    if mask.ndim != 3 or not np.any(mask):
        raise MetricError("brain mask must be a nonempty 3D array")
    count = int(iterations)
    if count < 1:
        raise MetricError("edge erosion iterations must be at least one")
    eroded = binary_erosion(mask, iterations=count, border_value=0)
    return mask & ~eroded


def _standardize_rows(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    centered = values - np.mean(values, axis=1, keepdims=True)
    scale = np.std(centered, axis=1, ddof=1, keepdims=True)
    if np.any(scale <= 1e-12):
        raise MetricError("template or component row is constant inside the mask")
    return centered / scale


def _standardize_columns(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    centered = values - np.mean(values, axis=0, keepdims=True)
    scale = np.std(centered, axis=0, ddof=1, keepdims=True)
    if np.any(scale <= 1e-12):
        raise MetricError("dual-regression timecourse is constant")
    return centered / scale


def fixed_template_dual_regression(
    data_time_first: np.ndarray,
    templates: np.ndarray,
    brain_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run deterministic two-stage fixed-template volumetric dual regression.

    Inputs use ``[T,X,Y,Z]`` data and ``[K,X,Y,Z]`` templates. Templates,
    timecourses, and output maps are standardized inside the shared mask.
    """

    data = np.asarray(data_time_first, dtype=np.float64)
    spatial_templates = np.asarray(templates, dtype=np.float64)
    mask = np.asarray(brain_mask, dtype=bool)
    if data.ndim != 4:
        raise MetricError(f"data must be [T,X,Y,Z], got {data.shape}")
    if spatial_templates.ndim != 4:
        raise MetricError(f"templates must be [K,X,Y,Z], got {spatial_templates.shape}")
    if data.shape[1:] != spatial_templates.shape[1:] or mask.shape != data.shape[1:]:
        raise MetricError("data, templates, and mask do not share a spatial grid")
    if data.shape[0] < 3 or spatial_templates.shape[0] < 1:
        raise MetricError("dual regression requires at least three frames and one template")
    if not np.all(np.isfinite(data)) or not np.all(np.isfinite(spatial_templates)):
        raise MetricError("dual-regression input contains NaN or infinity")
    indices = np.flatnonzero(mask.reshape(-1))
    if indices.size < spatial_templates.shape[0] + 2:
        raise MetricError("dual-regression mask contains too few voxels")

    x = data.reshape(data.shape[0], -1)[:, indices]
    x = x - np.mean(x, axis=0, keepdims=True)
    s = _standardize_rows(
        spatial_templates.reshape(spatial_templates.shape[0], -1)[:, indices]
    )
    timecourses = x @ s.T @ np.linalg.pinv(s @ s.T)
    timecourses = _standardize_columns(timecourses)
    maps_masked = x.T @ timecourses @ np.linalg.pinv(timecourses.T @ timecourses)
    maps_masked = _standardize_columns(maps_masked).T
    maps = np.zeros((spatial_templates.shape[0], int(np.prod(data.shape[1:]))))
    maps[:, indices] = maps_masked
    return {
        "timecourses": timecourses.astype(np.float32),
        "maps": maps.reshape((spatial_templates.shape[0],) + data.shape[1:]).astype(
            np.float32
        ),
    }


def power_fd(
    motion_parameters: np.ndarray,
    *,
    head_radius_mm: float = 50.0,
    rotations_in_radians: bool = True,
) -> np.ndarray:
    params = np.asarray(motion_parameters, dtype=np.float64)
    if params.ndim != 2 or params.shape[1] != 6 or params.shape[0] < 1:
        raise MetricError(f"motion parameters must be [T,6], got {params.shape}")
    if not np.all(np.isfinite(params)):
        raise MetricError("motion parameters contain NaN or infinity")
    rotations = params[:, 3:]
    if not rotations_in_radians:
        rotations = np.deg2rad(rotations)
    converted = np.concatenate(
        [params[:, :3], rotations * float(head_radius_mm)],
        axis=1,
    )
    differences = np.diff(converted, axis=0, prepend=converted[[0]])
    return np.sum(np.abs(differences), axis=1).astype(np.float64)


def jenkinson_fd(
    world_matrices: np.ndarray,
    *,
    head_radius_mm: float = 80.0,
) -> np.ndarray:
    matrices = np.asarray(world_matrices, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise MetricError(f"world matrices must be [T,4,4], got {matrices.shape}")
    if not np.all(np.isfinite(matrices)):
        raise MetricError("world matrices contain NaN or infinity")
    fd = np.zeros(matrices.shape[0], dtype=np.float64)
    for index in range(1, matrices.shape[0]):
        relative = matrices[index] @ np.linalg.inv(matrices[index - 1])
        rotation_difference = relative[:3, :3] - np.eye(3)
        translation = relative[:3, 3]
        value = (
            (float(head_radius_mm) ** 2 / 5.0)
            * np.trace(rotation_difference.T @ rotation_difference)
            + float(translation @ translation)
        )
        fd[index] = np.sqrt(max(value, 0.0))
    return fd


def world_matrices_to_motion_parameters(world_matrices: np.ndarray) -> np.ndarray:
    """Convert rigid world matrices to [translation-mm, rotation-vector-rad].

    These parameters are used only for the diagnostic Power-FD calculation;
    matrices remain authoritative and branch-estimated FD is never used as
    the primary comparative score.
    """

    matrices = np.asarray(world_matrices, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise MetricError(f"world matrices must be [T,4,4], got {matrices.shape}")
    if not np.all(np.isfinite(matrices)):
        raise MetricError("world matrices contain NaN or infinity")
    params = np.zeros((matrices.shape[0], 6), dtype=np.float64)
    params[:, :3] = matrices[:, :3, 3]
    for index, matrix in enumerate(matrices):
        rotation = matrix[:3, :3]
        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-5,
            rtol=0.0,
        ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0.0):
            raise MetricError(f"world matrix {index} is not a proper rigid transform")
        params[index, 3:] = Rotation.from_matrix(rotation).as_rotvec()
    return params


def branch_motion_summary(
    world_matrices: np.ndarray,
    *,
    power_radius_mm: float = 50.0,
    jenkinson_radius_mm: float = 80.0,
) -> dict[str, float]:
    """Summarize branch-estimated motion as diagnostic, non-primary FD."""

    matrices = np.asarray(world_matrices, dtype=np.float64)
    power = power_fd(
        world_matrices_to_motion_parameters(matrices),
        head_radius_mm=power_radius_mm,
        rotations_in_radians=True,
    )
    jenkinson = jenkinson_fd(matrices, head_radius_mm=jenkinson_radius_mm)
    return {
        "power_fd_mean": float(np.mean(power)),
        "power_fd_median": float(np.median(power)),
        "power_fd_max": float(np.max(power)),
        "jenkinson_fd_mean": float(np.mean(jenkinson)),
        "jenkinson_fd_median": float(np.median(jenkinson)),
        "jenkinson_fd_max": float(np.max(jenkinson)),
    }


def _lag1_per_voxel(data: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = data[:, mask].astype(np.float64)
    first = values[:-1]
    second = values[1:]
    first = first - np.mean(first, axis=0, keepdims=True)
    second = second - np.mean(second, axis=0, keepdims=True)
    denominator = np.sqrt(
        np.sum(first * first, axis=0) * np.sum(second * second, axis=0)
    )
    valid = denominator > 1e-12
    result = np.full(values.shape[1], np.nan, dtype=np.float64)
    result[valid] = np.sum(first[:, valid] * second[:, valid], axis=0) / denominator[valid]
    return result


def _spatial_fwhm(
    residuals: np.ndarray,
    mask: np.ndarray,
    voxel_sizes_mm: tuple[float, float, float],
) -> tuple[float, list[float]]:
    axis_values: list[float] = []
    for axis, spacing in enumerate(voxel_sizes_mm):
        left_slices = [slice(None)] * 4
        right_slices = [slice(None)] * 4
        left_slices[axis + 1] = slice(None, -1)
        right_slices[axis + 1] = slice(1, None)
        left_mask_slices = [slice(None)] * 3
        right_mask_slices = [slice(None)] * 3
        left_mask_slices[axis] = slice(None, -1)
        right_mask_slices[axis] = slice(1, None)
        pair_mask = mask[tuple(left_mask_slices)] & mask[tuple(right_mask_slices)]
        if not np.any(pair_mask):
            axis_values.append(float("nan"))
            continue
        left = residuals[tuple(left_slices)][:, pair_mask].reshape(-1)
        right = residuals[tuple(right_slices)][:, pair_mask].reshape(-1)
        try:
            rho = correlation(left, right)
        except MetricError:
            axis_values.append(float("nan"))
            continue
        if rho <= 0.0 or rho >= 0.999999:
            axis_values.append(float("nan"))
            continue
        sigma = float(spacing) / np.sqrt(-2.0 * np.log(rho))
        axis_values.append(float(2.354820045 * sigma))
    finite = np.asarray(axis_values, dtype=np.float64)
    return (
        float(np.nanmean(finite)) if np.any(np.isfinite(finite)) else float("nan"),
        axis_values,
    )


def signal_preservation_metrics(
    data_time_first: np.ndarray,
    brain_mask: np.ndarray,
    gm_probability: np.ndarray,
    *,
    voxel_sizes_mm: tuple[float, float, float],
    edge_iterations: int = 1,
    censored_frames: np.ndarray | None = None,
) -> dict[str, Any]:
    data = np.asarray(data_time_first, dtype=np.float64)
    mask = np.asarray(brain_mask, dtype=bool)
    gm = np.asarray(gm_probability, dtype=np.float64)
    if data.ndim != 4 or mask.shape != data.shape[1:] or gm.shape != mask.shape:
        raise MetricError("signal-preservation inputs do not share [T,X,Y,Z] geometry")
    if data.shape[0] < 3 or not np.all(np.isfinite(data)):
        raise MetricError("signal-preservation data are invalid")
    if not np.any(mask) or np.any(gm < 0) or not np.all(np.isfinite(gm)):
        raise MetricError("brain mask or GM probabilities are invalid")

    temporal_mean = np.mean(data, axis=0)
    temporal_sd = np.std(data, axis=0, ddof=1)
    residuals = data - temporal_mean[None, ...]
    valid_tsnr = mask & (temporal_sd > 1e-12)
    tsnr = np.abs(temporal_mean[valid_tsnr]) / temporal_sd[valid_tsnr]
    lag1 = _lag1_per_voxel(data, mask)
    median_lag1 = float(np.nanmedian(lag1))
    effective_dof = float(
        np.clip(
            data.shape[0] * (1.0 - median_lag1) / (1.0 + median_lag1 + 1e-12),
            1.0,
            float(data.shape[0]),
        )
    )
    fwhm, fwhm_axes = _spatial_fwhm(residuals, mask, voxel_sizes_mm)
    gradients = np.gradient(temporal_mean, *voxel_sizes_mm)
    gradient_magnitude = np.sqrt(sum(component * component for component in gradients))
    edge = make_edge_mask(mask, iterations=edge_iterations)
    signal_scale = float(np.mean(np.abs(temporal_mean[mask])) + 1e-12)
    gm_denominator = float(np.sum(gm))
    if gm_denominator <= 1e-12:
        raise MetricError("GM probability map has zero mass")
    gm_variance = float(np.sum((temporal_sd**2) * gm) / gm_denominator)
    censored = (
        np.zeros(data.shape[0], dtype=bool)
        if censored_frames is None
        else np.asarray(censored_frames, dtype=bool).reshape(-1)
    )
    if censored.size != data.shape[0]:
        raise MetricError("censored-frame vector length does not match data")
    return {
        "spatial_fwhm_mm": fwhm,
        "spatial_fwhm_axes_mm": fwhm_axes,
        "edge_sharpness_normalized": float(
            np.mean(gradient_magnitude[edge]) / signal_scale
        ),
        "temporal_sd_median": float(np.median(temporal_sd[mask])),
        "tsnr_median": float(np.median(tsnr)),
        "lag1_autocorrelation_median": median_lag1,
        "effective_temporal_dof": effective_dof,
        "gm_bold_variance": gm_variance,
        "failed_or_censored_frames": int(np.count_nonzero(censored)),
        "failed_or_censored_fraction": float(np.mean(censored)),
    }


def component_metrics(
    component_maps: np.ndarray,
    timecourses: np.ndarray,
    reference_fd: np.ndarray,
    gm_probability: np.ndarray,
    wm_probability: np.ndarray,
    csf_probability: np.ndarray,
    brain_mask: np.ndarray,
    *,
    edge_iterations: int = 1,
) -> list[dict[str, Any]]:
    maps = np.asarray(component_maps, dtype=np.float64)
    series = np.asarray(timecourses, dtype=np.float64)
    if maps.ndim != 4 or series.ndim != 2 or maps.shape[0] != series.shape[1]:
        raise MetricError("component maps/timecourses must be [K,X,Y,Z] and [T,K]")
    edge = make_edge_mask(brain_mask, iterations=edge_iterations).astype(np.float64)
    rows: list[dict[str, Any]] = []
    for index in range(maps.shape[0]):
        fd = lagged_absolute_correlations(series[:, index], reference_fd)
        rows.append(
            {
                "component": index,
                "r_fd_abs": fd["r_fd_abs"],
                "r_fd_lagged_max_abs": fd["r_fd_lagged_max_abs"],
                "r_fd_lag_minus1_abs": fd["r_fd_by_lag"]["-1"],
                "r_fd_lag_zero_abs": fd["r_fd_by_lag"]["0"],
                "r_fd_lag_plus1_abs": fd["r_fd_by_lag"]["1"],
                "gm_concentration": weighted_overlap(maps[index], gm_probability),
                "wm_concentration": weighted_overlap(maps[index], wm_probability),
                "csf_concentration": weighted_overlap(maps[index], csf_probability),
                "edge_concentration": weighted_overlap(maps[index], edge),
                "network_amplitude": float(np.std(series[:, index], ddof=1)),
            }
        )
    return rows


def thresholded_dice(
    first_map: np.ndarray,
    second_map: np.ndarray,
    *,
    threshold: float = 2.3,
) -> float:
    first = np.abs(np.asarray(first_map, dtype=np.float64)) >= float(threshold)
    second = np.abs(np.asarray(second_map, dtype=np.float64)) >= float(threshold)
    denominator = int(np.count_nonzero(first) + np.count_nonzero(second))
    if denominator == 0:
        raise MetricError("thresholded Dice is undefined when both maps are empty")
    return float(2 * np.count_nonzero(first & second) / denominator)


def reproducibility_metrics(
    first_maps: np.ndarray,
    second_maps: np.ndarray,
    *,
    map_threshold: float = 2.3,
) -> list[dict[str, float]]:
    first = np.asarray(first_maps, dtype=np.float64)
    second = np.asarray(second_maps, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 4:
        raise MetricError("reproducibility maps must share [K,X,Y,Z] shape")
    rows = []
    for index in range(first.shape[0]):
        rows.append(
            {
                "component": index,
                "spatial_correlation": correlation(
                    first[index].reshape(-1),
                    second[index].reshape(-1),
                ),
                "thresholded_dice": thresholded_dice(
                    first[index],
                    second[index],
                    threshold=map_threshold,
                ),
            }
        )
    return rows


def connectivity_reliability(
    first_timecourses: np.ndarray,
    second_timecourses: np.ndarray,
) -> float:
    """Correlate upper-triangle fixed-network connectivity across two runs."""

    first = np.asarray(first_timecourses, dtype=np.float64)
    second = np.asarray(second_timecourses, dtype=np.float64)
    if first.ndim != 2 or second.ndim != 2:
        raise MetricError("connectivity inputs must be [T,K]")
    if first.shape[1] != second.shape[1] or first.shape[1] < 3:
        raise MetricError(
            "connectivity reliability requires the same three or more networks"
        )
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise MetricError("connectivity timecourses contain NaN or infinity")
    first_connectivity = np.corrcoef(first, rowvar=False)
    second_connectivity = np.corrcoef(second, rowvar=False)
    upper = np.triu_indices(first.shape[1], k=1)
    return correlation(first_connectivity[upper], second_connectivity[upper])


def paired_reproducibility_metrics(
    first_maps: np.ndarray,
    second_maps: np.ndarray,
    first_timecourses: np.ndarray,
    second_timecourses: np.ndarray,
    *,
    map_threshold: float = 2.3,
) -> list[dict[str, float]]:
    """Combine component-map and network-connectivity reproducibility."""

    rows = reproducibility_metrics(
        first_maps,
        second_maps,
        map_threshold=map_threshold,
    )
    connectivity = connectivity_reliability(first_timecourses, second_timecourses)
    return [
        {
            **row,
            "connectivity_reliability": connectivity,
        }
        for row in rows
    ]


def registration_metrics(
    moving_image: np.ndarray,
    fixed_image: np.ndarray,
    mask: np.ndarray,
    *,
    histogram_bins: int = 64,
) -> dict[str, float]:
    """Return normalized cross-correlation and normalized mutual information."""

    moving = np.asarray(moving_image, dtype=np.float64)
    fixed = np.asarray(fixed_image, dtype=np.float64)
    roi = np.asarray(mask, dtype=bool)
    if moving.shape != fixed.shape or roi.shape != moving.shape:
        raise MetricError("registration inputs and mask must share one 3D shape")
    if moving.ndim != 3 or not np.any(roi):
        raise MetricError("registration inputs require a nonempty 3D mask")
    first = moving[roi]
    second = fixed[roi]
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise MetricError("registration inputs contain NaN or infinity")
    ncc = correlation(first, second)
    bins = int(histogram_bins)
    if bins < 8:
        raise MetricError("registration histogram requires at least eight bins")
    histogram, _, _ = np.histogram2d(first, second, bins=bins)
    total = float(np.sum(histogram))
    if total <= 0:
        raise MetricError("registration histogram is empty")
    joint = histogram / total
    first_probability = np.sum(joint, axis=1)
    second_probability = np.sum(joint, axis=0)

    def entropy(probability: np.ndarray) -> float:
        positive = probability[probability > 0]
        return float(-np.sum(positive * np.log(positive)))

    joint_entropy = entropy(joint.reshape(-1))
    if joint_entropy <= 1e-12:
        raise MetricError("registration mutual information is undefined")
    normalized_mutual_information = (
        entropy(first_probability) + entropy(second_probability)
    ) / joint_entropy
    return {
        "registration_ncc": ncc,
        "registration_nmi": float(normalized_mutual_information),
    }


def percent_change(new_value: float, reference_value: float) -> float:
    if not np.isfinite(new_value) or not np.isfinite(reference_value):
        raise MetricError("percent change requires finite values")
    if abs(reference_value) <= 1e-12:
        raise MetricError("percent change reference is zero")
    return float((new_value - reference_value) / abs(reference_value))


def evaluate_false_win_guardrails(
    h0: dict[str, float],
    d0: dict[str, float],
    thresholds: dict[str, float],
    *,
    contamination_improved: bool,
) -> dict[str, Any]:
    checks = {
        "spatial_fwhm_increase": percent_change(
            d0["spatial_fwhm_mm"], h0["spatial_fwhm_mm"]
        )
        > thresholds["max_spatial_fwhm_increase_fraction"],
        "edge_sharpness_loss": percent_change(
            d0["edge_sharpness_normalized"], h0["edge_sharpness_normalized"]
        )
        < -thresholds["max_edge_sharpness_loss_fraction"],
        "temporal_sd_loss": percent_change(
            d0["temporal_sd_median"], h0["temporal_sd_median"]
        )
        < -thresholds["max_temporal_sd_loss_fraction"],
        "tsnr_loss": percent_change(d0["tsnr_median"], h0["tsnr_median"])
        < -thresholds["max_tsnr_loss_fraction"],
        "effective_dof_loss": percent_change(
            d0["effective_temporal_dof"], h0["effective_temporal_dof"]
        )
        < -thresholds["max_effective_dof_loss_fraction"],
        "gm_variance_loss": percent_change(
            d0["gm_bold_variance"], h0["gm_bold_variance"]
        )
        < -thresholds["max_gm_variance_loss_fraction"],
        "excess_censored_frames": d0["failed_or_censored_fraction"]
        > thresholds["max_failed_or_censored_fraction"],
    }
    triggered = [name for name, value in checks.items() if value]
    return {
        "checks": checks,
        "triggered": triggered,
        "contamination_improved": bool(contamination_improved),
        "likely_smoothing_or_signal_loss_false_win": bool(
            contamination_improved and triggered
        ),
        "status": "PASS" if not triggered else "WARN",
    }


def efficiency_metrics(
    hcp_motion_seconds: float,
    dynamic_seconds: float,
    hcp_gpu_hours: float,
    dynamic_gpu_hours: float,
) -> dict[str, float | None]:
    if hcp_motion_seconds <= 0 or dynamic_seconds < 0:
        raise MetricError("runtime values are invalid")
    time_ratio = float(dynamic_seconds / hcp_motion_seconds)
    gpu_ratio = (
        None
        if hcp_gpu_hours <= 0
        else float(dynamic_gpu_hours / hcp_gpu_hours)
    )
    return {
        "E_time": time_ratio,
        "E_GPU": gpu_ratio,
    }
