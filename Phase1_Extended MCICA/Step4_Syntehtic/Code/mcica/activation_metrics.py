from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import ndimage


def _binary_dilate_mask(mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    """3D binary dilation with connectivity-1 structure (face neighbors)."""
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return m
    structure = ndimage.generate_binary_structure(3, 1)
    return ndimage.binary_dilation(m, structure=structure, iterations=int(iterations))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[ok]
    bb = bb[ok]
    if aa.size < 3:
        return 0.0
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if den < 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / den)


def _prepared_regressor(h: np.ndarray) -> np.ndarray:
    hh = np.asarray(h, dtype=np.float64).reshape(-1)
    if hh.size == 0:
        raise ValueError("Task regressor `h` is empty.")
    hh = hh - float(np.mean(hh))
    return hh


def glm_beta_map(vol4d: np.ndarray, h: np.ndarray) -> np.ndarray:
    vol = np.asarray(vol4d, dtype=np.float64)
    if vol.ndim != 4:
        raise ValueError(f"`vol4d` must be T x X x Y x Z, got shape {vol.shape}.")
    hh = _prepared_regressor(h)
    if vol.shape[0] != hh.shape[0]:
        raise ValueError(f"Time axis mismatch: vol4d has {vol.shape[0]} frames but h has {hh.shape[0]} samples.")
    y = vol.reshape(vol.shape[0], -1)
    x = np.column_stack([hh, np.ones(hh.shape[0], dtype=np.float64)])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta[0].reshape(vol.shape[1:]).astype(np.float32)


def activation_beta_maps(
    corrected_4d: np.ndarray,
    clean_4d: np.ndarray,
    activation_4d: np.ndarray,
    h: np.ndarray,
) -> Dict[str, np.ndarray]:
    corr = np.asarray(corrected_4d, dtype=np.float32)
    clean = np.asarray(clean_4d, dtype=np.float32)
    true_a = np.asarray(activation_4d, dtype=np.float32)
    if corr.shape != clean.shape or corr.shape != true_a.shape:
        raise ValueError(
            "Activation beta maps require corrected, clean, and activation arrays to share the same T x X x Y x Z shape. "
            f"Got corrected={corr.shape}, clean={clean.shape}, activation={true_a.shape}."
        )
    recovered = corr - clean
    beta_hat = glm_beta_map(recovered, h)
    beta_true = glm_beta_map(true_a, h)
    return {
        "recovered_activation": recovered.astype(np.float32),
        "beta_hat": beta_hat.astype(np.float32),
        "beta_true": beta_true.astype(np.float32),
        "h_centered": _prepared_regressor(h).astype(np.float32),
    }


def activation_metric_diagnostics(
    corrected_4d: np.ndarray,
    clean_4d: np.ndarray,
    activation_4d: np.ndarray,
    h: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
) -> Dict[str, float | int | bool | str]:
    corr = np.asarray(corrected_4d, dtype=np.float32)
    clean = np.asarray(clean_4d, dtype=np.float32)
    true_a = np.asarray(activation_4d, dtype=np.float32)
    mm = np.asarray(mask, dtype=bool)
    cl_raw = np.asarray(cluster_mask, dtype=bool)
    cl = cl_raw & mm
    beta_payload = activation_beta_maps(corr, clean, true_a, h)
    beta_hat = beta_payload["beta_hat"]
    beta_true = beta_payload["beta_true"]
    hh = np.asarray(h, dtype=np.float64).reshape(-1)
    hh_centered = _prepared_regressor(h)
    masked_true = beta_true[mm]
    masked_hat = beta_hat[mm]
    return {
        "glm_input": "recovered_activation_component",
        "corrected_clean_shape_match": bool(corr.shape == clean.shape),
        "corrected_activation_shape_match": bool(corr.shape == true_a.shape),
        "beta_grid_shape_match": bool(beta_hat.shape == beta_true.shape == mm.shape == cl_raw.shape),
        "cluster_within_mask": bool(np.count_nonzero(cl_raw & ~mm) == 0),
        "same_mask_used_for_true_and_recovered_beta": True,
        "mask_voxels": int(np.count_nonzero(mm)),
        "cluster_voxels": int(np.count_nonzero(cl)),
        "outside_cluster_voxels": int(np.count_nonzero(mm & ~cl)),
        "nan_beta_hat_masked": int(np.count_nonzero(~np.isfinite(masked_hat))),
        "nan_beta_true_masked": int(np.count_nonzero(~np.isfinite(masked_true))),
        "zero_var_beta_hat_masked": bool(np.nanstd(masked_hat) < 1e-12) if masked_hat.size else True,
        "zero_var_beta_true_masked": bool(np.nanstd(masked_true) < 1e-12) if masked_true.size else True,
        "h_length": int(hh.shape[0]),
        "h_mean_raw": float(np.mean(hh)) if hh.size else float("nan"),
        "h_std_raw": float(np.std(hh)) if hh.size else float("nan"),
        "h_mean_centered": float(np.mean(hh_centered)) if hh_centered.size else float("nan"),
        "h_std_centered": float(np.std(hh_centered)) if hh_centered.size else float("nan"),
    }


def centroid(mask_or_weights: np.ndarray) -> np.ndarray:
    w = np.asarray(mask_or_weights, dtype=np.float64)
    w = np.where(np.isfinite(w), np.maximum(w, 0.0), 0.0)
    if float(np.sum(w)) <= 1e-12:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    coords = np.indices(w.shape, dtype=np.float64)
    s = float(np.sum(w))
    return np.array([float(np.sum(coords[i] * w) / s) for i in range(3)], dtype=np.float64)


def activation_preservation_metrics(
    corrected_4d: np.ndarray,
    clean_4d: np.ndarray,
    activation_4d: np.ndarray,
    h: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
) -> Dict[str, float]:
    """
    All beta maps share the same XYZ grid as corrected_4d.

    `glm_beta_map(recovered, h)` fits a single task regressor plus intercept at each voxel over time;
    recovered = corrected - clean is the estimated activation component.

    Dice uses *asymmetric* thresholds: 0.5 * max(cluster true beta) vs 0.5 * max(full-mask estimated beta),
    so it can sit near zero when maps are diffuse or thresholds misalign; see report text.
    """
    corr = np.asarray(corrected_4d, dtype=np.float32)
    clean = np.asarray(clean_4d, dtype=np.float32)
    true_a = np.asarray(activation_4d, dtype=np.float32)
    mm = np.asarray(mask, dtype=bool)
    cl = np.asarray(cluster_mask, dtype=bool) & mm
    beta_payload = activation_beta_maps(corr, clean, true_a, h)
    recovered = beta_payload["recovered_activation"]
    beta_hat = beta_payload["beta_hat"]
    beta_true = beta_payload["beta_true"]
    beta_hat_m = beta_hat[mm]
    beta_true_m = beta_true[mm]
    map_corr = _safe_corr(beta_hat_m, beta_true_m)
    map_corr_cluster = _safe_corr(beta_hat[cl], beta_true[cl]) if np.any(cl) else 0.0
    dil_roi = _binary_dilate_mask(cl, iterations=2) & mm
    map_corr_dilated = _safe_corr(beta_hat[dil_roi], beta_true[dil_roi]) if np.any(dil_roi) else 0.0

    thr_true = 0.5 * float(np.max(beta_true[cl])) if np.any(cl) else 0.5 * float(np.max(beta_true_m))
    thr_hat = 0.5 * float(np.max(beta_hat[mm])) if np.any(mm) else 0.0
    true_bin = (beta_true >= thr_true) & mm
    hat_bin = (beta_hat >= thr_hat) & mm
    denom = int(np.count_nonzero(true_bin) + np.count_nonzero(hat_bin))
    dice = float(2 * np.count_nonzero(true_bin & hat_bin) / denom) if denom > 0 else 0.0

    c_true = centroid(np.maximum(beta_true, 0.0) * true_bin)
    c_hat = centroid(np.maximum(beta_hat, 0.0) * hat_bin)
    centroid_err = float(np.linalg.norm(c_true - c_hat)) if np.all(np.isfinite(c_true)) and np.all(np.isfinite(c_hat)) else float("nan")

    true_mass = float(np.sum(np.abs(beta_true[cl]))) + 1e-8
    retained = float(np.sum(beta_hat[cl]) / true_mass) if np.any(cl) else 0.0
    outside = mm & ~cl
    false_out = float(np.sum(np.abs(beta_hat[outside])) / true_mass) if np.any(cl) else 0.0
    n_out = int(np.count_nonzero(outside))
    mean_abs_hat_outside = float(np.mean(np.abs(beta_hat[outside]))) if n_out > 0 else 0.0
    mean_abs_true_cluster = float(np.mean(np.abs(beta_true[cl]))) if np.any(cl) else 1e-8
    false_outside_mean_norm = float(mean_abs_hat_outside / (mean_abs_true_cluster + 1e-8))
    beta_att = float(np.mean(beta_hat[cl]) / (np.mean(beta_true[cl]) + 1e-8)) if np.any(cl) else 0.0

    center_idx = tuple(np.round(c_true).astype(int)) if np.all(np.isfinite(c_true)) else tuple(np.array(corr.shape[1:]) // 2)
    center_idx = tuple(int(np.clip(center_idx[i], 0, corr.shape[i + 1] - 1)) for i in range(3))
    temporal_corr = _safe_corr(recovered[(slice(None),) + center_idx], h)

    return {
        "activation_map_corr": map_corr,
        "activation_map_corr_cluster": map_corr_cluster,
        "activation_map_corr_dilated": map_corr_dilated,
        "activation_dice": dice,
        "activation_centroid_error": centroid_err,
        "activation_percent_retained": retained,
        "false_activation_outside_cluster": false_out,
        "false_activation_outside_cluster_mean_norm": false_outside_mean_norm,
        "beta_attenuation": beta_att,
        "temporal_corr_centroid": temporal_corr,
        "true_cluster_voxels": int(np.count_nonzero(cl)),
        "n_brain_voxels_masked": int(np.count_nonzero(mm)),
        "n_outside_cluster_voxels": int(n_out),
    }
