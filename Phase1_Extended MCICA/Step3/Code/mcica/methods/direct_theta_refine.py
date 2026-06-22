from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.optimize import minimize

from ..metrics import mse
from ..transforms import apply_transform_from_array


@dataclass
class DirectRefineConfig:
    steps: int = 40
    maxiter: int = 40
    image_weight: float = 1.0
    bound_translation: float = 5.0
    bound_rotation: float = 5.0
    reconstruction_order: int = 3
    revert_on_worse: bool = True
    ncc_weight: float = 0.0
    mi_weight: float = 0.0
    activation_weight: float = 0.0
    normalize_mse: bool = False
    mi_bins: int = 48


def run_direct_theta_refine(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    init_params: np.ndarray,
    mask: np.ndarray,
    cfg: DirectRefineConfig | None = None,
    method_name: str = "adaptive_direct_refine",
    activation_mask: np.ndarray | None = None,
    activation_anchor_volume: np.ndarray | None = None,
) -> Dict:
    cfg = cfg or DirectRefineConfig()
    ref_mean = np.mean(reference_volumes, axis=0).astype(np.float32)
    mm = np.asarray(mask, dtype=bool)
    activation_mm = np.asarray(activation_mask, dtype=bool) & mm if activation_mask is not None else None
    anchor = np.asarray(activation_anchor_volume, dtype=np.float32) if activation_anchor_volume is not None else np.asarray(corrupted_volume, dtype=np.float32)
    mse_scale = float(np.var(ref_mean[mm])) if bool(cfg.normalize_mse) and np.any(mm) else 1.0
    mse_scale = max(mse_scale, 1e-8)
    init = np.asarray(init_params, dtype=np.float64).reshape(6)
    bounds = [
        (-float(cfg.bound_translation), float(cfg.bound_translation)),
        (-float(cfg.bound_translation), float(cfg.bound_translation)),
        (-float(cfg.bound_translation), float(cfg.bound_translation)),
        (-float(cfg.bound_rotation), float(cfg.bound_rotation)),
        (-float(cfg.bound_rotation), float(cfg.bound_rotation)),
        (-float(cfg.bound_rotation), float(cfg.bound_rotation)),
    ]

    def _ncc(a: np.ndarray, b: np.ndarray, roi: np.ndarray) -> float:
        if not np.any(roi):
            return 0.0
        av = np.asarray(a[roi], dtype=np.float64)
        bv = np.asarray(b[roi], dtype=np.float64)
        av -= float(np.mean(av))
        bv -= float(np.mean(bv))
        denom = float(np.sqrt(np.sum(av * av) * np.sum(bv * bv)))
        if denom <= 1e-12:
            return 0.0
        return float(np.clip(np.sum(av * bv) / denom, -1.0, 1.0))

    def _mi(a: np.ndarray, b: np.ndarray, roi: np.ndarray) -> float:
        if not np.any(roi):
            return 0.0
        av = np.asarray(a[roi], dtype=np.float64)
        bv = np.asarray(b[roi], dtype=np.float64)
        finite = np.isfinite(av) & np.isfinite(bv)
        if int(np.count_nonzero(finite)) < 2:
            return 0.0
        av = av[finite]
        bv = bv[finite]
        bins = int(max(8, cfg.mi_bins))
        hist, _, _ = np.histogram2d(av, bv, bins=bins)
        total = float(np.sum(hist))
        if total <= 0.0:
            return 0.0
        pxy = hist / total
        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)
        nz = pxy > 0.0
        denom = px[:, None] * py[None, :]
        return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(denom[nz], 1e-12))))

    def loss(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float32)
        th[:3] = np.clip(th[:3], -float(cfg.bound_translation), float(cfg.bound_translation))
        th[3:] = np.clip(th[3:], -float(cfg.bound_rotation), float(cfg.bound_rotation))
        vol = apply_transform_from_array(corrupted_volume, th, order=int(cfg.reconstruction_order))
        value = float(cfg.image_weight) * mse(vol, ref_mean, mask=mm) / mse_scale
        if float(cfg.ncc_weight) != 0.0:
            value -= float(cfg.ncc_weight) * _ncc(vol, ref_mean, mm)
        if float(cfg.mi_weight) != 0.0:
            value -= float(cfg.mi_weight) * _mi(vol, ref_mean, mm)
        if float(cfg.activation_weight) != 0.0 and activation_mm is not None and np.any(activation_mm):
            value -= float(cfg.activation_weight) * _ncc(vol, anchor, activation_mm)
        return float(value)

    init_loss = loss(init)
    if int(cfg.maxiter) <= 2:
        # Debug/smoke mode: bounded coordinate search avoids Powell's many
        # interpolation-heavy evaluations on full fMRI volumes.
        candidates = [init.astype(np.float64)]
        step = np.array([0.05, 0.05, 0.05, 0.1, 0.1, 0.1], dtype=np.float64)
        for i in range(6):
            for sign in (-1.0, 1.0):
                c = init.copy()
                c[i] += sign * step[i]
                lo, hi = bounds[i]
                c[i] = np.clip(c[i], lo, hi)
                candidates.append(c)
        vals = np.array([loss(c) for c in candidates], dtype=np.float64)
        best_i = int(np.argmin(vals))
        theta = candidates[best_i].astype(np.float32)
        final_loss = float(vals[best_i])
        success = final_loss <= init_loss
    else:
        try:
            res = minimize(loss, init, method="Powell", bounds=bounds, options={"maxiter": int(cfg.maxiter), "disp": False})
            theta = np.asarray(res.x, dtype=np.float32)
            final_loss = float(res.fun)
            success = bool(res.success)
        except Exception:
            theta = init.astype(np.float32)
            final_loss = init_loss
            success = False
    if bool(cfg.revert_on_worse) and final_loss > init_loss:
        theta = init.astype(np.float32)
        final_loss = init_loss
        success = False
    corrected = apply_transform_from_array(corrupted_volume, theta, order=int(cfg.reconstruction_order)).astype(np.float32)
    return {
        "method": method_name,
        "corrected_volume": corrected,
        "estimated_params": theta.astype(np.float32),
        "objective": -float(final_loss),
        "n_basis": 1,
        "optimization_meta": {
            "init_loss": float(init_loss),
            "final_loss": float(final_loss),
            "success": bool(success),
            "mode": "coordinate_search_masked_mse" if int(cfg.maxiter) <= 2 else "powell_masked_mse",
            "ncc_weight": float(cfg.ncc_weight),
            "mi_weight": float(cfg.mi_weight),
            "activation_weight": float(cfg.activation_weight),
            "normalize_mse": bool(cfg.normalize_mse),
        },
    }
