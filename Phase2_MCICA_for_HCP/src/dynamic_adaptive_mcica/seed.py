from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .transforms import apply_transform_from_array


@dataclass
class DirectRefineConfig:
    """Phase-1 Adaptive Direct Refine configuration.

    This is the seed estimator used by Step 7 Method B. Translations are in
    voxels and rotations are Euler degrees under the legacy Rz @ Ry @ Rx
    convention.
    """

    maxiter: int = 40
    bound_translation: float = 5.0
    bound_rotation: float = 5.0
    reconstruction_order: int = 3
    revert_on_worse: bool = True
    normalize_mse: bool = False


def _masked_mse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    roi = np.asarray(mask, dtype=bool)
    delta = np.asarray(a, dtype=np.float64)[roi] - np.asarray(b, dtype=np.float64)[roi]
    return float(np.mean(delta * delta))


def run_direct_theta_refine(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    init_params: np.ndarray,
    mask: np.ndarray,
    cfg: DirectRefineConfig | None = None,
) -> dict[str, object]:
    """Refine one six-parameter rigid seed against the reference mean.

    This preserves the deployable, non-activation-aware Step 5 seed behavior
    needed by Method B. It deliberately does not expose the synthetic-only
    activation-aware diagnostic terms.
    """

    cfg = cfg or DirectRefineConfig()
    reference_mean = np.mean(np.asarray(reference_volumes, dtype=np.float32), axis=0)
    roi = np.asarray(mask, dtype=bool)
    scale = float(np.var(reference_mean[roi])) if cfg.normalize_mse else 1.0
    scale = max(scale, 1e-8)
    initial = np.asarray(init_params, dtype=np.float64).reshape(6)
    bounds = [
        (-cfg.bound_translation, cfg.bound_translation),
        (-cfg.bound_translation, cfg.bound_translation),
        (-cfg.bound_translation, cfg.bound_translation),
        (-cfg.bound_rotation, cfg.bound_rotation),
        (-cfg.bound_rotation, cfg.bound_rotation),
        (-cfg.bound_rotation, cfg.bound_rotation),
    ]

    def loss(theta: np.ndarray) -> float:
        corrected = apply_transform_from_array(
            np.asarray(corrupted_volume, dtype=np.float32),
            np.asarray(theta, dtype=np.float32),
            order=cfg.reconstruction_order,
        )
        return _masked_mse(corrected, reference_mean, roi) / scale

    initial_loss = loss(initial)
    try:
        result = minimize(
            loss,
            initial,
            method="Powell",
            bounds=bounds,
            options={"maxiter": int(cfg.maxiter), "disp": False},
        )
        params = np.asarray(result.x, dtype=np.float32)
        final_loss = float(result.fun)
        success = bool(result.success)
    except Exception:
        params = initial.astype(np.float32)
        final_loss = initial_loss
        success = False

    if cfg.revert_on_worse and final_loss > initial_loss:
        params = initial.astype(np.float32)
        final_loss = initial_loss
        success = False

    return {
        "estimated_params": params,
        "initial_loss": float(initial_loss),
        "final_loss": float(final_loss),
        "success": success,
    }


def refine_seed_trajectory(
    corrupted_4d: np.ndarray,
    reference_volumes: np.ndarray,
    initial_params: np.ndarray,
    mask: np.ndarray,
    cfg: DirectRefineConfig | None = None,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    """Run Adaptive Direct Refine independently for every time point."""

    data = np.asarray(corrupted_4d, dtype=np.float32)
    initial = np.asarray(initial_params, dtype=np.float32).reshape(data.shape[0], 6)
    records = [
        run_direct_theta_refine(data[index], reference_volumes, initial[index], mask, cfg)
        for index in range(data.shape[0])
    ]
    return (
        np.stack([np.asarray(record["estimated_params"]) for record in records]).astype(np.float32),
        records,
    )

