from __future__ import annotations

import numpy as np

from dynamic_motion_utils import DynamicSmootherConfig, QuadraticTerms, smooth_trajectory


def confidence_lambdas(
    seed_ref_loss: np.ndarray,
    *,
    velocity_base: float = 0.05,
    acceleration_base: float = 0.02,
    velocity_clip: tuple[float, float] = (0.005, 0.15),
    acceleration_clip: tuple[float, float] = (0.002, 0.08),
) -> dict[str, np.ndarray]:
    q = np.asarray(seed_ref_loss, dtype=np.float64).reshape(-1)
    finite = np.isfinite(q)
    if not np.any(finite):
        q_norm = np.ones_like(q, dtype=np.float64)
    else:
        lo = float(np.min(q[finite]))
        hi = float(np.max(q[finite]))
        if hi - lo <= 1e-12:
            q_norm = np.ones_like(q, dtype=np.float64)
        else:
            q_norm = (q - lo) / (hi - lo)
            q_norm = np.where(np.isfinite(q_norm), q_norm, 1.0)
    lv = np.clip(float(velocity_base) * q_norm, float(velocity_clip[0]), float(velocity_clip[1]))
    la = np.clip(float(acceleration_base) * q_norm, float(acceleration_clip[0]), float(acceleration_clip[1]))
    return {
        "q_badness": q,
        "q_normalized": q_norm.astype(np.float64),
        "lambda_velocity": lv.astype(np.float64),
        "lambda_acceleration": la.astype(np.float64),
    }


def run_method_b(
    quadratic_terms: QuadraticTerms,
    rotation_voxel_scale: float,
    cfg: DynamicSmootherConfig | None = None,
) -> dict[str, object]:
    """Confidence-adaptive trajectory smoothing seeded by adaptive direct refine."""
    cfg = cfg or DynamicSmootherConfig(
        lambda_seed=0.1,
        lambda_velocity=0.05,
        lambda_acceleration=0.02,
        huber_delta=1.0,
    )
    schedule = confidence_lambdas(
        quadratic_terms.seed_ref_loss,
        velocity_base=float(cfg.lambda_velocity),
        acceleration_base=float(cfg.lambda_acceleration),
    )
    result = smooth_trajectory(
        quadratic_terms,
        rotation_voxel_scale,
        cfg,
        lambda_velocity=schedule["lambda_velocity"],
        lambda_acceleration=schedule["lambda_acceleration"],
    )
    result.update(schedule)
    result["method"] = "adaptive_dynamic_mcica_B_confidence_adaptive"
    result["seed_source"] = "adaptive_direct_refine_liao_seed"
    result["confidence_rule"] = "min-max normalized seed L_ref badness; poor seed fit receives stronger temporal regularization"
    return result
