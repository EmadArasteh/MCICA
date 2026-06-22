from __future__ import annotations

import numpy as np

from dynamic_motion_utils import DynamicSmootherConfig, QuadraticTerms, smooth_trajectory


def run_method_a(
    quadratic_terms: QuadraticTerms,
    rotation_voxel_scale: float,
    cfg: DynamicSmootherConfig | None = None,
) -> dict[str, object]:
    """Fixed-weight trajectory smoothing seeded by adaptive direct refine."""
    cfg = cfg or DynamicSmootherConfig(
        lambda_seed=0.1,
        lambda_velocity=0.05,
        lambda_acceleration=0.02,
        huber_delta=1.0,
    )
    result = smooth_trajectory(
        quadratic_terms,
        rotation_voxel_scale,
        cfg,
        lambda_velocity=float(cfg.lambda_velocity),
        lambda_acceleration=float(cfg.lambda_acceleration),
    )
    result["method"] = "adaptive_dynamic_mcica_A_fixed_weight"
    result["seed_source"] = "adaptive_direct_refine_liao_seed"
    return result


def run_lambda0_control(seed_params: np.ndarray, rotation_voxel_scale: float) -> dict[str, object]:
    """Pure per-frame seed control: no temporal smoothing and no data re-solve."""
    seeds = np.asarray(seed_params, dtype=np.float32).reshape(-1, 6)
    return {
        "method": "lambda0_control_direct_seed",
        "seed_source": "adaptive_direct_refine_liao_seed",
        "params": seeds,
        "lambda_velocity": np.zeros(seeds.shape[0], dtype=np.float64),
        "lambda_acceleration": np.zeros(seeds.shape[0], dtype=np.float64),
        "rotation_voxel_scale": float(rotation_voxel_scale),
        "iterations": 0,
    }
