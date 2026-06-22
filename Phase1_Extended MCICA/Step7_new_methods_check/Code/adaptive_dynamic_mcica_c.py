from __future__ import annotations

from dynamic_motion_utils import DynamicSmootherConfig, QuadraticTerms, smooth_trajectory


def run_method_c(
    quadratic_terms: QuadraticTerms,
    rotation_voxel_scale: float,
    cfg: DynamicSmootherConfig | None = None,
) -> dict[str, object]:
    """MCICA candidate-pool seeded temporal smoother.

    This is the defensible transform-space formulation: MCICA is used only to
    choose a raw candidate transform seed. The dynamic solve then matches A.
    """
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
    result["method"] = "adaptive_dynamic_mcica_C_candidate_pool"
    result["seed_source"] = "baseline_mcica_liao_raw_candidate_pool_nearest_to_pca_reconstruction"
    result["mcica_usage"] = "MCICA proposal only; no dense image mixing in the final Method C output"
    return result
