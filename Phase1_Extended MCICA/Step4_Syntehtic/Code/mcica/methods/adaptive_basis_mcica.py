from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..objective import CEMConfig, mcica_entropy_score, optimize_weights_cem_with_trace
from ..synthetic import build_adaptive_basis
from ..transforms import apply_transform_from_array
from .baseline_mcica_liao import BaselineMCICALiaoConfig, build_liao_dense_pca_basis


@dataclass
class AdaptiveBasisConfig:
    n_coarse: int = 20
    top_k: int = 4
    local_per_center: int = 4
    coarse_t_range: tuple[float, float] = (-3.0, 3.0)
    coarse_r_range: tuple[float, float] = (-3.0, 3.0)
    local_t_sigma: float = 0.5
    local_r_sigma: float = 0.5
    topk_sparsify: int = 4
    reconstruction_mode: str = "param_transform"  # weighted_sum | param_transform | hybrid
    hybrid_alpha: float = 0.15
    reconstruction_order: int = 3
    basis_mode: str = "legacy"  # legacy | liao_dense_pca | oracle_included_diagnostic


def _sparsify_weights(p: np.ndarray, top_k: int) -> np.ndarray:
    pp = np.asarray(p, dtype=np.float32).reshape(-1)
    k = int(max(0, top_k))
    if k <= 0 or k >= pp.size:
        s = float(np.sum(pp) + 1e-8)
        return (pp / s).astype(np.float32)
    keep = np.argpartition(pp, -k)[-k:]
    out = np.zeros_like(pp, dtype=np.float32)
    out[keep] = pp[keep]
    s = float(np.sum(out) + 1e-8)
    out /= s
    return out.astype(np.float32)


def run_adaptive_basis_mcica(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    voxel_idx: np.ndarray,
    rng: np.random.Generator,
    basis_cfg: AdaptiveBasisConfig,
    cem_config: CEMConfig | None = None,
) -> Dict:
    basis_mode = str(getattr(basis_cfg, "basis_mode", "legacy")).strip().lower()
    basis_meta: dict = {"basis_mode": basis_mode}
    if basis_mode in {"liao_dense_pca", "oracle_included_diagnostic"}:
        liao_cfg = BaselineMCICALiaoConfig(
            pca_min_components=max(4, min(20, int(basis_cfg.n_coarse))),
            pca_max_components=max(8, int(basis_cfg.n_coarse) + int(basis_cfg.top_k) * int(basis_cfg.local_per_center)),
            pca_max_voxels=25000,
            include_oracle_candidate=(basis_mode == "oracle_included_diagnostic"),
            interpolation_order=int(basis_cfg.reconstruction_order),
            method_name="adaptive_static_liao_basis_diagnostic",
        )
        pca = build_liao_dense_pca_basis(
            corrupted_volume=corrupted_volume,
            reference_volumes=reference_volumes,
            rng=rng,
            cfg=liao_cfg,
            mask_or_idx=voxel_idx,
        )
        mean_pool = np.asarray(pca["mean_pool"], dtype=np.float32)
        comps = np.asarray(pca["components"], dtype=np.float32)
        basis_matrix = (mean_pool[None, :] + comps).astype(np.float32)
        basis_params = np.zeros((basis_matrix.shape[0], 6), dtype=np.float32)
        basis_meta.update(
            {
                "n_pool": int(pca["n_pool"]),
                "n_pca_components": int(pca["n_pca_components"]),
                "pca_variance_explained": float(pca["pca_variance_explained"]),
                "basis_source": str(pca["basis_source"]),
                "basis_transform_direction": str(pca["basis_transform_direction"]),
                "diagnostic_note": "PCA eigenimage rows are used as weighted-sum candidates; estimated transform parameters are not physical.",
            }
        )
    else:
        basis_params, basis_matrix = build_adaptive_basis(
            corrupted_volume=corrupted_volume,
            reference_volumes=reference_volumes,
            rng=rng,
            n_coarse=basis_cfg.n_coarse,
            top_k=basis_cfg.top_k,
            local_per_center=basis_cfg.local_per_center,
            coarse_t_range=basis_cfg.coarse_t_range,
            coarse_r_range=basis_cfg.coarse_r_range,
            local_t_sigma=basis_cfg.local_t_sigma,
            local_r_sigma=basis_cfg.local_r_sigma,
        )

    ref_sub = reference_volumes.reshape(reference_volumes.shape[0], -1)[:, voxel_idx]
    b_sub = basis_matrix[:, voxel_idx]

    def score_fn(p: np.ndarray) -> float:
        x = p @ b_sub
        return mcica_entropy_score(x, ref_sub)

    p_hat, best_score, best_trace, mean_trace = optimize_weights_cem_with_trace(
        score_fn=score_fn,
        n_basis=basis_matrix.shape[0],
        rng=rng,
        config=cem_config,
    )

    p_hat = _sparsify_weights(p_hat, basis_cfg.topk_sparsify)
    est_params = (p_hat @ basis_params).astype(np.float32)
    corrected_weighted = (p_hat @ basis_matrix).reshape(corrupted_volume.shape).astype(np.float32)
    corrected_param = apply_transform_from_array(
        corrupted_volume,
        est_params,
        order=int(basis_cfg.reconstruction_order),
    ).astype(np.float32)

    mode = str(basis_cfg.reconstruction_mode).strip().lower()
    if basis_mode != "legacy":
        mode = "weighted_sum"
    if mode == "weighted_sum":
        corrected = corrected_weighted
    elif mode == "hybrid":
        a = float(np.clip(basis_cfg.hybrid_alpha, 0.0, 1.0))
        corrected = ((1.0 - a) * corrected_param + a * corrected_weighted).astype(np.float32)
    else:
        corrected = corrected_param

    return {
        "method": "adaptive_basis_mcica",
        "corrected_volume": corrected,
        "p_hat": p_hat,
        "basis_params": basis_params,
        "estimated_params": est_params,
        "objective": float(best_score),
        "n_basis": int(basis_matrix.shape[0]),
        "optimization_meta": {
            "objective_trace": [float(x) for x in best_trace],
            "population_mean_objective_trace": [float(x) for x in mean_trace],
            **basis_meta,
        },
        "reconstruction_meta": {
            "mode": mode,
            "topk_sparsify": int(basis_cfg.topk_sparsify),
        },
    }
