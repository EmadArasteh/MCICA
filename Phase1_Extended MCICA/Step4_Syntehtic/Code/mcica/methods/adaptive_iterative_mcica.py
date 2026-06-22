from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..objective import CEMConfig, mcica_entropy_score, optimize_weights_cem_with_trace
from ..transforms import apply_transform_from_array
from .adaptive_basis_mcica import _sparsify_weights
from .direct_theta_refine import DirectRefineConfig, run_direct_theta_refine


@dataclass
class AdaptiveIterativeConfig:
    rounds: int = 4
    candidates_per_round: int = 24
    n_elite: int = 6
    global_fraction: float = 0.15
    carryover: int = 4
    t_range: tuple[float, float] = (-3.0, 3.0)
    r_range: tuple[float, float] = (-3.0, 3.0)
    sigma_translation: float = 0.8
    sigma_rotation: float = 0.8
    sigma_floor_translation: float = 0.05
    sigma_floor_rotation: float = 0.05
    topk_sparsify: int = 4
    reconstruction_order: int = 3
    basis_mode: str = "legacy"  # legacy; liao_dense_pca/oracle_included_diagnostic are handled by static/ablation scripts


def _sample_broad(rng: np.random.Generator, n: int, cfg: AdaptiveIterativeConfig) -> np.ndarray:
    t = rng.uniform(float(cfg.t_range[0]), float(cfg.t_range[1]), size=(n, 3))
    r = rng.uniform(float(cfg.r_range[0]), float(cfg.r_range[1]), size=(n, 3))
    return np.concatenate([t, r], axis=1).astype(np.float32)


def _basis(corrupted_volume: np.ndarray, params: np.ndarray, order: int) -> np.ndarray:
    return np.stack([apply_transform_from_array(corrupted_volume, p, order=order).reshape(-1) for p in params], axis=0).astype(np.float32)


def run_adaptive_iterative_mcica(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    voxel_idx: np.ndarray,
    rng: np.random.Generator,
    cfg: AdaptiveIterativeConfig | None = None,
    cem_config: CEMConfig | None = None,
    method_name: str = "adaptive_iterative",
    seed_params: np.ndarray | None = None,
) -> Dict:
    cfg = cfg or AdaptiveIterativeConfig()
    cem = cem_config or CEMConfig()
    n = int(max(4, cfg.candidates_per_round))
    seed = np.asarray(seed_params, dtype=np.float32).reshape(1, 6) if seed_params is not None else np.zeros((1, 6), dtype=np.float32)
    seed[:, :3] = np.clip(seed[:, :3], float(cfg.t_range[0]), float(cfg.t_range[1]))
    seed[:, 3:] = np.clip(seed[:, 3:], float(cfg.r_range[0]), float(cfg.r_range[1]))
    params = _sample_broad(rng, n - 1, cfg)
    params = np.concatenate([seed, params], axis=0)
    ref_sub = reference_volumes.reshape(reference_volumes.shape[0], -1)[:, voxel_idx]

    best_score = -1e30
    best_p = None
    best_params = params
    rounds_meta: list[dict] = []
    best_trace_all: list[float] = []

    sigma = np.array([cfg.sigma_translation] * 3 + [cfg.sigma_rotation] * 3, dtype=np.float32)
    floor = np.array([cfg.sigma_floor_translation] * 3 + [cfg.sigma_floor_rotation] * 3, dtype=np.float32)
    for rr in range(int(max(1, cfg.rounds))):
        basis_matrix = _basis(corrupted_volume, params, order=int(cfg.reconstruction_order))
        b_sub = basis_matrix[:, voxel_idx]

        def score_fn(p: np.ndarray) -> float:
            return mcica_entropy_score(p @ b_sub, ref_sub)

        p_hat, score, best_trace, mean_trace = optimize_weights_cem_with_trace(
            score_fn=score_fn,
            n_basis=basis_matrix.shape[0],
            rng=rng,
            config=cem,
        )
        best_trace_all.extend([float(x) for x in best_trace])
        if float(score) > best_score:
            best_score = float(score)
            best_p = p_hat.copy()
            best_params = params.copy()

        importance = np.asarray(p_hat, dtype=np.float64)
        elite_k = int(max(1, min(cfg.n_elite, len(importance))))
        elite_idx = np.argsort(importance)[-elite_k:]
        weights = importance[elite_idx]
        weights = weights / (float(np.sum(weights)) + 1e-8)
        elite_params = params[elite_idx]
        mu = np.sum(elite_params * weights[:, None], axis=0)
        centered = elite_params - mu[None, :]
        cov_diag = np.sqrt(np.sum((centered * centered) * weights[:, None], axis=0) + floor * floor)
        sigma = np.maximum(0.7 * cov_diag + 0.3 * sigma, floor)
        rounds_meta.append(
            {
                "round": int(rr),
                "params": params.astype(np.float32),
                "mean": mu.astype(np.float32),
                "sigma": sigma.astype(np.float32),
                "best_score": float(score),
                "mean_trace": [float(x) for x in mean_trace],
                "elite_weight_concentration": float(np.sum(weights * weights)),
                "elite_weights": weights.astype(np.float32),
                "elite_indices": elite_idx.astype(np.int32),
            }
        )

        if rr == int(max(1, cfg.rounds)) - 1:
            break
        n_global = int(round(n * float(cfg.global_fraction)))
        n_carry = int(max(0, min(cfg.carryover, n - 1)))
        n_local = max(1, n - n_global - n_carry)
        local = rng.normal(mu[None, :], sigma[None, :], size=(n_local, 6)).astype(np.float32)
        local[:, :3] = np.clip(local[:, :3], float(cfg.t_range[0]), float(cfg.t_range[1]))
        local[:, 3:] = np.clip(local[:, 3:], float(cfg.r_range[0]), float(cfg.r_range[1]))
        global_p = _sample_broad(rng, n_global, cfg) if n_global > 0 else np.empty((0, 6), dtype=np.float32)
        carry = params[np.argsort(importance)[-n_carry:]] if n_carry > 0 else np.empty((0, 6), dtype=np.float32)
        params = np.concatenate([np.zeros((1, 6), dtype=np.float32), carry, local, global_p], axis=0)
        params = np.unique(np.round(params, 5), axis=0).astype(np.float32)
        while params.shape[0] < n:
            params = np.concatenate([params, _sample_broad(rng, 1, cfg)], axis=0)
        params = params[:n]

    if best_p is None:
        best_p = np.ones(best_params.shape[0], dtype=np.float32) / float(best_params.shape[0])
    p_sparse = _sparsify_weights(best_p, int(cfg.topk_sparsify))
    est_params = (p_sparse @ best_params).astype(np.float32)
    corrected = apply_transform_from_array(corrupted_volume, est_params, order=int(cfg.reconstruction_order)).astype(np.float32)
    return {
        "method": method_name,
        "corrected_volume": corrected,
        "p_hat": p_sparse,
        "basis_params": best_params.astype(np.float32),
        "estimated_params": est_params,
        "objective": float(best_score),
        "n_basis": int(best_params.shape[0]),
        "optimization_meta": {
            "rounds": rounds_meta,
            "objective_trace": best_trace_all,
            "basis_mode": str(getattr(cfg, "basis_mode", "legacy")),
        },
    }


def run_adaptive_hybrid_mcica(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    voxel_idx: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    iterative_cfg: AdaptiveIterativeConfig | None = None,
    cem_config: CEMConfig | None = None,
    direct_cfg: DirectRefineConfig | None = None,
) -> Dict:
    out = run_adaptive_iterative_mcica(
        corrupted_volume=corrupted_volume,
        reference_volumes=reference_volumes,
        voxel_idx=voxel_idx,
        rng=rng,
        cfg=iterative_cfg,
        cem_config=cem_config,
        method_name="adaptive_hybrid",
    )
    refined = run_direct_theta_refine(
        corrupted_volume=corrupted_volume,
        reference_volumes=reference_volumes,
        init_params=out["estimated_params"],
        mask=mask,
        cfg=direct_cfg,
        method_name="adaptive_hybrid",
    )
    refined["p_hat"] = out.get("p_hat")
    refined["basis_params"] = out.get("basis_params")
    refined["n_basis"] = out.get("n_basis", refined.get("n_basis", 1))
    refined["optimization_meta"] = {
        "iterative": out.get("optimization_meta", {}),
        "direct": refined.get("optimization_meta", {}),
    }
    return refined
