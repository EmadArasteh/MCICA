from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..liao_basis import (
    build_liao_dense_transform_pool,
    build_liao_pca_eigenbasis,
    compose_liao_transform_pool,
    fit_lms_weights_to_truth,
    fit_mcica_infomax_weights,
    project_liao_weights,
)
from ..metrics import mse, ssim_3d
from ..synthetic import _estimate_principal_axes_rigid
from ..transforms import apply_transform_from_array


@dataclass
class BaselineMCICALiaoConfig:
    """Step3 paper-faithful Liao PCA/eigenbasis MCICA baseline."""

    rotation_grid_deg: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    translations_per_rotation: int = 2
    translation_abs_max: float = 0.25
    include_identity: bool = True
    interpolation_order: int = 3
    pca_variance_threshold: float = 0.999
    pca_max_components: int = 100
    pca_min_components: int = 20
    pca_fixed_components: int = 0
    pca_max_voxels: int = 25000
    pca_seed: int = 20260521
    basis_source: str = "gross_aligned_target"
    basis_transform_direction: str = "correction"
    p_constraint: str = "unit_l2"
    objective_voxels: int = 0
    joint_steps: int = 600
    joint_lr_w: float = 1e-3
    joint_lr_p: float = 5e-3
    joint_lr_lambda: float = 1e-2
    joint_batch_voxels: int = 12000
    joint_eval_every: int = 5
    rescale_mode: str = "off"
    include_oracle_candidate: bool = False
    method_name: str = "baseline_mcica_liao_pca"
    display_name: str = "Baseline MCICA (Liao PCA/eigenbasis)"
    basis_mode: str = "liao_pca"
    pca_component_scaling: str = "singular_std"
    keep_objective_trace: bool = True
    diagnostic_notes: tuple[str, ...] = field(default_factory=tuple)


def _source_and_gross(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    cfg: BaselineMCICALiaoConfig,
) -> tuple[np.ndarray, np.ndarray, str, dict[str, Any]]:
    mode = str(cfg.basis_source).strip().lower()
    ref_mean = np.mean(np.asarray(reference_volumes, dtype=np.float32), axis=0).astype(np.float32)
    if mode == "reference_mean":
        return ref_mean, np.zeros(6, dtype=np.float32), "reference_mean", {"coarse_displacement": 0.0}
    if mode == "corrupted_target":
        return np.asarray(corrupted_volume, dtype=np.float32), np.zeros(6, dtype=np.float32), "corrupted_target", {"coarse_displacement": 0.0}
    coarse, displacement = _estimate_principal_axes_rigid(
        moving=np.asarray(corrupted_volume, dtype=np.float32),
        fixed=ref_mean,
        max_voxels=6000,
        seed=17,
    )
    return np.asarray(corrupted_volume, dtype=np.float32), coarse.astype(np.float32), "gross_aligned_target", {"coarse_displacement": float(displacement)}


def build_liao_dense_pca_basis(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    rng: np.random.Generator,
    cfg: BaselineMCICALiaoConfig | None = None,
    mask_or_idx: np.ndarray | None = None,
    true_inverse_params: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compatibility wrapper used by Step2-derived method families.

    New Step3 code should prefer mcica.liao_basis directly. This wrapper keeps
    adaptive/flow ablations able to request the same PCA/eigenimage basis.
    """
    cfg = cfg or BaselineMCICALiaoConfig()
    source, gross, source_name, source_meta = _source_and_gross(corrupted_volume, reference_volumes, cfg)
    local_pool = build_liao_dense_transform_pool(
        rotation_grid_deg=cfg.rotation_grid_deg,
        n_translated_versions_per_rotation=int(cfg.translations_per_rotation),
        translation_abs_max_vox=float(cfg.translation_abs_max),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        include_identity=bool(cfg.include_identity),
    )
    composed = compose_liao_transform_pool(
        gross,
        local_pool,
        tuple(int(x) for x in corrupted_volume.shape),
        transform_direction=str(cfg.basis_transform_direction),
    )
    if bool(cfg.include_oracle_candidate) and true_inverse_params is not None:
        composed = np.unique(
            np.round(
                np.concatenate([composed, np.asarray(true_inverse_params, dtype=np.float32).reshape(1, 6)], axis=0),
                6,
            ),
            axis=0,
        ).astype(np.float32)

    max_components = int(cfg.pca_fixed_components) if int(cfg.pca_fixed_components) > 0 else int(cfg.pca_max_components)
    min_components = int(cfg.pca_fixed_components) if int(cfg.pca_fixed_components) > 0 else int(cfg.pca_min_components)
    mask = np.ones(corrupted_volume.shape, dtype=bool) if mask_or_idx is None else np.asarray(mask_or_idx)
    basis = build_liao_pca_eigenbasis(
        source_volume=source,
        transform_pool=composed,
        brain_mask=mask,
        interpolation_order=int(cfg.interpolation_order),
        variance_threshold=float(cfg.pca_variance_threshold),
        max_components=max_components,
        min_components=min_components,
        return_pool=False,
        pca_max_voxels=int(cfg.pca_max_voxels),
        rng_seed=int(cfg.pca_seed),
        source_volume_type=source_name,
        transform_direction=str(cfg.basis_transform_direction),
        component_scaling=str(cfg.pca_component_scaling),
        config_name="baseline_mcica_liao_pca",
    )
    components = np.asarray(basis["basis_flat"], dtype=np.float32)
    mean_pool = np.asarray(basis["pool_mean_flat"], dtype=np.float32)
    meta = dict(basis["metadata"])
    return {
        "pool_params": composed.astype(np.float32),
        "mean_pool": mean_pool,
        "components": components,
        "components_sub": components[:, np.asarray(basis["pca_indices"], dtype=np.int64)],
        "pca_idx": np.asarray(basis["pca_indices"], dtype=np.int64),
        "basis_params": np.zeros((components.shape[0], 6), dtype=np.float32),
        "singular_values": np.asarray(basis["singular_values"], dtype=np.float32),
        "component_scale": np.asarray(basis["component_scale"], dtype=np.float32),
        "pca_variance_ratio": np.asarray(basis["explained_variance_ratio"], dtype=np.float32),
        "pca_variance_explained": float(meta.get("pca_variance_captured", 0.0)),
        "n_pool": int(basis["n_pool"]),
        "n_pca_components": int(basis["n_components_retained"]),
        "basis_source": source_name,
        "basis_transform_direction": str(cfg.basis_transform_direction),
        "basis_eigenimages": np.asarray(basis["basis_eigenimages"], dtype=np.float32),
        "pool_mean": np.asarray(basis["pool_mean"], dtype=np.float32),
        "source_volume": np.asarray(source, dtype=np.float32),
        "metadata": {**meta, **source_meta, "include_oracle_candidate": bool(cfg.include_oracle_candidate)},
        **source_meta,
    }


def solve_liao_lms_to_target(
    pca_basis: dict[str, Any],
    target_volume: np.ndarray,
    mask_or_idx: np.ndarray | None = None,
    constraint: str = "unit_l2",
) -> dict[str, Any]:
    mask = np.ones(target_volume.shape, dtype=bool) if mask_or_idx is None else np.asarray(mask_or_idx)
    return fit_lms_weights_to_truth(
        np.asarray(pca_basis["basis_eigenimages"], dtype=np.float32),
        np.asarray(pca_basis["pool_mean"], dtype=np.float32),
        target_volume,
        mask,
        constraint=constraint,
    )


def _weight_entropy(p: np.ndarray) -> float:
    pp = np.abs(np.asarray(p, dtype=np.float64).reshape(-1))
    s = float(np.sum(pp))
    if s <= 1e-12:
        return 0.0
    q = np.clip(pp / s, 1e-12, 1.0)
    return float(-np.sum(q * np.log(q)))


def run_baseline_mcica_liao(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    mask_or_idx: np.ndarray | None,
    rng: np.random.Generator,
    cfg: BaselineMCICALiaoConfig | None = None,
    true_inverse_params: np.ndarray | None = None,
) -> dict[str, Any]:
    cfg = cfg or BaselineMCICALiaoConfig()
    pca = build_liao_dense_pca_basis(
        corrupted_volume=corrupted_volume,
        reference_volumes=reference_volumes,
        rng=rng,
        cfg=cfg,
        mask_or_idx=mask_or_idx,
        true_inverse_params=true_inverse_params,
    )
    mask = np.ones(corrupted_volume.shape, dtype=bool) if mask_or_idx is None else np.asarray(mask_or_idx)
    fit = fit_mcica_infomax_weights(
        basis_eigenimages=np.asarray(pca["basis_eigenimages"], dtype=np.float32),
        pool_mean=np.asarray(pca["pool_mean"], dtype=np.float32),
        reference_volumes=np.asarray(reference_volumes, dtype=np.float32),
        brain_mask=mask,
        constraint=str(cfg.p_constraint),
        joint_steps=int(cfg.joint_steps),
        lr_w=float(cfg.joint_lr_w),
        lr_p=float(cfg.joint_lr_p),
        lr_lambda=float(cfg.joint_lr_lambda),
        batch_voxels=int(cfg.joint_batch_voxels),
        objective_voxels=int(cfg.objective_voxels),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        eval_every=int(cfg.joint_eval_every),
    )
    corrected = np.asarray(fit["corrected_volume"], dtype=np.float32)
    p_hat = np.asarray(fit["weights"], dtype=np.float32)
    # PCA weights are not physical transform weights. For downstream seeding
    # and parameter-error tables, report the raw local candidate whose
    # transformed source is closest to the PCA reconstruction.
    est_params = np.zeros(6, dtype=np.float32)
    pool_params = np.asarray(pca["pool_params"], dtype=np.float32)
    seed_mse = None
    seed_index = None
    if pool_params.size:
        source_volume = np.asarray(pca.get("source_volume", corrupted_volume), dtype=np.float32)
        flat_target = corrected.reshape(-1)
        idx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
        if idx.size == 0:
            idx = np.arange(flat_target.size, dtype=np.int64)
        if idx.size > 25000:
            rr = np.random.default_rng(int(cfg.pca_seed) + 97)
            idx = np.sort(rr.choice(idx, size=25000, replace=False)).astype(np.int64)
        best_i = 0
        best_mse = np.inf
        for ii, p in enumerate(pool_params):
            cand = apply_transform_from_array(source_volume, p, order=int(cfg.interpolation_order)).reshape(-1)
            d = cand[idx].astype(np.float64) - flat_target[idx].astype(np.float64)
            val = float(np.mean(d * d))
            if val < best_mse:
                best_mse = val
                best_i = int(ii)
        est_params = pool_params[best_i].astype(np.float32)
        seed_mse = float(best_mse)
        seed_index = int(best_i)

    meta = {
        "machine_name": "baseline_mcica_liao_pca",
        "display_name": "Baseline MCICA (Liao PCA/eigenbasis)",
        "basis_mode": "liao_pca",
        "n_pool": int(pca["n_pool"]),
        "n_pca_components": int(pca["n_pca_components"]),
        "pca_variance_explained": float(pca["pca_variance_explained"]),
        "pca_variance_threshold": float(cfg.pca_variance_threshold),
        "pca_component_scaling": str(cfg.pca_component_scaling),
        "p_constraint": str(cfg.p_constraint),
        "basis_source": str(pca["basis_source"]),
        "basis_transform_direction": str(pca["basis_transform_direction"]),
        "interpolation_order": int(cfg.interpolation_order),
        "objective": float(fit["objective"]),
        "objective_initial": float(fit["objective_trace"][0]["objective"]) if fit["objective_trace"] else None,
        "objective_final": float(fit["objective_trace"][-1]["objective"]) if fit["objective_trace"] else None,
        "objective_trace_len": int(len(fit["objective_trace"])),
        "objective_trace": fit["objective_trace"] if bool(cfg.keep_objective_trace) else [],
        "p_entropy": _weight_entropy(p_hat),
        "p_l2_norm": float(np.linalg.norm(p_hat)),
        "p_sum": float(np.sum(p_hat)),
        "effective_basis_count": int(np.count_nonzero(np.abs(p_hat) > 0.01 * (float(np.max(np.abs(p_hat))) + 1e-12))) if p_hat.size else 0,
        "include_oracle_candidate": bool(cfg.include_oracle_candidate),
        "estimated_params_source": "nearest_pool_candidate_to_pca_reconstruction; PCA weights are not physical transform parameters",
        "estimated_params_pool_index": seed_index,
        "estimated_params_pool_mse_to_pca_reconstruction": seed_mse,
        "objective_voxels_used": int(fit.get("objective_voxels_used", 0)),
        "pca_voxels_used": int(len(pca.get("pca_idx", []))),
        "coarse_displacement": float(pca.get("coarse_displacement", 0.0)),
        "diagnostic_notes": "; ".join(str(x) for x in cfg.diagnostic_notes),
    }
    try:
        meta["self_ssim_to_corrupted"] = ssim_3d(corrupted_volume, corrected, mask=mask, strict=True)
        meta["self_mse_to_corrupted"] = mse(corrupted_volume, corrected, mask=mask, strict=True)
    except Exception:
        pass
    return {
        "method": "baseline_mcica_liao_pca",
        "display_name": "Baseline MCICA (Liao PCA/eigenbasis)",
        "corrected_volume": corrected,
        "p_hat": p_hat,
        "basis_params": np.asarray(pca["basis_params"], dtype=np.float32),
        "pool_params": pool_params,
        "estimated_params": est_params,
        "objective": float(fit["objective"]),
        "n_basis": int(pca["n_pca_components"]),
        "optimization_meta": meta,
        "reconstruction_meta": {
            "mode": "pca_eigenimage_reconstruction",
            "basis_source": str(pca["basis_source"]),
            "basis_transform_direction": str(pca["basis_transform_direction"]),
            "rescale_mode": "off",
        },
    }
