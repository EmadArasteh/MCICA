#!/usr/bin/env python3
"""Run the Step6 adaptive-only subset and build the requested evidence figures.

This script intentionally reuses the copied Step5 full outputs for methods that
already exist, and computes only the three adaptive variants that were absent:
adaptive basis, adaptive iterative, and adaptive hybrid.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))

from config.load_config import load_config
from pipeline.provenance import stamp_provenance
from step5_io.dataset import resolve_real_root, resolve_synthetic_root
from step5_io.subjects import bold_path

from mcica.activation_metrics import activation_preservation_metrics
from mcica.fsl_integration import load_4d_nifti_txyz, save_4d_nifti_txyz
from mcica.io_utils import load_bold_4d
from mcica.methods import (
    AdaptiveBasisConfig,
    AdaptiveIterativeConfig,
    BaselineMCICAConfig,
    BaselineMCICALiaoConfig,
    DirectRefineConfig,
    run_adaptive_basis_mcica,
    run_adaptive_hybrid_mcica,
    run_adaptive_iterative_mcica,
    run_baseline_mcica,
    run_direct_theta_refine,
)
from mcica.liao_basis import (
    build_liao_dense_transform_pool,
    build_liao_pca_eigenbasis,
    compose_liao_transform_pool,
    fit_mcica_infomax_weights,
)
from mcica.metrics import mse, psnr, ssim_3d
from mcica.methods.baseline_mcica_liao import _source_and_gross
from mcica.objective import CEMConfig, sample_voxels_for_objective
from mcica.synthetic import build_basis_from_corrupted, select_reference_timepoints_paper
from mcica.transforms import apply_transform_from_array, compose_params


EXISTING_METHODS = [
    "corrupted_input",
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_direct_refine_liao_seed",
    "oracle_inverse_motion",
]

LEGACY_BASELINE_METHODS = [
    "baseline_mcica_legacy",
]

ADAPTIVE_METHODS = [
    "adaptive_basis_liao_pca",
    "adaptive_iterative_liao_seed",
    "adaptive_hybrid_liao_seed",
]

ALL_METHODS = [
    "corrupted_input",
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_basis_liao_pca",
    "adaptive_iterative_liao_seed",
    "adaptive_direct_refine_liao_seed",
    "adaptive_hybrid_liao_seed",
    "oracle_inverse_motion",
]

METHOD_DISPLAY = {
    "true_reference": "True target",
    "corrupted_input": "Corrupted",
    "baseline_mcica_legacy": "Baseline MCICA (legacy)",
    "baseline_mcica_liao_pca": "Baseline MCICA (Liao PCA)",
    "flow_mcica_liao_pca": "Flow MCICA",
    "adaptive_basis_liao_pca": "Adaptive Basis (Liao PCA)",
    "adaptive_iterative_liao_seed": "Adaptive Iterative (Liao seed)",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct",
    "adaptive_hybrid_liao_seed": "Adaptive Hybrid (Liao seed)",
    "oracle_inverse_motion": "Oracle",
    "adaptive_basis_mcica": "Adaptive Basis (legacy)",
    "adaptive_iterative_mcica": "Adaptive Iterative (standalone)",
    "adaptive_hybrid_mcica": "Adaptive Hybrid",
}

METHOD_COLOR = {
    "corrupted_input": "#7f7f7f",
    "baseline_mcica_legacy": "#8c564b",
    "baseline_mcica_liao_pca": "#1f77b4",
    "flow_mcica_liao_pca": "#2ca02c",
    "adaptive_basis_liao_pca": "#d62728",
    "adaptive_iterative_liao_seed": "#ff7f0e",
    "adaptive_direct_refine_liao_seed": "#9467bd",
    "adaptive_hybrid_liao_seed": "#17becf",
    "oracle_inverse_motion": "#111111",
    "adaptive_basis_mcica": "#d62728",
    "adaptive_iterative_mcica": "#ff7f0e",
    "adaptive_hybrid_mcica": "#17becf",
    "true_reference": "#000000",
}


@dataclass
class SubjectBundle:
    dataset: str
    subject: str
    dataset_root: Path
    full_subject_dir: Path
    output_subject_dir: Path
    source_bold_path: Path
    affine: np.ndarray
    selected_positions: np.ndarray
    time_indices: np.ndarray
    true_4d: np.ndarray
    clean_4d: np.ndarray
    corrupted_4d: np.ndarray
    activation_4d: np.ndarray
    activation_spatial: np.ndarray
    activation_cluster: np.ndarray
    mask: np.ndarray
    h_full: np.ndarray
    h_selected: np.ndarray
    inverse_params: np.ndarray
    refs: np.ndarray


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _parse_csv(value: str) -> list[str]:
    return [x.strip() for x in str(value).split(",") if x.strip()]


def _parse_time_indices(value: str) -> np.ndarray:
    idx = np.asarray([int(x.strip()) for x in str(value).split(",") if x.strip()], dtype=int)
    if idx.size == 0:
        raise ValueError("At least one time index is required.")
    if idx.size != np.unique(idx).size:
        raise ValueError(f"Duplicate time indices are not allowed: {idx.tolist()}")
    return idx


def _load_nii_3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    return arr, img.affine


def _load_ground_truth_4d(gt_dir: Path, subject: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    path = gt_dir / f"{subject}_{name}.nii.gz"
    img = nib.load(str(path))
    arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32).transpose(3, 0, 1, 2)
    return arr.astype(np.float32), img.affine


def _positions_for_times(saved_time_indices: np.ndarray, requested: np.ndarray) -> np.ndarray:
    out = []
    for t in requested:
        loc = np.flatnonzero(saved_time_indices == int(t))
        if loc.size == 0:
            raise ValueError(f"Requested time index {int(t)} was not present in saved Step5 outputs.")
        out.append(int(loc[0]))
    return np.asarray(out, dtype=int)


def _ref_volumes_with_activation(bold_4d: np.ndarray, ref_idx: np.ndarray, activation_spatial: np.ndarray, h_full: np.ndarray) -> np.ndarray:
    refs = bold_4d[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + h_full[ref_idx].astype(np.float32)[:, None, None, None] * activation_spatial[None, ...]
    return refs.astype(np.float32)


def _load_subject_bundle(cfg: dict[str, Any], dataset: str, subject: str, requested_time_indices: np.ndarray, out_root: Path) -> SubjectBundle:
    dataset_root = resolve_real_root(cfg) if dataset == "real" else resolve_synthetic_root(cfg)
    full_subject_dir = ROOT / "Results" / "full" / dataset / subject
    gt_dir = full_subject_dir / "activation_ground_truth"
    mask_path = full_subject_dir / "masks" / f"{subject}_brain_mask.nii.gz"
    if not gt_dir.exists():
        raise FileNotFoundError(f"Missing copied Step5 ground truth directory: {gt_dir}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing copied Step5 mask: {mask_path}")

    meta = json.loads((gt_dir / f"{subject}_activation_ground_truth.json").read_text(encoding="utf-8"))
    saved_time_indices = np.asarray(meta["time_indices"], dtype=int)
    positions = _positions_for_times(saved_time_indices, requested_time_indices)

    true_full, affine = _load_ground_truth_4d(gt_dir, subject, "true_4d")
    clean_full, _ = _load_ground_truth_4d(gt_dir, subject, "clean_4d")
    corr_full, _ = _load_ground_truth_4d(gt_dir, subject, "corrupted_4d")
    act_full, _ = _load_ground_truth_4d(gt_dir, subject, "activation_4d")
    activation_spatial, _ = _load_nii_3d(gt_dir / f"{subject}_activation_spatial.nii.gz")
    activation_cluster, _ = _load_nii_3d(gt_dir / f"{subject}_activation_cluster.nii.gz")
    mask, _ = _load_nii_3d(mask_path)

    h_full = np.asarray(meta["h"], dtype=np.float32)
    inverse_params = np.asarray(meta["inverse_params"], dtype=np.float32)[positions]
    bp = bold_path(dataset_root, subject)
    bold, _ = load_bold_4d(bp)
    bold = bold.astype(np.float32)
    ref_idx, _ = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    refs = _ref_volumes_with_activation(bold, ref_idx, activation_spatial, h_full)

    out_subject = out_root / dataset / subject
    for sub in ("corrected_outputs", "metrics", "figures"):
        (out_subject / sub).mkdir(parents=True, exist_ok=True)

    return SubjectBundle(
        dataset=dataset,
        subject=subject,
        dataset_root=dataset_root,
        full_subject_dir=full_subject_dir,
        output_subject_dir=out_subject,
        source_bold_path=bp,
        affine=affine,
        selected_positions=positions,
        time_indices=requested_time_indices.astype(int),
        true_4d=true_full[positions].astype(np.float32),
        clean_4d=clean_full[positions].astype(np.float32),
        corrupted_4d=corr_full[positions].astype(np.float32),
        activation_4d=act_full[positions].astype(np.float32),
        activation_spatial=activation_spatial.astype(np.float32),
        activation_cluster=activation_cluster.astype(bool),
        mask=mask.astype(bool),
        h_full=h_full.astype(np.float32),
        h_selected=h_full[requested_time_indices].astype(np.float32),
        inverse_params=inverse_params.astype(np.float32),
        refs=refs.astype(np.float32),
    )


def _params6(params: Any) -> np.ndarray:
    out = np.full(6, np.nan, dtype=np.float32)
    if params is None:
        return out
    arr = np.asarray(params, dtype=np.float32).reshape(-1)
    out[: min(6, arr.size)] = arr[: min(6, arr.size)]
    return out


def _case_metrics(truth: np.ndarray, corrected: np.ndarray, est_params: Any, true_inv: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    est = _params6(est_params)
    inv = _params6(true_inv)
    return {
        "mae": float(np.mean(np.abs(corrected[mask] - truth[mask]))),
        "mse": mse(truth, corrected, mask=mask, strict=True),
        "psnr": psnr(truth, corrected, mask=mask, strict=True),
        "ssim": ssim_3d(truth, corrected, mask=mask, strict=True),
        "param_l2_error": float(np.linalg.norm(est - inv)) if np.all(np.isfinite(est)) else None,
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in ALL_METHODS:
        rr = [row for row in rows if row["method"] == method]
        if not rr:
            continue
        agg: dict[str, Any] = {
            "dataset": rr[0]["dataset"],
            "subject": rr[0]["subject"],
            "method": method,
            "display_name": METHOD_DISPLAY.get(method, method),
            "n_cases": len(rr),
        }
        keys = [
            "mae",
            "mse",
            "psnr",
            "ssim",
            "runtime_sec",
            "activation_map_corr",
            "activation_map_corr_cluster",
            "activation_dice",
            "beta_attenuation",
            "false_activation_outside_cluster_mean_norm",
            "param_l2_error",
        ]
        for key in keys:
            vals = [float(row[key]) for row in rr if row.get(key) is not None and np.isfinite(float(row[key]))]
            agg[f"{key}_mean"] = float(np.mean(vals)) if vals else None
            agg[f"{key}_std"] = float(np.std(vals)) if vals else None
        out.append(agg)
    return out


def _load_existing_method_outputs(bundle: SubjectBundle) -> dict[str, np.ndarray]:
    outputs: dict[str, np.ndarray] = {}
    for method in EXISTING_METHODS:
        path = bundle.full_subject_dir / "corrected_outputs" / method / f"{bundle.subject}_{method}.nii.gz"
        if not path.exists():
            raise FileNotFoundError(f"Missing copied Step5 output for {bundle.dataset}/{bundle.subject}/{method}: {path}")
        vol = load_4d_nifti_txyz(path)[bundle.selected_positions].astype(np.float32)
        outputs[method] = vol
    return outputs


def _adaptive_output_path(bundle: SubjectBundle, method: str) -> Path:
    return bundle.output_subject_dir / "corrected_outputs" / method / f"{bundle.subject}_{method}_selected.nii.gz"


def _adaptive_meta_path(bundle: SubjectBundle, method: str) -> Path:
    return bundle.output_subject_dir / "corrected_outputs" / method / f"{bundle.subject}_{method}_selected_meta.json"


def _cached_adaptive_meta(bundle: SubjectBundle, method: str, out_path: Path) -> list[dict[str, Any]]:
    meta_path = _adaptive_meta_path(bundle, method)
    if meta_path.exists():
        try:
            rows = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                return rows
        except Exception:
            pass
    return [{
        "dataset": bundle.dataset,
        "subject": bundle.subject,
        "method": method,
        "status": "loaded_cached_subset",
        "path": str(out_path),
    }]


def _cem_from_args(args: argparse.Namespace) -> CEMConfig:
    return CEMConfig(
        n_steps=int(args.cem_steps),
        pop_size=int(args.cem_pop_size),
        n_elite=int(min(args.cem_elite, args.cem_pop_size)),
        init_sigma=float(args.cem_init_sigma),
        min_sigma=float(args.cem_min_sigma),
    )


def _seed_from_saved_liao_baseline(
    bundle: SubjectBundle,
    case_index: int,
    baseline_volume: np.ndarray,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recover a physical Liao seed from the saved PCA baseline correction.

    Step5 saved the PCA-corrected volume but not the six-parameter seed used by
    downstream direct refinement. For PCA-seeded adaptive variants, choose the
    dense-pool transform whose transformed source best matches that saved
    baseline correction on the brain mask.
    """
    liao_cfg = BaselineMCICALiaoConfig(interpolation_order=int(args.interpolation_order))
    corrupted = np.asarray(bundle.corrupted_4d[case_index], dtype=np.float32)
    source, gross, source_name, source_meta = _source_and_gross(corrupted, bundle.refs, liao_cfg)
    local_pool = build_liao_dense_transform_pool(
        rotation_grid_deg=liao_cfg.rotation_grid_deg,
        n_translated_versions_per_rotation=int(liao_cfg.translations_per_rotation),
        translation_abs_max_vox=float(liao_cfg.translation_abs_max),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        include_identity=bool(liao_cfg.include_identity),
    )
    pool = compose_liao_transform_pool(
        gross,
        local_pool,
        tuple(int(x) for x in corrupted.shape),
        transform_direction=str(liao_cfg.basis_transform_direction),
    )
    target_flat = np.asarray(baseline_volume, dtype=np.float32).reshape(-1)
    idx = np.flatnonzero(np.asarray(bundle.mask, dtype=bool).reshape(-1))
    if idx.size == 0:
        idx = np.arange(target_flat.size, dtype=np.int64)
    max_voxels = int(max(0, args.seed_match_voxels))
    if max_voxels > 0 and idx.size > max_voxels:
        idx = np.sort(rng.choice(idx, size=max_voxels, replace=False).astype(np.int64))

    best_i = 0
    best_mse = np.inf
    for ii, params in enumerate(pool):
        candidate = apply_transform_from_array(source, params, order=int(args.interpolation_order)).reshape(-1)
        diff = candidate[idx].astype(np.float64) - target_flat[idx].astype(np.float64)
        val = float(np.mean(diff * diff))
        if val < best_mse:
            best_i = int(ii)
            best_mse = val

    seed_params = pool[best_i].astype(np.float32)
    meta = {
        "seed_source": "saved_baseline_mcica_liao_pca_nearest_dense_pool_transform",
        "seed_source_volume": str(source_name),
        "seed_basis_transform_direction": str(liao_cfg.basis_transform_direction),
        "seed_pool_size": int(pool.shape[0]),
        "seed_pool_index": int(best_i),
        "seed_match_mse_to_saved_liao_baseline": float(best_mse),
        "seed_match_voxels": int(idx.size),
        "seed_coarse_displacement": float(source_meta.get("coarse_displacement", 0.0)),
    }
    return seed_params, meta


def _unique_params(params: np.ndarray) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float32).reshape(-1, 6)
    return np.unique(np.round(arr, 6), axis=0).astype(np.float32)


def _compose_pool_around_center(center_params: np.ndarray, local_pool: np.ndarray, volume_shape: tuple[int, int, int]) -> np.ndarray:
    center = np.asarray(center_params, dtype=np.float32).reshape(6)
    rows = [
        compose_params(center, np.asarray(local, dtype=np.float32).reshape(6), volume_shape=volume_shape).astype(np.float32)
        for local in np.asarray(local_pool, dtype=np.float32).reshape(-1, 6)
    ]
    return _unique_params(np.asarray(rows, dtype=np.float32))


def _nearest_pool_params_to_volume(
    source_volume: np.ndarray,
    pool_params: np.ndarray,
    target_volume: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    target_flat = np.asarray(target_volume, dtype=np.float32).reshape(-1)
    idx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    if idx.size == 0:
        idx = np.arange(target_flat.size, dtype=np.int64)
    max_voxels = int(max(0, args.seed_match_voxels))
    if max_voxels > 0 and idx.size > max_voxels:
        idx = np.sort(rng.choice(idx, size=max_voxels, replace=False).astype(np.int64))
    best_i = 0
    best_mse = np.inf
    for ii, params in enumerate(np.asarray(pool_params, dtype=np.float32).reshape(-1, 6)):
        candidate = apply_transform_from_array(source_volume, params, order=int(args.interpolation_order)).reshape(-1)
        diff = candidate[idx].astype(np.float64) - target_flat[idx].astype(np.float64)
        val = float(np.mean(diff * diff))
        if val < best_mse:
            best_i = int(ii)
            best_mse = val
    return np.asarray(pool_params, dtype=np.float32).reshape(-1, 6)[best_i].astype(np.float32), {
        "estimated_params_source": "nearest_adaptive_pool_candidate_to_full_pca_reconstruction",
        "estimated_params_pool_index": int(best_i),
        "estimated_params_pool_mse_to_reconstruction": float(best_mse),
        "estimated_params_match_voxels": int(idx.size),
    }


def _build_expanded_liao_pool(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    baseline_seed_params: np.ndarray | None,
    rng: np.random.Generator,
    args: argparse.Namespace,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    liao_cfg = BaselineMCICALiaoConfig(interpolation_order=int(args.interpolation_order))
    source, gross, source_name, source_meta = _source_and_gross(corrupted_volume, reference_volumes, liao_cfg)
    shape = tuple(int(x) for x in corrupted_volume.shape)
    standard_local = build_liao_dense_transform_pool(
        rotation_grid_deg=liao_cfg.rotation_grid_deg,
        n_translated_versions_per_rotation=int(liao_cfg.translations_per_rotation),
        translation_abs_max_vox=float(liao_cfg.translation_abs_max),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        include_identity=bool(liao_cfg.include_identity),
    )
    standard_pool = compose_liao_transform_pool(
        gross,
        standard_local,
        shape,
        transform_direction=str(liao_cfg.basis_transform_direction),
    )
    pools = [standard_pool]
    center_count = 0
    if baseline_seed_params is not None:
        seed_center = np.asarray(baseline_seed_params, dtype=np.float32).reshape(6)
        # Dense local expansion around the deployable Liao seed. This keeps the
        # baseline Liao pool and adds a seed-centered neighborhood, then PCA is
        # fit over the expanded image family.
        local_seed_pool = build_liao_dense_transform_pool(
            rotation_grid_deg=(-1.0, -0.5, 0.0, 0.5, 1.0),
            n_translated_versions_per_rotation=2,
            translation_abs_max_vox=0.35,
            rng_seed=int(rng.integers(0, 2**31 - 1)),
            include_identity=True,
        )
        pools.append(_compose_pool_around_center(seed_center, local_seed_pool, shape))
        center_count += 1
    pool = _unique_params(np.concatenate(pools, axis=0))
    meta = {
        "adaptive_pca_pool_mode": str(mode),
        "adaptive_pca_source_volume": str(source_name),
        "adaptive_pca_standard_pool_size": int(standard_pool.shape[0]),
        "adaptive_pca_seed_center_count": int(center_count),
        "adaptive_pca_expanded_pool_size": int(pool.shape[0]),
        "adaptive_pca_basis_transform_direction": str(liao_cfg.basis_transform_direction),
        "adaptive_pca_coarse_displacement": float(source_meta.get("coarse_displacement", 0.0)),
    }
    return np.asarray(source, dtype=np.float32), pool.astype(np.float32), meta


def _run_full_pca_infomax_from_pool(
    method: str,
    corrupted_volume: np.ndarray,
    bundle: SubjectBundle,
    pool_source: np.ndarray,
    pool_params: np.ndarray,
    rng: np.random.Generator,
    args: argparse.Namespace,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    basis = build_liao_pca_eigenbasis(
        source_volume=np.asarray(pool_source, dtype=np.float32),
        transform_pool=np.asarray(pool_params, dtype=np.float32).reshape(-1, 6),
        brain_mask=bundle.mask,
        interpolation_order=int(args.interpolation_order),
        variance_threshold=float(args.adaptive_pca_variance_threshold),
        max_components=int(args.adaptive_pca_max_components),
        min_components=int(args.adaptive_pca_min_components),
        return_pool=False,
        pca_max_voxels=int(args.adaptive_pca_voxels),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        source_volume_type=str(extra_meta.get("adaptive_pca_source_volume", "adaptive_source")),
        transform_direction=str(extra_meta.get("adaptive_pca_basis_transform_direction", "correction")),
        component_scaling="singular_std",
        config_name=method,
    )
    fit = fit_mcica_infomax_weights(
        basis_eigenimages=np.asarray(basis["basis_eigenimages"], dtype=np.float32),
        pool_mean=np.asarray(basis["pool_mean"], dtype=np.float32),
        reference_volumes=bundle.refs,
        brain_mask=bundle.mask,
        constraint="unit_l2",
        joint_steps=int(args.adaptive_pca_steps),
        lr_w=1e-3,
        lr_p=5e-3,
        lr_lambda=1e-2,
        batch_voxels=int(args.adaptive_joint_batch_voxels),
        objective_voxels=int(args.objective_voxels),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        eval_every=5,
    )
    corrected = np.asarray(fit["corrected_volume"], dtype=np.float32)
    est_params, est_meta = _nearest_pool_params_to_volume(
        np.asarray(pool_source, dtype=np.float32),
        np.asarray(pool_params, dtype=np.float32),
        corrected,
        bundle.mask,
        rng,
        args,
    )
    meta = {
        **extra_meta,
        **est_meta,
        "optimizer": "full_liao_pca_infomax_weights",
        "objective": float(fit["objective"]),
        "objective_trace": fit.get("objective_trace", []),
        "objective_trace_len": int(len(fit.get("objective_trace", []))),
        "objective_voxels_used": int(fit.get("objective_voxels_used", 0)),
        "pca_voxels_used": int(len(basis.get("pca_indices", []))),
        "n_pool": int(basis["n_pool"]),
        "n_pca_components": int(basis["n_components_retained"]),
        "pca_variance_explained": float(basis["metadata"].get("pca_variance_captured", 0.0)),
        "pca_max_components": int(args.adaptive_pca_max_components),
        "pca_min_components": int(args.adaptive_pca_min_components),
        "adaptive_pca_steps": int(args.adaptive_pca_steps),
        "small_cem_grid_removed": True,
    }
    return {
        "method": method,
        "corrected_volume": corrected,
        "p_hat": np.asarray(fit["weights"], dtype=np.float32),
        "basis_params": np.zeros((int(basis["n_components_retained"]), 6), dtype=np.float32),
        "estimated_params": est_params,
        "objective": float(fit["objective"]),
        "n_basis": int(basis["n_components_retained"]),
        "optimization_meta": meta,
        "reconstruction_meta": {
            "mode": "full_pca_eigenimage_reconstruction",
            "basis_source": str(extra_meta.get("adaptive_pca_source_volume", "adaptive_source")),
            "basis_transform_direction": str(extra_meta.get("adaptive_pca_basis_transform_direction", "correction")),
        },
    }


def _run_adaptive_iterative_full_pca(
    method: str,
    corrupted_volume: np.ndarray,
    bundle: SubjectBundle,
    baseline_seed_params: np.ndarray | None,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> dict[str, Any]:
    current_seed = None if baseline_seed_params is None else np.asarray(baseline_seed_params, dtype=np.float32).reshape(6)
    rounds: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for rr in range(int(max(1, args.iter_rounds))):
        source, pool, pool_meta = _build_expanded_liao_pool(
            corrupted_volume,
            bundle.refs,
            current_seed,
            rng,
            args,
            mode=f"iterative_full_pca_round_{rr}",
        )
        out = _run_full_pca_infomax_from_pool(
            method,
            corrupted_volume,
            bundle,
            source,
            pool,
            rng,
            args,
            {**pool_meta, "iterative_round": int(rr), "iterative_seed_params": _params6(current_seed).tolist()},
        )
        current_seed = np.asarray(out["estimated_params"], dtype=np.float32).reshape(6)
        rounds.append(
            {
                "round": int(rr),
                "objective": float(out.get("objective", np.nan)),
                "estimated_params": _params6(current_seed).tolist(),
                "n_pool": int(out.get("optimization_meta", {}).get("n_pool", 0)),
                "n_pca_components": int(out.get("n_basis", 0)),
            }
        )
        if best is None or float(out.get("objective", -np.inf)) > float(best.get("objective", -np.inf)):
            best = out
    assert best is not None
    best["optimization_meta"] = {
        **best.get("optimization_meta", {}),
        "iterative_full_pca_rounds": rounds,
        "iterative_full_pca_round_count": int(len(rounds)),
    }
    return best


def _run_legacy_baseline(bundle: SubjectBundle, args: argparse.Namespace) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    method = "baseline_mcica_legacy"
    out_path = _adaptive_output_path(bundle, method)
    force_methods = set(_parse_csv(str(getattr(args, "force_methods", ""))))
    if bool(args.resume) and method not in force_methods and out_path.exists():
        cached = load_4d_nifti_txyz(out_path).astype(np.float32)
        if cached.shape[0] == bundle.time_indices.size:
            print(f"[step6] loaded cached {bundle.dataset}/{bundle.subject}/{method}", flush=True)
            return {method: cached}, _cached_adaptive_meta(bundle, method, out_path)

    vols: list[np.ndarray] = []
    per_case_meta: list[dict[str, Any]] = []
    cem = _cem_from_args(args)
    baseline_cfg = BaselineMCICAConfig(
        no_basis=int(args.legacy_basis_count),
        no_comps=int(args.legacy_no_comps),
        joint_steps=int(args.legacy_baseline_steps),
        joint_batch_voxels=int(args.legacy_joint_batch_voxels),
        interpolation_order=int(args.interpolation_order),
    )
    print(f"[step6] running {bundle.dataset}/{bundle.subject}/{method}", flush=True)
    for ii, t_global in enumerate(bundle.time_indices):
        seed = int(args.seed + 30000 + (10000 if bundle.dataset == "synthetic" else 0) + 100 * ii)
        rng = np.random.default_rng(seed)
        voxel_idx = sample_voxels_for_objective(
            bundle.refs,
            int(args.objective_voxels),
            rng,
            mask=bundle.mask,
            mode="full_brain_mask" if int(args.objective_voxels) <= 0 else "random_mask_subset",
        )
        basis_params, basis_matrix = build_basis_from_corrupted(
            bundle.corrupted_4d[ii],
            rng,
            n_basis=int(args.legacy_basis_count),
            t_range=(-2.5, 2.5),
            r_range_deg=(-2.5, 2.5),
            reference_volumes=bundle.refs,
            include_identity=True,
            interpolation_order=int(args.interpolation_order),
        )
        t0 = time.time()
        result = run_baseline_mcica(
            bundle.corrupted_4d[ii],
            bundle.refs,
            basis_params,
            basis_matrix,
            voxel_idx,
            rng,
            cem_config=cem,
            baseline_config=baseline_cfg,
        )
        runtime = time.time() - t0
        vols.append(np.asarray(result["corrected_volume"], dtype=np.float32))
        per_case_meta.append({
            "dataset": bundle.dataset,
            "subject": bundle.subject,
            "method": method,
            "time_index": int(t_global),
            "runtime_sec": float(runtime),
            "status": "success",
            "estimated_params": _params6(result.get("estimated_params")).tolist(),
            "objective": float(result.get("objective", np.nan)),
            "n_basis": int(result.get("n_basis", 0)),
            "output_path": str(out_path),
            "basis_mode": "legacy_raw",
            "legacy_basis_count": int(args.legacy_basis_count),
            "legacy_no_comps": int(args.legacy_no_comps),
            "legacy_baseline_steps": int(args.legacy_baseline_steps),
        })
        print(
            f"[step6] {bundle.dataset}/{bundle.subject}/{method} "
            f"time={int(t_global)} runtime={runtime:.2f}s",
            flush=True,
        )

    vol4d = np.stack(vols, axis=0).astype(np.float32)
    save_4d_nifti_txyz(vol4d, bundle.affine, out_path)
    stamp_provenance(
        out_path,
        dataset=bundle.dataset,
        subject=bundle.subject,
        method=method,
        config_path=args.config,
        input_paths=[str(bundle.source_bold_path)],
        step5_root=ROOT,
        extra={
            "step": "Step6_Combined_all adaptive",
            "selected_time_indices": bundle.time_indices.tolist(),
            "runner": str(Path(__file__).resolve()),
            "note": "Matching legacy baseline added for fair comparison to adaptive legacy basis.",
        },
    )
    _adaptive_meta_path(bundle, method).write_text(json.dumps(per_case_meta, indent=2) + "\n", encoding="utf-8")
    return {method: vol4d}, per_case_meta


def _run_one_adaptive(
    method: str,
    corrupted_volume: np.ndarray,
    bundle: SubjectBundle,
    voxel_idx: np.ndarray,
    rng: np.random.Generator,
    args: argparse.Namespace,
    baseline_seed_params: np.ndarray | None = None,
) -> dict[str, Any]:
    cem = _cem_from_args(args)
    if method == "adaptive_basis_liao_pca":
        source, pool, pool_meta = _build_expanded_liao_pool(
            corrupted_volume,
            bundle.refs,
            baseline_seed_params,
            rng,
            args,
            mode="adaptive_basis_full_pca_infomax",
        )
        return _run_full_pca_infomax_from_pool(
            method,
            corrupted_volume,
            bundle,
            source,
            pool,
            rng,
            args,
            pool_meta,
        )
    if method == "adaptive_iterative_liao_seed":
        return _run_adaptive_iterative_full_pca(
            method,
            corrupted_volume,
            bundle,
            baseline_seed_params,
            rng,
            args,
        )
    if method == "adaptive_hybrid_liao_seed":
        iter_cfg = AdaptiveIterativeConfig(
            rounds=int(args.iter_rounds),
            candidates_per_round=int(args.iter_candidates),
            n_elite=int(min(args.iter_elite, args.iter_candidates)),
            carryover=int(min(args.iter_carryover, max(0, args.iter_candidates - 1))),
            topk_sparsify=int(args.topk_sparsify),
            reconstruction_order=int(args.interpolation_order),
            basis_mode="liao_seed",
        )
        direct_cfg = DirectRefineConfig(
            maxiter=int(args.hybrid_direct_maxiter),
            reconstruction_order=int(args.interpolation_order),
            normalize_mse=True,
        )
        iterative = run_adaptive_iterative_mcica(
            corrupted_volume,
            bundle.refs,
            voxel_idx,
            rng,
            cfg=iter_cfg,
            cem_config=cem,
            method_name=method,
            seed_params=baseline_seed_params,
        )
        refined = run_direct_theta_refine(
            corrupted_volume,
            bundle.refs,
            iterative["estimated_params"],
            bundle.mask,
            cfg=direct_cfg,
            method_name=method,
        )
        refined["p_hat"] = iterative.get("p_hat")
        refined["basis_params"] = iterative.get("basis_params")
        refined["n_basis"] = iterative.get("n_basis", refined.get("n_basis", 1))
        refined["optimization_meta"] = {
            "iterative": iterative.get("optimization_meta", {}),
            "direct": refined.get("optimization_meta", {}),
            "seed_params": _params6(baseline_seed_params).tolist(),
            "basis_mode": "liao_seed",
        }
        return refined
    raise ValueError(f"Unsupported adaptive method: {method}")


def _run_adaptive_methods(bundle: SubjectBundle, methods: list[str], args: argparse.Namespace, existing_outputs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    outputs: dict[str, np.ndarray] = {}
    method_meta: list[dict[str, Any]] = []
    force_methods = set(_parse_csv(str(getattr(args, "force_methods", ""))))
    for method in methods:
        out_path = _adaptive_output_path(bundle, method)
        if bool(args.resume) and method not in force_methods and out_path.exists():
            cached = load_4d_nifti_txyz(out_path).astype(np.float32)
            if cached.shape[0] == bundle.time_indices.size:
                outputs[method] = cached
                method_meta.extend(_cached_adaptive_meta(bundle, method, out_path))
                print(f"[step6] loaded cached {bundle.dataset}/{bundle.subject}/{method}", flush=True)
                continue

        vols = []
        per_case_meta = []
        print(f"[step6] running {bundle.dataset}/{bundle.subject}/{method}", flush=True)
        for ii, t_global in enumerate(bundle.time_indices):
            seed = int(args.seed + (10000 if bundle.dataset == "synthetic" else 0) + 100 * ii + 7 * (ADAPTIVE_METHODS.index(method) + 1))
            rng = np.random.default_rng(seed)
            voxel_idx = sample_voxels_for_objective(
                bundle.refs,
                int(args.objective_voxels),
                rng,
                mask=bundle.mask,
                mode="random_mask_subset",
            )
            baseline_seed_params = None
            seed_meta: dict[str, Any] = {}
            if method in {"adaptive_basis_liao_pca", "adaptive_iterative_liao_seed", "adaptive_hybrid_liao_seed"}:
                baseline_seed_params, seed_meta = _seed_from_saved_liao_baseline(
                    bundle,
                    ii,
                    existing_outputs["baseline_mcica_liao_pca"][ii],
                    rng,
                    args,
                )
            t0 = time.time()
            result = _run_one_adaptive(
                method,
                bundle.corrupted_4d[ii],
                bundle,
                voxel_idx,
                rng,
                args,
                baseline_seed_params=baseline_seed_params,
            )
            runtime = time.time() - t0
            corrected = np.asarray(result["corrected_volume"], dtype=np.float32)
            vols.append(corrected)
            per_case_meta.append({
                "dataset": bundle.dataset,
                "subject": bundle.subject,
                "method": method,
                "time_index": int(t_global),
                "runtime_sec": float(runtime),
                "status": "success",
                "estimated_params": _params6(result.get("estimated_params")).tolist(),
                "baseline_seed_params": _params6(baseline_seed_params).tolist() if baseline_seed_params is not None else None,
                "objective": float(result.get("objective", np.nan)),
                "n_basis": int(result.get("n_basis", 0)),
                "output_path": str(out_path),
                "optimizer": str(result.get("optimization_meta", {}).get("optimizer", "")),
                "n_pool": result.get("optimization_meta", {}).get("n_pool"),
                "n_pca_components": result.get("optimization_meta", {}).get("n_pca_components"),
                "pca_variance_explained": result.get("optimization_meta", {}).get("pca_variance_explained"),
                "small_cem_grid_removed": result.get("optimization_meta", {}).get("small_cem_grid_removed"),
                **seed_meta,
            })
            print(
                f"[step6] {bundle.dataset}/{bundle.subject}/{method} "
                f"time={int(t_global)} runtime={runtime:.2f}s",
                flush=True,
            )
        vol4d = np.stack(vols, axis=0).astype(np.float32)
        save_4d_nifti_txyz(vol4d, bundle.affine, out_path)
        stamp_provenance(
            out_path,
            dataset=bundle.dataset,
            subject=bundle.subject,
            method=method,
            config_path=args.config,
            input_paths=[str(bundle.source_bold_path)],
            step5_root=ROOT,
            extra={
                "step": "Step6_Combined_all adaptive",
                "selected_time_indices": bundle.time_indices.tolist(),
                "runner": str(Path(__file__).resolve()),
                "note": "Adaptive-only subset run on CPU; copied Step5 methods are not recomputed.",
            },
        )
        _adaptive_meta_path(bundle, method).write_text(
            json.dumps(per_case_meta, indent=2) + "\n", encoding="utf-8"
        )
        outputs[method] = vol4d
        method_meta.extend(per_case_meta)
    return outputs, method_meta


def _metrics_for_subject(bundle: SubjectBundle, outputs: dict[str, np.ndarray], adaptive_meta: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    runtime_lookup: dict[tuple[str, int], float] = {}
    status_lookup: dict[tuple[str, int], str] = {}
    for row in adaptive_meta:
        if "time_index" in row:
            key = (row["method"], int(row["time_index"]))
            runtime_lookup[key] = float(row.get("runtime_sec", 0.0))
            status_lookup[key] = str(row.get("status", "success"))

    case_rows: list[dict[str, Any]] = []
    activation_rows: list[dict[str, Any]] = []
    for method in ALL_METHODS:
        if method not in outputs:
            continue
        vol4d = outputs[method]
        am = activation_preservation_metrics(
            vol4d,
            bundle.clean_4d,
            bundle.activation_4d,
            bundle.h_selected,
            bundle.mask,
            bundle.activation_cluster,
        )
        activation_rows.append({
            "dataset": bundle.dataset,
            "subject": bundle.subject,
            "method": method,
            "display_name": METHOD_DISPLAY.get(method, method),
            **am,
        })
        for ii, t_global in enumerate(bundle.time_indices):
            row: dict[str, Any] = {
                "dataset": bundle.dataset,
                "subject": bundle.subject,
                "case_id": f"{bundle.subject}_tp{int(t_global):03d}",
                "time_index": int(t_global),
                "method": method,
                "display_name": METHOD_DISPLAY.get(method, method),
                "runtime_sec": runtime_lookup.get((method, int(t_global)), 0.0),
                "status": status_lookup.get((method, int(t_global)), "copied_from_step5" if method in EXISTING_METHODS else "success"),
            }
            est_params = None
            if method == "oracle_inverse_motion":
                est_params = bundle.inverse_params[ii]
            row.update(_case_metrics(bundle.true_4d[ii], vol4d[ii], est_params, bundle.inverse_params[ii], bundle.mask))
            row.update(am)
            case_rows.append(row)
    summary_rows = _aggregate(case_rows)
    return case_rows, summary_rows, activation_rows


def _fc_distribution_rows(
    bundle: SubjectBundle,
    outputs: dict[str, np.ndarray],
    rng: np.random.Generator,
    voxel_sample: int,
    pair_sample: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    if bundle.true_4d.shape[0] < 4:
        return (
            [{
                "dataset": bundle.dataset,
                "subject": bundle.subject,
                "method": "not_meaningful",
                "status": "fewer_than_4_timepoints",
                "n_timepoints": int(bundle.true_4d.shape[0]),
            }],
            {},
        )

    mask_idx = np.flatnonzero(bundle.mask.reshape(-1))
    keep = rng.choice(mask_idx, size=min(int(voxel_sample), mask_idx.size), replace=False)
    max_pairs = keep.size * (keep.size - 1) // 2
    n_pairs = int(min(pair_sample, max_pairs))
    pair_i = rng.integers(0, keep.size, size=n_pairs)
    pair_j = rng.integers(0, keep.size, size=n_pairs)
    ok = pair_i != pair_j
    pair_i = pair_i[ok]
    pair_j = pair_j[ok]

    def fc(vol4d: np.ndarray) -> np.ndarray:
        flat = vol4d.reshape(vol4d.shape[0], -1)[:, keep].astype(np.float64)
        flat -= np.mean(flat, axis=0, keepdims=True)
        den = np.sqrt(np.sum(flat * flat, axis=0)) + 1e-12
        z = flat / den[None, :]
        return np.sum(z[:, pair_i] * z[:, pair_j], axis=0).astype(np.float32)

    true_fc = fc(bundle.true_4d)
    rows = [{
        "dataset": bundle.dataset,
        "subject": bundle.subject,
        "method": "true_reference",
        "display_name": METHOD_DISPLAY["true_reference"],
        "n_pairs": int(true_fc.size),
        "n_timepoints": int(bundle.true_4d.shape[0]),
        "n_voxels_sampled": int(keep.size),
        "fc_mean": float(np.mean(true_fc)),
        "mean_abs_fc": float(np.mean(np.abs(true_fc))),
        "fc_std": float(np.std(true_fc)),
        "wasserstein_to_true": 0.0,
    }]
    samples = {"true_reference": true_fc}
    for method in ALL_METHODS:
        vals = fc(outputs[method])
        samples[method] = vals
        rows.append({
            "dataset": bundle.dataset,
            "subject": bundle.subject,
            "method": method,
            "display_name": METHOD_DISPLAY.get(method, method),
            "n_pairs": int(vals.size),
            "n_timepoints": int(outputs[method].shape[0]),
            "n_voxels_sampled": int(keep.size),
            "fc_mean": float(np.mean(vals)),
            "mean_abs_fc": float(np.mean(np.abs(vals))),
            "fc_std": float(np.std(vals)),
            "fc_median": float(np.median(vals)),
            "wasserstein_to_true": float(wasserstein_distance(true_fc, vals)),
        })
    return rows, samples


def _bar_metric(ax: plt.Axes, rows: list[dict[str, Any]], metric: str, title: str, higher_is_better: bool) -> None:
    methods = [row["method"] for row in rows]
    vals = [row.get(metric) for row in rows]
    x = np.arange(len(methods))
    colors = [METHOD_COLOR.get(m, "#666666") for m in methods]
    ax.bar(x, [np.nan if v is None else float(v) for v in vals], color=colors, width=0.72)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods], rotation=35, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.99, 0.94, "higher better" if higher_is_better else "lower better", transform=ax.transAxes, ha="right", va="top", fontsize=8)


def _plot_metrics_figure(dataset: str, subject: str, summary_rows: list[dict[str, Any]], path: Path) -> None:
    rows = [row for row in summary_rows if row["dataset"] == dataset and row["subject"] == subject]
    rows = sorted(rows, key=lambda r: ALL_METHODS.index(r["method"]) if r["method"] in ALL_METHODS else 999)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    _bar_metric(axes[0, 0], rows, "mae_mean", "Mean absolute error", higher_is_better=False)
    _bar_metric(axes[0, 1], rows, "psnr_mean", "PSNR", higher_is_better=True)
    _bar_metric(axes[1, 0], rows, "ssim_mean", "SSIM", higher_is_better=True)
    _bar_metric(axes[1, 1], rows, "activation_map_corr_mean", "Activation map correlation", higher_is_better=True)
    fig.suptitle(f"Step6 all-adaptive subset metrics: {dataset} {subject}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_tradeoff(summary_rows: list[dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 6.8))
    markers = {"real": "o", "synthetic": "s"}
    for row in summary_rows:
        x = row.get("mae_mean")
        y = row.get("activation_map_corr_mean")
        if x is None or y is None or not np.isfinite(float(x)) or not np.isfinite(float(y)):
            continue
        method = row["method"]
        dataset = row["dataset"]
        ax.scatter(float(x), float(y), s=72, marker=markers.get(dataset, "o"), color=METHOD_COLOR.get(method, "#666666"), edgecolor="black", linewidth=0.5)
        ax.annotate(
            METHOD_DISPLAY.get(method, method).replace("Adaptive ", "A. "),
            (float(x), float(y)),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    ax.set_xlabel("MAE to true activated target (lower is better)")
    ax.set_ylabel("Activation map correlation (higher is better)")
    ax.set_title("Figure 10 style: motion correction versus activation preservation")
    ax.grid(alpha=0.25)
    handles = [
        plt.Line2D([0], [0], marker=markers["real"], color="none", markerfacecolor="white", markeredgecolor="black", label="real"),
        plt.Line2D([0], [0], marker=markers["synthetic"], color="none", markerfacecolor="white", markeredgecolor="black", label="synthetic"),
    ]
    ax.legend(handles=handles, title="Dataset", loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_fc(samples_by_dataset: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), sharey=False)
    for ax, dataset in zip(axes, ["real", "synthetic"]):
        samples = samples_by_dataset.get(dataset, {})
        method_values = [samples[m] for m in ALL_METHODS if m in samples and len(samples[m]) >= 4]
        if method_values:
            pooled = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1) for v in method_values])
            finite = pooled[np.isfinite(pooled)]
            if finite.size:
                xlo, xhi = np.percentile(finite, [0.5, 99.5])
                pad = max(0.04, 0.06 * float(xhi - xlo))
                xlo = max(-1.0, float(xlo) - pad)
                xhi = min(1.0, float(xhi) + pad)
            else:
                xlo, xhi = -1.0, 1.0
        else:
            xlo, xhi = -1.0, 1.0
        if xhi - xlo < 0.2:
            mid = 0.5 * (xlo + xhi)
            xlo = max(-1.0, mid - 0.1)
            xhi = min(1.0, mid + 0.1)
        grid = np.linspace(xlo, xhi, 400)
        y_max = 0.0
        for method in ALL_METHODS:
            vals = samples.get(method)
            if vals is None or len(vals) < 4:
                continue
            color = METHOD_COLOR.get(method, "#666666")
            try:
                from scipy.stats import gaussian_kde

                kde = gaussian_kde(vals)
                dens = kde(grid)
                y_max = max(y_max, float(np.nanmax(dens)))
                ax.plot(grid, dens, color=color, linewidth=1.7, label=METHOD_DISPLAY.get(method, method))
            except Exception:
                hist_vals, bins = np.histogram(vals, bins=80, range=(xlo, xhi), density=True)
                y_max = max(y_max, float(np.nanmax(hist_vals)))
                centers = 0.5 * (bins[:-1] + bins[1:])
                ax.plot(centers, hist_vals, color=color, linewidth=1.7, label=METHOD_DISPLAY.get(method, method))
        if y_max > 0.0:
            ax.set_ylim(0.0, y_max * 1.15)
        ax.set_xlim(xlo, xhi)
        ax.set_title(dataset)
        ax.set_xlabel("Voxel-pair FC r")
        ax.grid(alpha=0.2)
        ax.text(
            0.02,
            0.96,
            "target/reference excluded from plotted density",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#444444",
        )
    axes[0].set_ylabel("Density")
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Figure 15 style: method FC distributions with all adaptive methods", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _best_residual_frame(bundle: SubjectBundle, outputs: dict[str, np.ndarray]) -> int:
    corrupted = outputs["corrupted_input"]
    scores = [float(np.mean(np.abs(corrupted[i][bundle.mask] - bundle.true_4d[i][bundle.mask]))) for i in range(corrupted.shape[0])]
    return int(np.argmax(scores))


def _central_slice(mask: np.ndarray, cluster: np.ndarray) -> int:
    roi = np.asarray(cluster, dtype=bool) & np.asarray(mask, dtype=bool)
    if not np.any(roi):
        roi = np.asarray(mask, dtype=bool)
    coords = np.argwhere(roi)
    return int(np.round(np.median(coords[:, 2]))) if coords.size else int(mask.shape[2] // 2)


def _plot_residual_montage(bundle: SubjectBundle, outputs: dict[str, np.ndarray], path: Path) -> None:
    frame = _best_residual_frame(bundle, outputs)
    z = _central_slice(bundle.mask, bundle.activation_cluster)
    panels: list[tuple[str, np.ndarray, str]] = [
        ("True target", bundle.true_4d[frame, :, :, z], "image"),
        ("Corrupted", outputs["corrupted_input"][frame, :, :, z], "image"),
    ]
    for method in ALL_METHODS:
        panels.append((METHOD_DISPLAY.get(method, method), np.abs(outputs[method][frame, :, :, z] - bundle.true_4d[frame, :, :, z]), "residual"))

    image_vals = np.concatenate([panels[0][1].reshape(-1), panels[1][1].reshape(-1)])
    image_vmin, image_vmax = np.percentile(image_vals[np.isfinite(image_vals)], [1, 99])
    residual_vals = np.concatenate([p[1].reshape(-1) for p in panels if p[2] == "residual"])
    residual_vmax = float(np.percentile(residual_vals[np.isfinite(residual_vals)], 98))
    residual_vmax = max(residual_vmax, 1e-6)

    fig, axes = plt.subplots(2, 5, figsize=(14.2, 6.2))
    axes_flat = axes.reshape(-1)
    last_res = None
    for ax, (title, img, kind) in zip(axes_flat, panels):
        if kind == "image":
            ax.imshow(np.rot90(img), cmap="gray", vmin=image_vmin, vmax=image_vmax)
        else:
            last_res = ax.imshow(np.rot90(img), cmap="magma", vmin=0.0, vmax=residual_vmax)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes_flat[len(panels):]:
        ax.axis("off")
    fig.suptitle(
        f"Figure {'17' if bundle.dataset == 'real' else '18'} style: residual montage "
        f"{bundle.dataset} {bundle.subject}, time {int(bundle.time_indices[frame])}, slice z={z}",
        y=0.995,
    )
    if last_res is not None:
        cbar = fig.colorbar(last_res, ax=axes_flat.tolist(), shrink=0.72, pad=0.012)
        cbar.set_label("Absolute residual")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _save_npz_samples(samples_by_dataset: dict[str, dict[str, np.ndarray]], path: Path) -> None:
    payload = {}
    for dataset, samples in samples_by_dataset.items():
        for method, vals in samples.items():
            payload[f"{dataset}__{method}"] = np.asarray(vals, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _run_dataset(cfg: dict[str, Any], dataset: str, subject: str, args: argparse.Namespace, out_root: Path) -> tuple[SubjectBundle, dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    bundle = _load_subject_bundle(cfg, dataset, subject, _parse_time_indices(args.time_indices), out_root)
    outputs = _load_existing_method_outputs(bundle)
    method_meta: list[dict[str, Any]] = []
    if bool(args.include_legacy_baseline):
        legacy_outputs, legacy_meta = _run_legacy_baseline(bundle, args)
        outputs.update(legacy_outputs)
        method_meta.extend(legacy_meta)
    methods_to_run = [m for m in _parse_csv(args.methods) if m in ADAPTIVE_METHODS]
    adaptive_outputs, adaptive_meta = _run_adaptive_methods(bundle, methods_to_run, args, outputs)
    outputs.update(adaptive_outputs)
    method_meta.extend(adaptive_meta)
    for method in ADAPTIVE_METHODS:
        if method in outputs:
            continue
        cached_path = _adaptive_output_path(bundle, method)
        if cached_path.exists():
            cached = load_4d_nifti_txyz(cached_path).astype(np.float32)
            if cached.shape[0] == bundle.time_indices.size:
                outputs[method] = cached
                method_meta.extend(_cached_adaptive_meta(bundle, method, cached_path))
    missing = [m for m in ADAPTIVE_METHODS if m not in outputs]
    if missing:
        raise RuntimeError(f"Missing adaptive outputs for {dataset}/{subject}: {missing}")

    case_rows, summary_rows, activation_rows = _metrics_for_subject(bundle, outputs, method_meta)
    fc_rows, fc_samples = _fc_distribution_rows(
        bundle,
        outputs,
        np.random.default_rng(int(args.seed) + (71 if dataset == "real" else 107)),
        voxel_sample=int(args.fc_voxel_sample),
        pair_sample=int(args.fc_pair_sample),
    )

    metrics_dir = bundle.output_subject_dir / "metrics"
    _write_csv(case_rows, metrics_dir / "case_metrics.csv")
    _write_csv(summary_rows, metrics_dir / "method_summary.csv")
    _write_csv(activation_rows, metrics_dir / "activation_preservation_summary.csv")
    _write_csv(fc_rows, metrics_dir / "fc_distribution_summary.csv")
    (metrics_dir / "adaptive_run_meta.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "subject": subject,
                "source_full_subject_dir": str(bundle.full_subject_dir),
                "selected_time_indices": bundle.time_indices.tolist(),
                "existing_methods_loaded_from_step5_copy": EXISTING_METHODS,
                "computed_baseline_methods": LEGACY_BASELINE_METHODS if bool(args.include_legacy_baseline) else [],
                "adaptive_methods_requested": methods_to_run,
                "adaptive_methods_available": ADAPTIVE_METHODS,
                "config_path": str(args.config),
                "adaptive_settings": {
                    "objective_voxels": int(args.objective_voxels),
                    "cem_steps": int(args.cem_steps),
                    "cem_pop_size": int(args.cem_pop_size),
                    "basis_coarse": int(args.basis_coarse),
                    "basis_top_k": int(args.basis_top_k),
                    "basis_local_per_center": int(args.basis_local_per_center),
                    "basis_mode": "liao_dense_pca",
                    "basis_reconstruction_mode": "full_pca_eigenimage_reconstruction",
                    "iter_rounds": int(args.iter_rounds),
                    "iter_candidates": int(args.iter_candidates),
                    "iter_seed": "nearest_pool_match_to_saved_baseline_mcica_liao_pca",
                    "adaptive_pca_optimizer": "full_liao_pca_infomax_weights",
                    "adaptive_pca_steps": int(args.adaptive_pca_steps),
                    "adaptive_pca_max_components": int(args.adaptive_pca_max_components),
                    "adaptive_pca_min_components": int(args.adaptive_pca_min_components),
                    "adaptive_pca_voxels": int(args.adaptive_pca_voxels),
                    "adaptive_joint_batch_voxels": int(args.adaptive_joint_batch_voxels),
                    "seed_match_voxels": int(args.seed_match_voxels),
                    "hybrid_direct_maxiter": int(args.hybrid_direct_maxiter),
                    "legacy_basis_count": int(args.legacy_basis_count),
                    "legacy_no_comps": int(args.legacy_no_comps),
                    "legacy_baseline_steps": int(args.legacy_baseline_steps),
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    stamp_provenance(
        metrics_dir / "method_summary.csv",
        dataset=dataset,
        subject=subject,
        method="all_step6_adaptive_subset",
        config_path=args.config,
        input_paths=[str(bundle.source_bold_path)],
        step5_root=ROOT,
    )
    return bundle, outputs, case_rows, summary_rows, activation_rows, fc_rows, fc_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Step6 copied-results plus missing adaptive-method subset runner")
    parser.add_argument("--config", default=str(ROOT / "Codes" / "config" / "step5_config.yaml"))
    parser.add_argument("--datasets", default="real,synthetic", help="Comma-separated subset of real,synthetic.")
    parser.add_argument("--real-subject", default="sub-xp101")
    parser.add_argument("--synthetic-subject", default="sub-bw01")
    parser.add_argument("--time-indices", default="0,32,65,97,130,162")
    parser.add_argument("--methods", default="adaptive_basis_liao_pca,adaptive_iterative_liao_seed,adaptive_hybrid_liao_seed")
    parser.add_argument("--force-methods", default="", help="Comma-separated adaptive methods to recompute even when cached.")
    parser.add_argument("--include-legacy-baseline", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-name", default="step6_all_adaptives_subset")
    parser.add_argument("--figure-name", default="step6_all_adaptives")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--objective-voxels", type=int, default=0)
    parser.add_argument("--cem-steps", type=int, default=3)
    parser.add_argument("--cem-pop-size", type=int, default=8)
    parser.add_argument("--cem-elite", type=int, default=3)
    parser.add_argument("--cem-init-sigma", type=float, default=1.0)
    parser.add_argument("--cem-min-sigma", type=float, default=0.05)
    parser.add_argument("--basis-coarse", type=int, default=64)
    parser.add_argument("--basis-top-k", type=int, default=4)
    parser.add_argument("--basis-local-per-center", type=int, default=4)
    parser.add_argument("--basis-local-sigma", type=float, default=0.5)
    parser.add_argument("--basis-reconstruction-mode", default="param_transform", choices=["param_transform", "weighted_sum", "hybrid"])
    parser.add_argument("--iter-rounds", type=int, default=2)
    parser.add_argument("--iter-candidates", type=int, default=14)
    parser.add_argument("--iter-elite", type=int, default=4)
    parser.add_argument("--iter-carryover", type=int, default=4)
    parser.add_argument("--hybrid-direct-maxiter", type=int, default=12)
    parser.add_argument("--topk-sparsify", type=int, default=4)
    parser.add_argument("--interpolation-order", type=int, default=3)
    parser.add_argument("--seed-match-voxels", type=int, default=25000)
    parser.add_argument("--adaptive-pca-steps", type=int, default=180)
    parser.add_argument("--adaptive-pca-max-components", type=int, default=160)
    parser.add_argument("--adaptive-pca-min-components", type=int, default=20)
    parser.add_argument("--adaptive-pca-variance-threshold", type=float, default=0.999)
    parser.add_argument("--adaptive-pca-voxels", type=int, default=25000)
    parser.add_argument("--adaptive-joint-batch-voxels", type=int, default=12000)
    parser.add_argument("--fc-voxel-sample", type=int, default=900)
    parser.add_argument("--fc-pair-sample", type=int, default=20000)
    parser.add_argument("--legacy-basis-count", type=int, default=24)
    parser.add_argument("--legacy-no-comps", type=int, default=10)
    parser.add_argument("--legacy-baseline-steps", type=int, default=60)
    parser.add_argument("--legacy-joint-batch-voxels", type=int, default=8192)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, profile="full")
    out_root = ROOT / "Results" / args.output_name
    fig_root = ROOT / "Figures" / args.figure_name
    out_root.mkdir(parents=True, exist_ok=True)
    fig_root.mkdir(parents=True, exist_ok=True)

    datasets = _parse_csv(args.datasets)
    subject_for = {"real": args.real_subject, "synthetic": args.synthetic_subject}
    all_case_rows: list[dict[str, Any]] = []
    all_summary_rows: list[dict[str, Any]] = []
    all_activation_rows: list[dict[str, Any]] = []
    all_fc_rows: list[dict[str, Any]] = []
    samples_by_dataset: dict[str, dict[str, np.ndarray]] = {}
    bundles: dict[str, SubjectBundle] = {}
    outputs_by_dataset: dict[str, dict[str, np.ndarray]] = {}

    for dataset in datasets:
        if dataset not in {"real", "synthetic"}:
            raise ValueError(f"Unsupported dataset '{dataset}'. Expected real or synthetic.")
        bundle, outputs, case_rows, summary_rows, activation_rows, fc_rows, fc_samples = _run_dataset(
            cfg, dataset, subject_for[dataset], args, out_root
        )
        bundles[dataset] = bundle
        outputs_by_dataset[dataset] = outputs
        samples_by_dataset[dataset] = fc_samples
        all_case_rows.extend(case_rows)
        all_summary_rows.extend(summary_rows)
        all_activation_rows.extend(activation_rows)
        all_fc_rows.extend(fc_rows)

    _write_csv(all_case_rows, out_root / "combined_case_metrics.csv")
    _write_csv(all_summary_rows, out_root / "combined_method_summary.csv")
    _write_csv(all_activation_rows, out_root / "combined_activation_preservation_summary.csv")
    _write_csv(all_fc_rows, out_root / "combined_fc_distribution_summary.csv")
    _save_npz_samples(samples_by_dataset, out_root / "fc_distribution_samples.npz")

    run_meta = {
        "step6_root": str(ROOT),
        "output_root": str(out_root),
        "figure_root": str(fig_root),
        "datasets": datasets,
        "subjects": {d: subject_for[d] for d in datasets},
        "selected_time_indices": _parse_time_indices(args.time_indices).tolist(),
        "existing_methods_loaded_from_copied_step5": EXISTING_METHODS,
        "computed_baseline_methods": LEGACY_BASELINE_METHODS if bool(args.include_legacy_baseline) else [],
        "adaptive_methods_run_or_loaded": _parse_csv(args.methods),
        "runner": str(Path(__file__).resolve()),
        "note": "Step6 copies Step5 results except report/paper, then adds requested adaptive variants for one real and one synthetic subject.",
    }
    (out_root / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    if not args.skip_figures:
        manifest: list[dict[str, Any]] = []
        if "real" in bundles:
            p = fig_root / "Figure02_real_metrics_with_all_adaptives.png"
            _plot_metrics_figure("real", bundles["real"].subject, all_summary_rows, p)
            manifest.append({"figure": "Figure02", "path": str(p), "description": "Real subject metric bars with all adaptive methods"})
            p = fig_root / "Figure17_real_residual_montage_all_adaptives.png"
            _plot_residual_montage(bundles["real"], outputs_by_dataset["real"], p)
            manifest.append({"figure": "Figure17", "path": str(p), "description": "Real subject residual montage with all adaptive methods"})
        if "synthetic" in bundles:
            p = fig_root / "Figure03_synthetic_metrics_with_all_adaptives.png"
            _plot_metrics_figure("synthetic", bundles["synthetic"].subject, all_summary_rows, p)
            manifest.append({"figure": "Figure03", "path": str(p), "description": "Synthetic subject metric bars with all adaptive methods"})
            p = fig_root / "Figure18_synthetic_residual_montage_all_adaptives.png"
            _plot_residual_montage(bundles["synthetic"], outputs_by_dataset["synthetic"], p)
            manifest.append({"figure": "Figure18", "path": str(p), "description": "Synthetic subject residual montage with all adaptive methods"})
        p = fig_root / "Figure10_motion_activation_tradeoff_all_adaptives.png"
        _plot_tradeoff(all_summary_rows, p)
        manifest.append({"figure": "Figure10", "path": str(p), "description": "Motion-error versus activation-preservation tradeoff"})
        p = fig_root / "Figure15_fc_distribution_all_adaptives.png"
        _plot_fc(samples_by_dataset, p)
        manifest.append({"figure": "Figure15", "path": str(p), "description": "FC distribution with true and all method outputs"})
        _write_csv(manifest, fig_root / "figure_manifest.csv")
        (fig_root / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[step6] completed. Results: {out_root}", flush=True)
    if not args.skip_figures:
        print(f"[step6] figures: {fig_root}", flush=True)


if __name__ == "__main__":
    main()
