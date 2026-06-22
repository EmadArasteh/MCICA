#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion

from mcica.brain_mask import BrainMaskConfig, make_brain_mask, save_mask_nifti
from mcica.io_utils import load_bold_4d
from mcica.liao_basis import (
    build_liao_pca_eigenbasis,
    build_liao_transform_pool_from_config,
    fit_lms_weights_to_truth,
    get_liao_basis_config,
)
from mcica.methods import (
    AdaptiveBasisConfig,
    AdaptiveIterativeConfig,
    BaselineMCICAConfig,
    BaselineMCICALiaoConfig,
    DirectRefineConfig,
    FlowConfig,
    run_adaptive_basis_mcica,
    run_adaptive_iterative_mcica,
    run_baseline_mcica,
    run_baseline_mcica_liao,
    run_direct_theta_refine,
    run_flow_mcica,
)
from mcica.metrics import mse, psnr, ssim_3d
from mcica.objective import CEMConfig, sample_voxels_for_objective
from mcica.synthetic import build_basis_from_corrupted, select_reference_timepoints_paper
from mcica.transforms import apply_transform_from_array, invert_params_exact


METHOD_DISPLAY = {
    "moved_image": "Moved image",
    "known_inverse_linear": "Known-transform linear inverse",
    "known_inverse_cubic": "Known-transform cubic inverse",
    "known_inverse_quintic": "Known-transform quintic inverse",
    "lms_pca_diagnostic": "LMS/PCA diagnostic (truth-used; not deployable)",
    "baseline_mcica_liao_pca": "Baseline MCICA (Liao PCA/eigenbasis)",
    "baseline_mcica_legacy": "Baseline MCICA (legacy Step2 raw basis)",
    "adaptive_static_liao_pca": "Adaptive Static (Liao PCA/eigenbasis)",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct Refine (Liao seed)",
    "adaptive_hybrid_liao_seed": "Adaptive Hybrid (Liao seed)",
    "flow_mcica_liao_pca": "Flow MCICA (Liao PCA/eigenbasis)",
    "fsl_mcflirt_default": "FSL MCFLIRT default",
}

METHOD_KIND = {
    "moved_image": "uncorrected input",
    "known_inverse_linear": "known-transform interpolation comparator",
    "known_inverse_cubic": "known-transform interpolation comparator",
    "known_inverse_quintic": "known-transform interpolation comparator",
    "lms_pca_diagnostic": "non-deployable diagnostic",
    "baseline_mcica_liao_pca": "deployable",
    "baseline_mcica_legacy": "deployable",
    "adaptive_static_liao_pca": "deployable",
    "adaptive_direct_refine_liao_seed": "deployable",
    "adaptive_hybrid_liao_seed": "deployable",
    "flow_mcica_liao_pca": "deployable",
    "fsl_mcflirt_default": "external comparator",
}

MAIN_METHODS = [
    "moved_image",
    "known_inverse_cubic",
    "lms_pca_diagnostic",
    "baseline_mcica_liao_pca",
]

FIG11_METHODS = [
    "moved_image",
    "known_inverse_linear",
    "known_inverse_cubic",
    "known_inverse_quintic",
    "lms_pca_diagnostic",
    "baseline_mcica_liao_pca",
    "baseline_mcica_legacy",
    "adaptive_static_liao_pca",
    "adaptive_direct_refine_liao_seed",
    "adaptive_hybrid_liao_seed",
    "flow_mcica_liao_pca",
    "fsl_mcflirt_default",
]

MOTION_CASES = [
    ("paper_like_012vox_1deg", [0.12, 0.12, 0.12, 1.0, 1.0, 1.0]),
    ("moderate_025vox_2deg", [0.25, 0.25, 0.25, 2.0, 2.0, 2.0]),
    ("strong_050vox_3deg", [0.50, 0.50, 0.50, 3.0, 3.0, 3.0]),
    ("harsh_075vox_4deg", [0.75, 0.75, 0.75, 4.0, 4.0, 4.0]),
    ("x_only_075vox", [0.75, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("zrot_only_4deg", [0.0, 0.0, 0.0, 0.0, 0.0, 4.0]),
    ("mixed_x_zrot", [0.75, 0.12, 0.12, 1.0, 1.0, 4.0]),
]


def _resolve_dataset_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    candidate = root / "clean_ds002336_motorloc_allsubs"
    return candidate if candidate.exists() else root


def _write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    if not fieldnames:
        fieldnames = ["status"]
        rows = [{"status": "empty"}]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _append_limit(results_root: Path, heading: str, message: str) -> None:
    path = results_root / "RUN_LIMITATIONS.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"\n## {heading}\n- {message}\n")


def _safe_float(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def histogram_mutual_information(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 64,
    normalized: bool = False,
) -> float:
    """Histogram-based MI inside mask. Public for tests and report metadata."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    mm = np.asarray(mask, dtype=bool)
    av = aa[mm].reshape(-1)
    bv = bb[mm].reshape(-1)
    finite = np.isfinite(av) & np.isfinite(bv)
    av = av[finite]
    bv = bv[finite]
    if av.size < 4:
        return 0.0
    lo_a, hi_a = np.percentile(av, [0.5, 99.5])
    lo_b, hi_b = np.percentile(bv, [0.5, 99.5])
    if hi_a <= lo_a or hi_b <= lo_b:
        return 0.0
    av = np.clip(av, lo_a, hi_a)
    bv = np.clip(bv, lo_b, hi_b)
    hist, _, _ = np.histogram2d(av, bv, bins=int(n_bins), range=[[lo_a, hi_a], [lo_b, hi_b]])
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    pxy = hist / total
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    nz = pxy > 0.0
    denom = px[:, None] * py[None, :]
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(denom[nz], 1e-12))))
    if not normalized:
        return mi
    hx = -float(np.sum(px[px > 0.0] * np.log(px[px > 0.0])))
    hy = -float(np.sum(py[py > 0.0] * np.log(py[py > 0.0])))
    return float(mi / max(math.sqrt(hx * hy), 1e-12))


def transform_metadata(label: str, params: np.ndarray, inv_params: np.ndarray, order: int = 3) -> dict[str, Any]:
    return {
        "motion_case": label,
        "transform_params_json": json.dumps([float(x) for x in np.asarray(params).reshape(6)]),
        "inverse_params_json": json.dumps([float(x) for x in np.asarray(inv_params).reshape(6)]),
        "translation_units": "voxels",
        "rotation_units": "degrees",
        "rotation_center": "image center",
        "translation_convention": "output-space voxel translation",
        "transform_direction": "forward corruption then exact inverse correction",
        "interpolation_order_for_corruption": int(order),
    }


def _metric_row(
    subject: str,
    frame_label: str,
    frame_idx: int,
    motion_case: str,
    method: str,
    corrected: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    cubic: np.ndarray,
    boundary: np.ndarray,
    interior: np.ndarray,
) -> dict[str, Any]:
    err = np.asarray(corrected, dtype=np.float32) - np.asarray(truth, dtype=np.float32)
    abs_err = np.abs(err)
    cubic_abs = np.abs(np.asarray(cubic, dtype=np.float32) - np.asarray(truth, dtype=np.float32))
    mm = np.asarray(mask, dtype=bool)
    bnd = np.asarray(boundary, dtype=bool) & mm
    inn = np.asarray(interior, dtype=bool) & mm
    return {
        "subject": subject,
        "frame_label": frame_label,
        "frame_idx": int(frame_idx),
        "motion_case": motion_case,
        "method": method,
        "method_label": METHOD_DISPLAY.get(method, method),
        "method_kind": METHOD_KIND.get(method, "unknown"),
        "MAE": float(np.mean(abs_err[mm])),
        "median_abs_error": float(np.median(abs_err[mm])),
        "RMSE": float(np.sqrt(np.mean(err[mm] * err[mm]))),
        "SSIM": ssim_3d(truth, corrected, mask=mm, strict=True),
        "PSNR": psnr(truth, corrected, mask=mm, strict=True),
        "mean_signed_error": float(np.mean(err[mm])),
        "std_signed_error": float(np.std(err[mm])),
        "percent_voxels_better_than_cubic": float(100.0 * np.mean(abs_err[mm] < cubic_abs[mm])) if method != "known_inverse_cubic" else 0.0,
        "percent_boundary_voxels_better_than_cubic": float(100.0 * np.mean(abs_err[bnd] < cubic_abs[bnd])) if method != "known_inverse_cubic" and np.any(bnd) else 0.0,
        "percent_interior_voxels_better_than_cubic": float(100.0 * np.mean(abs_err[inn] < cubic_abs[inn])) if method != "known_inverse_cubic" and np.any(inn) else 0.0,
        "n_mask_voxels": int(np.sum(mm)),
        "n_boundary_voxels": int(np.sum(bnd)),
        "n_interior_voxels": int(np.sum(inn)),
    }


def _boundary_mask(truth: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    mm = np.asarray(mask, dtype=bool)
    eroded = binary_erosion(mm, iterations=1, border_value=0)
    edge = mm & ~eroded
    grad = np.zeros_like(truth, dtype=np.float32)
    for g in np.gradient(np.asarray(truth, dtype=np.float32)):
        grad += g.astype(np.float32) * g.astype(np.float32)
    vals = grad[mm]
    high_grad = mm & (grad >= float(np.percentile(vals, 85.0))) if vals.size else edge
    boundary = edge | high_grad
    interior = mm & ~boundary
    definition = "boundary = mask edge after one binary erosion union voxels with gradient magnitude squared >= 85th percentile inside mask"
    return boundary, interior, definition


def _load_subject(subject: str, data_root: Path) -> tuple[np.ndarray, np.ndarray, Path, Path]:
    dataset_root = _resolve_dataset_root(data_root)
    bold_path = dataset_root / subject / "func" / f"{subject}_task-motorloc_bold.nii.gz"
    if not bold_path.exists():
        raise FileNotFoundError(f"Missing BOLD file: {bold_path}")
    bold, affine = load_bold_4d(bold_path)
    return bold.astype(np.float32), affine, dataset_root, bold_path


def _select_references(subject: str, bold: np.ndarray, affine: np.ndarray, out_root: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ref_idx, ref_info = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    ref_mean = np.mean(bold[..., ref_idx], axis=-1).astype(np.float32)
    mask, mask_meta = make_brain_mask(
        ref_mean,
        clean_volume=bold[..., int(ref_idx[0])],
        cfg=BrainMaskConfig(source="auto_union", threshold_method="otsu", keep_largest_component=True, fill_holes=True),
    )
    save_mask_nifti(mask, affine, out_root / "masks" / f"{subject}_step3_liao_fig11_fig15_mask.nii.gz")

    scores = np.asarray(ref_info.get("scores", np.zeros(bold.shape[-1])), dtype=np.float64)
    rows = []
    for rank, idx in enumerate(np.asarray(ref_idx, dtype=int), start=1):
        vol = bold[..., int(idx)]
        rows.append(
            {
                "subject": subject,
                "frame_idx": int(idx),
                "rank": int(rank),
                "principal_axis_discrepancy": float(scores[int(idx)]) if int(idx) < scores.size else float("nan"),
                "mean_intensity": float(np.mean(vol[mask])),
                "std_intensity": float(np.std(vol[mask])),
            }
        )
    _write_csv(rows, out_root / "metrics" / "selected_reference_frames.csv")
    meta = {
        "reference_indices": [int(x) for x in ref_idx.tolist()],
        "reference_selection": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ref_info.items()},
        "mask": mask_meta,
    }
    return ref_idx.astype(int), mask.astype(bool), meta


def _selected_frames(n_t: int, ref_idx: np.ndarray, max_frames: int = 0) -> list[tuple[str, int]]:
    frames: list[tuple[str, int]] = []
    for idx in [3, 4, 5]:
        if 0 <= idx < n_t:
            frames.append((f"manual_frame_{idx:03d}", int(idx)))
    for rank, idx in enumerate(np.asarray(ref_idx, dtype=int)[:3], start=1):
        label = f"reference_rank_{rank:02d}"
        if (label, int(idx)) not in frames:
            frames.append((label, int(idx)))
    if int(max_frames) > 0:
        return frames[: int(max_frames)]
    return frames


def _basis_for_moved(moved: np.ndarray, mask: np.ndarray, paper_config: str, seed: int) -> dict[str, Any]:
    cfg = get_liao_basis_config(paper_config)
    pool = build_liao_transform_pool_from_config(cfg, rng_seed=int(seed), include_identity=True)
    return build_liao_pca_eigenbasis(
        moved,
        pool,
        mask,
        interpolation_order=int(cfg.interpolation_order),
        variance_threshold=float(cfg.variance_threshold),
        max_components=int(cfg.max_components),
        min_components=int(cfg.min_components),
        return_pool=False,
        pca_max_voxels=25000,
        rng_seed=int(seed),
        source_volume_type="moved_volume_center_of_liao_pool",
        transform_direction="correction",
        component_scaling="singular_std",
        config_name=paper_config,
    )


def _prepare_liao_weight_basis(corrupted: np.ndarray, refs: np.ndarray, mask: np.ndarray, seed: int, paper_config: str) -> tuple[np.ndarray, np.ndarray]:
    cfg = get_liao_basis_config(paper_config)
    pool = build_liao_transform_pool_from_config(cfg, rng_seed=int(seed), include_identity=True)
    basis = build_liao_pca_eigenbasis(
        corrupted,
        pool,
        mask,
        interpolation_order=3,
        variance_threshold=0.999,
        max_components=100,
        min_components=20,
        return_pool=False,
        pca_max_voxels=25000,
        rng_seed=int(seed) + 5,
        source_volume_type="corrupted_target_for_validation",
        transform_direction="correction",
        component_scaling="singular_std",
        config_name=paper_config,
    )
    mean = np.asarray(basis["pool_mean_flat"], dtype=np.float32)
    comps = np.asarray(basis["basis_flat"], dtype=np.float32)
    return np.zeros((comps.shape[0], 6), dtype=np.float32), (mean[None, :] + comps).astype(np.float32)


def _method_availability_row(method: str, available: bool, reason: str, error: str = "") -> dict[str, Any]:
    return {
        "method": method,
        "method_label": METHOD_DISPLAY.get(method, method),
        "available": bool(available),
        "reason": reason,
        "error_message": error,
    }


def record_method_failure(rows: list[dict[str, Any]], method: str, reason: str, exc: Exception | None = None) -> None:
    err = "" if exc is None else f"{type(exc).__name__}: {exc}"
    rows.append(_method_availability_row(method, False, reason, err))


def _run_methods(
    args: argparse.Namespace,
    truth: np.ndarray,
    moved: np.ndarray,
    refs: np.ndarray,
    mask: np.ndarray,
    inv: np.ndarray,
    rng: np.random.Generator,
    availability_rows: list[dict[str, Any]],
    case_seed: int,
) -> dict[str, np.ndarray]:
    outputs: dict[str, np.ndarray] = {
        "moved_image": moved,
        "known_inverse_linear": apply_transform_from_array(moved, inv, order=1),
        "known_inverse_cubic": apply_transform_from_array(moved, inv, order=3),
    }
    availability_rows.extend(
        [
            _method_availability_row("moved_image", True, "computed"),
            _method_availability_row("known_inverse_linear", True, "computed"),
            _method_availability_row("known_inverse_cubic", True, "computed"),
        ]
    )
    try:
        outputs["known_inverse_quintic"] = apply_transform_from_array(moved, inv, order=5)
        availability_rows.append(_method_availability_row("known_inverse_quintic", True, "computed"))
    except Exception as exc:
        record_method_failure(availability_rows, "known_inverse_quintic", "scipy order=5 interpolation failed", exc)

    try:
        basis = _basis_for_moved(moved, mask, args.paper_config, case_seed)
        lms = fit_lms_weights_to_truth(basis["basis_eigenimages"], basis["pool_mean"], truth, mask, constraint="unconstrained_lstsq")
        outputs["lms_pca_diagnostic"] = np.asarray(lms["corrected_volume"], dtype=np.float32)
        availability_rows.append(_method_availability_row("lms_pca_diagnostic", True, "computed"))
    except Exception as exc:
        record_method_failure(availability_rows, "lms_pca_diagnostic", "LMS/PCA diagnostic failed", exc)

    vox_idx = sample_voxels_for_objective(
        refs,
        int(args.objective_voxels),
        rng,
        mask=mask,
        mode="full_brain_mask" if int(args.objective_voxels) <= 0 else "random_mask_subset",
    )
    cem = CEMConfig(n_steps=int(args.cem_steps), pop_size=8, n_elite=3, init_sigma=1.0, min_sigma=0.05)

    try:
        cfg = BaselineMCICALiaoConfig(
            joint_steps=int(args.liao_steps),
            objective_voxels=0,
            joint_batch_voxels=int(args.joint_batch_voxels),
            joint_eval_every=max(1, int(args.liao_steps) // 20),
            method_name="baseline_mcica_liao_pca",
        )
        out = run_baseline_mcica_liao(moved, refs, mask, rng, cfg=cfg, true_inverse_params=None)
        outputs["baseline_mcica_liao_pca"] = np.asarray(out["corrected_volume"], dtype=np.float32)
        availability_rows.append(_method_availability_row("baseline_mcica_liao_pca", True, "computed"))
    except Exception as exc:
        record_method_failure(availability_rows, "baseline_mcica_liao_pca", "Baseline MCICA Liao PCA failed", exc)

    if bool(args.run_extended_methods):
        try:
            legacy_params, legacy_basis = build_basis_from_corrupted(moved, rng, n_basis=24, t_range=(-2.5, 2.5), r_range_deg=(-2.5, 2.5), reference_volumes=refs, include_identity=True, interpolation_order=3)
            cfg = BaselineMCICAConfig(no_basis=24, no_comps=10, joint_steps=int(args.legacy_steps), joint_batch_voxels=4096, interpolation_order=3)
            out = run_baseline_mcica(moved, refs, legacy_params, legacy_basis, vox_idx, rng, cem_config=cem, baseline_config=cfg)
            outputs["baseline_mcica_legacy"] = np.asarray(out["corrected_volume"], dtype=np.float32)
            availability_rows.append(_method_availability_row("baseline_mcica_legacy", True, "computed"))
        except Exception as exc:
            record_method_failure(availability_rows, "baseline_mcica_legacy", "legacy baseline failed", exc)

        try:
            static_cfg = AdaptiveBasisConfig(n_coarse=32, top_k=4, local_per_center=4, reconstruction_mode="weighted_sum", basis_mode="liao_dense_pca")
            out = run_adaptive_basis_mcica(moved, refs, vox_idx, rng, basis_cfg=static_cfg, cem_config=cem)
            outputs["adaptive_static_liao_pca"] = np.asarray(out["corrected_volume"], dtype=np.float32)
            availability_rows.append(_method_availability_row("adaptive_static_liao_pca", True, "computed"))
        except Exception as exc:
            record_method_failure(availability_rows, "adaptive_static_liao_pca", "adaptive static Liao PCA failed", exc)

        try:
            seed = np.zeros(6, dtype=np.float32)
            cfg = DirectRefineConfig(maxiter=int(args.direct_maxiter), reconstruction_order=3, normalize_mse=True)
            out = run_direct_theta_refine(moved, refs, seed, mask, cfg=cfg, method_name="adaptive_direct_refine_liao_seed")
            outputs["adaptive_direct_refine_liao_seed"] = np.asarray(out["corrected_volume"], dtype=np.float32)
            availability_rows.append(_method_availability_row("adaptive_direct_refine_liao_seed", True, "computed"))
        except Exception as exc:
            record_method_failure(availability_rows, "adaptive_direct_refine_liao_seed", "direct refine failed", exc)

        try:
            iterative_cfg = AdaptiveIterativeConfig(rounds=1, candidates_per_round=8, n_elite=3, basis_mode="legacy")
            direct_cfg = DirectRefineConfig(maxiter=int(args.direct_maxiter), reconstruction_order=3, normalize_mse=True)
            seed_params = np.zeros(6, dtype=np.float32)
            hybrid_iter = run_adaptive_iterative_mcica(moved, refs, vox_idx, rng, cfg=iterative_cfg, cem_config=cem, method_name="adaptive_hybrid_liao_seed", seed_params=seed_params)
            refined = run_direct_theta_refine(moved, refs, hybrid_iter["estimated_params"], mask, cfg=direct_cfg, method_name="adaptive_hybrid_liao_seed")
            outputs["adaptive_hybrid_liao_seed"] = np.asarray(refined["corrected_volume"], dtype=np.float32)
            availability_rows.append(_method_availability_row("adaptive_hybrid_liao_seed", True, "computed"))
        except Exception as exc:
            record_method_failure(availability_rows, "adaptive_hybrid_liao_seed", "hybrid Liao seed failed", exc)

        if int(args.flow_steps) > 0:
            try:
                liao_params, liao_basis = _prepare_liao_weight_basis(moved, refs, mask, case_seed + 31, args.paper_config)
                fcfg = FlowConfig(steps=int(args.flow_steps), hidden_dim=32, reconstruction_mode="weighted_sum", topk_sparsify=4, basis_mode="liao_pca")
                device = "cpu"
                if bool(getattr(args, "use_gpu", False)):
                    try:
                        import torch

                        device = "cuda" if torch.cuda.is_available() else "cpu"
                    except Exception:
                        device = "cpu"
                out = run_flow_mcica(moved, refs, liao_params, liao_basis, vox_idx, device=device, cfg=fcfg)
                outputs["flow_mcica_liao_pca"] = np.asarray(out["corrected_volume"], dtype=np.float32)
                availability_rows.append(_method_availability_row("flow_mcica_liao_pca", True, f"computed on {device}"))
            except Exception as exc:
                record_method_failure(availability_rows, "flow_mcica_liao_pca", "flow method failed", exc)
        else:
            record_method_failure(availability_rows, "flow_mcica_liao_pca", "disabled by --flow-steps 0")
    else:
        for method in ["baseline_mcica_legacy", "adaptive_static_liao_pca", "adaptive_direct_refine_liao_seed", "adaptive_hybrid_liao_seed", "flow_mcica_liao_pca"]:
            record_method_failure(availability_rows, method, "disabled unless --run-extended-methods is set")

    record_method_failure(availability_rows, "fsl_mcflirt_default", "not run by this add-on unless an external FSL series wrapper is added")
    return outputs


def _plot_voxel_errors(
    outputs: dict[str, np.ndarray],
    truth: np.ndarray,
    mask: np.ndarray,
    frame_idx: int,
    motion_case: str,
    fig_dir: Path,
    sample_stride: int,
    main_only: bool,
    absolute: bool,
) -> None:
    methods = [m for m in (MAIN_METHODS if main_only else FIG11_METHODS) if m in outputs]
    flat_idx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    sample_idx = flat_idx[:: max(1, int(sample_stride))]
    if sample_idx.size == 0:
        return
    colors = {
        "moved_image": "#6b7280",
        "known_inverse_cubic": "#111827",
        "lms_pca_diagnostic": "#2563eb",
        "baseline_mcica_liao_pca": "#dc2626",
        "known_inverse_linear": "#78716c",
        "known_inverse_quintic": "#0f766e",
        "baseline_mcica_legacy": "#f97316",
        "adaptive_static_liao_pca": "#7c3aed",
        "adaptive_direct_refine_liao_seed": "#0891b2",
        "adaptive_hybrid_liao_seed": "#be123c",
        "flow_mcica_liao_pca": "#65a30d",
    }
    linestyles = {"moved_image": "--", "known_inverse_cubic": ":"}
    fig, ax = plt.subplots(figsize=(11.0, 5.5))
    truth_flat = truth.reshape(-1)
    cubic_abs = np.abs(outputs["known_inverse_cubic"].reshape(-1) - truth_flat)
    for method in methods:
        err = outputs[method].reshape(-1) - truth_flat
        vals = np.abs(err[sample_idx]) if absolute else err[sample_idx]
        abs_err = np.abs(err[flat_idx])
        label = f"{METHOD_DISPLAY.get(method, method)}: MAE={np.mean(abs_err):.4g}"
        if absolute:
            better = 0.0 if method == "known_inverse_cubic" else 100.0 * np.mean(abs_err < cubic_abs[flat_idx])
            label += f", med={np.median(abs_err):.4g}, better={better:.1f}%"
        else:
            label += f", mean signed={np.mean(err[flat_idx]):.4g}"
        ax.plot(np.arange(vals.size), vals, lw=1.0, alpha=0.85, marker=None, color=colors.get(method), ls=linestyles.get(method, "-"), label=label)
    ax.set_xlabel(f"Voxel index sample (one every {int(sample_stride)} masked voxels)")
    ax.set_ylabel("Absolute intensity difference from original motionless frame" if absolute else "Signed intensity difference from original motionless frame")
    title_kind = "absolute" if absolute else "signed"
    title_scope = "main methods" if main_only else "all available methods"
    ax.set_title(f"Liao Fig. 11-style {title_kind} voxel error, frame {frame_idx}, {motion_case} ({title_scope})")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    prefix = f"liao_fig11_{'abs' if absolute else 'signed'}"
    suffix = "_main" if main_only else ""
    path = fig_dir / f"{prefix}{suffix}_frame{int(frame_idx):03d}_{motion_case}.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _plot_summary_figures(rows: list[dict[str, Any]], out_root: Path) -> None:
    fig_dir = out_root / "figures"
    methods = [m for m in FIG11_METHODS if any(r.get("method") == m for r in rows)]
    cases = [name for name, _ in MOTION_CASES if any(r.get("motion_case") == name for r in rows)]
    for ykey, filename, ylabel in [
        ("MAE", "liao_fig11_mae_by_motion_case.png", "MAE"),
        ("percent_voxels_better_than_cubic", "liao_fig11_percent_voxels_better_than_cubic.png", "% voxels lower absolute error than cubic"),
    ]:
        fig, ax = plt.subplots(figsize=(11.0, 5.5))
        for method in methods:
            vals = []
            for case in cases:
                vv = [_safe_float(r.get(ykey)) for r in rows if r.get("method") == method and r.get("motion_case") == case]
                vals.append(float(np.nanmean(vv)) if vv else np.nan)
            if np.any(np.isfinite(vals)):
                ax.plot(np.arange(len(cases)), vals, marker="o", lw=1.8, label=METHOD_DISPLAY.get(method, method))
        ax.set_xticks(np.arange(len(cases)))
        ax.set_xticklabels(cases, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=220)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    xlabels: list[str] = []
    vals: list[float] = []
    colors: list[str] = []
    for method in [m for m in methods if m != "known_inverse_cubic"]:
        b = [_safe_float(r.get("percent_boundary_voxels_better_than_cubic")) for r in rows if r.get("method") == method]
        i = [_safe_float(r.get("percent_interior_voxels_better_than_cubic")) for r in rows if r.get("method") == method]
        xlabels.extend([METHOD_DISPLAY.get(method, method) + "\nboundary", METHOD_DISPLAY.get(method, method) + "\ninterior"])
        vals.extend([float(np.nanmean(b)) if b else np.nan, float(np.nanmean(i)) if i else np.nan])
        colors.extend(["#2563eb", "#0f766e"])
    ax.bar(np.arange(len(vals)), vals, color=colors)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("% voxels lower error than cubic")
    ax.set_title("Boundary vs interior improvement over known-transform cubic inverse")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "liao_fig11_boundary_vs_interior_better_than_cubic.png", dpi=220)
    plt.close(fig)


def _plot_better_maps(outputs: dict[str, np.ndarray], truth: np.ndarray, mask: np.ndarray, frame_idx: int, motion_case: str, fig_dir: Path) -> None:
    if "known_inverse_cubic" not in outputs:
        return
    cubic_abs = np.abs(outputs["known_inverse_cubic"] - truth)
    z = int(truth.shape[2] // 2)
    for method in ["lms_pca_diagnostic", "baseline_mcica_liao_pca", "adaptive_direct_refine_liao_seed", "adaptive_hybrid_liao_seed"]:
        if method not in outputs:
            data = np.zeros_like(truth, dtype=np.float32)
        else:
            data = np.zeros_like(truth, dtype=np.float32)
            data[mask] = np.where(np.abs(outputs[method][mask] - truth[mask]) < cubic_abs[mask], 1.0, -1.0)
        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        im = ax.imshow(np.rot90(data[:, :, z]), cmap="coolwarm", vmin=-1.0, vmax=1.0)
        ax.set_title(f"{METHOD_DISPLAY.get(method, method)}\nbeats cubic map, frame {frame_idx}, {motion_case}")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(fig_dir / f"liao_fig11_better_than_cubic_map_{method}.png", dpi=220)
        plt.close(fig)


def _run_fig11(args: argparse.Namespace, bold: np.ndarray, subject: str, ref_idx: np.ndarray, mask: np.ndarray, out_root: Path) -> list[dict[str, Any]]:
    rng = np.random.default_rng(int(args.seed))
    metrics_rows: list[dict[str, Any]] = []
    availability_rows: list[dict[str, Any]] = []
    transform_rows: list[dict[str, Any]] = []
    selected = _selected_frames(bold.shape[-1], ref_idx, int(args.max_frames))
    cases = MOTION_CASES[: int(args.max_motion_cases)] if int(args.max_motion_cases) > 0 else MOTION_CASES
    representative_outputs: dict[str, np.ndarray] | None = None
    representative_truth: np.ndarray | None = None
    representative_frame = 0
    representative_case = cases[0][0]
    boundary_definition = ""

    for fi, (frame_label, frame_idx) in enumerate(selected):
        truth = np.asarray(bold[..., int(frame_idx)], dtype=np.float32)
        ref_use = np.asarray([int(x) for x in ref_idx if int(x) != int(frame_idx)], dtype=int)
        if ref_use.size < 3:
            ref_use = np.asarray([i for i in range(min(10, bold.shape[-1])) if i != int(frame_idx)], dtype=int)
        refs = bold[..., ref_use[:10]].transpose(3, 0, 1, 2).astype(np.float32)
        boundary, interior, boundary_definition = _boundary_mask(truth, mask)
        for ci, (motion_case, params_list) in enumerate(cases):
            params = np.asarray(params_list, dtype=np.float32)
            moved = apply_transform_from_array(truth, params, order=3)
            inv = invert_params_exact(params, truth.shape)
            transform_rows.append({"subject": subject, "frame_label": frame_label, "frame_idx": int(frame_idx), **transform_metadata(motion_case, params, inv, order=3)})
            outputs = _run_methods(args, truth, moved, refs, mask, inv, rng, availability_rows, int(args.seed) + 1000 * fi + ci)
            cubic = outputs["known_inverse_cubic"]
            for method, vol in outputs.items():
                row = _metric_row(subject, frame_label, frame_idx, motion_case, method, vol, truth, mask, cubic, boundary, interior)
                metrics_rows.append(row)
            for main_only in [False, True]:
                for absolute in [False, True]:
                    _plot_voxel_errors(outputs, truth, mask, frame_idx, motion_case, out_root / "figures", int(args.sample_stride), main_only, absolute)
            if representative_outputs is None:
                representative_outputs = outputs
                representative_truth = truth
                representative_frame = int(frame_idx)
                representative_case = motion_case
    _write_csv(transform_rows, out_root / "metrics" / "fig11_transform_metadata.csv")
    _write_csv(availability_rows, out_root / "metrics" / "method_availability_fig11.csv")
    _write_csv(metrics_rows, out_root / "metrics" / "liao_fig11_frame_motion_method_summary.csv")
    if representative_outputs is not None and representative_truth is not None:
        _plot_better_maps(representative_outputs, representative_truth, mask, representative_frame, representative_case, out_root / "figures")
    _plot_summary_figures(metrics_rows, out_root)
    (out_root / "metrics" / "liao_fig11_metadata.json").write_text(
        json.dumps({"boundary_definition": boundary_definition, "sample_stride": int(args.sample_stride), "selected_frames": selected, "motion_cases": [x[0] for x in cases]}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    for row in availability_rows:
        if not bool(row.get("available")):
            _append_limit(out_root, "Fig. 11 method availability", f"{row.get('method')}: {row.get('reason')} {row.get('error_message', '')}".strip())
    return metrics_rows


def _run_multi_timepoint(args: argparse.Namespace, bold: np.ndarray, subject: str, ref_idx: np.ndarray, mask: np.ndarray, out_root: Path) -> None:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(args.seed) + 77)
    segment = np.arange(min(10, bold.shape[-1]), dtype=int)
    fixed_ref = int(ref_idx[0]) if ref_idx.size else 0
    candidates = [int(x) for x in segment if int(x) != fixed_ref]
    if not candidates:
        candidates = [int(x) for x in segment]
    severities = [np.asarray(x[1], dtype=np.float32) for x in MOTION_CASES[:5]]
    refs = bold[..., ref_idx[:10]].transpose(3, 0, 1, 2).astype(np.float32)
    modes = ["one_at_a_time_correction"] if str(args.runtime_profile) == "smoke" else ["one_at_a_time_correction", "multi_corrupted_series_correction"]
    moved_counts = [1] if str(args.runtime_profile) == "smoke" else [1, 2, 3, 5]
    for mode in modes:
        for n_moved in moved_counts:
            chosen = candidates[: min(int(n_moved), len(candidates))]
            maes_mcica: list[float] = []
            maes_cubic: list[float] = []
            ssims_mcica: list[float] = []
            better = 0
            for j, frame_idx in enumerate(chosen):
                truth = np.asarray(bold[..., frame_idx], dtype=np.float32)
                p = severities[min(j, len(severities) - 1)]
                moved = apply_transform_from_array(truth, p, order=3)
                inv = invert_params_exact(p, truth.shape)
                cubic = apply_transform_from_array(moved, inv, order=3)
                try:
                    cfg = BaselineMCICALiaoConfig(joint_steps=max(5, int(args.liao_steps) // 2), joint_batch_voxels=int(args.joint_batch_voxels), joint_eval_every=5)
                    out = run_baseline_mcica_liao(moved, refs, mask, rng, cfg=cfg)
                    mcica = np.asarray(out["corrected_volume"], dtype=np.float32)
                except Exception as exc:
                    mcica = moved
                    _append_limit(out_root, "Multi-timepoint", f"Baseline MCICA (Liao PCA/eigenbasis) failed for frame {frame_idx}: {exc}")
                mae_c = float(np.mean(np.abs(cubic[mask] - truth[mask])))
                mae_m = float(np.mean(np.abs(mcica[mask] - truth[mask])))
                maes_cubic.append(mae_c)
                maes_mcica.append(mae_m)
                ssims_mcica.append(ssim_3d(truth, mcica, mask=mask, strict=True))
                better += int(mae_m < mae_c)
            rows.append(
                {
                    "subject": subject,
                    "mode": mode,
                    "n_moved_timepoints": int(n_moved),
                    "moved_frame_indices": json.dumps(chosen),
                    "method": "baseline_mcica_liao_pca",
                    "mean_MAE": float(np.mean(maes_mcica)) if maes_mcica else float("nan"),
                    "mean_cubic_MAE": float(np.mean(maes_cubic)) if maes_cubic else float("nan"),
                    "mean_SSIM": float(np.mean(ssims_mcica)) if ssims_mcica else float("nan"),
                    "percent_cases_better_than_cubic": float(100.0 * better / max(1, len(chosen))),
                }
            )
    _write_csv(rows, out_root / "metrics" / "multi_timepoint_motion_summary.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for mode in sorted({r["mode"] for r in rows}):
        rr = [r for r in rows if r["mode"] == mode]
        ax.plot([r["n_moved_timepoints"] for r in rr], [r["mean_MAE"] for r in rr], marker="o", label=mode)
    ax.set_xlabel("Number of synthetically moved frames")
    ax.set_ylabel("Mean MAE across moved frames")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "multi_timepoint_mae_vs_num_moved_frames.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for mode in sorted({r["mode"] for r in rows}):
        rr = [r for r in rows if r["mode"] == mode]
        ax.plot([r["n_moved_timepoints"] for r in rr], [r["percent_cases_better_than_cubic"] for r in rr], marker="o", label=mode)
    ax.set_xlabel("Number of synthetically moved frames")
    ax.set_ylabel("% cases lower MAE than cubic")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "multi_timepoint_percent_cases_better_than_cubic.png", dpi=220)
    plt.close(fig)


def _run_reference_corruption(args: argparse.Namespace, bold: np.ndarray, subject: str, ref_idx: np.ndarray, mask: np.ndarray, out_root: Path) -> None:
    rng = np.random.default_rng(int(args.seed) + 144)
    target_idx = int(ref_idx[0]) if ref_idx.size else 0
    truth = np.asarray(bold[..., target_idx], dtype=np.float32)
    p = np.asarray(MOTION_CASES[0][1], dtype=np.float32)
    moved = apply_transform_from_array(truth, p, order=3)
    inv = invert_params_exact(p, truth.shape)
    cubic = apply_transform_from_array(moved, inv, order=3)
    cubic_mae = float(np.mean(np.abs(cubic[mask] - truth[mask])))
    ref_base = [int(x) for x in ref_idx if int(x) != target_idx]
    ref_base = (ref_base + [i for i in range(bold.shape[-1]) if i not in ref_base and i != target_idx])[:9]
    rows = []
    n_corr_values = range(2) if str(args.runtime_profile) == "smoke" else range(8)
    for n_corr in n_corr_values:
        refs = bold[..., ref_base[:9]].transpose(3, 0, 1, 2).astype(np.float32)
        for j in range(min(n_corr, refs.shape[0])):
            rp = rng.uniform([-0.20, -0.20, -0.20, -1.0, -1.0, -1.0], [0.20, 0.20, 0.20, 1.0, 1.0, 1.0]).astype(np.float32)
            refs[j] = apply_transform_from_array(refs[j], rp, order=3)
        try:
            cfg = BaselineMCICALiaoConfig(joint_steps=max(5, int(args.liao_steps) // 2), joint_batch_voxels=int(args.joint_batch_voxels), joint_eval_every=5)
            out = run_baseline_mcica_liao(moved, refs, mask, rng, cfg=cfg)
            mcica = np.asarray(out["corrected_volume"], dtype=np.float32)
            mcica_mae = float(np.mean(np.abs(mcica[mask] - truth[mask])))
        except Exception as exc:
            mcica_mae = float("nan")
            _append_limit(out_root, "Reference corruption", f"Baseline MCICA (Liao PCA/eigenbasis) failed for n_corrupted={n_corr}: {exc}")
        rows.append({"subject": subject, "n_corrupted_reference_frames": int(n_corr), "baseline_mcica_liao_pca_MAE": mcica_mae, "known_inverse_cubic_MAE": cubic_mae, "mcica_better_than_cubic": bool(mcica_mae < cubic_mae) if np.isfinite(mcica_mae) else False})
    _write_csv(rows, out_root / "metrics" / "reference_corruption_robustness.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot([r["n_corrupted_reference_frames"] for r in rows], [r["baseline_mcica_liao_pca_MAE"] for r in rows], marker="o", label=METHOD_DISPLAY["baseline_mcica_liao_pca"])
    ax.axhline(cubic_mae, color="#111827", ls="--", label=METHOD_DISPLAY["known_inverse_cubic"])
    ax.set_xlabel("Number of corrupted reference frames")
    ax.set_ylabel("MAE")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "reference_corruption_mae_vs_n_corrupted_refs.png", dpi=220)
    plt.close(fig)


def _run_between_slice(args: argparse.Namespace, bold: np.ndarray, subject: str, ref_idx: np.ndarray, mask: np.ndarray, out_root: Path) -> None:
    frame_idx = 3 if bold.shape[-1] > 3 else 0
    truth = np.asarray(bold[..., frame_idx], dtype=np.float32)
    base = np.asarray(MOTION_CASES[2][1], dtype=np.float32)
    moved = np.zeros_like(truth, dtype=np.float32)
    nz = truth.shape[2]
    for z0, z1, scale in [(0, int(0.25 * nz), 0.6), (int(0.25 * nz), int(0.50 * nz), 0.8), (int(0.50 * nz), int(0.75 * nz), 1.0), (int(0.75 * nz), nz, 1.2)]:
        moved_part = apply_transform_from_array(truth, base * float(scale), order=3)
        moved[:, :, z0:z1] = moved_part[:, :, z0:z1]
    inv = invert_params_exact(base, truth.shape)
    cubic = apply_transform_from_array(moved, inv, order=3)
    refs = bold[..., ref_idx[:10]].transpose(3, 0, 1, 2).astype(np.float32)
    rng = np.random.default_rng(int(args.seed) + 199)
    try:
        basis = _basis_for_moved(moved, mask, args.paper_config, int(args.seed) + 199)
        lms = fit_lms_weights_to_truth(basis["basis_eigenimages"], basis["pool_mean"], truth, mask, constraint="unconstrained_lstsq")
        lms_vol = np.asarray(lms["corrected_volume"], dtype=np.float32)
    except Exception as exc:
        lms_vol = moved
        _append_limit(out_root, "Between-slice", f"LMS/PCA diagnostic failed: {exc}")
    try:
        cfg = BaselineMCICALiaoConfig(joint_steps=max(5, int(args.liao_steps) // 2), joint_batch_voxels=int(args.joint_batch_voxels), joint_eval_every=5)
        out = run_baseline_mcica_liao(moved, refs, mask, rng, cfg=cfg)
        mcica = np.asarray(out["corrected_volume"], dtype=np.float32)
    except Exception as exc:
        mcica = moved
        _append_limit(out_root, "Between-slice", f"Baseline MCICA (Liao PCA/eigenbasis) failed: {exc}")
    vols = {"moved_image": moved, "known_inverse_cubic": cubic, "lms_pca_diagnostic": lms_vol, "baseline_mcica_liao_pca": mcica}
    rows = []
    for method, vol in vols.items():
        for z in range(nz):
            roi = mask[:, :, z]
            if np.any(roi):
                rows.append({"subject": subject, "slice_index": int(z), "method": method, "method_label": METHOD_DISPLAY.get(method, method), "MAE": float(np.mean(np.abs(vol[:, :, z][roi] - truth[:, :, z][roi])))})
    _write_csv(rows, out_root / "metrics" / "between_slice_motion_summary.csv")
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    flat_idx = np.flatnonzero(mask.reshape(-1))[:: max(1, int(args.sample_stride))]
    for method, vol in vols.items():
        err = (vol - truth).reshape(-1)[flat_idx]
        ax.plot(np.arange(err.size), err, lw=1.0, label=METHOD_DISPLAY.get(method, method))
    ax.set_xlabel(f"Voxel index sample (one every {int(args.sample_stride)} masked voxels)")
    ax.set_ylabel("Signed intensity difference")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "between_slice_motion_voxel_error.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for method in vols:
        rr = [r for r in rows if r["method"] == method]
        ax.plot([r["slice_index"] for r in rr], [r["MAE"] for r in rr], marker=".", lw=1.4, label=METHOD_DISPLAY.get(method, method))
    ax.set_xlabel("Slice index")
    ax.set_ylabel("MAE")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "between_slice_motion_mae_by_slice.png", dpi=220)
    plt.close(fig)


def _run_fig15(args: argparse.Namespace, bold: np.ndarray, subject: str, ref_idx: np.ndarray, mask: np.ndarray, out_root: Path) -> None:
    rng = np.random.default_rng(int(args.seed) + 515)
    n_t = min(int(args.mi_timepoints), bold.shape[-1])
    timepoints = np.arange(n_t, dtype=int)
    ref_tp = int(ref_idx[0]) if ref_idx.size else 0
    ref_tp = int(min(ref_tp, bold.shape[-1] - 1))
    ref_vol = np.asarray(bold[..., ref_tp], dtype=np.float32)
    refs = bold[..., ref_idx[:10]].transpose(3, 0, 1, 2).astype(np.float32)
    methods_data: dict[str, list[tuple[int, float]]] = {m: [] for m in ["corrupted_input", "known_inverse_cubic", "baseline_mcica_liao_pca"]}
    for j, tp in enumerate(timepoints):
        truth = np.asarray(bold[..., int(tp)], dtype=np.float32)
        p = np.asarray(MOTION_CASES[j % len(MOTION_CASES)][1], dtype=np.float32)
        moved = apply_transform_from_array(truth, p, order=3)
        inv = invert_params_exact(p, truth.shape)
        cubic = apply_transform_from_array(moved, inv, order=3)
        try:
            cfg = BaselineMCICALiaoConfig(joint_steps=max(5, int(args.liao_steps) // 2), joint_batch_voxels=int(args.joint_batch_voxels), joint_eval_every=5)
            out = run_baseline_mcica_liao(moved, refs, mask, rng, cfg=cfg)
            mcica = np.asarray(out["corrected_volume"], dtype=np.float32)
        except Exception as exc:
            mcica = moved
            _append_limit(out_root, "Fig. 15 MI", f"Baseline MCICA (Liao PCA/eigenbasis) failed for frame {tp}: {exc}")
        for method, vol in [("corrupted_input", moved), ("known_inverse_cubic", cubic), ("baseline_mcica_liao_pca", mcica)]:
            methods_data[method].append((int(tp), histogram_mutual_information(ref_vol, vol, mask, n_bins=int(args.mi_bins), normalized=False)))

    baseline_rows = [
        {"subject": subject, "reference_timepoint": ref_tp, "timepoint": tp, "method": "corrupted_input", "method_label": "Original/corrupted input", "MI": mi}
        for tp, mi in methods_data["corrupted_input"]
    ] + [
        {"subject": subject, "reference_timepoint": ref_tp, "timepoint": tp, "method": "baseline_mcica_liao_pca", "method_label": METHOD_DISPLAY["baseline_mcica_liao_pca"], "MI": mi}
        for tp, mi in methods_data["baseline_mcica_liao_pca"]
    ]
    all_rows = []
    for method, vals in methods_data.items():
        for tp, mi in vals:
            all_rows.append({"subject": subject, "reference_timepoint": ref_tp, "timepoint": tp, "method": method, "method_label": METHOD_DISPLAY.get(method, "Corrupted input" if method == "corrupted_input" else method), "MI": mi})
    _write_csv(baseline_rows, out_root / "metrics" / "liao_fig15_baseline_mcica_liao_pca_mi.csv")
    _write_csv(all_rows, out_root / "metrics" / "liao_fig15_all_methods_mi.csv")
    meta = {
        "n_bins": int(args.mi_bins),
        "mask_definition": "Step3 auto_union brain mask from selected reference mean",
        "intensity_normalization": "0.5-99.5 percentile clipping per pair before fixed-bin histogram",
        "reference_timepoint": int(ref_tp),
        "timepoints_used": [int(x) for x in timepoints.tolist()],
        "whether_mi_is_raw_or_normalized": "raw",
    }
    (out_root / "metrics" / "mi_estimator_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def plot_mi(rows: list[dict[str, Any]], path: Path, title: str, split: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        markers = ["o", "s", "^", "D", "v", "P", "X"]
        for i, method in enumerate(sorted({r["method"] for r in rows})):
            rr = [r for r in rows if r["method"] == method]
            ax.plot([r["timepoint"] for r in rr], [r["MI"] for r in rr], marker=markers[i % len(markers)], alpha=0.75, label=rr[0]["method_label"])
        ax.set_xlabel("Time point / frame")
        ax.set_ylabel("Mutual information with reference frame")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        fig.savefig(path, dpi=220)
        plt.close(fig)

    plot_mi(baseline_rows, out_root / "figures" / "liao_fig15_baseline_mcica_liao_pca_mi_curve.png", "Liao Fig. 15-style MI with fixed reference frame")
    plot_mi(all_rows, out_root / "figures" / "liao_fig15_all_methods_mi_spaghetti.png", "Liao Fig. 15-style MI, all available methods")
    plot_mi(all_rows, out_root / "figures" / "liao_fig15_all_methods_mi_spaghetti_split.png", "Liao Fig. 15-style MI, compact method set")
    corrupted = {int(tp): mi for tp, mi in methods_data["corrupted_input"]}
    summary_rows = []
    for method, vals in methods_data.items():
        mis = np.asarray([mi for _, mi in vals], dtype=np.float64)
        deltas = np.asarray([mi - corrupted.get(int(tp), np.nan) for tp, mi in vals], dtype=np.float64)
        summary_rows.append(
            {
                "subject": subject,
                "method": method,
                "method_label": METHOD_DISPLAY.get(method, "Corrupted input" if method == "corrupted_input" else method),
                "mean_MI": float(np.nanmean(mis)),
                "median_MI": float(np.nanmedian(mis)),
                "delta_mean_MI_vs_corrupted": float(np.nanmean(deltas)),
                "percent_timepoints_MI_increased_vs_corrupted": float(100.0 * np.nanmean(deltas > 0.0)),
            }
        )
    _write_csv(summary_rows, out_root / "metrics" / "liao_fig15_mi_summary.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(np.arange(len(summary_rows)), [r["delta_mean_MI_vs_corrupted"] for r in summary_rows], color="#2563eb")
    ax.set_xticks(np.arange(len(summary_rows)))
    ax.set_xticklabels([r["method_label"] for r in summary_rows], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Delta mean MI vs corrupted")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "liao_fig15_mi_summary_bar.png", dpi=220)
    plt.close(fig)


def _write_placeholder_png(path: Path, title: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.text(0.5, 0.5, title, ha="center", va="center", wrap=True)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _ensure_acceptance_placeholders(out_root: Path) -> None:
    # Placeholders are only for figures whose underlying optional method did not run.
    for rel, title in [
        ("figures/liao_fig11_mae_by_motion_case.png", "Fig. 11 MAE by motion case unavailable"),
        ("figures/liao_fig11_percent_voxels_better_than_cubic.png", "Fig. 11 percent better unavailable"),
        ("figures/liao_fig11_boundary_vs_interior_better_than_cubic.png", "Boundary/interior unavailable"),
        ("figures/liao_fig15_baseline_mcica_liao_pca_mi_curve.png", "Fig. 15 baseline MI unavailable"),
        ("figures/liao_fig15_all_methods_mi_spaghetti.png", "Fig. 15 all-method MI unavailable"),
        ("figures/liao_fig15_mi_summary_bar.png", "Fig. 15 MI summary unavailable"),
        ("figures/reference_corruption_mae_vs_n_corrupted_refs.png", "Reference corruption unavailable"),
        ("figures/multi_timepoint_mae_vs_num_moved_frames.png", "Multi-timepoint MAE unavailable"),
    ]:
        _write_placeholder_png(out_root / rel, title)


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_root = Path(args.results_root)
    for sub in ["metrics", "figures", "logs", "masks"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bold, affine, dataset_root, bold_path = _load_subject(args.subject, Path(args.data_root))
    ref_idx, mask, ref_meta = _select_references(args.subject, bold, affine, out_root)
    _run_fig11(args, bold, args.subject, ref_idx, mask, out_root)
    _run_multi_timepoint(args, bold, args.subject, ref_idx, mask, out_root)
    _run_reference_corruption(args, bold, args.subject, ref_idx, mask, out_root)
    if not bool(args.skip_between_slice):
        _run_between_slice(args, bold, args.subject, ref_idx, mask, out_root)
    else:
        _write_csv([{"status": "skipped", "reason": "--skip-between-slice"}], out_root / "metrics" / "between_slice_motion_summary.csv")
        _append_limit(out_root, "Between-slice", "Skipped by --skip-between-slice.")
    _run_fig15(args, bold, args.subject, ref_idx, mask, out_root)
    _ensure_acceptance_placeholders(out_root)
    meta = {
        "script": "run_liao_fig11_fig15_validation.py",
        "subject": args.subject,
        "dataset_root": str(dataset_root),
        "bold_path": str(bold_path),
        "bold_shape": list(map(int, bold.shape)),
        "results_root": str(out_root),
        "paper_config": args.paper_config,
        "runtime_sec": float(time.time() - t0),
        "reference_metadata": ref_meta,
        "runtime_profile": args.runtime_profile,
    }
    (out_root / "metrics" / "liao_fig11_fig15_validation_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    if not (out_root / "RUN_LIMITATIONS.md").exists():
        (out_root / "RUN_LIMITATIONS.md").write_text("# RUN LIMITATIONS\n\n- No method failures were recorded by the validation script.\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step3 Liao Fig. 11/Fig. 15 validation add-on.")
    parser.add_argument("--subject", default="sub-xp101")
    parser.add_argument("--data-root", default="/scratch/earasteh/MCICA/Data")
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--paper-config", default="liao_full_375_pca100")
    parser.add_argument("--seed", type=int, default=20260525)
    parser.add_argument("--runtime-profile", choices=["balanced", "full", "smoke"], default="balanced")
    parser.add_argument("--sample-stride", type=int, default=200)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-motion-cases", type=int, default=0)
    parser.add_argument("--liao-steps", type=int, default=80)
    parser.add_argument("--legacy-steps", type=int, default=40)
    parser.add_argument("--cem-steps", type=int, default=3)
    parser.add_argument("--flow-steps", type=int, default=0)
    parser.add_argument("--direct-maxiter", type=int, default=2)
    parser.add_argument("--objective-voxels", type=int, default=5000)
    parser.add_argument("--joint-batch-voxels", type=int, default=6000)
    parser.add_argument("--mi-bins", type=int, default=64)
    parser.add_argument("--mi-timepoints", type=int, default=10)
    parser.add_argument("--run-extended-methods", action="store_true")
    parser.add_argument("--skip-between-slice", action="store_true")
    parser.add_argument("--use-gpu", action="store_true")
    args = parser.parse_args()
    if args.runtime_profile == "smoke":
        args.max_frames = args.max_frames or 1
        args.max_motion_cases = args.max_motion_cases or 1
        args.liao_steps = min(int(args.liao_steps), 5)
        args.legacy_steps = min(int(args.legacy_steps), 5)
        args.cem_steps = min(int(args.cem_steps), 1)
        args.flow_steps = 0
        args.direct_maxiter = min(int(args.direct_maxiter), 2)
        args.mi_timepoints = min(int(args.mi_timepoints), 3)
    elif args.runtime_profile == "full":
        args.run_extended_methods = True
        args.flow_steps = max(int(args.flow_steps), 10)
        args.liao_steps = max(int(args.liao_steps), 300)
    meta = run(args)
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
