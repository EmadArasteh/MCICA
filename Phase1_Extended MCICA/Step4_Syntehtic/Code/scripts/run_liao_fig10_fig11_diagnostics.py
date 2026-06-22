#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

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
    fit_mcica_infomax_weights,
    get_liao_basis_config,
    write_objective_trace_csv,
)
from mcica.metrics import mse, ssim_3d
from mcica.synthetic import select_reference_timepoints_paper
from mcica.transforms import apply_transform_from_array, invert_params_exact

DEFAULT_TRANSLATION_VALUES = [-1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
DEFAULT_ROTATION_VALUES = [-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
DEFAULT_COMPONENT_K_VALUES = [5, 10, 20, 32, 50, 64, 100, 150, 200]
DEFAULT_COMPONENT_DISPLACEMENTS = {
    "paper_representative": np.asarray([0.12, 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32),
    "larger_x075": np.asarray([0.75, 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32),
}


from synthetic_dataset_utils import BRAINWEB_DATA_ROOT, DEFAULT_SUBJECT, resolve_dataset_root

def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _readable_float(x: Any) -> float:
    try:
        v = float(x)
    except Exception:
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def _mae(truth: np.ndarray, vol: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(vol, dtype=np.float32)[mask] - np.asarray(truth, dtype=np.float32)[mask])))


def _metric_pack(prefix: str, truth: np.ndarray, vol: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    return {
        f"{prefix}_mae": _mae(truth, vol, mask),
        f"{prefix}_mse": mse(truth, vol, mask=mask, strict=True),
        f"{prefix}_ssim": ssim_3d(truth, vol, mask=mask, strict=True),
    }


def _parse_float_list(raw: str | None, default: list[float]) -> np.ndarray:
    if raw is None or not str(raw).strip():
        return np.asarray(default, dtype=np.float32)
    values = [float(item.strip()) for item in str(raw).split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one numeric value in comma-separated float list.")
    return np.asarray(values, dtype=np.float32)


def _parse_int_list(raw: str | None, default: list[int]) -> list[int]:
    if raw is None or not str(raw).strip():
        return [int(v) for v in default]
    values = [int(item.strip()) for item in str(raw).split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one numeric value in comma-separated integer list.")
    return values


def _component_displacements_from_args(args: argparse.Namespace) -> list[tuple[str, np.ndarray]]:
    if args.component_displacements:
        names = [item.strip() for item in str(args.component_displacements).split(",") if item.strip()]
        unknown = [name for name in names if name not in DEFAULT_COMPONENT_DISPLACEMENTS]
        if unknown:
            raise ValueError(f"Unknown component displacement names: {unknown}")
        return [(name, DEFAULT_COMPONENT_DISPLACEMENTS[name].copy()) for name in names]
    return [(name, delta.copy()) for name, delta in DEFAULT_COMPONENT_DISPLACEMENTS.items()]


def _load_subject(subject: str, data_root: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    dataset_root = resolve_dataset_root(data_root)
    bold_path = dataset_root / subject / "func" / f"{subject}_task-motorloc_bold.nii.gz"
    if not bold_path.exists():
        raise FileNotFoundError(f"Missing BOLD file: {bold_path}")
    bold, affine = load_bold_4d(bold_path)
    return bold.astype(np.float32), affine, dataset_root


def _reference_payload(subject: str, bold: np.ndarray, affine: np.ndarray, out_root: Path) -> tuple[int, np.ndarray, np.ndarray, dict[str, Any]]:
    ref_idx, ref_info = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    t0 = int(ref_idx[0]) if ref_idx.size else 0
    ref_use = np.asarray([int(x) for x in ref_idx if int(x) != t0], dtype=int)
    if ref_use.size < 3:
        ref_use = np.asarray([i for i in range(min(10, bold.shape[-1])) if i != t0], dtype=int)
    refs = bold[..., ref_use].transpose(3, 0, 1, 2).astype(np.float32)
    ref_mean = np.mean(bold[..., ref_idx], axis=-1).astype(np.float32)
    mask, mask_meta = make_brain_mask(
        ref_mean,
        clean_volume=bold[..., t0],
        cfg=BrainMaskConfig(source="auto_union", threshold_method="otsu", keep_largest_component=True, fill_holes=True),
    )
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    save_mask_nifti(mask, affine, out_root / "masks" / f"{subject}_step3_liao_diag_mask.nii.gz")
    meta = {
        "reference_indices": ref_idx.astype(int).tolist(),
        "reference_indices_used_for_mcica": ref_use.astype(int).tolist(),
        "selected_frame": int(t0),
        "reference_selection": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ref_info.items()},
        "mask": mask_meta,
    }
    return t0, refs, mask, meta


def _basis_for_volume(
    moved: np.ndarray,
    mask: np.ndarray,
    paper_config: str,
    rng_seed: int,
    max_components: int | None = None,
    include_transform: np.ndarray | None = None,
    return_pool: bool = False,
) -> dict[str, Any]:
    cfg = get_liao_basis_config(paper_config)
    pool = build_liao_transform_pool_from_config(cfg, rng_seed=int(rng_seed), include_identity=True)
    if include_transform is not None:
        pool = np.unique(np.round(np.concatenate([pool, np.asarray(include_transform, dtype=np.float32).reshape(1, 6)], axis=0), 6), axis=0).astype(np.float32)
    return build_liao_pca_eigenbasis(
        moved,
        pool,
        mask,
        interpolation_order=int(cfg.interpolation_order),
        variance_threshold=float(cfg.variance_threshold),
        max_components=int(max_components or cfg.max_components),
        min_components=int(min(cfg.min_components, max_components or cfg.max_components)),
        return_pool=bool(return_pool),
        pca_max_voxels=25000,
        rng_seed=int(rng_seed),
        source_volume_type="moved_volume_center_of_liao_pool",
        transform_direction="correction",
        component_scaling="singular_std",
        config_name=paper_config,
    )


def _pct_better(candidate: np.ndarray | None, oracle: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    if candidate is None:
        return float("nan")
    cand_err = np.abs(np.asarray(candidate, dtype=np.float32)[mask] - truth[mask])
    oracle_err = np.abs(np.asarray(oracle, dtype=np.float32)[mask] - truth[mask])
    return float(100.0 * np.mean(cand_err < oracle_err))


def _plot_sweep(rows: list[dict[str, Any]], x_key: str, title: str, out_path: Path, ylabel: str = "MAE") -> None:
    if not rows:
        return
    xs = np.asarray([float(r["sweep_value"]) for r in rows], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    specs = [
        ("movement_mae", "Moved image", "#6b7280", "--"),
        ("oracle_cubic_mae", "Known inverse cubic", "#111827", "-"),
        ("lms_pca_mae", "LMS/PCA diagnostic", "#2563eb", "-"),
        ("mcica_pca_mae", "MCICA/PCA", "#dc2626", "-"),
    ]
    if ylabel.upper() == "SSIM":
        specs = [
            ("movement_ssim", "Moved image", "#6b7280", "--"),
            ("oracle_cubic_ssim", "Known inverse cubic", "#111827", "-"),
            ("lms_pca_ssim", "LMS/PCA diagnostic", "#2563eb", "-"),
            ("mcica_pca_ssim", "MCICA/PCA", "#dc2626", "-"),
        ]
    vals_by_key: dict[str, np.ndarray] = {}
    for key, label, color, ls in specs:
        ys = np.asarray([_readable_float(r.get(key)) for r in rows], dtype=np.float64)
        vals_by_key[key] = ys
        if np.any(np.isfinite(ys)):
            ax.plot(xs, ys, marker="o", lw=2.0, ls=ls, color=color, label=label)
    if ylabel.upper() != "SSIM":
        oracle = vals_by_key.get("oracle_cubic_mae")
        for key, color, label in [("lms_pca_mae", "#bfdbfe", "LMS/PCA below cubic"), ("mcica_pca_mae", "#fecaca", "MCICA/PCA below cubic")]:
            ys = vals_by_key.get(key)
            if ys is not None and oracle is not None:
                ok = np.isfinite(ys) & np.isfinite(oracle) & (ys < oracle)
                if np.any(ok):
                    ax.fill_between(xs, np.nanmin(np.vstack([ys, oracle]), axis=0), np.nanmax(np.vstack([ys, oracle]), axis=0), where=ok, color=color, alpha=0.35, label=label)
    ax.set_xlabel(x_key)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _run_one_displacement(
    subject: str,
    frame: int,
    truth: np.ndarray,
    refs: np.ndarray,
    mask: np.ndarray,
    delta: np.ndarray,
    paper_config: str,
    sweep_type: str,
    sweep_value: float,
    rng_seed: int,
    run_mcica: bool,
    mcica_steps: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray | None, np.ndarray, list[dict[str, Any]]]:
    moved = apply_transform_from_array(truth, delta, order=3)
    inv = invert_params_exact(delta, truth.shape)
    oracle_linear = apply_transform_from_array(moved, inv, order=1)
    oracle_cubic = apply_transform_from_array(moved, inv, order=3)
    oracle_quintic = apply_transform_from_array(moved, inv, order=5)
    basis = _basis_for_volume(moved, mask, paper_config, rng_seed=int(rng_seed))
    lms = fit_lms_weights_to_truth(basis["basis_eigenimages"], basis["pool_mean"], truth, mask, constraint="unconstrained_lstsq")
    mcica_vol = None
    mcica_ssim = float("nan")
    mcica_mae = float("nan")
    mcica_trace: list[dict[str, Any]] = []
    if run_mcica:
        mcica = fit_mcica_infomax_weights(
            basis["basis_eigenimages"],
            basis["pool_mean"],
            refs,
            mask,
            constraint="unit_l2",
            joint_steps=int(mcica_steps),
            batch_voxels=12000,
            objective_voxels=0,
            rng_seed=int(rng_seed) + 101,
            eval_every=max(5, int(mcica_steps) // 25),
        )
        mcica_vol = np.asarray(mcica["corrected_volume"], dtype=np.float32)
        mcica_mae = _mae(truth, mcica_vol, mask)
        mcica_ssim = ssim_3d(truth, mcica_vol, mask=mask, strict=True)
        mcica_trace = mcica.get("objective_trace", [])
    row: dict[str, Any] = {
        "subject": subject,
        "frame": int(frame),
        "sweep_type": sweep_type,
        "sweep_value": float(sweep_value),
        "delta_params_json": json.dumps([float(x) for x in delta.tolist()], separators=(",", ":")),
        "movement_mae": _mae(truth, moved, mask),
        "oracle_linear_mae": _mae(truth, oracle_linear, mask),
        "oracle_cubic_mae": _mae(truth, oracle_cubic, mask),
        "oracle_quintic_mae": _mae(truth, oracle_quintic, mask),
        "lms_pca_mae": float(lms["mae"]),
        "mcica_pca_mae": mcica_mae,
        "movement_ssim": ssim_3d(truth, moved, mask=mask, strict=True),
        "oracle_cubic_ssim": ssim_3d(truth, oracle_cubic, mask=mask, strict=True),
        "lms_pca_ssim": float(lms["ssim"]),
        "mcica_pca_ssim": mcica_ssim,
        "n_pool": int(basis["n_pool"]),
        "n_pca_components": int(basis["n_components_retained"]),
        "pca_variance_captured": float(basis["metadata"]["pca_variance_captured"]),
        "pct_voxels_lms_better_than_oracle": _pct_better(np.asarray(lms["corrected_volume"], dtype=np.float32), oracle_cubic, truth, mask),
        "pct_voxels_mcica_better_than_oracle": _pct_better(mcica_vol, oracle_cubic, truth, mask),
        "mcica_run": bool(run_mcica),
    }
    return row, np.asarray(lms["corrected_volume"], dtype=np.float32), mcica_vol, oracle_cubic, mcica_trace


def _run_sweeps(args: argparse.Namespace, truth: np.ndarray, refs: np.ndarray, mask: np.ndarray, out_root: Path, frame: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    translation_values = _parse_float_list(args.translation_values, DEFAULT_TRANSLATION_VALUES)
    rotation_values = _parse_float_list(args.rotation_values, DEFAULT_ROTATION_VALUES)
    translation_rows: list[dict[str, Any]] = []
    rotation_rows: list[dict[str, Any]] = []
    for i, val in enumerate(translation_values):
        run_mcica = args.mcica_sweep_mode == "all" or (args.mcica_sweep_mode == "representative" and abs(float(val) - 0.25) < 1e-6)
        delta = np.asarray([float(val), 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32)
        row, _, _, _, _ = _run_one_displacement(args.subject, frame, truth, refs, mask, delta, args.paper_config, "translation_x", float(val), int(args.seed) + i, run_mcica, int(args.mcica_steps))
        translation_rows.append(row)
        print(f"[liao-diagnostics] translation {val}: LMS MAE={row['lms_pca_mae']:.6g}, cubic MAE={row['oracle_cubic_mae']:.6g}", flush=True)
    for i, val in enumerate(rotation_values):
        run_mcica = args.mcica_sweep_mode == "all" or (args.mcica_sweep_mode == "representative" and abs(float(val) - 1.0) < 1e-6)
        delta = np.asarray([0.12, 0.12, 0.12, 1.0, 1.0, float(val)], dtype=np.float32)
        row, _, _, _, _ = _run_one_displacement(args.subject, frame, truth, refs, mask, delta, args.paper_config, "rotation_z", float(val), int(args.seed) + 100 + i, run_mcica, int(args.mcica_steps))
        rotation_rows.append(row)
        print(f"[liao-diagnostics] rotation {val}: LMS MAE={row['lms_pca_mae']:.6g}, cubic MAE={row['oracle_cubic_mae']:.6g}", flush=True)
    metrics_dir = out_root / "metrics"
    figures_dir = out_root / "figures"
    _write_csv(translation_rows, metrics_dir / "liao_fig10_translation_sweep.csv")
    _write_csv(rotation_rows, metrics_dir / "liao_fig10_rotation_sweep.csv")
    _plot_sweep(translation_rows, "x shift (voxels)", "Figure L1: Liao Fig. 10-style translation sweep", figures_dir / "liao_fig10_translation_mae_vs_shift.png")
    _plot_sweep(rotation_rows, "z rotation (degrees)", "Figure L2: Liao Fig. 10-style rotation sweep", figures_dir / "liao_fig10_rotation_mae_vs_rotation.png")
    _plot_sweep(translation_rows, "x shift (voxels)", "Figure L1 supplement: translation SSIM", figures_dir / "liao_fig10_translation_ssim_vs_shift.png", ylabel="SSIM")
    _plot_sweep(rotation_rows, "z rotation (degrees)", "Figure L2 supplement: rotation SSIM", figures_dir / "liao_fig10_rotation_ssim_vs_rotation.png", ylabel="SSIM")
    return translation_rows, rotation_rows


def _run_component_sweep(args: argparse.Namespace, truth: np.ndarray, refs: np.ndarray, mask: np.ndarray, out_root: Path, frame: int) -> list[dict[str, Any]]:
    deltas = _component_displacements_from_args(args)
    k_values = _parse_int_list(args.component_k_values, DEFAULT_COMPONENT_K_VALUES)
    rows: list[dict[str, Any]] = []
    for di, (name, delta) in enumerate(deltas):
        moved = apply_transform_from_array(truth, delta, order=3)
        inv = invert_params_exact(delta, truth.shape)
        oracle = apply_transform_from_array(moved, inv, order=3)
        basis = _basis_for_volume(moved, mask, args.paper_config, rng_seed=int(args.seed) + 300 + di, max_components=max(k_values))
        max_k = int(basis["basis_eigenimages"].shape[0])
        for k in k_values:
            kk = int(min(k, max_k))
            lms = fit_lms_weights_to_truth(basis["basis_eigenimages"][:kk], basis["pool_mean"], truth, mask, constraint="unconstrained_lstsq")
            mcica_mae = float("nan")
            mcica_ssim = float("nan")
            run_mcica = bool(args.component_mcica and kk in {20, 100, max_k})
            if run_mcica:
                mcica = fit_mcica_infomax_weights(
                    basis["basis_eigenimages"][:kk],
                    basis["pool_mean"],
                    refs,
                    mask,
                    constraint="unit_l2",
                    joint_steps=int(args.mcica_steps),
                    batch_voxels=12000,
                    rng_seed=int(args.seed) + 400 + kk,
                    eval_every=max(5, int(args.mcica_steps) // 25),
                )
                mcica_mae = _mae(truth, mcica["corrected_volume"], mask)
                mcica_ssim = ssim_3d(truth, mcica["corrected_volume"], mask=mask, strict=True)
            rows.append(
                {
                    "subject": args.subject,
                    "frame": int(frame),
                    "displacement_name": name,
                    "k_requested": int(k),
                    "k_used": int(kk),
                    "oracle_cubic_mae": _mae(truth, oracle, mask),
                    "oracle_cubic_ssim": ssim_3d(truth, oracle, mask=mask, strict=True),
                    "lms_pca_mae": float(lms["mae"]),
                    "lms_pca_ssim": float(lms["ssim"]),
                    "mcica_pca_mae": mcica_mae,
                    "mcica_pca_ssim": mcica_ssim,
                    "mcica_run": run_mcica,
                    "n_pool": int(basis["n_pool"]),
                    "pca_variance_captured_at_k": float(basis["cumulative_variance"][kk - 1]) if basis["cumulative_variance"].size >= kk else float("nan"),
                }
            )
        print(f"[liao-diagnostics] component sweep {name}: max_k={max_k}", flush=True)
    _write_csv(rows, out_root / "metrics" / "liao_pca_component_sweep.csv")

    audit_rows: list[dict[str, Any]] = []
    for di, (name, delta) in enumerate(deltas):
        moved = apply_transform_from_array(truth, delta, order=3)
        inv = invert_params_exact(delta, truth.shape)
        oracle = apply_transform_from_array(moved, inv, order=3)
        basis = _basis_for_volume(moved, mask, args.paper_config, rng_seed=int(args.seed) + 300 + di, max_components=max(k_values))
        max_k = int(basis["basis_eigenimages"].shape[0])
        n_pool = int(basis["n_pool"])
        n_voxels = int(np.sum(mask))
        cfg = get_liao_basis_config(args.paper_config)
        for k in k_values:
            kk = int(min(k, max_k))
            lms = fit_lms_weights_to_truth(basis["basis_eigenimages"][:kk], basis["pool_mean"], truth, mask, constraint="unconstrained_lstsq")
            oracle_mae = float(np.mean(np.abs(oracle[mask] - truth[mask])))
            lms_mae = float(lms["mae"])
            cum_var = float(basis["cumulative_variance"][kk - 1]) if basis["cumulative_variance"].size >= kk else float("nan")
            audit_rows.append({
                "subject": args.subject,
                "frame_index": int(frame),
                "displacement_name": name,
                "config_name": args.paper_config,
                "n_pool_raw": int(len(cfg.rotation_grid_deg) ** 3 * cfg.n_translated_versions_per_rotation),
                "n_pool_unique": n_pool,
                "n_voxels_mask": n_voxels,
                "pca_solver": "svd_truncated_subsample",
                "pool_rank_estimate": max_k,
                "requested_k": int(k),
                "actual_k": kk,
                "pca_variance_captured": cum_var,
                "lms_mae": lms_mae,
                "lms_ssim": float(lms["ssim"]),
                "cubic_mae": oracle_mae,
                "cubic_ssim": float(ssim_3d(truth, oracle, mask=mask, strict=True)),
                "lms_better_than_cubic": bool(lms_mae < oracle_mae),
            })
    _write_csv(audit_rows, out_root / "metrics" / "pca_sweep_rank_audit.csv")

    for metric, filename, ylabel in [
        ("mae", "liao_pca_component_sweep_mae.png", "MAE"),
        ("ssim", "liao_pca_component_sweep_ssim.png", "SSIM"),
    ]:
        fig, ax = plt.subplots(figsize=(8.4, 5.0))
        for name, _ in deltas:
            rr = [r for r in rows if r["displacement_name"] == name]
            xs = [int(r["k_used"]) for r in rr]
            ys = [float(r[f"lms_pca_{metric}"]) for r in rr]
            ax.plot(xs, ys, marker="o", lw=2.0, label=f"{name} LMS/PCA")
            oracle_vals = [float(r[f"oracle_cubic_{metric}"]) for r in rr if np.isfinite(float(r[f"oracle_cubic_{metric}"]))]
            if oracle_vals:
                ax.axhline(float(np.mean(oracle_vals)), ls="--", lw=1.4, alpha=0.65, label=f"{name} cubic inverse")
        ax.set_xlabel("PCA/eigenimage components")
        ax.set_ylabel(ylabel)
        ax.set_title("Figure L3/L4: PCA component sweep")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_root / "figures" / filename, dpi=220)
        plt.close(fig)
    return rows


def _boundary_mask(truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    eroded = binary_erosion(mask, iterations=1, border_value=0)
    edge = mask & ~eroded
    grad = np.zeros_like(truth, dtype=np.float32)
    grads = np.gradient(np.asarray(truth, dtype=np.float32))
    for g in grads:
        grad += g.astype(np.float32) * g.astype(np.float32)
    vals = grad[mask]
    high_grad = mask & (grad >= float(np.percentile(vals, 85.0))) if vals.size else edge
    return edge | high_grad


def _run_fig11(args: argparse.Namespace, truth: np.ndarray, refs: np.ndarray, mask: np.ndarray, out_root: Path, frame: int) -> None:
    delta = np.asarray([0.12, 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32)
    row, lms_vol, mcica_vol, oracle, mcica_trace = _run_one_displacement(
        args.subject,
        frame,
        truth,
        refs,
        mask,
        delta,
        args.paper_config,
        "fig11_representative",
        0.0,
        int(args.seed) + 700,
        True,
        int(args.mcica_steps),
    )
    moved = apply_transform_from_array(truth, delta, order=3)
    if mcica_vol is None:
        mcica_vol = np.full_like(truth, np.nan, dtype=np.float32)
    errors = {
        "movement": moved - truth,
        "oracle_cubic": oracle - truth,
        "lms_pca": lms_vol - truth,
        "mcica_pca": mcica_vol - truth,
    }
    flat_idx = np.flatnonzero(mask.reshape(-1))
    stride = int(max(1, math.ceil(flat_idx.size / 2400)))
    sample_idx = flat_idx[::stride]
    colors = {"movement": "#6b7280", "oracle_cubic": "#111827", "lms_pca": "#2563eb", "mcica_pca": "#dc2626"}
    for absolute, filename, ylabel in [
        (True, "liao_fig11_voxel_index_error_absolute.png", "Absolute error (Figure L4)"),
        (False, "liao_fig11_voxel_index_error_signed.png", "Signed error"),
    ]:
        fig, ax = plt.subplots(figsize=(10.0, 5.0))
        for method, err in errors.items():
            vals = err.reshape(-1)[sample_idx]
            if absolute:
                vals = np.abs(vals)
            ax.plot(np.arange(vals.size), vals, lw=1.0, alpha=0.85, color=colors[method], label=method)
        ax.set_xlabel(f"Voxel index sample (one of every {stride} masked voxels)")
        ax.set_ylabel(ylabel)
        ax.set_title("Figure L4: Liao Fig. 11-style voxel-index error")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_root / "figures" / filename, dpi=220)
        plt.close(fig)

    boundary = _boundary_mask(truth, mask)
    interior = mask & ~boundary
    oracle_abs = np.abs(errors["oracle_cubic"])
    voxel_rows: list[dict[str, Any]] = []
    for method, err in errors.items():
        abs_err = np.abs(err)
        voxel_rows.append(
            {
                "method": method,
                "mae": float(np.mean(abs_err[mask])),
                "median_abs_error": float(np.median(abs_err[mask])),
                "p95_abs_error": float(np.percentile(abs_err[mask], 95.0)),
                "max_abs_error": float(np.max(abs_err[mask])),
                "pct_voxels_better_than_oracle_cubic": float(100.0 * np.mean(abs_err[mask] < oracle_abs[mask])) if method != "oracle_cubic" else 0.0,
                "pct_boundary_voxels_better_than_oracle_cubic": float(100.0 * np.mean(abs_err[boundary] < oracle_abs[boundary])) if method != "oracle_cubic" and np.any(boundary) else 0.0,
                "pct_interior_voxels_better_than_oracle_cubic": float(100.0 * np.mean(abs_err[interior] < oracle_abs[interior])) if method != "oracle_cubic" and np.any(interior) else 0.0,
            }
        )
    _write_csv(voxel_rows, out_root / "metrics" / "liao_fig11_voxel_error_summary.csv")

    better_rows: list[dict[str, Any]] = []
    for r in voxel_rows:
        if r["method"] in {"lms_pca", "mcica_pca"}:
            better_rows.append({
                "method": r["method"],
                "pct_whole_mask_better_than_cubic": r["pct_voxels_better_than_oracle_cubic"],
                "pct_boundary_better_than_cubic": r["pct_boundary_voxels_better_than_oracle_cubic"],
                "pct_interior_better_than_cubic": r["pct_interior_voxels_better_than_oracle_cubic"],
                "mae": r["mae"],
                "oracle_cubic_mae": float(np.mean(oracle_abs[mask])),
                "n_mask_voxels": int(np.sum(mask)),
                "n_boundary_voxels": int(np.sum(boundary)),
                "n_interior_voxels": int(np.sum(interior)),
                "deployment_note": "non-deployable: oracle LMS weights used" if r["method"] == "lms_pca" else "deployable: Infomax weights",
            })
    _write_csv(better_rows, out_root / "metrics" / "better_than_oracle_voxel_summary.csv")

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for method, color in [("lms_pca", "#2563eb"), ("mcica_pca", "#dc2626")]:
        diff = (oracle_abs - np.abs(errors[method]))[mask]
        diff = diff[np.isfinite(diff)]
        if diff.size:
            ax.hist(diff, bins=80, alpha=0.55, color=color, label=f"{method}: positive means better than cubic")
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_xlabel("|oracle cubic error| - |method error|")
    ax.set_ylabel("Masked voxel count")
    ax.set_title("Figure L5: voxel-wise lower-error-than-oracle histogram")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "voxelwise_better_than_oracle_histogram.png", dpi=220)
    fig.savefig(out_root / "figures" / "L5_error_difference_histogram.png", dpi=220)
    plt.close(fig)

    if mcica_trace:
        trace_csv = out_root / "metrics" / "mcica_pca_objective_trace.csv"
        write_objective_trace_csv(mcica_trace, trace_csv)
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
        steps = [int(t.get("step", i)) for i, t in enumerate(mcica_trace)]
        objs = [float(t.get("objective", np.nan)) for t in mcica_trace]
        norms = [float(t.get("p_l2_norm", np.nan)) for t in mcica_trace]
        axes[0].plot(steps, objs, marker="o", lw=1.6, color="#2563eb")
        axes[0].set_xlabel("Step")
        axes[0].set_ylabel("Infomax objective")
        axes[0].set_title("MCICA/PCA objective trace (Fig 11 representative case)")
        axes[0].grid(alpha=0.25)
        axes[1].plot(steps, norms, marker="o", lw=1.6, color="#dc2626")
        axes[1].axhline(1.0, color="black", ls="--", lw=1.0, label="unit-L2 target")
        axes[1].set_xlabel("Step")
        axes[1].set_ylabel("||p||₂")
        axes[1].set_title("p weight L2 norm vs step")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.25)
        fig.suptitle("Figure L7: MCICA/PCA optimization trace (representative case, Infomax on Liao PCA basis)")
        fig.tight_layout()
        fig.savefig(out_root / "figures" / "L7_mcica_pca_objective_trace.png", dpi=220)
        plt.close(fig)
        print(f"[liao-diagnostics] MCICA trace: {len(mcica_trace)} points saved to {trace_csv}", flush=True)
    else:
        (out_root / "metrics" / "mcica_pca_objective_trace.csv").write_text("step,objective,lambda,p_l2_norm\n", encoding="utf-8")
        print("[liao-diagnostics] WARNING: MCICA trace empty — check mcica_steps and whether MCICA ran.", flush=True)

    (out_root / "metrics" / "liao_fig11_representative_meta.json").write_text(json.dumps(row, indent=2, default=str) + "\n", encoding="utf-8")


def _run_oracle_candidate(args: argparse.Namespace, truth: np.ndarray, mask: np.ndarray, out_root: Path, frame: int) -> None:
    delta = np.asarray([0.12, 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32)
    moved = apply_transform_from_array(truth, delta, order=3)
    inv = invert_params_exact(delta, truth.shape)
    oracle = apply_transform_from_array(moved, inv, order=3)
    rows = []
    for label, include in [("oracle_candidate_excluded", False), ("oracle_candidate_included", True)]:
        basis = _basis_for_volume(moved, mask, args.paper_config, rng_seed=int(args.seed) + 900 + int(include), include_transform=inv if include else None)
        lms = fit_lms_weights_to_truth(basis["basis_eigenimages"], basis["pool_mean"], truth, mask, constraint="unconstrained_lstsq")
        rows.append(
            {
                "subject": args.subject,
                "frame": int(frame),
                "setting": label,
                "diagnostic_label": "oracle candidate included: diagnostic only, not deployable" if include else "oracle candidate excluded",
                "oracle_cubic_mae": _mae(truth, oracle, mask),
                "lms_pca_mae": float(lms["mae"]),
                "lms_pca_ssim": float(lms["ssim"]),
                "n_pool": int(basis["n_pool"]),
                "n_pca_components": int(basis["n_components_retained"]),
                "pca_variance_captured": float(basis["metadata"]["pca_variance_captured"]),
            }
        )
    _write_csv(rows, out_root / "metrics" / "oracle_candidate_inclusion.csv")
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.bar([r["setting"] for r in rows], [float(r["lms_pca_mae"]) for r in rows], color=["#94a3b8", "#2563eb"])
    ax.axhline(float(rows[0]["oracle_cubic_mae"]), color="#111827", ls="--", label="Known inverse cubic")
    ax.set_ylabel("MAE")
    ax.set_title("Figure L7: oracle-candidate inclusion diagnostic")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "figures" / "oracle_candidate_inclusion_mae.png", dpi=220)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_root = Path(args.results_root)
    for sub in ["metrics", "figures", "logs"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    bold, affine, dataset_root = _load_subject(args.subject, Path(args.data_root))
    frame, refs, mask, ref_meta = _reference_payload(args.subject, bold, affine, out_root)
    truth = np.asarray(bold[..., frame], dtype=np.float32)
    meta = {
        "script": "run_liao_fig10_fig11_diagnostics.py",
        "subject": args.subject,
        "dataset_root": str(dataset_root),
        "paper_config": args.paper_config,
        "selected_frame": int(frame),
        "bold_shape": list(map(int, bold.shape)),
        "reference_metadata": ref_meta,
        "mcica_sweep_mode": args.mcica_sweep_mode,
        "mcica_steps": int(args.mcica_steps),
        "translation_values": [float(v) for v in _parse_float_list(args.translation_values, DEFAULT_TRANSLATION_VALUES)],
        "rotation_values": [float(v) for v in _parse_float_list(args.rotation_values, DEFAULT_ROTATION_VALUES)],
        "component_k_values": [int(v) for v in _parse_int_list(args.component_k_values, DEFAULT_COMPONENT_K_VALUES)],
        "component_displacements": [name for name, _ in _component_displacements_from_args(args)],
    }
    print(f"[liao-diagnostics] subject={args.subject} frame={frame} config={args.paper_config}", flush=True)
    translation_rows, rotation_rows = _run_sweeps(args, truth, refs, mask, out_root, frame)
    component_rows = _run_component_sweep(args, truth, refs, mask, out_root, frame)
    _run_fig11(args, truth, refs, mask, out_root, frame)
    _run_oracle_candidate(args, truth, mask, out_root, frame)
    meta.update(
        {
            "runtime_sec": float(time.time() - t_start),
            "n_translation_rows": int(len(translation_rows)),
            "n_rotation_rows": int(len(rotation_rows)),
            "n_component_rows": int(len(component_rows)),
        }
    )
    (out_root / "metrics" / "liao_diagnostics_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    if args.mcica_sweep_mode != "all" or not args.component_mcica or int(args.mcica_steps) < 600:
        with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
            f.write(
                "\n## Liao diagnostics runtime reductions\n"
                f"- MCICA/PCA sweep mode was `{args.mcica_sweep_mode}`; LMS/PCA Fig. 10-style diagnostics were run for every displacement.\n"
                f"- MCICA/PCA joint steps were `{int(args.mcica_steps)}`; paper-faithful default target is 600 when runtime permits.\n"
                f"- Component-sweep MCICA was {'enabled' if args.component_mcica else 'not enabled'}; LMS/PCA component sweep was run for all configured k values.\n"
            )
            if args.translation_values or args.rotation_values or args.component_k_values or args.component_displacements:
                f.write(
                    f"- Custom Step4 diagnostic grids were used: translations=`{meta['translation_values']}`, rotations=`{meta['rotation_values']}`, "
                    f"component_k=`{meta['component_k_values']}`, displacements=`{meta['component_displacements']}`.\n"
                )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step4 Synthetic Liao Fig. 10/Fig. 11 diagnostics for one subject.")
    parser.add_argument("--subject", default=DEFAULT_SUBJECT)
    parser.add_argument("--data-root", default=str(BRAINWEB_DATA_ROOT))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--paper-config", default="liao_full_375_pca100", choices=sorted(["liao_full_375_pca100", "liao_small_54_pca20"]))
    parser.add_argument("--seed", type=int, default=20260525)
    parser.add_argument("--mcica-steps", type=int, default=600)
    parser.add_argument("--mcica-sweep-mode", choices=["none", "representative", "all"], default="representative")
    parser.add_argument("--component-mcica", action="store_true")
    parser.add_argument("--translation-values", default=None, help="Comma-separated x-translation sweep values in voxels.")
    parser.add_argument("--rotation-values", default=None, help="Comma-separated z-rotation sweep values in degrees.")
    parser.add_argument("--component-k-values", default=None, help="Comma-separated PCA component counts for the component sweep.")
    parser.add_argument("--component-displacements", default=None, help="Comma-separated component sweep displacement names.")
    args = parser.parse_args()
    meta = run(args)
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
