#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from scipy.stats import wasserstein_distance

from mcica.activation_metrics import activation_preservation_metrics
from mcica.brain_mask import BrainMaskConfig, make_brain_mask, save_mask_nifti
from mcica.fsl_integration import require_mcflirt, run_mcflirt, save_4d_nifti_txyz
from mcica.io_utils import load_bold_4d, tr_and_duration_from_json_and_data
from mcica.liao_basis import build_liao_pca_eigenbasis, build_liao_transform_pool_from_config
from mcica.methods import (
    AdaptiveBasisConfig,
    AdaptiveIterativeConfig,
    BaselineMCICAConfig,
    BaselineMCICALiaoConfig,
    DirectRefineConfig,
    DynamicRecomputedBasisConfig,
    FlowConfig,
    run_adaptive_basis_mcica,
    run_adaptive_iterative_mcica,
    run_baseline_mcica,
    run_baseline_mcica_liao,
    run_direct_theta_refine,
    run_dynamic_recomputed_basis_mcica,
    run_flow_mcica,
)
from mcica.metrics import mse, psnr, ssim_3d
from mcica.objective import CEMConfig, sample_voxels_for_objective
from mcica.synthetic import build_basis_from_corrupted, select_reference_timepoints_paper
from mcica.synthetic_activation import ActivationConfig, build_activation_run, save_activation_ground_truth, task_regressor_from_events
from mcica.transforms import apply_transform_from_array
from mcica.variance_scatter_analysis import variance_scatter_summary


METHOD_DISPLAY = {
    "corrupted_input": "Corrupted input",
    "oracle_inverse_motion": "Oracle inverse motion",
    "baseline_mcica_legacy": "Baseline MCICA (legacy Step2 raw basis)",
    "baseline_mcica_liao_pca": "Baseline MCICA (Liao PCA/eigenbasis)",
    "flow_mcica_legacy": "Flow MCICA (legacy raw basis)",
    "flow_mcica_liao_pca": "Flow MCICA (Liao PCA/eigenbasis)",
    "adaptive_static_legacy": "Adaptive Static (legacy raw basis)",
    "adaptive_static_liao_pca": "Adaptive Static (Liao PCA/eigenbasis)",
    "adaptive_direct_refine_legacy_seed": "Adaptive Direct Refine (legacy seed)",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct Refine (Liao seed)",
    "adaptive_hybrid_legacy": "Adaptive Hybrid (legacy seed)",
    "adaptive_hybrid_liao_seed": "Adaptive Hybrid (Liao seed)",
    "drb_legacy": "DRB (legacy seed)",
    "drb_liao_seed": "DRB (Liao seed)",
    "fsl_mcflirt_default": "FSL MCFLIRT default",
}

SMOKE_METHODS = {
    "corrupted_input",
    "oracle_inverse_motion",
    "baseline_mcica_legacy",
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_direct_refine_liao_seed",
}


from synthetic_dataset_utils import (
    DEFAULT_SUBJECT,
    BRAINWEB_DATA_ROOT,
    dataset_metadata,
    is_brainweb_dataset,
    resolve_dataset_root,
)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _choose_time_indices(n_t: int, n_timepoints: int) -> np.ndarray:
    if int(n_timepoints) <= 0 or int(n_timepoints) >= int(n_t):
        return np.arange(n_t, dtype=int)
    return np.unique(np.linspace(0, n_t - 1, num=int(n_timepoints), dtype=int)).astype(int)


def _params6(params: Any) -> np.ndarray:
    out = np.full(6, np.nan, dtype=np.float32)
    if params is None:
        return out
    try:
        arr = np.asarray(params, dtype=np.float32).reshape(-1)
        out[: min(6, arr.size)] = arr[: min(6, arr.size)]
    except Exception:
        pass
    return out


def _params_to_cols(prefix: str, params: Any) -> dict[str, Any]:
    names = ("tx", "ty", "tz", "rx_deg", "ry_deg", "rz_deg")
    arr = _params6(params)
    return {f"{prefix}_{name}": float(arr[i]) if np.isfinite(arr[i]) else None for i, name in enumerate(names)}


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


def _aggregate(rows: list[dict[str, Any]], group_key: str = "method") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    methods = sorted({str(r.get(group_key, "")) for r in rows})
    metrics = [
        "mae",
        "mse",
        "psnr",
        "ssim",
        "param_l2_error",
        "runtime_sec",
        "activation_map_corr",
        "beta_attenuation",
        "false_activation_outside_cluster_mean_norm",
    ]
    for method in methods:
        rr = [r for r in rows if str(r.get(group_key, "")) == method]
        row: dict[str, Any] = {
            group_key: method,
            "display_name": METHOD_DISPLAY.get(method, method),
            "n_cases": int(len(rr)),
        }
        for key in metrics:
            vals = []
            for r in rr:
                try:
                    v = float(r.get(key))
                except Exception:
                    continue
                if np.isfinite(v):
                    vals.append(v)
            row[f"{key}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{key}_std"] = float(np.std(vals)) if vals else None
        basis_modes = sorted({str(r.get("basis_mode", "")) for r in rr if str(r.get("basis_mode", "")).strip()})
        row["basis_mode"] = ",".join(basis_modes)
        out.append(row)
    return out


def _ref_volumes_with_activation(bold_4d: np.ndarray, ref_idx: np.ndarray, activation_spatial: np.ndarray, all_h: np.ndarray) -> np.ndarray:
    refs = bold_4d[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + all_h[ref_idx].astype(np.float32)[:, None, None, None] * activation_spatial[None, ...]
    return refs.astype(np.float32)


def _liao_weight_basis(corrupted: np.ndarray, refs: np.ndarray, mask: np.ndarray, seed: int, paper_config: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    pool = build_liao_transform_pool_from_config(paper_config, rng_seed=int(seed), include_identity=True)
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
        source_volume_type="corrupted_target_for_extended_method",
        transform_direction="correction",
        component_scaling="singular_std",
        config_name=paper_config,
    )
    mean = np.asarray(basis["pool_mean_flat"], dtype=np.float32)
    comps = np.asarray(basis["basis_flat"], dtype=np.float32)
    basis_matrix = (mean[None, :] + comps).astype(np.float32)
    basis_params = np.zeros((basis_matrix.shape[0], 6), dtype=np.float32)
    return basis_params, basis_matrix, basis


def _plot_trace(trace: list[dict[str, Any]], path: Path, title: str) -> None:
    if not trace:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot([int(x.get("step", i)) for i, x in enumerate(trace)], [float(x.get("objective", np.nan)) for x in trace], marker="o", lw=1.6)
    ax.set_xlabel("Step")
    ax.set_ylabel("Infomax objective")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _save_trace(trace: list[dict[str, Any]], path: Path) -> None:
    if not trace:
        return
    _write_csv(trace, path)


def _plot_m1(summary_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    methods = [r["method"] for r in summary_rows]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    for ax, key, title in zip(axes, ["ssim_mean", "psnr_mean", "mae_mean"], ["SSIM", "PSNR", "MAE"]):
        vals = [float(r[key]) if r.get(key) is not None else np.nan for r in summary_rows]
        ax.bar(np.arange(len(methods)), vals, color="#2563eb")
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods], rotation=45, ha="right", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Figure M1: one-subject image-fidelity summary")
    fig.tight_layout()
    fig.savefig(fig_dir / "M1_one_subject_ssim_psnr_mae_bar.png", dpi=220)
    plt.close(fig)


def _plot_tradeoffs(summary_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for r in summary_rows:
        x = r.get("ssim_mean")
        y = r.get("activation_map_corr_mean")
        if x is None or y is None:
            continue
        ax.scatter(float(x), float(y), s=70)
        ax.annotate(r["method"], (float(x), float(y)), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("SSIM vs truth")
    ax.set_ylabel("Activation map correlation")
    ax.set_title("Figure M2: motion fidelity vs activation preservation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "M2_motion_fidelity_vs_activation_preservation.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for r in summary_rows:
        x = r.get("beta_attenuation_mean")
        y = r.get("false_activation_outside_cluster_mean_norm_mean")
        if x is None or y is None:
            continue
        ax.scatter(float(x), float(y), s=70)
        ax.annotate(r["method"], (float(x), float(y)), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.axvline(1.0, color="black", ls="--", lw=1.0)
    ax.set_xlabel("AttenC")
    ax.set_ylabel("FNm")
    ax.set_title("Figure M3: activation attenuation vs false outside activation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "M3_activation_attenuation_vs_false_outside.png", dpi=220)
    plt.close(fig)


def _plot_variance(variance_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    if not variance_rows:
        return
    keys = [k for k in variance_rows[0] if k not in {"subject", "method"}]
    value_key = "outside_cluster_variance_reduction_mean" if "outside_cluster_variance_reduction_mean" in keys else (keys[0] if keys else "")
    if not value_key:
        return
    methods = [str(r.get("method")) for r in variance_rows]
    vals = []
    for r in variance_rows:
        try:
            vals.append(float(r.get(value_key)))
        except Exception:
            vals.append(np.nan)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.bar(np.arange(len(methods)), vals, color="#0f766e")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([METHOD_DISPLAY.get(m, m) for m in methods], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(value_key)
    ax.set_title("Figure M4: variance scatter/reduction summary")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "M4_variance_scatter_reduction_summary.png", dpi=220)
    plt.close(fig)


def _fc_summary(
    corrected: dict[str, np.ndarray],
    true_4d: np.ndarray,
    mask: np.ndarray,
    fig_dir: Path,
    metrics_dir: Path,
    rng: np.random.Generator,
    voxel_sample: int = 2500,
    pair_sample: int = 100000,
    hist_bins: int = 120,
) -> list[dict[str, Any]]:
    if true_4d.shape[0] < 4:
        return [{"method": "not_meaningful", "status": "fewer_than_4_timepoints"}]
    idx = np.flatnonzero(mask.reshape(-1))
    if idx.size < 16:
        return [{"method": "not_meaningful", "status": "too_few_mask_voxels"}]
    keep = rng.choice(idx, size=min(int(voxel_sample), idx.size), replace=False)
    n_pairs = min(int(pair_sample), keep.size * (keep.size - 1) // 2)
    pair_i = rng.integers(0, keep.size, size=n_pairs)
    pair_j = rng.integers(0, keep.size, size=n_pairs)
    ok = pair_i != pair_j
    pair_i, pair_j = pair_i[ok], pair_j[ok]

    def fc(vol4d: np.ndarray) -> np.ndarray:
        flat = vol4d.reshape(vol4d.shape[0], -1)[:, keep].astype(np.float64)
        flat = flat - np.mean(flat, axis=0, keepdims=True)
        den = np.sqrt(np.sum(flat * flat, axis=0)) + 1e-12
        z = flat / den[None, :]
        return np.sum(z[:, pair_i] * z[:, pair_j], axis=0).astype(np.float32)

    true_fc = fc(true_4d)
    rows = []
    sample_rows: list[dict[str, Any]] = []
    plot_methods = {"corrupted_input", "oracle_inverse_motion", "baseline_mcica_legacy", "baseline_mcica_liao_pca", "adaptive_direct_refine_liao_seed", "adaptive_hybrid_liao_seed", "fsl_mcflirt_default"}
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    kde_x = np.linspace(-1.0, 1.0, 400)
    for method, vol in corrected.items():
        vals = fc(vol)
        q = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99]) if vals.size else np.full(7, np.nan)
        rows.append(
            {
                "method": method,
                "display_name": METHOD_DISPLAY.get(method, method),
                "n_pairs": int(vals.size),
                "n_timepoints": int(vol.shape[0]),
                "n_voxels_sampled": int(keep.size),
                "fc_mean": float(np.mean(vals)),
                "mean_abs_fc": float(np.mean(np.abs(vals))),
                "fc_std": float(np.std(vals)),
                "fc_q01": float(q[0]),
                "fc_q05": float(q[1]),
                "fc_q25": float(q[2]),
                "fc_median": float(q[3]),
                "fc_q75": float(q[4]),
                "fc_q95": float(q[5]),
                "fc_q99": float(q[6]),
                "wasserstein_to_true": float(wasserstein_distance(true_fc, vals)),
            }
        )
        stride = max(1, int(np.ceil(vals.size / 25000)))
        for v in vals[::stride]:
            sample_rows.append({"method": method, "display_name": METHOD_DISPLAY.get(method, method), "fc_r": float(v)})
        if method in plot_methods:
            ax.hist(vals, bins=int(hist_bins), range=(-1, 1), density=True, histtype="step", lw=1.0, alpha=0.28)
            try:
                from scipy.stats import gaussian_kde

                kde = gaussian_kde(vals)
                ax.plot(kde_x, kde(kde_x), lw=1.9, label=METHOD_DISPLAY.get(method, method))
            except Exception:
                ax.hist(vals, bins=int(hist_bins), range=(-1, 1), density=True, histtype="step", lw=1.7, label=METHOD_DISPLAY.get(method, method))
    ax.set_xlabel("Voxel-pair FC r")
    ax.set_ylabel("Density")
    ax.set_title(f"Figure M6: full-series FC distribution (T={true_4d.shape[0]}, pairs={len(pair_i):,})")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(fig_dir / "M6_fc_distribution_exploratory.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    for method, vol in corrected.items():
        if method not in plot_methods:
            continue
        vals = fc(vol)
        xs = np.sort(vals)
        ys = np.linspace(0.0, 1.0, xs.size, endpoint=True)
        ax.plot(xs, ys, lw=1.8, label=METHOD_DISPLAY.get(method, method))
    ax.set_xlabel("Voxel-pair FC r")
    ax.set_ylabel("Empirical cumulative probability")
    ax.set_title(f"Figure M6 supplement: full-series FC ECDF (T={true_4d.shape[0]}, pairs={len(pair_i):,})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "M6_fc_distribution_full_ecdf.png", dpi=220)
    plt.close(fig)

    _write_csv(sample_rows, metrics_dir / "fc_distribution_sampled_values.csv")
    meta = {
        "n_timepoints": int(true_4d.shape[0]),
        "n_mask_voxels": int(idx.size),
        "n_voxels_sampled": int(keep.size),
        "n_pairs_requested": int(pair_sample),
        "n_pairs_used": int(len(pair_i)),
        "hist_bins": int(hist_bins),
        "plot_note": "M6 overlays a lightly transparent histogram and Gaussian KDE when available; ECDF supplement avoids binning artifacts.",
    }
    (metrics_dir / "fc_distribution_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return rows


def _copy_audit_to_results(results_root: Path) -> None:
    for src in [
        Path("/scratch/earasteh/MCICA/Step4_Syntehtic/documentation/extended_methods_liao_basis_audit.md"),
        Path("/scratch/earasteh/MCICA/Step4_Syntehtic/documentation/extended_methods_liao_basis_audit.csv"),
    ]:
        if src.exists():
            dst = results_root / "documentation" / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_root = Path(args.results_root)
    for sub in ["metrics", "figures", "logs", "corrected_outputs", "activation_ground_truth", "masks", "documentation"]:
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))
    dataset_root = resolve_dataset_root(args.data_root)
    bold_path = dataset_root / args.subject / "func" / f"{args.subject}_task-motorloc_bold.nii.gz"
    bold_json = dataset_root / args.subject / "func" / f"{args.subject}_task-motorloc_bold.json"
    task_json = dataset_root / "task-motorloc_bold.json"
    events_path = dataset_root / "task-motorloc_events.tsv"
    bold, affine = load_bold_4d(bold_path)
    bold = bold.astype(np.float32)
    n_t = int(bold.shape[-1])
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    time_idx = _choose_time_indices(n_t, int(args.n_timepoints))

    ref_idx, ref_info = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    ref_mean = np.mean(bold[..., ref_idx], axis=-1).astype(np.float32)
    mask, mask_meta = make_brain_mask(ref_mean, clean_volume=bold[..., int(time_idx[0])], cfg=BrainMaskConfig(source="auto_union", threshold_method="otsu", keep_largest_component=True, fill_holes=True))
    save_mask_nifti(mask, affine, out_root / "masks" / f"{args.subject}_brain_mask.nii.gz")
    activation_cfg = ActivationConfig(seed=int(args.seed), mode="event_hrf", location="motor_like", n_clusters=2, sigma_vox=(4.0, 4.0, 3.0), amplitude_fraction=0.05, coupling="low", task_label_contains="Task")
    payload = build_activation_run(bold, time_idx, mask, events_path, float(timing["tr"]), rng, activation_cfg)
    save_activation_ground_truth(payload, affine, out_root / "activation_ground_truth", args.subject)
    all_h = task_regressor_from_events(events_path, n_t, float(timing["tr"]), mode=activation_cfg.mode, task_label_contains=activation_cfg.task_label_contains)
    refs = _ref_volumes_with_activation(bold, ref_idx, np.asarray(payload["activation_spatial"]), all_h)

    clean_4d = np.asarray(payload["clean_4d"], dtype=np.float32)
    true_4d = np.asarray(payload["true_4d"], dtype=np.float32)
    corr_4d = np.asarray(payload["corrupted_4d"], dtype=np.float32)
    inv_params = np.asarray(payload["inverse_params"], dtype=np.float32)
    device = "cuda" if bool(args.use_gpu and torch.cuda.is_available()) else "cpu"
    cem = CEMConfig(n_steps=3, pop_size=8, n_elite=3, init_sigma=1.0, min_sigma=0.05)
    baseline_cfg = BaselineMCICAConfig(no_basis=24, no_comps=10, joint_steps=60, joint_batch_voxels=8192, interpolation_order=3)
    liao_cfg = BaselineMCICALiaoConfig(joint_steps=int(args.liao_steps), objective_voxels=0, joint_batch_voxels=12000, method_name="baseline_mcica_liao_pca")
    flow_cfg_legacy = FlowConfig(steps=int(args.flow_steps), hidden_dim=64, reconstruction_mode="param_transform", topk_sparsify=4, basis_mode="legacy")
    flow_cfg_liao = FlowConfig(steps=int(args.flow_steps), hidden_dim=64, reconstruction_mode="weighted_sum", topk_sparsify=4, basis_mode="liao_pca")
    static_legacy_cfg = AdaptiveBasisConfig(n_coarse=16, top_k=4, local_per_center=3, reconstruction_mode="param_transform", basis_mode="legacy")
    static_liao_cfg = AdaptiveBasisConfig(n_coarse=64, top_k=4, local_per_center=4, reconstruction_mode="weighted_sum", basis_mode="liao_dense_pca")
    iterative_cfg = AdaptiveIterativeConfig(rounds=2, candidates_per_round=14, n_elite=4, basis_mode="legacy")
    direct_cfg = DirectRefineConfig(maxiter=int(args.direct_maxiter), reconstruction_order=3, normalize_mse=True)
    method_profile = str(getattr(args, "method_profile", "full"))
    requested_methods = set(SMOKE_METHODS) if method_profile == "smoke" else set()

    def want(method: str) -> bool:
        return method_profile == "full" or method in requested_methods

    case_rows: list[dict[str, Any]] = []
    corrected_lists: dict[str, list[np.ndarray]] = {}
    est_lists: dict[str, list[np.ndarray | None]] = {}
    objective_trace_dir = out_root / "metrics" / "objective_traces"
    objective_trace_fig_dir = out_root / "figures" / "objective_traces"

    for ti in range(corr_4d.shape[0]):
        t_global = int(time_idx[ti])
        print(f"[step4-synthetic-benchmark] case {ti + 1}/{corr_4d.shape[0]} timepoint={t_global}", flush=True)
        vox_idx = sample_voxels_for_objective(refs, int(args.objective_voxels), rng, mask=mask, mode="full_brain_mask" if int(args.objective_voxels) <= 0 else "random_mask_subset")
        legacy_params = legacy_basis = None
        if any(
            want(method)
            for method in ["baseline_mcica_legacy", "flow_mcica_legacy"]
        ):
            legacy_params, legacy_basis = build_basis_from_corrupted(corr_4d[ti], rng, n_basis=24, t_range=(-2.5, 2.5), r_range_deg=(-2.5, 2.5), reference_volumes=refs, include_identity=True, interpolation_order=3)
        liao_params = liao_basis = liao_basis_meta = None
        if any(
            want(method)
            for method in ["flow_mcica_liao_pca"]
        ):
            liao_params, liao_basis, liao_basis_meta = _liao_weight_basis(corr_4d[ti], refs, mask, int(args.seed) + ti, args.paper_config)
        outputs: dict[str, dict[str, Any]] = {
            "corrupted_input": {"corrected_volume": corr_4d[ti], "estimated_params": np.zeros(6, dtype=np.float32), "runtime_sec": 0.0, "basis_mode": "none"},
        }
        t0 = time.time()
        outputs["oracle_inverse_motion"] = {"corrected_volume": apply_transform_from_array(corr_4d[ti], inv_params[ti], order=3), "estimated_params": inv_params[ti], "runtime_sec": time.time() - t0, "basis_mode": "oracle_inverse"}

        if want("baseline_mcica_legacy"):
            t0 = time.time()
            out = run_baseline_mcica(corr_4d[ti], refs, legacy_params, legacy_basis, vox_idx, rng, cem_config=cem, baseline_config=baseline_cfg)
            out["runtime_sec"] = time.time() - t0
            out["basis_mode"] = "legacy_raw"
            outputs["baseline_mcica_legacy"] = out

        if any(
            want(method)
            for method in ["baseline_mcica_liao_pca", "adaptive_direct_refine_liao_seed", "adaptive_hybrid_liao_seed", "drb_liao_seed"]
        ):
            t0 = time.time()
            out = run_baseline_mcica_liao(corr_4d[ti], refs, mask, rng, cfg=liao_cfg, true_inverse_params=None)
            out["runtime_sec"] = time.time() - t0
            out["basis_mode"] = "liao_pca"
            outputs["baseline_mcica_liao_pca"] = out
            trace = out.get("optimization_meta", {}).get("objective_trace", [])
            _save_trace(trace, objective_trace_dir / f"{args.subject}_tp{t_global:03d}_baseline_mcica_liao_pca_trace.csv")
            _plot_trace(trace, objective_trace_fig_dir / f"{args.subject}_tp{t_global:03d}_baseline_mcica_liao_pca_trace.png", "Liao PCA baseline objective trace")

        for method, params, basis, fcfg in [
            ("flow_mcica_legacy", legacy_params, legacy_basis, flow_cfg_legacy),
            ("flow_mcica_liao_pca", liao_params, liao_basis, flow_cfg_liao),
        ]:
            if not want(method):
                continue
            t0 = time.time()
            out = run_flow_mcica(corr_4d[ti], refs, params, basis, vox_idx, device=device, cfg=fcfg)
            out["runtime_sec"] = time.time() - t0
            out["basis_mode"] = "liao_pca" if "liao" in method else "legacy_raw"
            outputs[method] = out

        static_legacy = None
        if any(
            want(method)
            for method in ["adaptive_static_legacy", "adaptive_direct_refine_legacy_seed", "adaptive_hybrid_legacy", "drb_legacy"]
        ):
            t0 = time.time()
            static_legacy = run_adaptive_basis_mcica(corr_4d[ti], refs, vox_idx, rng, basis_cfg=static_legacy_cfg, cem_config=cem)
            static_legacy["runtime_sec"] = time.time() - t0
            static_legacy["basis_mode"] = "legacy_raw"
            if want("adaptive_static_legacy"):
                outputs["adaptive_static_legacy"] = static_legacy

        if want("adaptive_static_liao_pca"):
            t0 = time.time()
            static_liao = run_adaptive_basis_mcica(corr_4d[ti], refs, vox_idx, rng, basis_cfg=static_liao_cfg, cem_config=cem)
            static_liao["runtime_sec"] = time.time() - t0
            static_liao["basis_mode"] = "liao_pca"
            outputs["adaptive_static_liao_pca"] = static_liao

        for method, seed_params, basis_mode in [
            ("adaptive_direct_refine_legacy_seed", static_legacy.get("estimated_params") if static_legacy is not None else None, "legacy_seed"),
            ("adaptive_direct_refine_liao_seed", outputs.get("baseline_mcica_liao_pca", {}).get("estimated_params"), "liao_seed"),
        ]:
            if not want(method):
                continue
            t0 = time.time()
            out = run_direct_theta_refine(corr_4d[ti], refs, seed_params, mask, cfg=direct_cfg, method_name=method)
            out["runtime_sec"] = time.time() - t0
            out["basis_mode"] = basis_mode
            outputs[method] = out

        if want("adaptive_hybrid_legacy"):
            t0 = time.time()
            hybrid_iter = run_adaptive_iterative_mcica(corr_4d[ti], refs, vox_idx, rng, cfg=iterative_cfg, cem_config=cem, method_name="adaptive_hybrid_legacy")
            hybrid_refined = run_direct_theta_refine(corr_4d[ti], refs, hybrid_iter["estimated_params"], mask, cfg=direct_cfg, method_name="adaptive_hybrid_legacy")
            hybrid_refined["runtime_sec"] = time.time() - t0
            hybrid_refined["basis_mode"] = "legacy_seed"
            hybrid_refined["optimization_meta"] = {"iterative": hybrid_iter.get("optimization_meta", {}), "direct": hybrid_refined.get("optimization_meta", {})}
            outputs["adaptive_hybrid_legacy"] = hybrid_refined

        if want("adaptive_hybrid_liao_seed"):
            t0 = time.time()
            hybrid_iter_liao = run_adaptive_iterative_mcica(corr_4d[ti], refs, vox_idx, rng, cfg=iterative_cfg, cem_config=cem, method_name="adaptive_hybrid_liao_seed", seed_params=outputs["baseline_mcica_liao_pca"].get("estimated_params"))
            hybrid_refined_liao = run_direct_theta_refine(corr_4d[ti], refs, hybrid_iter_liao["estimated_params"], mask, cfg=direct_cfg, method_name="adaptive_hybrid_liao_seed")
            hybrid_refined_liao["runtime_sec"] = time.time() - t0
            hybrid_refined_liao["basis_mode"] = "liao_seed"
            hybrid_refined_liao["optimization_meta"] = {"iterative": hybrid_iter_liao.get("optimization_meta", {}), "direct": hybrid_refined_liao.get("optimization_meta", {})}
            outputs["adaptive_hybrid_liao_seed"] = hybrid_refined_liao

        if bool(args.run_drb):
            for method, seed_params, basis_mode in [
                ("drb_legacy", static_legacy.get("estimated_params") if static_legacy is not None else None, "legacy_seed"),
                ("drb_liao_seed", outputs.get("baseline_mcica_liao_pca", {}).get("estimated_params"), "liao_seed"),
            ]:
                if not want(method):
                    continue
                t0 = time.time()
                out = run_dynamic_recomputed_basis_mcica(corr_4d[ti], refs, seed_params, mask, cfg=DynamicRecomputedBasisConfig(basis_size=48, maxiter=40, method_name=method, basis_mode=basis_mode), rng=rng)
                out["runtime_sec"] = time.time() - t0
                out["basis_mode"] = basis_mode
                outputs[method] = out

        for method, out in outputs.items():
            corrected = np.asarray(out["corrected_volume"], dtype=np.float32)
            corrected_lists.setdefault(method, []).append(corrected)
            est_lists.setdefault(method, []).append(out.get("estimated_params"))
            row = {
                "subject": args.subject,
                "case_id": f"{args.subject}_tp{t_global:03d}",
                "time_index": int(t_global),
                "method": method,
                "display_name": METHOD_DISPLAY.get(method, method),
                "runtime_sec": float(out.get("runtime_sec", 0.0)),
                "objective": out.get("objective"),
                "n_basis": int(out.get("n_basis", 0) or 0),
                "basis_mode": out.get("basis_mode") or out.get("optimization_meta", {}).get("basis_mode", ""),
                "n_pool": out.get("optimization_meta", {}).get("n_pool"),
                "n_pca_components": out.get("optimization_meta", {}).get("n_pca_components"),
                "pca_variance_explained": out.get("optimization_meta", {}).get("pca_variance_explained"),
            }
            row.update(_case_metrics(true_4d[ti], corrected, out.get("estimated_params"), inv_params[ti], mask))
            row.update(_params_to_cols("estimated", out.get("estimated_params")))
            row.update(_params_to_cols("true_inv", inv_params[ti]))
            case_rows.append(row)

    corrected_4d = {m: np.stack(v, axis=0).astype(np.float32) for m, v in corrected_lists.items() if len(v) == corr_4d.shape[0]}
    if bool(args.enable_fsl):
        try:
            require_mcflirt()
            t0 = time.time()
            fsl_dir = out_root / "corrected_outputs" / "fsl_mcflirt_default"
            fsl_out = run_mcflirt(corr_4d, affine, fsl_dir, args.subject, cost="normcorr")
            fsl_vol = np.asarray(fsl_out["corrected_4d"], dtype=np.float32)
            corrected_4d["fsl_mcflirt_default"] = fsl_vol
            for ti in range(fsl_vol.shape[0]):
                est = fsl_out.get("motion_params")[ti] if isinstance(fsl_out.get("motion_params"), np.ndarray) else None
                row = {
                    "subject": args.subject,
                    "case_id": f"{args.subject}_tp{int(time_idx[ti]):03d}",
                    "time_index": int(time_idx[ti]),
                    "method": "fsl_mcflirt_default",
                    "display_name": METHOD_DISPLAY["fsl_mcflirt_default"],
                    "runtime_sec": float((time.time() - t0) / max(1, fsl_vol.shape[0])),
                    "objective": None,
                    "n_basis": 0,
                    "basis_mode": "not_applicable",
                }
                row.update(_case_metrics(true_4d[ti], fsl_vol[ti], est, inv_params[ti], mask))
                row.update(_params_to_cols("estimated", est))
                row.update(_params_to_cols("true_inv", inv_params[ti]))
                case_rows.append(row)
        except Exception as exc:
            with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
                f.write(f"\n## FSL MCFLIRT\n- `fsl_mcflirt_default` was requested but unavailable or failed: `{exc}`.\n")

    for method, vol in corrected_4d.items():
        method_dir = out_root / "corrected_outputs" / method
        method_dir.mkdir(parents=True, exist_ok=True)
        save_4d_nifti_txyz(vol, affine, method_dir / f"{args.subject}_{method}.nii.gz")

    activation_rows: list[dict[str, Any]] = []
    for method, vol in corrected_4d.items():
        am = activation_preservation_metrics(vol, clean_4d, np.asarray(payload["activation_4d"]), np.asarray(payload["h"]), mask, np.asarray(payload["activation_cluster"]))
        activation_rows.append({"subject": args.subject, "method": method, "display_name": METHOD_DISPLAY.get(method, method), **am})
        for row in case_rows:
            if row["method"] == method:
                row.update(am)

    variance_rows: list[dict[str, Any]] = []
    try:
        variance_rows = variance_scatter_summary(
            corr_4d,
            corrected_4d,
            mask,
            np.asarray(payload["activation_cluster"]),
            out_root / "metrics" / f"{args.subject}_variance_scatter_detail.csv",
            out_root / "figures" / "variance_scatter_detail.png",
            out_root / "figures" / "variance_case_study.png",
        )
        for r in variance_rows:
            r["subject"] = args.subject
            r["display_name"] = METHOD_DISPLAY.get(str(r.get("method")), str(r.get("method")))
    except Exception as exc:
        with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
            f.write(f"\n## Variance scatter\n- Variance-scatter helper failed: `{exc}`.\n")

    summary_rows = _aggregate(case_rows)
    oracle_by_case = {(r["case_id"], r["time_index"]): float(r["mae"]) for r in case_rows if r["method"] == "oracle_inverse_motion"}
    floor_rows = []
    for r in case_rows:
        oracle_mae = oracle_by_case.get((r["case_id"], r["time_index"]))
        mae_val = r.get("mae")
        floor_rows.append(
            {
                "subject": r["subject"],
                "case_id": r["case_id"],
                "time_index": r["time_index"],
                "method": r["method"],
                "display_name": r["display_name"],
                "mae": mae_val,
                "oracle_cubic_mae": oracle_mae,
                "mae_minus_oracle": float(mae_val) - float(oracle_mae) if oracle_mae is not None and mae_val is not None else None,
                "below_oracle_cubic": bool(float(mae_val) < float(oracle_mae)) if oracle_mae is not None and mae_val is not None else None,
            }
        )

    fc_rows = _fc_summary(
        corrected_4d,
        true_4d,
        mask,
        out_root / "figures",
        out_root / "metrics",
        rng,
        voxel_sample=int(args.fc_voxel_sample),
        pair_sample=int(args.fc_pair_sample),
        hist_bins=int(args.fc_hist_bins),
    )

    n_tp_used = int(corr_4d.shape[0])
    variance_status = "meaningful" if n_tp_used >= 6 else "degenerate"
    n_inside = int(np.sum(np.asarray(payload["activation_cluster"], dtype=bool)))
    n_outside = int(np.sum(mask)) - n_inside
    corr_flat = corr_4d.reshape(n_tp_used, -1)[:, mask.reshape(-1)]
    corrupted_var = float(np.var(corr_flat, axis=0).mean()) if n_tp_used > 1 else 0.0
    corrupted_var_min = float(np.var(corr_flat, axis=0).min()) if n_tp_used > 1 else 0.0
    corrupted_var_max = float(np.var(corr_flat, axis=0).max()) if n_tp_used > 1 else 0.0
    variance_audit_rows: list[dict[str, Any]] = []
    for method, vol in corrected_4d.items():
        vol_flat = vol.reshape(vol.shape[0], -1)[:, mask.reshape(-1)] if vol.ndim == 4 else None
        if vol_flat is not None and vol_flat.shape[0] > 1:
            corr_var_m = float(np.var(vol_flat, axis=0).mean())
            corr_var_min = float(np.var(vol_flat, axis=0).min())
            corr_var_max = float(np.var(vol_flat, axis=0).max())
        else:
            corr_var_m = corr_var_min = corr_var_max = 0.0
        variance_audit_rows.append({
            "method": method,
            "display_name": METHOD_DISPLAY.get(method, method),
            "n_timepoints_used": n_tp_used,
            "n_inside_voxels": n_inside,
            "n_outside_voxels": n_outside,
            "corrupted_variance_min": corrupted_var_min,
            "corrupted_variance_median": corrupted_var,
            "corrupted_variance_max": corrupted_var_max,
            "corrected_variance_min": corr_var_min,
            "corrected_variance_median": corr_var_m,
            "corrected_variance_max": corr_var_max,
            "variance_status": variance_status,
        })
    _write_csv(variance_audit_rows, out_root / "metrics" / "variance_diagnostic_audit.csv")
    if variance_status == "degenerate":
        with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
            f.write(f"\n## Variance scatter\n- n_timepoints_used={n_tp_used} < 6: variance scatter marked degenerate and not used for method ranking.\n")

    METHOD_LIAO_AUDIT: dict[str, dict[str, Any]] = {
        "corrupted_input":                   {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "none",     "n_pool": 0,   "n_pca": 0,   "notes": "No correction applied"},
        "oracle_inverse_motion":              {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": False, "uses_truth": True,  "p_constraint": "none",     "n_pool": 0,   "n_pca": 0,   "notes": "Uses true inverse params — non-deployable oracle"},
        "baseline_mcica_legacy":              {"uses_legacy_raw_basis": True,  "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "unit_l2",  "n_pool": 24,  "n_pca": 0,   "notes": "Legacy Step2 raw transformed-copy basis, no PCA reduction"},
        "baseline_mcica_liao_pca":            {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": True,  "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "unit_l2",  "n_pool": 375, "n_pca": 100, "notes": "Paper Liao PCA/eigenbasis, Infomax joint optimizer"},
        "flow_mcica_legacy":                  {"uses_legacy_raw_basis": True,  "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "param_transform", "n_pool": 24, "n_pca": 0,  "notes": "Flow MCICA on legacy raw basis, param-transform reconstruction"},
        "flow_mcica_liao_pca":                {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": True,  "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "weighted_sum", "n_pool": 375, "n_pca": 100, "notes": "Flow MCICA on Liao PCA basis, weighted-sum reconstruction"},
        "adaptive_static_legacy":             {"uses_legacy_raw_basis": True,  "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "param_transform", "n_pool": 16, "n_pca": 0,  "notes": "Coarse+local adaptive static; legacy raw basis"},
        "adaptive_static_liao_pca":           {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": True,  "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "weighted_sum", "n_pool": 375, "n_pca": 100, "notes": "Adaptive static on Liao dense PCA basis"},
        "adaptive_direct_refine_legacy_seed": {"uses_legacy_raw_basis": True,  "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": True,  "uses_direct_continuous_refine_after_seed": True,  "deployable": True,  "uses_truth": False, "p_constraint": "continuous_rigid", "n_pool": 16, "n_pca": 0, "notes": "Liao-seeded direct refine: legacy seed → scipy rigid param refinement"},
        "adaptive_direct_refine_liao_seed":   {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": True,  "uses_liao_only_as_seed": True,  "uses_direct_continuous_refine_after_seed": True,  "deployable": True,  "uses_truth": False, "p_constraint": "continuous_rigid", "n_pool": 375, "n_pca": 100, "notes": "Liao-seeded direct refine: Liao PCA seed → scipy rigid param refinement"},
        "adaptive_hybrid_legacy":             {"uses_legacy_raw_basis": True,  "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": True,  "uses_direct_continuous_refine_after_seed": True,  "deployable": True,  "uses_truth": False, "p_constraint": "continuous_rigid", "n_pool": 16, "n_pca": 0, "notes": "Iterative adaptive MCICA (legacy) → direct refine hybrid"},
        "adaptive_hybrid_liao_seed":          {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": True,  "uses_liao_only_as_seed": True,  "uses_direct_continuous_refine_after_seed": True,  "deployable": True,  "uses_truth": False, "p_constraint": "continuous_rigid", "n_pool": 375, "n_pca": 100, "notes": "Iterative adaptive MCICA (Liao seed) → direct refine hybrid"},
        "drb_legacy":                         {"uses_legacy_raw_basis": True,  "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": True,  "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "convex",     "n_pool": 48,  "n_pca": 0,   "notes": "DRB-MCICA with legacy seed and local re-computed basis"},
        "drb_liao_seed":                      {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": True,  "uses_liao_only_as_seed": True,  "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "convex",     "n_pool": 375, "n_pca": 100, "notes": "DRB-MCICA seeded from Liao PCA baseline"},
        "fsl_mcflirt_default":                {"uses_legacy_raw_basis": False, "uses_liao_raw_basis": False, "uses_liao_pca_eigenbasis": False, "uses_liao_only_as_seed": False, "uses_direct_continuous_refine_after_seed": False, "deployable": True,  "uses_truth": False, "p_constraint": "rigid_fsl",  "n_pool": 0,   "n_pca": 0,   "notes": "FSL MCFLIRT 6-DOF rigid motion correction, external comparator"},
    }
    liao_audit_rows = []
    for method, meta in METHOD_LIAO_AUDIT.items():
        summary_row = next((r for r in summary_rows if r.get("method") == method), {})
        liao_audit_rows.append({
            "method": method,
            "method_label": METHOD_DISPLAY.get(method, method),
            "basis_mode": summary_row.get("basis_mode", meta.get("p_constraint", "")),
            **meta,
        })
    _write_csv(liao_audit_rows, out_root / "metrics" / "method_liao_usage_audit.csv")

    _write_csv(case_rows, out_root / "metrics" / "one_subject_case_metrics.csv")
    _write_csv(summary_rows, out_root / "metrics" / "one_subject_method_summary.csv")
    _write_csv(activation_rows, out_root / "metrics" / "activation_preservation_summary.csv")
    _write_csv(variance_rows, out_root / "metrics" / "variance_scatter_summary.csv")
    _write_csv(fc_rows, out_root / "metrics" / "fc_distribution_summary.csv")
    _write_csv(floor_rows, out_root / "metrics" / "interpolation_floor_summary.csv")
    _plot_m1(summary_rows, out_root / "figures")
    _plot_tradeoffs(summary_rows, out_root / "figures")
    _plot_variance(variance_rows, out_root / "figures")
    _copy_audit_to_results(out_root)
    if not bool(args.run_drb):
        with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
            f.write("\n## DRB variants\n- `drb_legacy` and `drb_liao_seed` were deferred in the default one-subject run. Enable `--run-drb` for the slower diagnostic.\n")
    if method_profile != "full":
        with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
            f.write(
                "\n## Step4 synthetic smoke method profile\n"
                f"- Method profile was `{method_profile}`.\n"
                f"- Methods executed: {', '.join(sorted(requested_methods))}.\n"
                "- Full submission runs should keep `--method-profile full` to reproduce the full Step3-style comparison family.\n"
            )
    if int(args.n_timepoints) < 6 or int(args.liao_steps) < 300 or int(args.flow_steps) < 15 or int(args.direct_maxiter) < 12:
        with (out_root / "RUN_LIMITATIONS.md").open("a", encoding="utf-8") as f:
            f.write(
                "\n## Benchmark runtime reductions\n"
                f"- Requested n_timepoints={int(args.n_timepoints)}; Step4 synthetic default target is 6 when runtime permits.\n"
                f"- Liao baseline joint steps={int(args.liao_steps)}, flow steps={int(args.flow_steps)}, direct maxiter={int(args.direct_maxiter)}.\n"
                "- These reductions affect deployable method comparisons, not the LMS/PCA representational diagnostics already written by `run_liao_fig10_fig11_diagnostics.py`.\n"
            )
    dataset_name, dataset_description = dataset_metadata(dataset_root)
    meta = {
        "script": "run_step3_one_subject_benchmark.py",
        "subject": args.subject,
        "dataset_root": str(dataset_root),
        "dataset_name": dataset_name,
        "dataset_description": dataset_description,
        "benchmark_family": "Step4 synthetic one-subject",
        "bold_shape": list(map(int, bold.shape)),
        "time_indices": [int(x) for x in time_idx.tolist()],
        "reference_indices": [int(x) for x in ref_idx.tolist()],
        "mask": mask_meta,
        "device": device,
        "method_profile": method_profile,
        "n_case_rows": int(len(case_rows)),
        "n_methods": int(len(summary_rows)),
    }
    (out_root / "metrics" / "one_subject_benchmark_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step4 synthetic one-subject legacy vs Liao PCA MCICA benchmark.")
    parser.add_argument("--subject", default=DEFAULT_SUBJECT)
    parser.add_argument("--data-root", default=str(BRAINWEB_DATA_ROOT))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--paper-config", default="liao_full_375_pca100")
    parser.add_argument("--n-timepoints", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260525)
    parser.add_argument("--objective-voxels", type=int, default=0)
    parser.add_argument("--liao-steps", type=int, default=300)
    parser.add_argument("--flow-steps", type=int, default=15)
    parser.add_argument("--direct-maxiter", type=int, default=12)
    parser.add_argument("--fc-voxel-sample", type=int, default=2500)
    parser.add_argument("--fc-pair-sample", type=int, default=100000)
    parser.add_argument("--fc-hist-bins", type=int, default=120)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--enable-fsl", action="store_true")
    parser.add_argument("--run-drb", action="store_true")
    parser.add_argument("--method-profile", choices=["full", "smoke"], default="full")
    args = parser.parse_args()
    meta = run(args)
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
