#!/usr/bin/env python3
"""Step5 per-subject benchmark — four deployable methods + comparators."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wasserstein_distance

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))

from config.load_config import load_config
from step5_io.dataset import resolve_real_root, resolve_synthetic_root
from step5_io.subjects import bold_path
from pipeline.provenance import assert_not_step3_step4_copy, stamp_provenance

from mcica.activation_metrics import activation_preservation_metrics
from mcica.brain_mask import BrainMaskConfig, make_brain_mask, save_mask_nifti
from mcica.io_utils import load_bold_4d, tr_and_duration_from_json_and_data
from mcica.liao_basis import build_liao_pca_eigenbasis, build_liao_transform_pool_from_config
from mcica.methods import (
    AdaptiveBasisConfig,
    BaselineMCICALiaoConfig,
    DirectRefineConfig,
    FlowConfig,
    run_adaptive_basis_mcica,
    run_baseline_mcica_liao,
    run_direct_theta_refine,
    run_flow_mcica,
)
from mcica.metrics import mse, psnr, ssim_3d
from mcica.objective import CEMConfig, sample_voxels_for_objective
from mcica.synthetic import select_reference_timepoints_paper
from mcica.synthetic_activation import ActivationConfig, build_activation_run, save_activation_ground_truth, task_regressor_from_events
from mcica.transforms import apply_transform_from_array
from mcica.fsl_integration import save_4d_nifti_txyz

METHOD_DISPLAY = {
    "corrupted_input": "Corrupted input",
    "oracle_inverse_motion": "Oracle inverse motion (non-deployable)",
    "baseline_mcica_liao_pca": "Baseline MCICA (Liao PCA/eigenbasis)",
    "flow_mcica_liao_pca": "Flow MCICA (Liao PCA/eigenbasis)",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct Refine (Liao seed)",
}


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _choose_time_indices(n_t: int, n_timepoints: int) -> np.ndarray:
    if int(n_timepoints) <= 0 or int(n_timepoints) >= int(n_t):
        return np.arange(n_t, dtype=int)
    return np.unique(np.linspace(0, n_t - 1, num=int(n_timepoints), dtype=int)).astype(int)


def _params6(params: Any) -> np.ndarray:
    out = np.full(6, np.nan, dtype=np.float32)
    if params is None:
        return out
    arr = np.asarray(params, dtype=np.float32).reshape(-1)
    out[: min(6, arr.size)] = arr[: min(6, arr.size)]
    return out


def _case_metrics(truth, corrected, est_params, true_inv, mask) -> dict[str, Any]:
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
    out = []
    for method in sorted({r["method"] for r in rows}):
        rr = [r for r in rows if r["method"] == method]
        row = {"method": method, "display_name": METHOD_DISPLAY.get(method, method), "n_cases": len(rr)}
        for key in ("mae", "mse", "psnr", "ssim", "runtime_sec", "activation_map_corr", "beta_attenuation"):
            vals = [float(r[key]) for r in rr if r.get(key) is not None and np.isfinite(float(r[key]))]
            row[f"{key}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{key}_std"] = float(np.std(vals)) if vals else None
        out.append(row)
    return out


def _ref_volumes_with_activation(bold_4d, ref_idx, activation_spatial, all_h):
    refs = bold_4d[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + all_h[ref_idx].astype(np.float32)[:, None, None, None] * activation_spatial[None, ...]
    return refs.astype(np.float32)


def _liao_weight_basis(corrupted, refs, mask, seed, paper_config):
    pool = build_liao_transform_pool_from_config(paper_config, rng_seed=int(seed), include_identity=True)
    basis = build_liao_pca_eigenbasis(
        corrupted, pool, mask, interpolation_order=3, variance_threshold=0.999,
        max_components=100, min_components=20, return_pool=False, pca_max_voxels=25000,
        rng_seed=int(seed) + 5, source_volume_type="corrupted_target_for_extended_method",
        transform_direction="correction", component_scaling="singular_std", config_name=paper_config,
    )
    mean = np.asarray(basis["pool_mean_flat"], dtype=np.float32)
    comps = np.asarray(basis["basis_flat"], dtype=np.float32)
    basis_matrix = (mean[None, :] + comps).astype(np.float32)
    basis_params = np.zeros((basis_matrix.shape[0], 6), dtype=np.float32)
    return basis_params, basis_matrix, basis


def _fc_summary(corrected, true_4d, mask, fig_dir, metrics_dir, rng, voxel_sample=2500, pair_sample=100000):
    if true_4d.shape[0] < 4:
        return [{"method": "not_meaningful", "status": "fewer_than_4_timepoints"}]
    idx = np.flatnonzero(mask.reshape(-1))
    keep = rng.choice(idx, size=min(int(voxel_sample), idx.size), replace=False)
    n_pairs = min(int(pair_sample), keep.size * (keep.size - 1) // 2)
    pair_i = rng.integers(0, keep.size, size=n_pairs)
    pair_j = rng.integers(0, keep.size, size=n_pairs)
    ok = pair_i != pair_j
    pair_i, pair_j = pair_i[ok], pair_j[ok]

    def fc(vol4d):
        flat = vol4d.reshape(vol4d.shape[0], -1)[:, keep].astype(np.float64)
        flat = flat - np.mean(flat, axis=0, keepdims=True)
        den = np.sqrt(np.sum(flat * flat, axis=0)) + 1e-12
        z = flat / den[None, :]
        return np.sum(z[:, pair_i] * z[:, pair_j], axis=0).astype(np.float32)

    true_fc = fc(true_4d)
    rows = []
    plot_methods = set(corrected.keys())
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    kde_x = np.linspace(-1.0, 1.0, 400)
    for method, vol in corrected.items():
        vals = fc(vol)
        q = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99])
        rows.append({
            "method": method,
            "display_name": METHOD_DISPLAY.get(method, method),
            "n_pairs": int(vals.size),
            "n_timepoints": int(vol.shape[0]),
            "n_voxels_sampled": int(keep.size),
            "fc_mean": float(np.mean(vals)),
            "mean_abs_fc": float(np.mean(np.abs(vals))),
            "fc_std": float(np.std(vals)),
            "fc_median": float(q[3]),
            "wasserstein_to_true": float(wasserstein_distance(true_fc, vals)),
        })
        if method in plot_methods:
            try:
                from scipy.stats import gaussian_kde
                kde = gaussian_kde(vals)
                ax.plot(kde_x, kde(kde_x), lw=1.9, label=METHOD_DISPLAY.get(method, method))
            except Exception:
                ax.hist(vals, bins=120, range=(-1, 1), density=True, histtype="step", lw=1.7,
                        label=METHOD_DISPLAY.get(method, method))
    ax.set_xlabel("Voxel-pair FC r")
    ax.set_ylabel("Density")
    ax.set_title("Step5: FC distribution across method outputs")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(fig_dir / "fc_distribution_exploratory.png", dpi=220)
    plt.close(fig)
    return rows


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config, profile=args.profile)
    settings = cfg["full"] if args.profile == "full" else cfg["smoke"]
    dataset_root = resolve_real_root(cfg) if args.dataset == "real" else resolve_synthetic_root(cfg)
    out_root = Path(args.output_dir)
    for sub in ("metrics", "figures", "corrected_outputs", "activation_ground_truth", "masks"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(cfg["seed"]))
    bp = bold_path(dataset_root, args.subject)
    bold_json = dataset_root / args.subject / "func" / f"{args.subject}_task-motorloc_bold.json"
    task_json = dataset_root / "task-motorloc_bold.json"
    events_path = dataset_root / "task-motorloc_events.tsv"
    bold, affine = load_bold_4d(bp)
    bold = bold.astype(np.float32)
    n_t = int(bold.shape[-1])
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    n_tp = int(args.n_timepoints if args.n_timepoints is not None else cfg.get("n_timepoints", 0))
    time_idx = _choose_time_indices(n_t, n_tp)

    ref_idx, _ = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    ref_mean = np.mean(bold[..., ref_idx], axis=-1).astype(np.float32)
    mask, _ = make_brain_mask(ref_mean, clean_volume=bold[..., int(time_idx[0])],
                              cfg=BrainMaskConfig(source="auto_union", threshold_method="otsu",
                                                  keep_largest_component=True, fill_holes=True))
    save_mask_nifti(mask, affine, out_root / "masks" / f"{args.subject}_brain_mask.nii.gz")

    activation_cfg = ActivationConfig(seed=int(cfg["seed"]), mode="event_hrf", location="motor_like",
                                      n_clusters=2, sigma_vox=(4.0, 4.0, 3.0), amplitude_fraction=0.05,
                                      coupling="low", task_label_contains="Task")
    payload = build_activation_run(bold, time_idx, mask, events_path, float(timing["tr"]), rng, activation_cfg)
    save_activation_ground_truth(payload, affine, out_root / "activation_ground_truth", args.subject)
    all_h = task_regressor_from_events(events_path, n_t, float(timing["tr"]), mode=activation_cfg.mode,
                                       task_label_contains=activation_cfg.task_label_contains)
    refs = _ref_volumes_with_activation(bold, ref_idx, np.asarray(payload["activation_spatial"]), all_h)

    true_4d = np.asarray(payload["true_4d"], dtype=np.float32)
    corr_4d = np.asarray(payload["corrupted_4d"], dtype=np.float32)
    clean_4d = np.asarray(payload["clean_4d"], dtype=np.float32)
    inv_params = np.asarray(payload["inverse_params"], dtype=np.float32)

    device = "cuda" if bool(args.use_gpu and torch.cuda.is_available()) else "cpu"
    cem = CEMConfig(n_steps=3, pop_size=8, n_elite=3, init_sigma=1.0, min_sigma=0.05)
    liao_cfg = BaselineMCICALiaoConfig(
        joint_steps=int(settings.get("liao_steps", settings.get("liao_steps", 300))),
        objective_voxels=0, joint_batch_voxels=12000, method_name="baseline_mcica_liao_pca",
    )
    flow_cfg = FlowConfig(steps=int(settings.get("flow_steps", 15)), hidden_dim=64,
                          reconstruction_mode="weighted_sum", topk_sparsify=4, basis_mode="liao_pca")
    direct_cfg = DirectRefineConfig(maxiter=int(settings.get("direct_maxiter", 12)),
                                    reconstruction_order=3, normalize_mse=True)

    case_rows: list[dict[str, Any]] = []
    corrected_lists: dict[str, list[np.ndarray]] = {}

    for ti in range(corr_4d.shape[0]):
        t_global = int(time_idx[ti])
        print(f"[step5] {args.dataset}/{args.subject} case {ti+1}/{corr_4d.shape[0]} tp={t_global}", flush=True)
        vox_idx = sample_voxels_for_objective(refs, 12000, rng, mask=mask, mode="random_mask_subset")
        liao_params, liao_basis, _ = _liao_weight_basis(corr_4d[ti], refs, mask, int(cfg["seed"]) + ti, cfg["paper_config"])
        outputs: dict[str, dict[str, Any]] = {
            "corrupted_input": {"corrected_volume": corr_4d[ti], "estimated_params": np.zeros(6, dtype=np.float32),
                                "runtime_sec": 0.0, "basis_mode": "none"},
        }
        t0 = time.time()
        outputs["oracle_inverse_motion"] = {
            "corrected_volume": apply_transform_from_array(corr_4d[ti], inv_params[ti], order=3),
            "estimated_params": inv_params[ti], "runtime_sec": time.time() - t0, "basis_mode": "oracle_inverse",
        }

        t0 = time.time()
        out = run_baseline_mcica_liao(corr_4d[ti], refs, mask, rng, cfg=liao_cfg, true_inverse_params=None)
        out["runtime_sec"] = time.time() - t0
        out["basis_mode"] = "liao_pca"
        outputs["baseline_mcica_liao_pca"] = out

        t0 = time.time()
        try:
            out = run_flow_mcica(corr_4d[ti], refs, liao_params, liao_basis, vox_idx, device=device, cfg=flow_cfg)
            out["runtime_sec"] = time.time() - t0
            out["basis_mode"] = "liao_pca"
            out["status"] = "success"
        except Exception as exc:
            out = {"corrected_volume": corr_4d[ti], "estimated_params": None, "runtime_sec": time.time() - t0,
                   "basis_mode": "liao_pca", "status": "failed", "error": str(exc)}
            print(f"[step5] flow_mcica_liao_pca FAILED: {exc}", flush=True)
        outputs["flow_mcica_liao_pca"] = out

        t0 = time.time()
        out = run_direct_theta_refine(
            corr_4d[ti], refs, outputs["baseline_mcica_liao_pca"].get("estimated_params"),
            mask, cfg=direct_cfg, method_name="adaptive_direct_refine_liao_seed",
        )
        out["runtime_sec"] = time.time() - t0
        out["basis_mode"] = "liao_seed"
        outputs["adaptive_direct_refine_liao_seed"] = out

        for method, out in outputs.items():
            corrected = np.asarray(out["corrected_volume"], dtype=np.float32)
            corrected_lists.setdefault(method, []).append(corrected)
            row = {
                "dataset": args.dataset, "subject": args.subject,
                "case_id": f"{args.subject}_tp{t_global:03d}", "time_index": t_global,
                "method": method, "display_name": METHOD_DISPLAY.get(method, method),
                "runtime_sec": float(out.get("runtime_sec", 0.0)),
                "status": out.get("status", "success"), "basis_mode": out.get("basis_mode", ""),
            }
            row.update(_case_metrics(true_4d[ti], corrected, out.get("estimated_params"), inv_params[ti], mask))
            case_rows.append(row)

    corrected_4d = {m: np.stack(v, axis=0).astype(np.float32) for m, v in corrected_lists.items()}

    activation_rows = []
    for method, vol in corrected_4d.items():
        am = activation_preservation_metrics(
            vol, clean_4d, np.asarray(payload["activation_4d"]), np.asarray(payload["h"]),
            mask, np.asarray(payload["activation_cluster"]),
        )
        activation_rows.append({"dataset": args.dataset, "subject": args.subject, "method": method, **am})
        for row in case_rows:
            if row["method"] == method:
                row.update(am)

    summary_rows = _aggregate(case_rows)
    for r in summary_rows:
        r["dataset"] = args.dataset
        r["subject"] = args.subject
    fc_rows = _fc_summary(
        corrected_4d, true_4d, mask, out_root / "figures", out_root / "metrics", rng,
        voxel_sample=int(settings.get("fc_voxel_sample", 2500)),
        pair_sample=int(settings.get("fc_pair_sample", 100000)),
    )
    for r in fc_rows:
        r["dataset"] = args.dataset
        r["subject"] = args.subject

    metrics_dir = out_root / "metrics"
    _write_csv(case_rows, metrics_dir / "case_metrics.csv")
    _write_csv(summary_rows, metrics_dir / "method_summary.csv")
    _write_csv(fc_rows, metrics_dir / "fc_distribution_summary.csv")
    _write_csv(activation_rows, metrics_dir / "activation_preservation_summary.csv")

    meta = {
        "dataset": args.dataset, "subject": args.subject, "profile": args.profile,
        "n_timepoints_used": int(corr_4d.shape[0]), "has_known_activation": args.dataset == "synthetic",
        "methods": list(corrected_4d.keys()), "config_path": cfg["_config_path"],
    }
    meta_path = metrics_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    for method, vol in corrected_4d.items():
        p = out_root / "corrected_outputs" / method / f"{args.subject}_{method}.nii.gz"
        p.parent.mkdir(parents=True, exist_ok=True)
        save_4d_nifti_txyz(vol, affine, p)
        stamp_provenance(
            p, dataset=args.dataset, subject=args.subject, method=method,
            config_path=cfg["_config_path"], input_paths=[str(bp)],
            step5_root=ROOT, extra={"profile": args.profile},
        )
        assert_not_step3_step4_copy(
            p, Path(cfg["provenance"]["step3_results"]), Path(cfg["provenance"]["step4_results"]),
        )

    stamp_provenance(
        metrics_dir / "method_summary.csv", dataset=args.dataset, subject=args.subject, method="all",
        config_path=cfg["_config_path"], input_paths=[str(bp)], step5_root=ROOT,
    )
    return meta


def main():
    p = argparse.ArgumentParser(description="Step5 subject benchmark")
    p.add_argument("--dataset", choices=["real", "synthetic"], required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--config", default=str(ROOT / "Codes/config/step5_config.yaml"))
    p.add_argument("--profile", choices=["smoke", "full"], default="full")
    p.add_argument("--n-timepoints", type=int, default=None)
    p.add_argument("--use-gpu", action="store_true")
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
