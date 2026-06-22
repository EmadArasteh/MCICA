#!/usr/bin/env python3
"""One-subject baseline MCICA basis/PCA capacity sweep for Step5.

This script is intentionally separate from the main Step5 Results tree.  It
tests whether increasing the deployable baseline MCICA transform-pool size and
PCA component count closes the gap to the already-saved adaptive direct-refine
output for one completed synthetic subject.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


THIS_FILE = Path(__file__).resolve()
SWEEP_ROOT = THIS_FILE.parents[1]
STEP5_ROOT = SWEEP_ROOT.parent
CODES_ROOT = STEP5_ROOT / "Codes"
sys.path.insert(0, str(CODES_ROOT))

from config.load_config import load_config  # noqa: E402
from step5_io.dataset import resolve_synthetic_root  # noqa: E402
from step5_io.subjects import bold_path  # noqa: E402

from mcica.io_utils import load_bold_4d, tr_and_duration_from_json_and_data  # noqa: E402
from mcica.liao_basis import (  # noqa: E402
    build_liao_dense_transform_pool,
    build_liao_pca_eigenbasis,
    fit_lms_weights_to_truth,
    fit_mcica_infomax_weights,
)
from mcica.metrics import mse, psnr, ssim_3d  # noqa: E402
from mcica.synthetic import select_reference_timepoints_paper  # noqa: E402
from mcica.synthetic_activation import task_regressor_from_events  # noqa: E402


def _parse_int_list(text: str) -> list[int]:
    out = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    if not out:
        raise ValueError(f"No integers parsed from {text!r}")
    return out


def _load_nifti_txyz(path: Path) -> np.ndarray:
    arr = np.asanyarray(nib.load(str(path)).dataobj).astype(np.float32)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D NIfTI at {path}, got shape {arr.shape}")
    return arr.transpose(3, 0, 1, 2).astype(np.float32)


def _load_nifti_xyz(path: Path, dtype=np.float32) -> np.ndarray:
    arr = np.asanyarray(nib.load(str(path)).dataobj).astype(dtype)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI at {path}, got shape {arr.shape}")
    return arr


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _metric_row(case_rows: list[dict[str, str]], method: str, time_index: int) -> dict[str, str]:
    for row in case_rows:
        if row.get("method") == method and int(float(row.get("time_index", -1))) == int(time_index):
            return row
    return {}


def _pool_of_size(target: int, rng_seed: int) -> np.ndarray:
    full = build_liao_dense_transform_pool(
        rotation_grid_deg=(-2.0, -1.0, 0.0, 1.0, 2.0),
        n_translated_versions_per_rotation=2,
        translation_abs_max_vox=0.25,
        rng_seed=int(rng_seed),
        include_identity=True,
    )
    n_full = int(full.shape[0])
    if int(target) == n_full:
        return full.astype(np.float32)
    if int(target) < n_full:
        rng = np.random.default_rng(int(rng_seed))
        idx = rng.choice(n_full, size=int(target), replace=False)
        return full[np.sort(idx)].astype(np.float32)

    rng = np.random.default_rng(int(rng_seed))
    rows = [full]
    extra_rows = []
    while n_full + len(extra_rows) < int(target):
        base = full[int(rng.integers(0, n_full))].copy()
        base[:3] = rng.uniform(-0.25, 0.25, size=3).astype(np.float32)
        base[3:] += rng.uniform(-0.25, 0.25, size=3).astype(np.float32)
        base[3:] = np.clip(base[3:], -2.5, 2.5)
        extra_rows.append(base.astype(np.float32))
    rows.append(np.asarray(extra_rows, dtype=np.float32))
    pool = np.unique(np.round(np.vstack(rows), 6), axis=0).astype(np.float32)
    if pool.shape[0] > int(target):
        pool = pool[: int(target)]
    return pool.astype(np.float32)


def _masked_mae(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred)[mask] - np.asarray(truth)[mask])))


def _case_metrics(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    return {
        "mae": _masked_mae(truth, pred, mask),
        "mse": mse(truth, pred, mask=mask, strict=True),
        "psnr": psnr(truth, pred, mask=mask, strict=True),
        "ssim": ssim_3d(truth, pred, mask=mask, strict=True),
    }


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["pool_size_actual"]), int(row["pca_k_requested"]))
        grouped.setdefault(key, []).append(row)

    summary = []
    for (pool, pca), items in sorted(grouped.items()):
        vals_mae = np.asarray([float(r["sweep_baseline_mae"]) for r in items], dtype=float)
        vals_ssim = np.asarray([float(r["sweep_baseline_ssim"]) for r in items], dtype=float)
        vals_adapt_mae = np.asarray([float(r["saved_adaptive_mae"]) for r in items], dtype=float)
        vals_adapt_ssim = np.asarray([float(r["saved_adaptive_ssim"]) for r in items], dtype=float)
        summary.append(
            {
                "pool_size_actual": pool,
                "pca_k_requested": pca,
                "pca_k_used_min": int(min(int(r["pca_k_used"]) for r in items)),
                "pca_k_used_max": int(max(int(r["pca_k_used"]) for r in items)),
                "n_timepoints": len(items),
                "baseline_mae_mean": float(np.mean(vals_mae)),
                "baseline_mae_sd": float(np.std(vals_mae, ddof=1)) if len(vals_mae) > 1 else 0.0,
                "adaptive_mae_mean": float(np.mean(vals_adapt_mae)),
                "baseline_minus_adaptive_mae_mean": float(np.mean(vals_mae - vals_adapt_mae)),
                "baseline_ssim_mean": float(np.mean(vals_ssim)),
                "adaptive_ssim_mean": float(np.mean(vals_adapt_ssim)),
                "baseline_minus_adaptive_ssim_mean": float(np.mean(vals_ssim - vals_adapt_ssim)),
                "baseline_beats_adaptive_mae_count": int(np.sum(vals_mae < vals_adapt_mae)),
                "baseline_beats_adaptive_ssim_count": int(np.sum(vals_ssim > vals_adapt_ssim)),
                "all_timepoints_baseline_worse_mae": bool(np.all(vals_mae > vals_adapt_mae)),
            }
        )
    return summary


def _plot_summary(summary_rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not summary_rows:
        return
    pcas = sorted({int(r["pca_k_requested"]) for r in summary_rows})
    adaptive = float(np.mean([float(r["adaptive_mae_mean"]) for r in summary_rows]))

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for pca in pcas:
        rows = sorted([r for r in summary_rows if int(r["pca_k_requested"]) == pca], key=lambda r: int(r["pool_size_actual"]))
        ax.plot(
            [int(r["pool_size_actual"]) for r in rows],
            [float(r["baseline_mae_mean"]) for r in rows],
            marker="o",
            linewidth=2,
            label=f"baseline MCICA, PCA={pca}",
        )
    ax.axhline(adaptive, color="black", linestyle="--", linewidth=2, label=f"saved adaptive mean MAE={adaptive:.3f}")
    ax.set_title("One synthetic subject: baseline capacity sweep vs saved adaptive")
    ax.set_xlabel("Basis transform pool size")
    ax.set_ylabel("Masked MAE vs Step5 truth, mean over selected timepoints")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, profile=args.profile)
    subject = str(args.subject)
    subject_root = STEP5_ROOT / "Results" / args.profile / "synthetic" / subject
    if not subject_root.exists():
        raise FileNotFoundError(f"Step5 subject result not found: {subject_root}")

    pool_sizes = _parse_int_list(args.pool_sizes)
    pca_list = _parse_int_list(args.pca_components)
    time_indices = _parse_int_list(args.time_indices)

    out_dir = Path(args.output_dir or (SWEEP_ROOT / "results" / subject))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frames").mkdir(exist_ok=True)

    true_4d = _load_nifti_txyz(subject_root / "activation_ground_truth" / f"{subject}_true_4d.nii.gz")
    corrupted_4d = _load_nifti_txyz(subject_root / "activation_ground_truth" / f"{subject}_corrupted_4d.nii.gz")
    activation_spatial = _load_nifti_xyz(subject_root / "activation_ground_truth" / f"{subject}_activation_spatial.nii.gz")
    adaptive_4d = _load_nifti_txyz(
        subject_root / "corrected_outputs" / "adaptive_direct_refine_liao_seed" / f"{subject}_adaptive_direct_refine_liao_seed.nii.gz"
    )
    mask = _load_nifti_xyz(subject_root / "masks" / f"{subject}_brain_mask.nii.gz", dtype=np.float32).astype(bool)

    if true_4d.shape != corrupted_4d.shape or true_4d.shape != adaptive_4d.shape:
        raise ValueError(f"Mismatched 4D shapes: true={true_4d.shape}, corrupted={corrupted_4d.shape}, adaptive={adaptive_4d.shape}")
    n_t = int(true_4d.shape[0])
    time_indices = [int(t) for t in time_indices if 0 <= int(t) < n_t]
    if not time_indices:
        raise ValueError(f"No requested time indices are inside 0..{n_t - 1}")

    dataset_root = resolve_synthetic_root(cfg)
    bold, _ = load_bold_4d(bold_path(dataset_root, subject))
    bold = bold.astype(np.float32)
    ref_idx, _ = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    bold_json = dataset_root / subject / "func" / f"{subject}_task-motorloc_bold.json"
    task_json = dataset_root / "task-motorloc_bold.json"
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, bold.shape[-1])
    h = task_regressor_from_events(dataset_root / "task-motorloc_events.tsv", bold.shape[-1], float(timing["tr"]), mode="event_hrf", task_label_contains="Task")
    refs = bold[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + h[ref_idx].astype(np.float32)[:, None, None, None] * activation_spatial[None, ...]

    case_rows = _read_csv(subject_root / "metrics" / "case_metrics.csv")
    rows: list[dict[str, Any]] = []
    started = time.time()

    for time_index in time_indices:
        truth = true_4d[time_index]
        corrupted = corrupted_4d[time_index]
        adaptive = adaptive_4d[time_index]
        adaptive_metrics = _case_metrics(truth, adaptive, mask)
        saved_baseline_row = _metric_row(case_rows, "baseline_mcica_liao_pca", time_index)
        saved_adaptive_row = _metric_row(case_rows, "adaptive_direct_refine_liao_seed", time_index)

        for pool_size in pool_sizes:
            pool = _pool_of_size(pool_size, rng_seed=int(args.seed) + int(pool_size) + int(time_index))
            build_t0 = time.time()
            basis = build_liao_pca_eigenbasis(
                corrupted,
                pool,
                mask,
                interpolation_order=3,
                variance_threshold=float(args.variance_threshold),
                max_components=max(pca_list),
                min_components=min(pca_list),
                return_pool=False,
                pca_max_voxels=int(args.pca_max_voxels),
                rng_seed=int(args.seed) + int(pool_size) * 10 + int(time_index),
                source_volume_type="saved_step5_corrupted",
                transform_direction="correction",
                component_scaling="singular_std",
                config_name="one_subject_capacity_sweep",
            )
            basis_build_sec = time.time() - build_t0
            max_k = int(basis["basis_eigenimages"].shape[0])

            for pca_k in pca_list:
                kk = int(max(1, min(int(pca_k), max_k)))
                fit_t0 = time.time()
                status = "success"
                error = ""
                try:
                    fit = fit_mcica_infomax_weights(
                        basis["basis_eigenimages"][:kk],
                        basis["pool_mean"],
                        refs,
                        mask,
                        constraint="unit_l2",
                        joint_steps=int(args.joint_steps),
                        batch_voxels=int(args.batch_voxels),
                        objective_voxels=int(args.objective_voxels),
                        rng_seed=int(args.seed) + int(pool_size) * 1000 + int(pca_k) * 10 + int(time_index),
                        eval_every=max(1, int(args.eval_every)),
                    )
                    corrected = np.asarray(fit["corrected_volume"], dtype=np.float32)
                    objective = float(fit.get("objective", float("nan")))
                    objective_voxels_used = int(fit.get("objective_voxels_used", 0))
                except Exception as exc:
                    status = "failed"
                    error = str(exc)
                    corrected = corrupted
                    objective = float("nan")
                    objective_voxels_used = 0

                fit_sec = time.time() - fit_t0
                sweep_metrics = _case_metrics(truth, corrected, mask)
                lms_diag = fit_lms_weights_to_truth(
                    basis["basis_eigenimages"][:kk],
                    basis["pool_mean"],
                    truth,
                    mask,
                    constraint="unconstrained_lstsq",
                )
                row = {
                    "dataset": "synthetic",
                    "subject": subject,
                    "time_index": int(time_index),
                    "pool_size_requested": int(pool_size),
                    "pool_size_actual": int(pool.shape[0]),
                    "pca_k_requested": int(pca_k),
                    "pca_k_used": int(kk),
                    "available_pca_components": int(max_k),
                    "status": status,
                    "error": error,
                    "sweep_baseline_mae": sweep_metrics["mae"],
                    "sweep_baseline_mse": sweep_metrics["mse"],
                    "sweep_baseline_psnr": sweep_metrics["psnr"],
                    "sweep_baseline_ssim": sweep_metrics["ssim"],
                    "saved_adaptive_mae": adaptive_metrics["mae"],
                    "saved_adaptive_ssim": adaptive_metrics["ssim"],
                    "saved_full_baseline_mae": _float_or_nan(saved_baseline_row.get("mae")),
                    "saved_full_baseline_ssim": _float_or_nan(saved_baseline_row.get("ssim")),
                    "saved_full_adaptive_mae": _float_or_nan(saved_adaptive_row.get("mae")),
                    "saved_full_adaptive_ssim": _float_or_nan(saved_adaptive_row.get("ssim")),
                    "sweep_minus_adaptive_mae": sweep_metrics["mae"] - adaptive_metrics["mae"],
                    "sweep_minus_adaptive_ssim": sweep_metrics["ssim"] - adaptive_metrics["ssim"],
                    "sweep_beats_adaptive_mae": bool(sweep_metrics["mae"] < adaptive_metrics["mae"]),
                    "sweep_beats_adaptive_ssim": bool(sweep_metrics["ssim"] > adaptive_metrics["ssim"]),
                    "lms_oracle_mae": float(lms_diag["mae"]),
                    "lms_oracle_ssim": float(lms_diag["ssim"]),
                    "objective": objective,
                    "objective_voxels_used": int(objective_voxels_used),
                    "basis_build_sec": float(basis_build_sec),
                    "fit_sec": float(fit_sec),
                }
                rows.append(row)
                print(
                    "[capacity-sweep] "
                    f"tp={time_index} pool={pool.shape[0]} pca={kk} "
                    f"baseline_mae={row['sweep_baseline_mae']:.3f} "
                    f"adaptive_mae={row['saved_adaptive_mae']:.3f} "
                    f"delta={row['sweep_minus_adaptive_mae']:.3f} status={status}",
                    flush=True,
                )

    summary_rows = _summarize(rows)
    _write_csv(rows, out_dir / "baseline_capacity_sweep_cases.csv")
    _write_csv(summary_rows, out_dir / "baseline_capacity_sweep_summary.csv")
    _plot_summary(summary_rows, out_dir / "baseline_capacity_sweep_mae_vs_adaptive.png")

    best = min(summary_rows, key=lambda r: float(r["baseline_mae_mean"])) if summary_rows else {}
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "One-subject Step5 baseline MCICA basis/PCA capacity sweep versus saved adaptive direct refinement.",
        "step5_root": str(STEP5_ROOT),
        "subject": subject,
        "dataset": "synthetic",
        "source_subject_results": str(subject_root),
        "output_dir": str(out_dir),
        "time_indices": time_indices,
        "pool_sizes": pool_sizes,
        "pca_components": pca_list,
        "joint_steps": int(args.joint_steps),
        "batch_voxels": int(args.batch_voxels),
        "objective_voxels": int(args.objective_voxels),
        "pca_max_voxels": int(args.pca_max_voxels),
        "variance_threshold": float(args.variance_threshold),
        "n_case_rows": len(rows),
        "n_summary_rows": len(summary_rows),
        "best_baseline_summary": best,
        "elapsed_sec": float(time.time() - started),
        "interpretation_guardrail": (
            "This is a one-subject capacity stress test. It supports a baseline-capacity claim only for "
            "the selected subject/timepoints/settings until broadened to more subjects and full paired sweeps."
        ),
    }
    (out_dir / "baseline_capacity_sweep_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Step5 One-Subject Baseline Capacity Sweep",
        "",
        f"Subject: `{subject}`",
        f"Selected timepoints: `{', '.join(map(str, time_indices))}`",
        f"Pool sizes: `{', '.join(map(str, pool_sizes))}`",
        f"PCA components: `{', '.join(map(str, pca_list))}`",
        "",
        "This run tests whether scaling baseline MCICA basis pool size and PCA components closes the gap to the saved adaptive direct-refine output.",
    ]
    if best:
        md.extend(
            [
                "",
                "## Best Swept Baseline Cell",
                "",
                f"- Pool size: `{best['pool_size_actual']}`",
                f"- PCA requested: `{best['pca_k_requested']}`",
                f"- Baseline mean MAE: `{float(best['baseline_mae_mean']):.6f}`",
                f"- Saved adaptive mean MAE on same frames: `{float(best['adaptive_mae_mean']):.6f}`",
                f"- Baseline minus adaptive MAE: `{float(best['baseline_minus_adaptive_mae_mean']):.6f}`",
                f"- Baseline beats adaptive by MAE count: `{best['baseline_beats_adaptive_mae_count']}/{best['n_timepoints']}`",
            ]
        )
    md.extend(
        [
            "",
            "## Files",
            "",
            "- `baseline_capacity_sweep_cases.csv`",
            "- `baseline_capacity_sweep_summary.csv`",
            "- `baseline_capacity_sweep_meta.json`",
            "- `baseline_capacity_sweep_mae_vs_adaptive.png`",
            "",
            "Guardrail: this is separate from the main Step5 paired aggregate and does not modify the current report.",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="sub-bw01")
    parser.add_argument("--config", default=str(CODES_ROOT / "config" / "step5_config.yaml"))
    parser.add_argument("--profile", default="full", choices=["full", "smoke"])
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--time-indices", default="0,81,162")
    parser.add_argument("--pool-sizes", default="75,150,375,500")
    parser.add_argument("--pca-components", default="20,50,100,150")
    parser.add_argument("--joint-steps", type=int, default=180)
    parser.add_argument("--batch-voxels", type=int, default=12000)
    parser.add_argument("--objective-voxels", type=int, default=12000)
    parser.add_argument("--pca-max-voxels", type=int, default=12000)
    parser.add_argument("--variance-threshold", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=4205)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
