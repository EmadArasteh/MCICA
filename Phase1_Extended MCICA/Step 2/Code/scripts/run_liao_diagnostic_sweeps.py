#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mcica.metrics import mse, ssim_3d
from mcica.methods.baseline_mcica_liao import BaselineMCICALiaoConfig, run_baseline_mcica_liao
from mcica.transforms import apply_transform_from_array, invert_params_exact


def _blob(shape=(20, 20, 20)) -> np.ndarray:
    grid = np.indices(shape).astype(np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0)[:, None, None, None] / 2.0
    vol = np.exp(-0.5 * np.sum(((grid - center) / 4.5) ** 2, axis=0))
    vol += 0.2 * np.exp(-0.5 * (((grid[0] - 7.0) / 2.2) ** 2 + ((grid[1] - 13.0) / 2.5) ** 2 + ((grid[2] - 9.0) / 2.0) ** 2))
    return vol.astype(np.float32)


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _eval(name: str, cfg: BaselineMCICALiaoConfig, truth: np.ndarray, corrupted: np.ndarray, refs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> dict:
    t0 = time.time()
    out = run_baseline_mcica_liao(corrupted, refs, mask, rng, cfg=cfg)
    runtime = time.time() - t0
    corrected = out["corrected_volume"]
    meta = out.get("optimization_meta", {})
    return {
        "setting": name,
        "SSIM": ssim_3d(truth, corrected, mask=mask, strict=True),
        "MSE": mse(truth, corrected, mask=mask, strict=True),
        "MAE": float(np.mean(np.abs(corrected[mask] - truth[mask]))),
        "runtime_sec": float(runtime),
        "n_pool": int(meta.get("n_pool", 0)),
        "n_pca_components": int(meta.get("n_pca_components", 0)),
        "pca_variance_explained": float(meta.get("pca_variance_explained", np.nan)),
        "p_constraint": str(meta.get("p_constraint", "")),
        "basis_source": str(meta.get("basis_source", "")),
        "basis_transform_direction": str(meta.get("basis_transform_direction", "")),
        "objective_initial": float(meta.get("objective_initial", np.nan)),
        "objective_final": float(meta.get("objective_final", np.nan)),
        "objective_best": float(meta.get("objective_best", np.nan)),
        "p_l2_norm": float(meta.get("p_l2_norm", np.nan)),
        "p_sum": float(meta.get("p_sum", np.nan)),
        "p_entropy": float(meta.get("p_entropy", np.nan)),
        "rescale_mode": str(meta.get("rescale_mode", "")),
    }


def _plot(rows: list[dict], x_key: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    labels = [str(r[x_key]) for r in rows]
    ax.plot(labels, [float(r["SSIM"]) for r in rows], marker="o", label="SSIM")
    ax2 = ax.twinx()
    ax2.plot(labels, [float(r["MAE"]) for r in rows], marker="s", color="#ef4444", label="MAE")
    ax.set_title(title)
    ax.set_ylabel("SSIM")
    ax2.set_ylabel("MAE")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_sweeps(output_root: Path, seed: int = 20260521) -> dict:
    rng = np.random.default_rng(int(seed))
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_dir = output_root / "metrics"
    figures_dir = output_root / "figures"
    truth = _blob()
    motion = np.array([0.45, -0.3, 0.25, 1.2, -0.7, 0.5], dtype=np.float32)
    corrupted = apply_transform_from_array(truth, motion, order=3)
    oracle = apply_transform_from_array(corrupted, invert_params_exact(motion, truth.shape), order=3)
    mask = truth > np.percentile(truth, 35)
    refs_same = np.stack([truth, truth * 1.01, truth * 0.99], axis=0).astype(np.float32)
    refs_low_task = np.stack([truth * 0.995, truth, truth * 1.005], axis=0).astype(np.float32)
    refs_contam = np.stack([truth + 0.06 * mask.astype(np.float32), truth + 0.04 * mask.astype(np.float32), truth], axis=0).astype(np.float32)
    base = dict(
        rotation_grid_deg=(-1.0, 0.0, 1.0),
        translations_per_rotation=1,
        translation_abs_max=0.4,
        pca_min_components=6,
        pca_max_components=30,
        pca_max_voxels=6000,
        objective_voxels=4000,
        joint_steps=40,
        joint_batch_voxels=3000,
        rescale_mode="off",
    )
    control_rows = [
        {"setting": "corrupted", "SSIM": ssim_3d(truth, corrupted, mask=mask, strict=True), "MAE": float(np.mean(np.abs(corrupted[mask] - truth[mask]))), "MSE": mse(truth, corrupted, mask=mask, strict=True)},
        {"setting": "oracle_inverse", "SSIM": ssim_3d(truth, oracle, mask=mask, strict=True), "MAE": float(np.mean(np.abs(oracle[mask] - truth[mask]))), "MSE": mse(truth, oracle, mask=mask, strict=True)},
    ]
    _write_csv(control_rows, metrics_dir / "synthetic_controls.csv")

    pca_rows = []
    for k in [8, 16, 32, 64]:
        pca_rows.append(_eval(f"k{k}", BaselineMCICALiaoConfig(**{**base, "pca_fixed_components": k, "pca_min_components": min(6, k), "pca_max_components": k}), truth, corrupted, refs_same, mask, rng))
    _write_csv(pca_rows, metrics_dir / "pca_component_sweep.csv")
    _plot(pca_rows, "setting", "PCA component sweep", figures_dir / "pca_component_sweep.png")

    voxel_rows = []
    for vox in [900, 2500, 5000, 0]:
        voxel_rows.append(_eval("full_mask" if vox == 0 else f"vox{vox}", BaselineMCICALiaoConfig(**{**base, "objective_voxels": vox}), truth, corrupted, refs_same, mask, rng))
    _write_csv(voxel_rows, metrics_dir / "voxel_budget_sweep.csv")
    _plot(voxel_rows, "setting", "Objective voxel-budget sweep", figures_dir / "voxel_budget_sweep.png")

    step_rows = []
    for steps in [20, 80, 220]:
        step_rows.append(_eval(f"steps{steps}", BaselineMCICALiaoConfig(**{**base, "joint_steps": steps}), truth, corrupted, refs_same, mask, rng))
    _write_csv(step_rows, metrics_dir / "optimization_step_sweep.csv")
    _plot(step_rows, "setting", "Optimization-step sweep", figures_dir / "optimization_step_sweep.png")

    constraint_rows = []
    for constraint in ["unit_l2", "unit_l2_nonnegative", "simplex", "softmax"]:
        constraint_rows.append(_eval(constraint, BaselineMCICALiaoConfig(**{**base, "p_constraint": constraint}), truth, corrupted, refs_same, mask, rng))
    _write_csv(constraint_rows, metrics_dir / "constraint_ablation.csv")
    _plot(constraint_rows, "setting", "Weight-constraint ablation", figures_dir / "constraint_ablation.png")

    source_rows = []
    for source in ["gross_aligned_target", "corrupted_target", "reference_mean"]:
        source_rows.append(_eval(source, BaselineMCICALiaoConfig(**{**base, "basis_source": source}), truth, corrupted, refs_same, mask, rng))
    _write_csv(source_rows, metrics_dir / "basis_source_ablation.csv")
    _plot(source_rows, "setting", "Basis-source ablation", figures_dir / "basis_source_ablation.png")

    direction_rows = []
    for direction in ["correction", "forward", "inverse"]:
        direction_rows.append(_eval(direction, BaselineMCICALiaoConfig(**{**base, "basis_transform_direction": direction}), truth, corrupted, refs_same, mask, rng))
    _write_csv(direction_rows, metrics_dir / "transform_direction_ablation.csv")
    _plot(direction_rows, "setting", "Transform-direction ablation", figures_dir / "transform_direction_ablation.png")

    ref_rows = []
    for name, refs in [("same_run_medoid_like", refs_same), ("low_activation_frames", refs_low_task), ("task_contaminated_refs", refs_contam)]:
        ref_rows.append(_eval(name, BaselineMCICALiaoConfig(**base), truth, corrupted, refs, mask, rng))
    _write_csv(ref_rows, metrics_dir / "reference_contamination_ablation.csv")
    _plot(ref_rows, "setting", "Reference-contamination ablation", figures_dir / "reference_contamination_ablation.png")

    meta = {
        "seed": int(seed),
        "motion": motion.tolist(),
        "controls": control_rows,
        "csvs": [
            "synthetic_controls.csv",
            "pca_component_sweep.csv",
            "voxel_budget_sweep.csv",
            "optimization_step_sweep.csv",
            "constraint_ablation.csv",
            "basis_source_ablation.csv",
            "transform_direction_ablation.csv",
            "reference_contamination_ablation.csv",
        ],
    }
    (metrics_dir / "liao_diagnostic_sweeps_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Liao-faithful baseline diagnostic sweeps.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=20260521)
    args = parser.parse_args()
    meta = run_sweeps(Path(args.output_root), seed=int(args.seed))
    print(json.dumps(meta, indent=2, default=str))


if __name__ == "__main__":
    main()
