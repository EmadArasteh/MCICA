#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mcica.metrics import mse, ssim_3d
from mcica.methods.baseline_mcica_liao import (
    BaselineMCICALiaoConfig,
    build_liao_dense_pca_basis,
    run_baseline_mcica_liao,
    solve_liao_lms_to_target,
)
from mcica.transforms import apply_transform_from_array, invert_params_exact


def _blob(shape=(24, 24, 24)) -> np.ndarray:
    grid = np.indices(shape).astype(np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0)[:, None, None, None] / 2.0
    r2 = np.sum(((grid - center) / 5.0) ** 2, axis=0)
    vol = np.exp(-0.5 * r2)
    vol += 0.18 * np.exp(-0.5 * (((grid[0] - 7.0) / 2.5) ** 2 + ((grid[1] - 15.0) / 3.0) ** 2 + ((grid[2] - 10.0) / 2.0) ** 2))
    return vol.astype(np.float32)


def _row(method: str, truth: np.ndarray, vol: np.ndarray, mask: np.ndarray) -> dict:
    return {
        "method": method,
        "MAE": float(np.mean(np.abs(vol[mask] - truth[mask]))),
        "MSE": mse(truth, vol, mask=mask, strict=True),
        "SSIM": ssim_3d(truth, vol, mask=mask, strict=True),
    }


def run_synthetic(output_root: Path, seed: int = 13) -> list[dict]:
    rng = np.random.default_rng(int(seed))
    truth = _blob()
    motion = np.array([0.35, -0.2, 0.25, 1.2, -0.8, 0.5], dtype=np.float32)
    corrupted = apply_transform_from_array(truth, motion, order=3)
    inv = invert_params_exact(motion, truth.shape)
    oracle = apply_transform_from_array(corrupted, inv, order=3)
    refs = np.stack([truth, truth * 1.01, truth * 0.99, truth + 0.005 * rng.normal(size=truth.shape).astype(np.float32)], axis=0).astype(np.float32)
    mask = truth > np.percentile(truth, 35)
    cfg = BaselineMCICALiaoConfig(
        rotation_grid_deg=(-2.0, -1.0, 0.0, 1.0, 2.0),
        translations_per_rotation=1,
        translation_abs_max=0.35,
        pca_min_components=8,
        pca_max_components=40,
        pca_max_voxels=5000,
        objective_voxels=4000,
        joint_steps=80,
        joint_batch_voxels=4000,
        rescale_mode="off",
    )
    basis = build_liao_dense_pca_basis(corrupted, refs, rng, cfg=cfg, mask_or_idx=mask)
    lms = solve_liao_lms_to_target(basis, truth, mask_or_idx=mask, constraint=cfg.p_constraint)
    mcica = run_baseline_mcica_liao(corrupted, refs, mask, rng, cfg=cfg)
    cfg_oracle = BaselineMCICALiaoConfig(**{**cfg.__dict__, "include_oracle_candidate": True})
    basis_oracle = build_liao_dense_pca_basis(corrupted, refs, rng, cfg=cfg_oracle, mask_or_idx=mask, true_inverse_params=inv)
    lms_oracle = solve_liao_lms_to_target(basis_oracle, truth, mask_or_idx=mask, constraint=cfg.p_constraint)
    rows = [
        _row("corrupted", truth, corrupted, mask),
        _row("oracle_inverse", truth, oracle, mask),
        _row("liao_lms_without_oracle_candidate", truth, lms["corrected_volume"], mask),
        _row("liao_lms_with_oracle_candidate", truth, lms_oracle["corrected_volume"], mask),
        _row("liao_mcica", truth, mcica["corrected_volume"], mask),
    ]
    for r in rows:
        r.update(
            {
                "n_pool": int(basis["n_pool"]),
                "n_pca_components": int(basis["n_pca_components"]),
                "pca_variance_explained": float(basis["pca_variance_explained"]),
                "seed": int(seed),
            }
        )
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "metrics" / "oracle_lms_sanity.csv"
    fig_path = output_root / "figures" / "oracle_lms_sanity.png"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar([r["method"] for r in rows], [r["MAE"] for r in rows], color="#3b82f6")
    ax.set_ylabel("MAE to truth inside mask")
    ax.set_title("Oracle-LMS sanity check for Liao dense PCA basis")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    (output_root / "metrics" / "oracle_lms_sanity_meta.json").write_text(json.dumps({"metrics": str(metrics_path), "figure": str(fig_path)}, indent=2) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Oracle/LMS representability diagnostic for Liao-faithful MCICA basis.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rows = run_synthetic(Path(args.output_root), seed=int(args.seed))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
