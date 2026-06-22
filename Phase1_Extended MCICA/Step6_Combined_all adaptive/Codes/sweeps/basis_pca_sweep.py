#!/usr/bin/env python3
"""Basis pool / PCA component sweep for Step5 — deployable + oracle tracks."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))

from config.load_config import load_config
from step5_io.dataset import resolve_real_root, resolve_synthetic_root
from step5_io.subjects import bold_path
from pipeline.provenance import stamp_provenance

from mcica.brain_mask import BrainMaskConfig, make_brain_mask
from mcica.io_utils import load_bold_4d, tr_and_duration_from_json_and_data
from mcica.liao_basis import (
    build_liao_dense_transform_pool,
    build_liao_pca_eigenbasis,
    fit_lms_weights_to_truth,
    fit_mcica_infomax_weights,
    get_liao_basis_config,
)
from mcica.metrics import ssim_3d
from mcica.synthetic import select_reference_timepoints_paper
from mcica.synthetic_activation import ActivationConfig, build_activation_run, task_regressor_from_events
from mcica.transforms import apply_transform_from_array, invert_params_exact


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _mae(truth, pred, mask):
    return float(np.mean(np.abs(truth[mask] - pred[mask])))


def pool_of_size(target: int, rng_seed: int = 0) -> np.ndarray:
    """Build or subsample Liao-style pool to approximate target size."""
    full = build_liao_dense_transform_pool(
        rotation_grid_deg=(-2.0, -1.0, 0.0, 1.0, 2.0),
        n_translated_versions_per_rotation=2,
        translation_abs_max_vox=0.25,
        rng_seed=rng_seed,
        include_identity=True,
    )
    n = full.shape[0]
    if target >= n:
        if target == n:
            return full
        rng = np.random.default_rng(rng_seed)
        extra = []
        while len(extra) + n < target:
            base = full[rng.integers(0, n)]
            shifted = base.copy()
            shifted[:3] = rng.uniform(-0.25, 0.25, size=3).astype(np.float32)
            extra.append(shifted)
        out = np.vstack([full, np.asarray(extra, dtype=np.float32)])
        return np.unique(np.round(out, 6), axis=0).astype(np.float32)[:target]
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(n, size=target, replace=False)
    return full[idx].astype(np.float32)


def run_sweep(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, profile=args.profile)
    settings = cfg["full"] if args.profile == "full" else cfg["smoke"]
    dataset_root = resolve_real_root(cfg) if args.dataset == "real" else resolve_synthetic_root(cfg)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pool_sizes = [int(args.pool_size)] if args.pool_size else list(cfg.get("sweep_pool_sizes", [75]))
    pca_list = [int(args.pca_k)] if args.pca_k else list(cfg.get("sweep_pca_components", [20]))

    rng = np.random.default_rng(int(cfg["seed"]))
    bp = bold_path(dataset_root, args.subject)
    bold, _ = load_bold_4d(bp)
    bold = bold.astype(np.float32)
    n_t = bold.shape[-1]
    time_idx = np.array([0], dtype=int)
    ref_idx, _ = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    ref_mean = np.mean(bold[..., ref_idx], axis=-1).astype(np.float32)
    mask, _ = make_brain_mask(ref_mean, clean_volume=bold[..., 0],
                              cfg=BrainMaskConfig(source="auto_union", threshold_method="otsu",
                                                  keep_largest_component=True, fill_holes=True))
    events_path = dataset_root / "task-motorloc_events.tsv"
    bold_json = dataset_root / args.subject / "func" / f"{args.subject}_task-motorloc_bold.json"
    task_json = dataset_root / "task-motorloc_bold.json"
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    payload = build_activation_run(
        bold, time_idx, mask, events_path, float(timing["tr"]), rng,
        ActivationConfig(seed=int(cfg["seed"]), mode="event_hrf", location="motor_like",
                         n_clusters=2, sigma_vox=(4.0, 4.0, 3.0), amplitude_fraction=0.05,
                         coupling="low", task_label_contains="Task"),
    )
    all_h = task_regressor_from_events(events_path, n_t, float(timing["tr"]), mode="event_hrf", task_label_contains="Task")
    refs = bold[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + all_h[ref_idx].astype(np.float32)[:, None, None, None] * np.asarray(payload["activation_spatial"])[None, ...]

    truth = np.asarray(payload["true_4d"][0], dtype=np.float32)
    delta = np.asarray([0.12, 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32)
    moved = apply_transform_from_array(truth, delta, order=3)
    inv = invert_params_exact(delta, truth.shape)
    oracle = apply_transform_from_array(moved, inv, order=3)

    rows: list[dict[str, Any]] = []
    for pool_size in pool_sizes:
        pool = pool_of_size(int(pool_size), rng_seed=int(cfg["seed"]) + int(pool_size))
        basis = build_liao_pca_eigenbasis(
            moved, pool, mask, interpolation_order=3, variance_threshold=0.999,
            max_components=max(pca_list), min_components=min(pca_list),
            return_pool=False, pca_max_voxels=25000, rng_seed=int(cfg["seed"]) + int(pool_size),
            config_name=cfg["paper_config"],
        )
        max_k = basis["basis_eigenimages"].shape[0]
        for k in pca_list:
            kk = int(min(k, max_k, pool_size))
            lms = fit_lms_weights_to_truth(
                basis["basis_eigenimages"][:kk], basis["pool_mean"], truth, mask,
                constraint="unconstrained_lstsq",
            )
            mcica_mae = mcica_ssim = float("nan")
            mcica_status = "skipped"
            try:
                mcica = fit_mcica_infomax_weights(
                    basis["basis_eigenimages"][:kk], basis["pool_mean"], refs, mask,
                    constraint="unit_l2", joint_steps=int(settings.get("liao_steps", 300)),
                    batch_voxels=12000, rng_seed=int(cfg["seed"]) + kk,
                )
                mcica_mae = _mae(truth, mcica["corrected_volume"], mask)
                mcica_ssim = ssim_3d(truth, mcica["corrected_volume"], mask=mask, strict=True)
                mcica_status = "success"
            except Exception as exc:
                mcica_status = f"failed:{exc}"

            # Oracle-candidate inclusion control: add exact correcting transform to pool
            pool_with_oracle = np.vstack([pool, inv.reshape(1, -1).astype(np.float32)])
            basis_oracle = build_liao_pca_eigenbasis(
                moved, pool_with_oracle, mask, interpolation_order=3, variance_threshold=0.999,
                max_components=kk, min_components=min(20, kk), return_pool=False,
                pca_max_voxels=25000, rng_seed=int(cfg["seed"]) + 999,
                config_name=cfg["paper_config"],
            )
            lms_oracle_pool = fit_lms_weights_to_truth(
                basis_oracle["basis_eigenimages"][:kk], basis_oracle["pool_mean"], truth, mask,
                constraint="unconstrained_lstsq",
            )
            rows.append({
                "dataset": args.dataset, "subject": args.subject, "pool_size": int(pool_size),
                "pca_k_requested": int(k), "pca_k_used": kk,
                "oracle_cubic_mae": _mae(truth, oracle, mask),
                "lms_oracle_mae": float(lms["mae"]),
                "deployable_mcica_mae": mcica_mae,
                "deployable_mcica_ssim": mcica_ssim,
                "deployable_mcica_status": mcica_status,
                "lms_with_oracle_in_pool_mae": float(lms_oracle_pool["mae"]),
                "oracle_inclusion_delta_mae": float(lms_oracle_pool["mae"]) - float(lms["mae"]),
            })

    metrics_path = out_root / "sweep_metrics.csv"
    _write_csv(rows, metrics_path)
    stamp_provenance(
        metrics_path, dataset=args.dataset, subject=args.subject, method="sweep",
        config_path=cfg["_config_path"], input_paths=[str(bp)], step5_root=ROOT,
        extra={"pool_sizes": pool_sizes, "pca_list": pca_list},
    )
    (out_root / "sweep_meta.json").write_text(json.dumps({"n_rows": len(rows)}, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["real", "synthetic"], required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--config", default=str(ROOT / "Codes/config/step5_config.yaml"))
    p.add_argument("--profile", choices=["smoke", "full"], default="full")
    p.add_argument("--pool-size", type=int, default=None)
    p.add_argument("--pca-k", type=int, default=None)
    run_sweep(p.parse_args())


if __name__ == "__main__":
    main()
