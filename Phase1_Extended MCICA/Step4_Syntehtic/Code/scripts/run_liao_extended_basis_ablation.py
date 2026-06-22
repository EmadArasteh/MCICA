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
from mcica.methods import (
    AdaptiveBasisConfig,
    AmortizedConfig,
    AmortizedMCICA,
    BaselineMCICALiaoConfig,
    DynamicRecomputedBasisConfig,
    FlowConfig,
    build_liao_dense_pca_basis,
    prepare_amortized_item,
    run_adaptive_basis_mcica,
    run_baseline_mcica_liao,
    run_dynamic_recomputed_basis_mcica,
    run_flow_mcica,
)
from mcica.objective import CEMConfig
from mcica.synthetic import build_basis_from_corrupted
from mcica.transforms import apply_transform_from_array, invert_params_exact


def _blob(shape=(20, 20, 20)) -> np.ndarray:
    grid = np.indices(shape).astype(np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0)[:, None, None, None] / 2.0
    vol = np.exp(-0.5 * np.sum(((grid - center) / 4.8) ** 2, axis=0))
    vol += 0.2 * np.exp(-0.5 * (((grid[0] - 6.0) / 2.2) ** 2 + ((grid[1] - 13.0) / 2.5) ** 2 + ((grid[2] - 10.0) / 2.0) ** 2))
    return vol.astype(np.float32)


def _metrics(method: str, family: str, basis_mode: str, truth: np.ndarray, corrected: np.ndarray, mask: np.ndarray, runtime: float, extra: dict | None = None) -> dict:
    row = {
        "method": method,
        "method_family": family,
        "basis_mode": basis_mode,
        "SSIM": ssim_3d(truth, corrected, mask=mask, strict=True),
        "MSE": mse(truth, corrected, mask=mask, strict=True),
        "MAE": float(np.mean(np.abs(corrected[mask] - truth[mask]))),
        "runtime_sec": float(runtime),
    }
    if extra:
        row.update(extra)
    return row


def _liao_candidate_images(corrupted: np.ndarray, refs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict]:
    cfg = BaselineMCICALiaoConfig(
        rotation_grid_deg=(-1.0, 0.0, 1.0),
        translations_per_rotation=1,
        translation_abs_max=0.35,
        pca_min_components=6,
        pca_max_components=24,
        pca_max_voxels=5000,
        objective_voxels=3000,
        joint_steps=20,
    )
    pca = build_liao_dense_pca_basis(corrupted, refs, rng, cfg=cfg, mask_or_idx=mask)
    mean_pool = np.asarray(pca["mean_pool"], dtype=np.float32)
    comps = np.asarray(pca["components"], dtype=np.float32)
    basis_matrix = (mean_pool[None, :] + comps).astype(np.float32)
    basis_params = np.zeros((basis_matrix.shape[0], 6), dtype=np.float32)
    return basis_params, basis_matrix, pca


def run_ablation(output_root: Path, seed: int = 20260521) -> list[dict]:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "metrics").mkdir(parents=True, exist_ok=True)
    (output_root / "figures").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    truth = _blob()
    motion = np.array([0.4, -0.25, 0.2, 1.0, -0.6, 0.4], dtype=np.float32)
    corrupted = apply_transform_from_array(truth, motion, order=3)
    oracle = apply_transform_from_array(corrupted, invert_params_exact(motion, truth.shape), order=3)
    refs = np.stack([truth, truth * 1.01, truth * 0.99], axis=0).astype(np.float32)
    mask = truth > np.percentile(truth, 35)
    vox = np.flatnonzero(mask.reshape(-1))
    rows = [
        _metrics("corrupted", "control", "none", truth, corrupted, mask, 0.0),
        _metrics("oracle_motion", "control", "stored_inverse", truth, oracle, mask, 0.0),
    ]
    cem = CEMConfig(n_steps=2, pop_size=6, n_elite=2, init_sigma=0.6, min_sigma=0.05)

    t0 = time.time()
    legacy_static = run_adaptive_basis_mcica(
        corrupted,
        refs,
        vox,
        rng,
        basis_cfg=AdaptiveBasisConfig(n_coarse=8, top_k=2, local_per_center=2, reconstruction_mode="weighted_sum", basis_mode="legacy"),
        cem_config=cem,
    )
    rows.append(_metrics("adaptive_static_legacy", "adaptive_static", "legacy", truth, legacy_static["corrected_volume"], mask, time.time() - t0, {"n_basis": legacy_static.get("n_basis")}))

    t0 = time.time()
    liao_static = run_adaptive_basis_mcica(
        corrupted,
        refs,
        vox,
        rng,
        basis_cfg=AdaptiveBasisConfig(n_coarse=12, top_k=2, local_per_center=2, reconstruction_mode="weighted_sum", basis_mode="liao_dense_pca"),
        cem_config=cem,
    )
    rows.append(_metrics("adaptive_static_liao_dense_pca", "adaptive_static", "liao_dense_pca", truth, liao_static["corrected_volume"], mask, time.time() - t0, {"n_basis": liao_static.get("n_basis")}))

    legacy_params, legacy_basis = build_basis_from_corrupted(corrupted, rng, n_basis=16, t_range=(-2.5, 2.5), r_range_deg=(-2.5, 2.5), reference_volumes=refs, include_identity=True)
    liao_params, liao_basis, liao_meta = _liao_candidate_images(corrupted, refs, mask, rng)
    for name, basis_mode, params, basis in [
        ("flow_legacy", "legacy", legacy_params, legacy_basis),
        ("flow_liao_dense_pca", "liao_dense_pca", liao_params, liao_basis),
    ]:
        t0 = time.time()
        flow = run_flow_mcica(
            corrupted,
            refs,
            params,
            basis,
            vox,
            device="cpu",
            cfg=FlowConfig(steps=4, hidden_dim=16, reconstruction_mode="weighted_sum", topk_sparsify=4, basis_mode=basis_mode),
        )
        rows.append(_metrics(name, "flow", basis_mode, truth, flow["corrected_volume"], mask, time.time() - t0, {"n_basis": flow.get("n_basis")}))

    for name, basis_mode, params, basis in [
        ("amortized_current_legacy", "legacy", legacy_params, legacy_basis),
        ("amortized_current_liao_dense_pca", "liao_dense_pca", liao_params, liao_basis),
    ]:
        cfg = AmortizedConfig(hidden_dim=32, epochs=2, reconstruction_mode="weighted_sum", topk_sparsify=4, basis_mode=basis_mode)
        model = AmortizedMCICA(basis.shape[0], refs.shape[0], int(prepare_amortized_item(corrupted, refs, basis, vox, cfg)["feature"].shape[0]), device="cpu", cfg=cfg)
        item = prepare_amortized_item(corrupted, refs, basis, vox, cfg)
        t0 = time.time()
        model.fit([item])
        out = model.infer(corrupted, refs, params, basis)
        rows.append(_metrics(name, "amortized_current", basis_mode, truth, out["corrected_volume"], mask, time.time() - t0, {"n_basis": out.get("n_basis")}))

    t0 = time.time()
    liao_seed = run_baseline_mcica_liao(corrupted, refs, mask, rng, cfg=BaselineMCICALiaoConfig(rotation_grid_deg=(-1.0, 0.0, 1.0), translations_per_rotation=1, pca_max_components=16, pca_min_components=6, joint_steps=12, objective_voxels=3000))
    seed_params = np.asarray(liao_seed["estimated_params"], dtype=np.float32)
    drb_legacy = run_dynamic_recomputed_basis_mcica(corrupted, refs, np.zeros(6, dtype=np.float32), mask, cfg=DynamicRecomputedBasisConfig(basis_size=24, maxiter=15, method_name="drb_legacy", basis_mode="legacy"), rng=rng)
    rows.append(_metrics("drb_legacy", "dynamic_recomputed_basis", "legacy", truth, drb_legacy["corrected_volume"], mask, time.time() - t0, {"n_basis": drb_legacy.get("n_basis"), "seed": "zero"}))
    t0 = time.time()
    drb_liao = run_dynamic_recomputed_basis_mcica(corrupted, refs, seed_params, mask, cfg=DynamicRecomputedBasisConfig(basis_size=24, maxiter=15, method_name="drb_liao_seed", basis_mode="liao_dense_pca_seed_diagnostic"), rng=rng)
    rows.append(_metrics("drb_liao_seed_diagnostic", "dynamic_recomputed_basis", "liao_dense_pca_seed_diagnostic", truth, drb_liao["corrected_volume"], mask, time.time() - t0, {"n_basis": drb_liao.get("n_basis"), "seed": "baseline_mcica_liao_nearest_pool"}))

    for r in rows:
        if r.get("basis_mode") == "liao_dense_pca":
            r.setdefault("n_pool", int(liao_meta["n_pool"]))
            r.setdefault("n_pca_components", int(liao_meta["n_pca_components"]))
            r.setdefault("pca_variance_explained", float(liao_meta["pca_variance_explained"]))

    csv_path = output_root / "metrics" / "extended_method_basis_ablation.csv"
    keys = sorted({k for r in rows for k in r.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    order = [r["method"] for r in rows]
    ax.bar(order, [r["SSIM"] for r in rows], color=["#111827" if "oracle" in m else "#3b82f6" if "liao" in m else "#9ca3af" for m in order])
    ax.set_ylabel("SSIM to truth")
    ax.set_title("Diagnostic effect of Liao dense PCA basis on extended method families")
    ax.tick_params(axis="x", rotation=40, labelsize=8)
    fig.tight_layout()
    fig.savefig(output_root / "figures" / "extended_method_basis_ablation.png", dpi=200)
    plt.close(fig)
    (output_root / "README_EXTENDED_METHOD_BASIS_ABLATION.md").write_text(
        "# Extended Method Liao-Basis Ablation\n\n"
        "This is a synthetic smoke diagnostic, not the final low-motion benchmark. It compares legacy transformed-copy behavior with optional Liao dense PCA basis modes for adaptive static, flow, amortized, and DRB-style method families. "
        "Liao PCA rows are diagnostic eigenimage candidates; transform-parameter rows are not physical unless reported by a direct transform method.\n\n"
        f"Metrics: `{csv_path}`\nFigure: `figures/extended_method_basis_ablation.png`\n",
        encoding="utf-8",
    )
    (output_root / "metrics" / "extended_method_basis_ablation_meta.json").write_text(json.dumps({"seed": int(seed), "rows": rows}, indent=2, default=str) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run small Liao dense PCA basis ablation across extended MCICA method families.")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seed", type=int, default=20260521)
    args = parser.parse_args()
    rows = run_ablation(Path(args.output_root), seed=int(args.seed))
    print(json.dumps(rows, indent=2, default=str))


if __name__ == "__main__":
    main()
