#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import nibabel as nib
import numpy as np
from scipy.optimize import minimize

STEP7_ROOT = Path(__file__).resolve().parents[1]
MCICA_ROOT = Path("/scratch/earasteh/MCICA")
STEP5_ROOT = MCICA_ROOT / "Step5_Combined"
STEP6_ROOT = MCICA_ROOT / "Step6_Combined_all adaptive"
STEP6_FIG_ROOT = STEP6_ROOT / "Figures" / "step6_all_adaptives"
STEP5_CODE = STEP5_ROOT / "Codes"
sys.path.insert(0, str(STEP5_CODE))
sys.path.insert(0, str(STEP7_ROOT / "Code"))

from adaptive_dynamic_mcica_a import run_lambda0_control, run_method_a
from adaptive_dynamic_mcica_b import run_method_b
from adaptive_dynamic_mcica_c import run_method_c
from dynamic_motion_utils import (
    DynamicSmootherConfig,
    build_quadratic_terms,
    infer_rotation_voxel_scale,
    lag1_autocorrelation,
    motion_magnitude,
    reference_loss,
)
from step7_metrics_and_figures import (
    METHOD_DISPLAY,
    add_activation_metrics,
    compute_fc_summary_and_plot,
    compute_image_metrics,
    plot_b_lambdas,
    plot_metrics_bar,
    plot_reference_loss,
    plot_residual_montage,
    plot_trajectories,
    write_csv,
)

from mcica.fsl_integration import load_4d_nifti_txyz, save_4d_nifti_txyz
from mcica.io_utils import load_bold_4d
from mcica.liao_basis import build_liao_dense_transform_pool, compose_liao_transform_pool
from mcica.methods import BaselineMCICALiaoConfig
from mcica.methods.baseline_mcica_liao import _source_and_gross
from mcica.synthetic import select_reference_timepoints_paper
from mcica.transforms import apply_transform_from_array, compose_params


SAVED_METHODS = [
    "corrupted_input",
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_direct_refine_liao_seed",
    "oracle_inverse_motion",
]


def parse_time_indices(value: str, n_t: int, stride: int) -> np.ndarray:
    text = str(value).strip().lower()
    if text in {"step6", "step6_subset"}:
        return np.asarray([0, 32, 65, 97, 130, 162], dtype=int)
    if text in {"", "stride"}:
        return np.arange(0, int(n_t), max(1, int(stride)), dtype=int)
    if text == "all":
        return np.arange(int(n_t), dtype=int)
    idx = np.asarray([int(x.strip()) for x in str(value).split(",") if x.strip()], dtype=int)
    if idx.size == 0:
        raise ValueError("No time indices were selected.")
    if np.any(idx < 0) or np.any(idx >= int(n_t)):
        raise ValueError(f"Time indices out of range 0..{int(n_t)-1}: {idx.tolist()}")
    if idx.size != np.unique(idx).size:
        raise ValueError(f"Duplicate time indices are not allowed: {idx.tolist()}")
    return idx.astype(int)


def dataset_default_root(dataset: str) -> Path:
    if str(dataset) == "real":
        return MCICA_ROOT / "Data" / "clean_ds002336_motorloc_allsubs"
    return MCICA_ROOT / "Data" / "BrainWeb" / "generated" / "brainweb_synthetic_motorloc_allsubs"


def output_locations(dataset: str, subject: str) -> tuple[Path, Path, Path, Path]:
    if str(dataset) == "synthetic":
        out_subject = STEP7_ROOT / "Results" / subject
        fig_dir = STEP7_ROOT / "Figures" / "step7_dynamic_comparison"
        copied_dir = STEP7_ROOT / "Figures" / "copied_step6_reference"
        readme_path = STEP7_ROOT / "README_STEP7_DYNAMIC_MCICA.md"
    else:
        out_subject = STEP7_ROOT / "Results" / "real" / subject
        fig_dir = STEP7_ROOT / "Figures" / f"step7_dynamic_comparison_real_{subject}"
        copied_dir = STEP7_ROOT / "Figures" / f"copied_step6_reference_real_{subject}"
        readme_path = STEP7_ROOT / f"README_STEP7_DYNAMIC_MCICA_real_{subject}.md"
    return out_subject, fig_dir, copied_dir, readme_path


def find_full_subject_dir(subject: str, source: str, dataset: str) -> Path:
    candidates = []
    if source in {"step6", "auto"}:
        candidates.append(STEP6_ROOT / "Results" / "full" / dataset / subject)
    if source in {"step5", "auto"}:
        candidates.append(STEP5_ROOT / "Results" / "full" / dataset / subject)
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find Step5/Step6 full {dataset} subject directory for {subject}")


def load_nii_3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    return np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32), img.affine


def load_saved_bundle(args: argparse.Namespace) -> dict[str, Any]:
    subject = str(args.subject)
    dataset = str(args.dataset)
    full_dir = find_full_subject_dir(subject, str(args.source_results), dataset)
    gt_dir = full_dir / "activation_ground_truth"
    mask_path = full_dir / "masks" / f"{subject}_brain_mask.nii.gz"
    meta = json.loads((gt_dir / f"{subject}_activation_ground_truth.json").read_text(encoding="utf-8"))
    saved_time_indices = np.asarray(meta["time_indices"], dtype=int)
    time_indices = parse_time_indices(str(args.time_indices), int(saved_time_indices.size), int(args.time_stride))
    positions = []
    for t in time_indices:
        loc = np.flatnonzero(saved_time_indices == int(t))
        if loc.size == 0:
            raise ValueError(f"Requested time index {int(t)} was not in saved Step5/6 outputs.")
        positions.append(int(loc[0]))
    positions_arr = np.asarray(positions, dtype=int)

    true_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_true_4d.nii.gz")[positions_arr].astype(np.float32)
    clean_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_clean_4d.nii.gz")[positions_arr].astype(np.float32)
    corr_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_corrupted_4d.nii.gz")[positions_arr].astype(np.float32)
    activation_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_activation_4d.nii.gz")[positions_arr].astype(np.float32)
    activation_spatial, affine = load_nii_3d(gt_dir / f"{subject}_activation_spatial.nii.gz")
    activation_cluster, _ = load_nii_3d(gt_dir / f"{subject}_activation_cluster.nii.gz")
    mask, _ = load_nii_3d(mask_path)
    mask = mask.astype(bool)

    corrected = {}
    for method in SAVED_METHODS:
        path = full_dir / "corrected_outputs" / method / f"{subject}_{method}.nii.gz"
        corrected[method] = load_4d_nifti_txyz(path)[positions_arr].astype(np.float32)

    data_root = dataset_default_root(dataset) if not str(args.data_root).strip() else Path(args.data_root)
    bold_path = data_root / subject / "func" / f"{subject}_task-motorloc_bold.nii.gz"
    bold, _ = load_bold_4d(bold_path)
    bold = bold.astype(np.float32)
    ref_idx, ref_meta = select_reference_timepoints_paper(bold, k_ref=10, downsample_stride=4, max_voxels=6000)
    h_full = np.asarray(meta["h"], dtype=np.float32)
    refs = bold[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + h_full[ref_idx].astype(np.float32)[:, None, None, None] * activation_spatial[None, ...]

    return {
        "subject": subject,
        "dataset": dataset,
        "full_dir": full_dir,
        "time_indices": time_indices.astype(int),
        "positions": positions_arr,
        "true_4d": true_4d,
        "clean_4d": clean_4d,
        "corrupted_4d": corr_4d,
        "activation_4d": activation_4d,
        "activation_spatial": activation_spatial.astype(np.float32),
        "activation_cluster": activation_cluster.astype(bool),
        "mask": mask,
        "affine": affine,
        "corrected": corrected,
        "refs": refs.astype(np.float32),
        "ref_mean": np.mean(refs, axis=0).astype(np.float32),
        "h_full": h_full,
        "h_selected": h_full[time_indices].astype(np.float32),
        "motion_params": np.asarray(meta["motion_params"], dtype=np.float32)[positions_arr],
        "inverse_params": np.asarray(meta["inverse_params"], dtype=np.float32)[positions_arr],
        "source_bold_path": bold_path,
        "ref_meta": ref_meta,
        "meta": meta,
    }


def clear_step7_outputs(out_subject: Path, fig_dir: Path, copied_dir: Path) -> None:
    for path in [out_subject, fig_dir, copied_dir]:
        if path.exists():
            shutil.rmtree(path)
    for path in [out_subject / "corrected", out_subject / "metrics", out_subject / "trajectories", out_subject / "masks", fig_dir, copied_dir, STEP7_ROOT / "logs"]:
        path.mkdir(parents=True, exist_ok=True)


def copy_step6_reference_figures(copied_dir: Path) -> list[str]:
    out = copied_dir
    copied: list[str] = []
    if STEP6_FIG_ROOT.exists():
        for src in sorted(STEP6_FIG_ROOT.glob("*.png")):
            dst = out / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst))
    return copied


def sample_match_indices(mask: np.ndarray, max_voxels: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    if idx.size == 0:
        raise ValueError("Mask contains no voxels.")
    if int(max_voxels) > 0 and idx.size > int(max_voxels):
        idx = np.sort(rng.choice(idx, size=int(max_voxels), replace=False)).astype(np.int64)
    return idx.astype(np.int64)


def nearest_liao_candidate_seed(
    corrupted: np.ndarray,
    refs: np.ndarray,
    target_corrected: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *,
    max_voxels: int,
    interpolation_order: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    cfg = BaselineMCICALiaoConfig(interpolation_order=int(interpolation_order))
    source, gross, source_name, source_meta = _source_and_gross(corrupted, refs, cfg)
    local_pool = build_liao_dense_transform_pool(
        rotation_grid_deg=cfg.rotation_grid_deg,
        n_translated_versions_per_rotation=int(cfg.translations_per_rotation),
        translation_abs_max_vox=float(cfg.translation_abs_max),
        rng_seed=int(rng.integers(0, 2**31 - 1)),
        include_identity=bool(cfg.include_identity),
    )
    pool = compose_liao_transform_pool(
        gross,
        local_pool,
        tuple(int(x) for x in corrupted.shape),
        transform_direction=str(cfg.basis_transform_direction),
    )
    idx = sample_match_indices(mask, int(max_voxels), rng)
    target_flat = np.asarray(target_corrected, dtype=np.float32).reshape(-1)
    best_i = 0
    best_mse = np.inf
    for ii, params in enumerate(pool):
        cand = apply_transform_from_array(source, params, order=int(interpolation_order)).reshape(-1)
        d = cand[idx].astype(np.float64) - target_flat[idx].astype(np.float64)
        val = float(np.mean(d * d))
        if val < best_mse:
            best_i = int(ii)
            best_mse = val
    return pool[best_i].astype(np.float32), {
        "seed_source": "Step6 nearest raw Liao candidate to saved baseline MCICA corrected frame",
        "seed_pool_index": int(best_i),
        "seed_pool_size": int(pool.shape[0]),
        "seed_match_mse": float(best_mse),
        "seed_source_volume": str(source_name),
        "seed_coarse_displacement": float(source_meta.get("coarse_displacement", 0.0)),
        "seed_match_voxels": int(idx.size),
    }


def recover_direct_seed_to_saved_output(
    corrupted: np.ndarray,
    saved_direct: np.ndarray,
    mask: np.ndarray,
    init_params: np.ndarray,
    rng: np.random.Generator,
    *,
    max_voxels: int,
    maxiter: int,
    interpolation_order: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    idx = sample_match_indices(mask, int(max_voxels), rng)
    target = np.asarray(saved_direct, dtype=np.float32).reshape(-1)
    init = np.asarray(init_params, dtype=np.float64).reshape(6)
    lower = init - np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0], dtype=np.float64)
    upper = init + np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0], dtype=np.float64)
    lower[:3] = np.maximum(lower[:3], -5.0)
    upper[:3] = np.minimum(upper[:3], 5.0)
    lower[3:] = np.maximum(lower[3:], -5.0)
    upper[3:] = np.minimum(upper[3:], 5.0)
    bounds = [(float(a), float(b)) for a, b in zip(lower, upper)]

    def loss(theta: np.ndarray) -> float:
        th = np.asarray(theta, dtype=np.float32).reshape(6)
        vol = apply_transform_from_array(corrupted, th, order=int(interpolation_order)).reshape(-1)
        d = vol[idx].astype(np.float64) - target[idx].astype(np.float64)
        return float(np.mean(d * d))

    init_loss = loss(init)
    try:
        res = minimize(loss, init, method="Powell", bounds=bounds, options={"maxiter": int(maxiter), "disp": False})
        theta = np.asarray(res.x, dtype=np.float32)
        final_loss = float(res.fun)
        success = bool(res.success) or final_loss <= init_loss
    except Exception:
        theta = init.astype(np.float32)
        final_loss = init_loss
        success = False
    if final_loss > init_loss:
        theta = init.astype(np.float32)
        final_loss = init_loss
        success = False
    return theta.astype(np.float32), {
        "seed_source": "recovered by matching saved Step6 adaptive_direct_refine_liao_seed corrected frame",
        "match_init_mse": float(init_loss),
        "match_final_mse": float(final_loss),
        "match_success": bool(success),
        "match_voxels": int(idx.size),
        "match_maxiter": int(maxiter),
    }


def corrected_from_params(corrupted_4d: np.ndarray, params: np.ndarray, order: int = 3) -> np.ndarray:
    corr = np.asarray(corrupted_4d, dtype=np.float32)
    pp = np.asarray(params, dtype=np.float32).reshape(corr.shape[0], 6)
    return np.stack([apply_transform_from_array(corr[i], pp[i], order=int(order)) for i in range(corr.shape[0])], axis=0).astype(np.float32)


def reference_losses_for_params(corrupted_4d: np.ndarray, ref_mean: np.ndarray, mask: np.ndarray, params: np.ndarray) -> np.ndarray:
    return np.asarray(
        [reference_loss(corrupted_4d[i], ref_mean, mask, params=np.asarray(params)[i], interpolation_order=1) for i in range(corrupted_4d.shape[0])],
        dtype=np.float64,
    )


def reference_losses_for_volumes(vol4d: np.ndarray, ref_mean: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mm = np.asarray(mask, dtype=bool)
    var = max(float(np.var(np.asarray(ref_mean, dtype=np.float32)[mm])), 1e-8)
    losses = []
    for vol in np.asarray(vol4d, dtype=np.float32):
        d = vol[mm].astype(np.float64) - np.asarray(ref_mean, dtype=np.float32)[mm].astype(np.float64)
        losses.append(float(np.mean(d * d) / var))
    return np.asarray(losses, dtype=np.float64)


def trajectory_rows_for_method(
    subject: str,
    method: str,
    time_indices: np.ndarray,
    params: np.ndarray,
    ref_losses: np.ndarray,
    *,
    seed_ref_losses: np.ndarray | None = None,
    lambda_velocity: np.ndarray | None = None,
    lambda_acceleration: np.ndarray | None = None,
    q_badness: np.ndarray | None = None,
    q_normalized: np.ndarray | None = None,
    curvature: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    pp = np.asarray(params, dtype=np.float32).reshape(-1, 6)
    rows = []
    for i, row in enumerate(pp):
        rows.append(
            {
                "subject": subject,
                "case_index": int(i),
                "time_index": int(time_indices[i]),
                "method": method,
                "display_name": METHOD_DISPLAY.get(method, method),
                "tx": float(row[0]),
                "ty": float(row[1]),
                "tz": float(row[2]),
                "rx": float(row[3]),
                "ry": float(row[4]),
                "rz": float(row[5]),
                "ref_loss": float(ref_losses[i]) if i < len(ref_losses) and np.isfinite(ref_losses[i]) else None,
                "seed_ref_loss": float(seed_ref_losses[i]) if seed_ref_losses is not None and i < len(seed_ref_losses) else None,
                "lambda_velocity": float(lambda_velocity[i]) if lambda_velocity is not None and i < len(lambda_velocity) else None,
                "lambda_acceleration": float(lambda_acceleration[i]) if lambda_acceleration is not None and i < len(lambda_acceleration) else None,
                "q_badness": float(q_badness[i]) if q_badness is not None and i < len(q_badness) else None,
                "q_normalized": float(q_normalized[i]) if q_normalized is not None and i < len(q_normalized) else None,
                "curvature": float(curvature[i]) if curvature is not None and i < len(curvature) else None,
            }
        )
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_readme(
    *,
    subject: str,
    command: str,
    copied_figures: list[str],
    bundle: dict[str, Any],
    motion_structure: dict[str, Any],
    diagnostic_rows: list[dict[str, Any]],
    paths: dict[str, str],
    statuses: dict[str, str],
    readme_path: Path,
) -> None:
    b_diag = {r["diagnostic"]: r["value"] for r in diagnostic_rows}
    interpretation = (
        "The saved Step5/6 motion is effectively per-frame i.i.d.; temporal smoothing has no genuine temporal trajectory to exploit here. "
        "These Step7 numbers therefore test plumbing and output generation only, not efficacy."
        if float(motion_structure["saved_motion_lag1_mean_abs"]) < 0.30
        else "The saved Step5/6 motion shows nontrivial lag-1 temporal structure, so trajectory diagnostics are interpretable."
    )
    text = f"""# Step7 Adaptive Dynamic MCICA Feasibility Check

This folder was regenerated from scratch using the saved Step5/Step6 full `{bundle["dataset"]}` subject bundle, not a newly generated series.

## Provenance And Scope

- Source full subject directory: `{bundle["full_dir"]}`
- Existing Step6-style saved outputs loaded directly: corrupted input, baseline MCICA, flow MCICA, adaptive direct refine, and oracle inverse motion.
- Step6 reference figures copied: {len(copied_figures)}
- Dataset: `{bundle["dataset"]}`
- Subject: `{subject}`
- Time indices: `{",".join(str(int(x)) for x in bundle["time_indices"])}`
- Exact command:

```bash
{command}
```

## Motion-Structure Gate

The saved Step5/6 synthetic motion has mean absolute lag-1 autocorrelation `{motion_structure["saved_motion_lag1_mean_abs"]}` on the selected frames and `{motion_structure["saved_motion_full_lag1_mean_abs"]}` on the full saved run.

{interpretation}

## Methods

- A fixed-weight trajectory smoothing: recovered adaptive-direct seed plus local reference-loss quadratic terms and Huber velocity/acceleration penalties.
- B confidence-adaptive weights: same as A, but deterministic temporal weights from min-max normalized seed reference loss.
- C MCICA candidate-pool dynamic: raw Liao candidate transform seed recovered by matching the saved baseline MCICA corrected frame, then the same temporal smoother is applied.
- lambda=0 control: the saved adaptive-direct corrected output, included as the pure seed control.

## Interpretation Gates

- Cubic interpolation floor is represented by the non-deployable saved oracle inverse-motion comparator.
- Adaptive Direct Refine is the deployable comparator loaded from Step6 saved outputs.
- B diagnostic `corr(q_t, true motion magnitude)` = `{b_diag.get("b_corr_q_true_motion_magnitude")}`.

## Outputs

- Corrected NIfTI outputs: `{paths["corrected"]}`
- Metrics CSVs: `{paths["metrics"]}`
- Trajectory CSV: `{paths["trajectories"]}`
- Step7 figures: `{paths["figures"]}`
- Config JSON: `{paths["config"]}`

## Limitations

This is still a one-subject feasibility test. The `{bundle["dataset"]}` label follows Step6: for real data this means a real BOLD base with the saved Step5/6 imposed activation/corruption bundle used for evaluation. Since the saved Step5/6 imposed motion is effectively i.i.d., dynamic smoothing should not be interpreted as an efficacy result. C remains exploratory because the PCA/eigenbasis MCICA family is the weaker deployable family from the earlier report.

## Status

- A: {statuses.get("A", "unknown")}
- B: {statuses.get("B", "unknown")}
- C: {statuses.get("C", "unknown")}
"""
    readme_path.write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, str]:
    t0 = time.time()
    bundle = load_saved_bundle(args)
    subject = bundle["subject"]
    out_subject, fig_dir, copied_dir, readme_path = output_locations(bundle["dataset"], subject)
    clear_step7_outputs(out_subject, fig_dir, copied_dir)
    copied_figures = copy_step6_reference_figures(copied_dir)

    corrected_dir = out_subject / "corrected"
    metrics_dir = out_subject / "metrics"
    traj_dir = out_subject / "trajectories"
    masks_dir = out_subject / "masks"

    corr_4d = bundle["corrupted_4d"]
    ref_mean = bundle["ref_mean"]
    mask = bundle["mask"]
    time_indices = bundle["time_indices"]
    rotation_voxel_scale, brain_radius = infer_rotation_voxel_scale(mask)
    rng = np.random.default_rng(int(args.seed))

    print("[step7] recovering MCICA candidate-pool and adaptive-direct seeds from saved Step6 outputs", flush=True)
    mcica_seed_params = []
    direct_seed_params = []
    seed_rows: list[dict[str, Any]] = []
    for i, t_global in enumerate(time_indices):
        frame_rng = np.random.default_rng(int(args.seed) + 1000 + i)
        mcica_seed, mcica_meta = nearest_liao_candidate_seed(
            corr_4d[i],
            bundle["refs"],
            bundle["corrected"]["baseline_mcica_liao_pca"][i],
            mask,
            frame_rng,
            max_voxels=int(args.seed_match_voxels),
            interpolation_order=int(args.seed_match_order),
        )
        direct_seed, direct_meta = recover_direct_seed_to_saved_output(
            corr_4d[i],
            bundle["corrected"]["adaptive_direct_refine_liao_seed"][i],
            mask,
            mcica_seed,
            frame_rng,
            max_voxels=int(args.direct_match_voxels),
            maxiter=int(args.direct_recovery_maxiter),
            interpolation_order=int(args.seed_match_order),
        )
        mcica_seed_params.append(mcica_seed)
        direct_seed_params.append(direct_seed)
        seed_rows.append(
            {
                "subject": subject,
                "case_index": int(i),
                "time_index": int(t_global),
                **{f"mcica_{k}": v for k, v in mcica_meta.items()},
                **{f"direct_{k}": v for k, v in direct_meta.items()},
            }
        )
        print(f"[step7] recovered seeds {i + 1}/{len(time_indices)} time_index={int(t_global)}", flush=True)
    mcica_seed_params = np.stack(mcica_seed_params, axis=0).astype(np.float32)
    direct_seed_params = np.stack(direct_seed_params, axis=0).astype(np.float32)
    write_csv(seed_rows, metrics_dir / "seed_method_details.csv")

    print("[step7] fitting local quadratics around recovered direct seeds", flush=True)
    direct_quad = build_quadratic_terms(
        corr_4d,
        ref_mean,
        mask,
        direct_seed_params,
        max_voxels=int(args.quadratic_voxels),
        rng=np.random.default_rng(int(args.seed) + 3001),
        interpolation_order=1,
    )
    print("[step7] fitting local quadratics around recovered MCICA candidate seeds", flush=True)
    c_quad = build_quadratic_terms(
        corr_4d,
        ref_mean,
        mask,
        mcica_seed_params,
        max_voxels=int(args.quadratic_voxels),
        rng=np.random.default_rng(int(args.seed) + 4001),
        interpolation_order=1,
    )

    smoother_cfg = DynamicSmootherConfig(
        lambda_seed=0.1,
        lambda_velocity=0.05,
        lambda_acceleration=0.02,
        huber_delta=1.0,
        irls_iterations=int(args.irls_iterations),
        translation_bound_vox=1.0,
        rotation_bound_deg=2.0,
    )
    status = {"A": "failed", "B": "failed", "C": "failed"}
    lambda0 = run_lambda0_control(direct_seed_params, rotation_voxel_scale)
    try:
        a_result = run_method_a(direct_quad, rotation_voxel_scale, smoother_cfg)
        status["A"] = "completed"
    except Exception as exc:
        a_result = {"params": direct_seed_params, "lambda_velocity": np.zeros(corr_4d.shape[0]), "lambda_acceleration": np.zeros(corr_4d.shape[0]), "error": str(exc)}
        print(f"[step7] Method A failed: {exc}", flush=True)
    try:
        b_result = run_method_b(direct_quad, rotation_voxel_scale, smoother_cfg)
        status["B"] = "completed"
    except Exception as exc:
        b_result = {"params": direct_seed_params, "lambda_velocity": np.zeros(corr_4d.shape[0]), "lambda_acceleration": np.zeros(corr_4d.shape[0]), "q_badness": direct_quad.seed_ref_loss, "q_normalized": np.zeros(corr_4d.shape[0]), "error": str(exc)}
        print(f"[step7] Method B failed: {exc}", flush=True)
    try:
        c_result = run_method_c(c_quad, rotation_voxel_scale, smoother_cfg)
        status["C"] = "completed"
    except Exception as exc:
        c_result = {"params": mcica_seed_params, "lambda_velocity": np.zeros(corr_4d.shape[0]), "lambda_acceleration": np.zeros(corr_4d.shape[0]), "error": str(exc)}
        print(f"[step7] Method C failed: {exc}", flush=True)

    corrected: dict[str, np.ndarray] = dict(bundle["corrected"])
    corrected["lambda0_control_direct_seed"] = corrected["adaptive_direct_refine_liao_seed"].copy()
    corrected["adaptive_dynamic_mcica_A_fixed_weight"] = corrected_from_params(corr_4d, np.asarray(a_result["params"]), order=3)
    corrected["adaptive_dynamic_mcica_B_confidence_adaptive"] = corrected_from_params(corr_4d, np.asarray(b_result["params"]), order=3)
    corrected["adaptive_dynamic_mcica_C_candidate_pool"] = corrected_from_params(corr_4d, np.asarray(c_result["params"]), order=3)

    for method, vol in corrected.items():
        save_4d_nifti_txyz(vol, bundle["affine"], corrected_dir / f"{subject}_{method}.nii.gz")
    save_4d_nifti_txyz(bundle["true_4d"], bundle["affine"], corrected_dir / f"{subject}_truth_for_metrics.nii.gz")
    nib.save(nib.Nifti1Image(bundle["activation_spatial"], bundle["affine"]), str(corrected_dir / f"{subject}_activation_spatial.nii.gz"))
    nib.save(nib.Nifti1Image(mask.astype(np.float32), bundle["affine"]), str(masks_dir / f"{subject}_brain_mask.nii.gz"))

    direct_losses = reference_losses_for_volumes(corrected["adaptive_direct_refine_liao_seed"], ref_mean, mask)
    mcica_losses = reference_losses_for_params(corr_4d, ref_mean, mask, mcica_seed_params)
    a_losses = reference_losses_for_params(corr_4d, ref_mean, mask, np.asarray(a_result["params"]))
    b_losses = reference_losses_for_params(corr_4d, ref_mean, mask, np.asarray(b_result["params"]))
    c_losses = reference_losses_for_params(corr_4d, ref_mean, mask, np.asarray(c_result["params"]))

    trajectory_rows: list[dict[str, Any]] = []
    trajectory_rows.extend(trajectory_rows_for_method(subject, "true_inverse_motion", time_indices, bundle["inverse_params"], np.full(corr_4d.shape[0], np.nan)))
    trajectory_rows.extend(trajectory_rows_for_method(subject, "direct_seed", time_indices, direct_seed_params, direct_losses, seed_ref_losses=direct_losses, curvature=direct_quad.curvature))
    trajectory_rows.extend(trajectory_rows_for_method(subject, "mcica_candidate_seed", time_indices, mcica_seed_params, mcica_losses, seed_ref_losses=mcica_losses, curvature=c_quad.curvature))
    trajectory_rows.extend(trajectory_rows_for_method(subject, "lambda0_control_direct_seed", time_indices, np.asarray(lambda0["params"]), direct_losses, seed_ref_losses=direct_losses, lambda_velocity=np.asarray(lambda0["lambda_velocity"]), lambda_acceleration=np.asarray(lambda0["lambda_acceleration"]), curvature=direct_quad.curvature))
    trajectory_rows.extend(trajectory_rows_for_method(subject, "adaptive_dynamic_mcica_A_fixed_weight", time_indices, np.asarray(a_result["params"]), a_losses, seed_ref_losses=direct_losses, lambda_velocity=np.asarray(a_result["lambda_velocity"]), lambda_acceleration=np.asarray(a_result["lambda_acceleration"]), curvature=direct_quad.curvature))
    trajectory_rows.extend(trajectory_rows_for_method(subject, "adaptive_dynamic_mcica_B_confidence_adaptive", time_indices, np.asarray(b_result["params"]), b_losses, seed_ref_losses=direct_losses, lambda_velocity=np.asarray(b_result["lambda_velocity"]), lambda_acceleration=np.asarray(b_result["lambda_acceleration"]), q_badness=np.asarray(b_result.get("q_badness", direct_quad.seed_ref_loss)), q_normalized=np.asarray(b_result.get("q_normalized", np.zeros(corr_4d.shape[0]))), curvature=direct_quad.curvature))
    trajectory_rows.extend(trajectory_rows_for_method(subject, "adaptive_dynamic_mcica_C_candidate_pool", time_indices, np.asarray(c_result["params"]), c_losses, seed_ref_losses=mcica_losses, lambda_velocity=np.asarray(c_result["lambda_velocity"]), lambda_acceleration=np.asarray(c_result["lambda_acceleration"]), curvature=c_quad.curvature))
    trajectory_csv = traj_dir / "step7_trajectories.csv"
    write_csv(trajectory_rows, trajectory_csv)

    case_rows, summary_rows = compute_image_metrics(corrected, bundle["true_4d"], mask, subject, time_indices)
    activation_rows = add_activation_metrics(
        case_rows,
        summary_rows,
        corrected,
        bundle["clean_4d"],
        bundle["activation_4d"],
        bundle["h_selected"],
        mask,
        bundle["activation_cluster"],
        subject,
    )
    fc_rows, _ = compute_fc_summary_and_plot(
        corrected,
        bundle["true_4d"],
        mask,
        subject,
        fig_dir / "step7_fc_distribution_overlay.png",
        rng=np.random.default_rng(int(args.seed) + 9001),
        voxel_sample=int(args.fc_voxels),
        pair_sample=int(args.fc_pairs),
    )
    fc_by_method = {r["method"]: r for r in fc_rows}
    for row in summary_rows:
        fc_row = fc_by_method.get(row["method"])
        if fc_row:
            row["fc_wasserstein_to_true"] = fc_row["wasserstein_to_true"]
            row["fc_mean"] = fc_row["fc_mean"]
            row["fc_std"] = fc_row["fc_std"]

    case_csv = metrics_dir / "step7_case_metrics.csv"
    summary_csv = metrics_dir / "step7_method_summary.csv"
    fc_csv = metrics_dir / "step7_fc_distribution_summary.csv"
    activation_csv = metrics_dir / "step7_activation_preservation_summary.csv"
    write_csv(case_rows, case_csv)
    write_csv(summary_rows, summary_csv)
    write_csv(fc_rows, fc_csv)
    write_csv(activation_rows, activation_csv)

    true_mag = motion_magnitude(bundle["motion_params"], rotation_voxel_scale)
    q_bad = np.asarray(b_result.get("q_badness", direct_quad.seed_ref_loss), dtype=np.float64)
    b_corr = float(np.corrcoef(q_bad, true_mag)[0, 1]) if np.std(q_bad) > 1e-12 and np.std(true_mag) > 1e-12 else float("nan")
    full_motion = np.asarray(bundle["meta"]["motion_params"], dtype=np.float32)
    motion_structure = {
        "saved_motion_lag1": lag1_autocorrelation(bundle["motion_params"]),
        "saved_motion_full_lag1": lag1_autocorrelation(full_motion),
    }
    motion_structure["saved_motion_lag1_mean_abs"] = float(motion_structure["saved_motion_lag1"].get("mean_abs"))
    motion_structure["saved_motion_full_lag1_mean_abs"] = float(motion_structure["saved_motion_full_lag1"].get("mean_abs"))
    diagnostic_rows = [
        {"subject": subject, "diagnostic": "b_corr_q_true_motion_magnitude", "value": b_corr},
        {"subject": subject, "diagnostic": "rotation_voxel_scale", "value": float(rotation_voxel_scale)},
        {"subject": subject, "diagnostic": "brain_radius_vox_95pct", "value": float(brain_radius)},
        {"subject": subject, "diagnostic": "saved_motion_lag1_mean_abs_selected", "value": motion_structure["saved_motion_lag1_mean_abs"]},
        {"subject": subject, "diagnostic": "saved_motion_lag1_mean_abs_full", "value": motion_structure["saved_motion_full_lag1_mean_abs"]},
    ]
    diagnostics_csv = metrics_dir / "step7_diagnostics.csv"
    write_csv(diagnostic_rows, diagnostics_csv)

    high_motion_index = int(np.argmax(true_mag))
    plot_metrics_bar(summary_rows, fc_rows, fig_dir / "step7_metrics_bar_comparison.png")
    plot_residual_montage(corrected, bundle["true_4d"], high_motion_index, fig_dir / "step7_residual_montage_high_motion.png")
    plot_trajectories(trajectory_rows, fig_dir / "step7_motion_trajectory_A_B_C.png")
    plot_b_lambdas(trajectory_rows, fig_dir / "step7_dynamic_lambdas_B.png")
    plot_reference_loss(trajectory_rows, fig_dir / "step7_reference_loss_over_time.png")

    config_path = metrics_dir / "step7_run_config.json"
    config = {
        "subject": subject,
        "source_results": str(bundle["full_dir"]),
        "time_indices": [int(x) for x in time_indices],
        "seed": int(args.seed),
        "seed_match_voxels": int(args.seed_match_voxels),
        "direct_match_voxels": int(args.direct_match_voxels),
        "direct_recovery_maxiter": int(args.direct_recovery_maxiter),
        "quadratic_voxels": int(args.quadratic_voxels),
        "irls_iterations": int(args.irls_iterations),
        "fc_voxels": int(args.fc_voxels),
        "fc_pairs": int(args.fc_pairs),
        "rotation_voxel_scale": float(rotation_voxel_scale),
        "brain_radius_vox_95pct": float(brain_radius),
        "motion_structure": motion_structure,
        "status": status,
        "runtime_sec": float(time.time() - t0),
    }
    write_json(config_path, config)

    command = f"{shlex.quote(sys.executable)} Code/run_step7_one_synthetic_subject.py " + " ".join(shlex.quote(x) for x in sys.argv[1:])
    paths = {
        "corrected": str(corrected_dir),
        "metrics": str(metrics_dir),
        "trajectories": str(trajectory_csv),
        "figures": str(fig_dir),
        "config": str(config_path),
    }
    write_readme(
        subject=subject,
        command=command,
        copied_figures=copied_figures,
        bundle=bundle,
        motion_structure=motion_structure,
        diagnostic_rows=diagnostic_rows,
        paths=paths,
        statuses=status,
        readme_path=readme_path,
    )

    final_paths = {
        "code_path": str(STEP7_ROOT / "Code"),
        "results_path": str(out_subject),
        "figures_path": str(fig_dir),
        "metrics_csv_path": str(summary_csv),
        "trajectory_csv_path": str(trajectory_csv),
        "readme_path": str(readme_path),
        "A_status": status["A"],
        "B_status": status["B"],
        "C_status": status["C"],
    }
    print(json.dumps(final_paths, indent=2), flush=True)
    return final_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Step7 dynamic MCICA from saved Step6 synthetic subject bundle")
    parser.add_argument("--dataset", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--subject", default="sub-bw01")
    parser.add_argument("--source-results", choices=["auto", "step6", "step5"], default="step6")
    parser.add_argument("--data-root", default="")
    parser.add_argument("--time-indices", default="step6_subset", help="'step6_subset', 'all', 'stride', or comma-separated indices")
    parser.add_argument("--time-stride", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-match-voxels", type=int, default=4000)
    parser.add_argument("--direct-match-voxels", type=int, default=4000)
    parser.add_argument("--direct-recovery-maxiter", type=int, default=12)
    parser.add_argument("--seed-match-order", type=int, default=1)
    parser.add_argument("--quadratic-voxels", type=int, default=3000)
    parser.add_argument("--irls-iterations", type=int, default=5)
    parser.add_argument("--fc-voxels", type=int, default=1200)
    parser.add_argument("--fc-pairs", type=int, default=30000)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
