#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml
from scipy import stats

from mcica.activation_mass_metrics import activation_mass_trajectory
from mcica.activation_metrics import activation_preservation_metrics
from mcica.brain_mask import BrainMaskConfig, make_brain_mask, save_mask_nifti
from mcica.fsl_integration import run_mcflirt, save_4d_nifti_txyz
from mcica.io_utils import load_bold_4d, tr_and_duration_from_json_and_data
from mcica.metrics import mse, psnr, ssim_3d
from mcica.objective import CEMConfig, sample_voxels_for_objective
from mcica.synthetic import build_basis_from_corrupted, select_reference_timepoints_paper
from mcica.synthetic_activation import ActivationConfig, activation_spatial_map, task_regressor_from_events
from mcica.transforms import apply_transform_from_array, invert_params_exact
from mcica.methods import (
    AdaptiveBasisConfig,
    AdaptiveIterativeConfig,
    BaselineMCICAConfig,
    DirectRefineConfig,
    DynamicRecomputedBasisConfig,
    run_adaptive_basis_mcica,
    run_adaptive_hybrid_mcica,
    run_baseline_mcica,
    run_direct_theta_refine,
    run_dynamic_recomputed_basis_mcica,
)
from mcica.methods.dynamic_recomputed_basis import _mutual_information_fixed_bins, weight_entropy


STEP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = STEP_ROOT / "Results" / "figure75_fc_stress" / "dynamic_basis_v1"
DEFAULT_DATASET_ROOT = STEP_ROOT.parent / "Data" / "clean_ds002336_motorloc_allsubs"
DEFAULT_SUBJECTS = [f"sub-xp{i:03d}" for i in range(101, 111)]
DEFAULT_PILOT_SUBJECTS = ["sub-xp101", "sub-xp106", "sub-xp109"]
PARAM_NAMES = ("tx", "ty", "tz", "rx", "ry", "rz")


METHOD_LABELS = {
    "corrupted": "Corrupted",
    "oracle_motion": "Oracle",
    "baseline_mcica": "Baseline MCICA",
    "baseline_mcica_tuned": "Baseline MCICA tuned",
    "adaptive_static": "Adaptive Static",
    "adaptive_direct_refine": "Adaptive Direct Refine",
    "adaptive_hybrid": "Adaptive Hybrid",
    "fsl_refmean": "FSL refmean",
    "direct_refine_v2_mi": "Direct Refine V2 MI",
    "DirectRefine_K20": "DirectRefine K20",
    "DRB_B64": "DRB-MCICA",
    "DRB_B128": "DRB-MCICA 128",
    "DRB_2pass_B64": "DRB-MCICA-2pass",
    "DRB_MI_prefilter_128_to32": "DRB-MI-prefilter",
    "DRB_K20": "DRB K20",
    "DRB_tasklow": "DRB task-low",
    "DRB_activation_aware_diagnostic": "DRB activation-aware diagnostic, not deployable",
}


@dataclass
class SubjectStressData:
    subject: str
    regime: str
    affine: np.ndarray
    time_indices: np.ndarray
    clean_4d: np.ndarray
    true_4d: np.ndarray
    corrupted_4d: np.ndarray
    oracle_4d: np.ndarray
    activation_4d: np.ndarray
    activation_spatial: np.ndarray
    activation_cluster: np.ndarray
    h: np.ndarray
    motion_params: np.ndarray
    inverse_params: np.ndarray
    mask: np.ndarray
    all_h: np.ndarray
    bold_4d: np.ndarray


def _now_stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_output_tree(root: Path) -> None:
    for rel in [
        "configs",
        "logs",
        "activation_ground_truth",
        "corrected_outputs",
        "references",
        "metrics",
        "figures",
        "report",
    ]:
        (root / rel).mkdir(parents=True, exist_ok=True)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _stable_seed(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    seed = 17
    for ch in text:
        seed = (seed * 131 + ord(ch)) % (2**32 - 1)
    return int(seed)


def motion_regime_limits(regime: str) -> tuple[float, float]:
    name = str(regime).lower()
    if name == "high":
        return 1.5, 4.0
    if name == "moderate":
        return 0.75, 3.0
    if name == "low":
        return 0.25, 2.0
    raise ValueError(f"Unknown motion regime: {regime}")


def sample_temporally_smooth_motion(
    n_timepoints: int,
    regime: str,
    seed: int = 0,
    rho: float = 0.85,
) -> np.ndarray:
    t_lim, r_lim = motion_regime_limits(regime)
    rng = np.random.default_rng(int(seed))
    eps = rng.normal(0.0, 1.0, size=(int(n_timepoints), 6)).astype(np.float32)
    series = np.zeros_like(eps)
    series[0] = eps[0]
    rho = float(np.clip(rho, 0.0, 0.99))
    scale = float(math.sqrt(max(1e-6, 1.0 - rho * rho)))
    for i in range(1, int(n_timepoints)):
        series[i] = rho * series[i - 1] + scale * eps[i]
    for j, lim in enumerate([t_lim, t_lim, t_lim, r_lim, r_lim, r_lim]):
        col = series[:, j]
        p95 = float(np.percentile(np.abs(col), 95.0))
        if p95 <= 1e-8:
            p95 = 1.0
        series[:, j] = np.clip(col / p95 * (0.82 * lim), -lim, lim)
    return series.astype(np.float32)


def motion_translation_l2(params: np.ndarray) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.linalg.norm(arr[:, :3], axis=1)


def _choose_time_indices(n_t: int, n_timepoints: int) -> np.ndarray:
    n = int(max(2, min(n_t, n_timepoints)))
    return np.unique(np.linspace(0, n_t - 1, n, dtype=int)).astype(np.int32)


def _load_config_defaults() -> dict[str, Any]:
    path = STEP_ROOT / "Code" / "configs" / "benchmark_v2_default.yaml"
    if path.exists():
        return yaml.safe_load(path.read_text()) or {}
    return {}


def _subject_paths(dataset_root: Path, subject: str, task: str) -> tuple[Path, Path, Path, Path]:
    bold_path = dataset_root / subject / "func" / f"{subject}_task-{task}_bold.nii.gz"
    bold_json = dataset_root / subject / "func" / f"{subject}_task-{task}_bold.json"
    task_json = dataset_root / f"task-{task}_bold.json"
    events_path = dataset_root / f"task-{task}_events.tsv"
    return bold_path, bold_json, task_json, events_path


def build_stress_subject_data(
    subject: str,
    regime: str,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    task: str = "motorloc",
    n_timepoints: int = 24,
    output_root: Path | None = None,
) -> SubjectStressData:
    defaults = _load_config_defaults()
    bold_path, bold_json, task_json, events_path = _subject_paths(dataset_root, subject, task)
    bold_4d, affine = load_bold_4d(bold_path)
    n_t = int(bold_4d.shape[-1])
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    tr = float(timing["tr"])
    time_indices = _choose_time_indices(n_t, int(n_timepoints))

    ref_idx, _ = select_reference_timepoints_paper(bold_4d, k_ref=40, downsample_stride=4, max_voxels=6000)
    ref_mean = np.mean(bold_4d[..., ref_idx[:10]], axis=-1).astype(np.float32)
    current_mask_path = STEP_ROOT / "Results" / "current" / "masks" / f"{subject}_brain_mask.nii.gz"
    if current_mask_path.exists():
        mask = np.asarray(nib.load(str(current_mask_path)).get_fdata() > 0, dtype=bool)
    else:
        mask_cfg = BrainMaskConfig(**(defaults.get("mask", {}) or {}))
        mask, _ = make_brain_mask(ref_mean, clean_volume=bold_4d[..., int(time_indices[0])], cfg=mask_cfg)

    act_cfg = ActivationConfig(seed=13 + _stable_seed(subject) % 1000, **(defaults.get("activation", {}) or {}))
    all_h = task_regressor_from_events(events_path, n_t, tr, mode=act_cfg.mode, task_label_contains=act_cfg.task_label_contains)
    clean_4d = bold_4d[..., time_indices].transpose(3, 0, 1, 2).astype(np.float32)
    activation_spatial, activation_cluster, spatial_meta = activation_spatial_map(mask, ref_mean, act_cfg)
    h = all_h[time_indices].astype(np.float32)
    activation_4d = h[:, None, None, None] * activation_spatial[None, ...]
    true_4d = (clean_4d + activation_4d).astype(np.float32)
    motion = sample_temporally_smooth_motion(len(time_indices), regime, seed=_stable_seed(subject, regime), rho=0.85)
    corrupted = []
    oracle = []
    inv = []
    for i in range(len(time_indices)):
        corr = apply_transform_from_array(true_4d[i], motion[i], order=3).astype(np.float32)
        ip = invert_params_exact(motion[i], true_4d[i].shape).astype(np.float32)
        corrupted.append(corr)
        inv.append(ip)
        oracle.append(apply_transform_from_array(corr, ip, order=3).astype(np.float32))
    data = SubjectStressData(
        subject=subject,
        regime=regime,
        affine=affine,
        time_indices=time_indices,
        clean_4d=clean_4d,
        true_4d=true_4d,
        corrupted_4d=np.stack(corrupted, axis=0).astype(np.float32),
        oracle_4d=np.stack(oracle, axis=0).astype(np.float32),
        activation_4d=activation_4d.astype(np.float32),
        activation_spatial=activation_spatial.astype(np.float32),
        activation_cluster=np.asarray(activation_cluster, dtype=bool),
        h=h.astype(np.float32),
        motion_params=motion.astype(np.float32),
        inverse_params=np.stack(inv, axis=0).astype(np.float32),
        mask=np.asarray(mask, dtype=bool),
        all_h=all_h.astype(np.float32),
        bold_4d=bold_4d.astype(np.float32),
    )
    if output_root is not None:
        save_stress_ground_truth(data, output_root, spatial_meta)
    return data


def save_stress_ground_truth(data: SubjectStressData, output_root: Path, spatial_meta: dict[str, Any] | None = None) -> None:
    out = output_root / "activation_ground_truth"
    prefix = f"{data.subject}_{data.regime}"
    save_4d_nifti_txyz(data.clean_4d, data.affine, out / f"{prefix}_clean_4d.nii.gz")
    save_4d_nifti_txyz(data.true_4d, data.affine, out / f"{prefix}_true_4d.nii.gz")
    save_4d_nifti_txyz(data.corrupted_4d, data.affine, out / f"{prefix}_corrupted_4d.nii.gz")
    save_4d_nifti_txyz(data.oracle_4d, data.affine, out / f"{prefix}_oracle_4d.nii.gz")
    save_4d_nifti_txyz(data.activation_4d, data.affine, out / f"{prefix}_activation_4d.nii.gz")
    nib.save(nib.Nifti1Image(data.activation_spatial.astype(np.float32), data.affine), str(out / f"{prefix}_activation_spatial.nii.gz"))
    nib.save(nib.Nifti1Image(data.activation_cluster.astype(np.uint8), data.affine), str(out / f"{prefix}_activation_cluster.nii.gz"))
    save_mask_nifti(data.mask, data.affine, output_root / "masks" / f"{prefix}_brain_mask.nii.gz")
    _json_dump(
        {
            "subject": data.subject,
            "motion_regime": data.regime,
            "time_indices": data.time_indices,
            "h": data.h,
            "motion_params": data.motion_params,
            "inverse_params": data.inverse_params,
            "spatial_meta": spatial_meta or {},
        },
        out / f"{prefix}_stress_ground_truth.json",
    )


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[ok]
    bb = bb[ok]
    if aa.size < 3:
        return 0.0
    aa -= float(np.mean(aa))
    bb -= float(np.mean(bb))
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if den <= 1e-12:
        return 0.0
    return float(np.dot(aa, bb) / den)


def reference_condition_indices(
    data: SubjectStressData,
    condition: str,
    k_default: int = 10,
) -> np.ndarray:
    bold = data.bold_4d
    cond = str(condition)
    k_map = {"K10_medoid_current": 10, "K20_medoid": 20, "K40_medoid": 40}
    if cond in k_map:
        idx, _ = select_reference_timepoints_paper(bold, k_ref=k_map[cond], downsample_stride=4, max_voxels=6000)
        return np.asarray(idx, dtype=np.int32)
    if cond == "K_task_low":
        candidates = np.flatnonzero(data.all_h < 0.2)
        if candidates.size == 0:
            candidates = np.arange(bold.shape[-1], dtype=int)
        medoid, info = select_reference_timepoints_paper(bold[..., candidates], k_ref=min(max(k_default, 10), candidates.size), downsample_stride=4, max_voxels=6000)
        return np.asarray(candidates[np.asarray(medoid, dtype=int)], dtype=np.int32)
    if cond == "K_motion_low_task_low":
        candidates = np.flatnonzero(data.all_h < 0.2)
        if candidates.size == 0:
            candidates = np.arange(bold.shape[-1], dtype=int)
        idx40, info = select_reference_timepoints_paper(bold[..., candidates], k_ref=min(40, candidates.size), downsample_stride=4, max_voxels=6000)
        scores = np.asarray(info.get("scores", np.zeros(candidates.size)), dtype=np.float64)
        ranked_local = np.argsort(scores[np.asarray(idx40, dtype=int)])
        chosen = np.asarray(idx40, dtype=int)[ranked_local[: min(k_default, len(idx40))]]
        return np.asarray(candidates[chosen], dtype=np.int32)
    if cond == "K_subject_adaptive":
        best_k = choose_subject_adaptive_k(data)
        idx, _ = select_reference_timepoints_paper(bold, k_ref=best_k, downsample_stride=4, max_voxels=6000)
        return np.asarray(idx, dtype=np.int32)
    idx, _ = select_reference_timepoints_paper(bold, k_ref=int(k_default), downsample_stride=4, max_voxels=6000)
    return np.asarray(idx, dtype=np.int32)


def reference_volumes(data: SubjectStressData, condition: str) -> tuple[np.ndarray, np.ndarray]:
    idx = reference_condition_indices(data, condition)
    refs = data.bold_4d[..., idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + data.all_h[idx].astype(np.float32)[:, None, None, None] * data.activation_spatial[None, ...]
    return refs.astype(np.float32), idx


def choose_subject_adaptive_k(data: SubjectStressData) -> int:
    best_k = 10
    best_score = -1e30
    mm = data.mask
    for k in (10, 20, 40):
        idx, _ = select_reference_timepoints_paper(data.bold_4d, k_ref=k, downsample_stride=4, max_voxels=6000)
        refs = data.bold_4d[..., idx].transpose(3, 0, 1, 2).astype(np.float32)
        vals = refs[:, mm].astype(np.float32)
        if vals.shape[0] < 2:
            score = -1e9
        else:
            pairs = []
            for i in range(vals.shape[0]):
                for j in range(i + 1, vals.shape[0]):
                    pairs.append(_ncc(vals[i], vals[j]))
            variance_cv = float(np.std(np.var(vals, axis=1)) / (np.mean(np.var(vals, axis=1)) + 1e-8))
            score = float(np.mean(pairs) - 0.1 * variance_cv)
        if score > best_score:
            best_score = score
            best_k = k
    return int(best_k)


def _case_metrics(true_vol: np.ndarray, corrected: np.ndarray, est_params: np.ndarray | None, true_inv: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if est_params is None:
        param_l2 = float("nan")
    else:
        param_l2 = float(np.linalg.norm(np.asarray(est_params, dtype=np.float32).reshape(-1)[:6] - true_inv.reshape(-1)[:6]))
    return {
        "SSIM": ssim_3d(true_vol, corrected, mask=mask, strict=True),
        "PSNR": psnr(true_vol, corrected, mask=mask, strict=True),
        "MAE": float(np.mean(np.abs(np.asarray(true_vol, dtype=np.float32)[mask] - np.asarray(corrected, dtype=np.float32)[mask]))),
        "MSE": mse(true_vol, corrected, mask=mask, strict=True),
        "param_l2_error": param_l2,
    }


def _method_family(method: str) -> str:
    if method.startswith("DRB"):
        return "Dynamic basis"
    if "DirectRefine" in method or "direct_refine" in method:
        return "Direct refine"
    if method.startswith("baseline"):
        return "Baseline"
    if method.startswith("adaptive"):
        return "Adaptive"
    if method.startswith("fsl"):
        return "FSL"
    return "Control"


def _local_ranges_for_regime(regime: str) -> tuple[float, float]:
    if regime == "high":
        return 0.55, 1.15
    if regime == "moderate":
        return 0.35, 0.75
    return 0.18, 0.35


def _drb_cfg(method: str, regime: str) -> DynamicRecomputedBasisConfig:
    tr, rr = _local_ranges_for_regime(regime)
    cfg = DynamicRecomputedBasisConfig(basis_size=64, local_translation_range=tr, local_rotation_range=rr, method_name=method)
    if method == "DRB_B128":
        cfg.basis_size = 128
    elif method == "DRB_2pass_B64":
        cfg.pass_count = 2
        cfg.method_name = method
    elif method == "DRB_MI_prefilter_128_to32":
        cfg.basis_size = 128
        cfg.mi_prefilter_keep = 32
        cfg.method_name = method
    elif method == "DRB_activation_aware_diagnostic":
        cfg.activation_weight = 0.05
        cfg.not_deployable = True
        cfg.method_name = method
    if "sparse" in method.lower():
        cfg.entropy_weight = 0.01
    cfg.ncc_weight = 0.05
    cfg.maxiter = 18 if cfg.basis_size <= 64 else 14
    cfg.reconstruction_order = 1
    return cfg


def _run_frame_methods(
    data: SubjectStressData,
    frame_idx: int,
    method_specs: list[dict[str, Any]],
    output_root: Path,
    enable_fsl: bool,
    stage: str,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray | None]]:
    rng = np.random.default_rng(_stable_seed(data.subject, data.regime, frame_idx, stage))
    corr = data.corrupted_4d[frame_idx]
    true = data.true_4d[frame_idx]
    true_inv = data.inverse_params[frame_idx]
    mask = data.mask
    corrected: dict[str, np.ndarray] = {}
    frame_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    est_params: dict[str, np.ndarray | None] = {}
    seed_cache: dict[str, np.ndarray] = {}
    output_cache: dict[str, dict[str, Any]] = {}

    def add_method_result(method: str, ref_cond: str, out: dict[str, Any], basis_size: int = 0, pass_count: int = 0, convergence_flag: str = "ok") -> None:
        vol = np.asarray(out["corrected_volume"], dtype=np.float32)
        corrected[method] = vol
        est = out.get("estimated_params")
        est_params[method] = np.asarray(est, dtype=np.float32).reshape(6) if est is not None else None
        row = {
            "subject": data.subject,
            "motion_regime": data.regime,
            "frame_index": int(frame_idx),
            "time_index": int(data.time_indices[frame_idx]),
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "method_family": _method_family(method),
            "reference_condition": ref_cond,
            "basis_size": int(basis_size or out.get("n_basis", 0) or 0),
            "pass_count": int(pass_count),
            "runtime": float(out.get("runtime_sec", 0.0) or 0.0),
            "convergence_flag": convergence_flag,
            "number_active_basis": int(out.get("number_active_basis", 0) or 0),
            "weight_entropy": float(out.get("weight_entropy", 0.0) or 0.0),
            "objective": out.get("objective"),
            "not_deployable": bool((out.get("optimization_meta") or {}).get("not_deployable", False)),
        }
        row.update(_case_metrics(true, vol, est_params[method], true_inv, mask))
        frame_rows.append(row)
        sweep_rows.append(
            {
                **row,
                "status": "success" if convergence_flag == "ok" else convergence_flag,
                "top_weights": json.dumps(out.get("top_weights", []), default=_json_default),
                "optimization_meta": json.dumps(out.get("optimization_meta", {}), default=_json_default),
            }
        )

    for spec in method_specs:
        method = str(spec["method"])
        ref_cond = str(spec.get("reference_condition", "K10_medoid_current"))
        try:
            print(f"[figure75:{stage}] {data.subject} {data.regime} frame {frame_idx + 1}: {method}", flush=True)
            if method == "corrupted":
                add_method_result(method, ref_cond, {"corrected_volume": corr, "estimated_params": np.zeros(6, dtype=np.float32), "runtime_sec": 0.0})
            elif method == "oracle_motion":
                add_method_result(method, ref_cond, {"corrected_volume": data.oracle_4d[frame_idx], "estimated_params": true_inv, "runtime_sec": 0.0})
            elif method == "adaptive_static":
                refs, _ = reference_volumes(data, ref_cond)
                vox = sample_voxels_for_objective(refs, 3000, rng, mask=mask, mode="random_mask_subset")
                cfg = AdaptiveBasisConfig(n_coarse=12, top_k=4, local_per_center=3, topk_sparsify=4, reconstruction_order=1)
                t0 = time.time()
                out = run_adaptive_basis_mcica(corr, refs, vox, rng, cfg, CEMConfig(n_steps=3, pop_size=8, n_elite=3))
                out["runtime_sec"] = time.time() - t0
                out["method"] = method
                output_cache[method] = out
                seed_cache[ref_cond] = np.asarray(out["estimated_params"], dtype=np.float32)
                add_method_result(method, ref_cond, out, pass_count=1)
            elif method in {"adaptive_direct_refine", "direct_refine_v2_mi", "DirectRefine_K20"}:
                refs, _ = reference_volumes(data, ref_cond)
                seed_key = ref_cond
                if seed_key not in seed_cache:
                    seed_cache[seed_key] = np.zeros(6, dtype=np.float32)
                dcfg = DirectRefineConfig(maxiter=2, ncc_weight=0.0, mi_weight=0.0, normalize_mse=True, reconstruction_order=1)
                if method == "direct_refine_v2_mi":
                    dcfg.mi_weight = 0.1
                    dcfg.maxiter = 2
                t0 = time.time()
                out = run_direct_theta_refine(corr, refs, seed_cache[seed_key], mask, cfg=dcfg, method_name=method)
                out["runtime_sec"] = time.time() - t0
                output_cache[method] = out
                if method == "adaptive_direct_refine":
                    seed_cache["direct_default"] = np.asarray(out["estimated_params"], dtype=np.float32)
                add_method_result(method, ref_cond, out, pass_count=1)
            elif method == "adaptive_hybrid":
                refs, _ = reference_volumes(data, ref_cond)
                vox = sample_voxels_for_objective(refs, 3000, rng, mask=mask, mode="random_mask_subset")
                icfg = AdaptiveIterativeConfig(rounds=2, candidates_per_round=12, n_elite=4, carryover=3, global_fraction=0.10, topk_sparsify=3, reconstruction_order=1)
                dcfg = DirectRefineConfig(maxiter=2, normalize_mse=True, reconstruction_order=1)
                t0 = time.time()
                out = run_adaptive_hybrid_mcica(corr, refs, vox, mask, rng, iterative_cfg=icfg, cem_config=CEMConfig(n_steps=2, pop_size=7, n_elite=3), direct_cfg=dcfg)
                out["runtime_sec"] = time.time() - t0
                output_cache[method] = out
                add_method_result(method, ref_cond, out, pass_count=1)
            elif method in {"baseline_mcica", "baseline_mcica_tuned"}:
                refs, _ = reference_volumes(data, ref_cond)
                vox = sample_voxels_for_objective(refs, 3000, rng, mask=mask, mode="random_mask_subset")
                n_basis = 16 if method == "baseline_mcica_tuned" else 12
                basis_params, basis_mat = build_basis_from_corrupted(corr, rng, n_basis=n_basis, t_range=(-2.5, 2.5), r_range_deg=(-2.5, 2.5), reference_volumes=refs, interpolation_order=1)
                bcfg = BaselineMCICAConfig(no_basis=n_basis, joint_steps=12 if method == "baseline_mcica_tuned" else 8, joint_batch_voxels=4096, interpolation_order=1)
                t0 = time.time()
                out = run_baseline_mcica(corr, refs, basis_params, basis_mat, vox, rng, cem_config=CEMConfig(n_steps=2, pop_size=6, n_elite=2), baseline_config=bcfg)
                out["runtime_sec"] = time.time() - t0
                out["method"] = method
                add_method_result(method, ref_cond, out, basis_size=n_basis, pass_count=1)
            elif method.startswith("DRB"):
                refs, _ = reference_volumes(data, ref_cond)
                if "direct_default" in seed_cache:
                    seed = seed_cache["direct_default"]
                else:
                    seed = np.zeros(6, dtype=np.float32)
                    if "adaptive_direct_refine" not in output_cache:
                        dcfg = DirectRefineConfig(maxiter=2, normalize_mse=True, reconstruction_order=1)
                        out_seed = run_direct_theta_refine(corr, refs, seed, mask, cfg=dcfg, method_name="adaptive_direct_refine_seed")
                        seed = np.asarray(out_seed["estimated_params"], dtype=np.float32)
                cfg = _drb_cfg(method, data.regime)
                t0 = time.time()
                out = run_dynamic_recomputed_basis_mcica(
                    corr,
                    refs,
                    seed,
                    mask,
                    cfg=cfg,
                    rng=rng,
                    activation_mask=data.activation_cluster if method == "DRB_activation_aware_diagnostic" else None,
                    activation_anchor_volume=corr,
                )
                out["runtime_sec"] = time.time() - t0
                add_method_result(method, ref_cond, out, basis_size=int(cfg.basis_size), pass_count=int(cfg.pass_count))
        except Exception as exc:
            sweep_rows.append(
                {
                    "subject": data.subject,
                    "motion_regime": data.regime,
                    "frame_index": int(frame_idx),
                    "time_index": int(data.time_indices[frame_idx]),
                    "method": method,
                    "reference_condition": ref_cond,
                    "basis_size": spec.get("basis_size", ""),
                    "pass_count": spec.get("pass_count", ""),
                    "status": "failed",
                    "convergence_flag": f"failed:{exc}",
                }
            )
    return corrected, frame_rows, sweep_rows, est_params


def _run_fsl_refmean(data: SubjectStressData, output_root: Path, reference_condition: str, enable_fsl: bool) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    if not enable_fsl:
        rows.append({"subject": data.subject, "motion_regime": data.regime, "method": "fsl_refmean", "status": "skipped_fsl_disabled"})
        return None, rows
    refs, idx = reference_volumes(data, reference_condition)
    refmean = np.mean(refs, axis=0).astype(np.float32)
    ref_path = output_root / "references" / f"{data.subject}_{data.regime}_{reference_condition}_R_mean.nii.gz"
    nib.save(nib.Nifti1Image(refmean, data.affine), str(ref_path))
    try:
        t0 = time.time()
        out = run_mcflirt(
            data.corrupted_4d,
            data.affine,
            output_root / "corrected_outputs",
            f"{data.subject}_{data.regime}",
            cost="normcorr",
            reffile=ref_path,
            method_name="fsl_refmean",
            output_suffix="fsl_refmean",
        )
        runtime = float((time.time() - t0) / max(1, data.corrupted_4d.shape[0]))
        rows.append({"subject": data.subject, "motion_regime": data.regime, "method": "fsl_refmean", "status": "success", "runtime_per_frame": runtime, "command": " ".join(out.get("command", [])), "reference_indices": json.dumps(idx.tolist())})
        return np.asarray(out["corrected_4d"], dtype=np.float32), rows
    except Exception as exc:
        rows.append({"subject": data.subject, "motion_regime": data.regime, "method": "fsl_refmean", "status": f"failed:{exc}", "reference_indices": json.dumps(idx.tolist())})
        return None, rows


def _sample_voxel_pairs(mask: np.ndarray, seed: int, n_pairs: int = 6000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coords = np.argwhere(np.asarray(mask, dtype=bool))
    rng = np.random.default_rng(int(seed))
    if coords.shape[0] < 2:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=np.float32)
    n = int(min(n_pairs, max(1, coords.shape[0] * 4)))
    i = rng.integers(0, coords.shape[0], size=n)
    j = rng.integers(0, coords.shape[0], size=n)
    same = i == j
    while np.any(same):
        j[same] = rng.integers(0, coords.shape[0], size=int(np.count_nonzero(same)))
        same = i == j
    flat = np.ravel_multi_index(coords.T, mask.shape)
    dist = np.linalg.norm(coords[i].astype(np.float32) - coords[j].astype(np.float32), axis=1)
    return flat[i].astype(np.int64), flat[j].astype(np.int64), dist.astype(np.float32)


def fc_distribution(vol4d: np.ndarray, mask: np.ndarray, pair_i: np.ndarray, pair_j: np.ndarray) -> np.ndarray:
    vol = np.asarray(vol4d, dtype=np.float32)
    flat = vol.reshape(vol.shape[0], -1)
    a = flat[:, pair_i].astype(np.float64)
    b = flat[:, pair_j].astype(np.float64)
    a -= np.mean(a, axis=0, keepdims=True)
    b -= np.mean(b, axis=0, keepdims=True)
    den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    r = np.divide(np.sum(a * b, axis=0), den, out=np.zeros_like(den), where=den > 1e-12)
    return np.clip(r, -1.0, 1.0).astype(np.float32)


def js_distance(a: np.ndarray, b: np.ndarray, bins: int = 80) -> float:
    hist_a, edges = np.histogram(a, bins=bins, range=(-1, 1), density=False)
    hist_b, _ = np.histogram(b, bins=edges, density=False)
    pa = hist_a.astype(np.float64) + 1e-12
    pb = hist_b.astype(np.float64) + 1e-12
    pa /= float(np.sum(pa))
    pb /= float(np.sum(pb))
    pm = 0.5 * (pa + pb)
    kl_a = float(np.sum(pa * np.log(pa / pm)))
    kl_b = float(np.sum(pb * np.log(pb / pm)))
    return float(math.sqrt(max(0.0, 0.5 * (kl_a + kl_b))))


def distance_bin_metrics(fc: np.ndarray, dist: np.ndarray) -> dict[str, float]:
    bins = {
        "short": dist < 30.0,
        "medium": (dist >= 30.0) & (dist < 70.0),
        "long": dist >= 70.0,
    }
    out: dict[str, float] = {}
    for name, mm in bins.items():
        out[f"{name}_abs_FC"] = float(np.mean(np.abs(fc[mm]))) if np.any(mm) else float("nan")
    out["mean_abs_FC"] = float(np.mean(np.abs(fc))) if fc.size else float("nan")
    out["short_minus_long_FC"] = float(out["short_abs_FC"] - out["long_abs_FC"]) if np.isfinite(out["short_abs_FC"]) and np.isfinite(out["long_abs_FC"]) else float("nan")
    return out


def mean_pairwise_mi(vol4d: np.ndarray, mask: np.ndarray, max_pairs: int = 160, seed: int = 0) -> float:
    vol = np.asarray(vol4d, dtype=np.float32)
    n = int(vol.shape[0])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > max_pairs:
        rng = np.random.default_rng(seed)
        pairs = [pairs[int(i)] for i in rng.choice(np.arange(len(pairs)), size=max_pairs, replace=False)]
    vals = [_mutual_information_fixed_bins(vol[i][mask], vol[j][mask], bins=48) for i, j in pairs]
    return float(np.mean(vals)) if vals else float("nan")


def mi_to_first_clean(vol4d: np.ndarray, first_clean: np.ndarray, mask: np.ndarray) -> float:
    vals = [_mutual_information_fixed_bins(np.asarray(v)[mask], first_clean[mask], bins=48) for v in np.asarray(vol4d)]
    return float(np.mean(vals)) if vals else float("nan")


def summarize_subject_regime(
    data: SubjectStressData,
    corrected_by_method: dict[str, np.ndarray],
    frame_rows: list[dict[str, Any]],
    fsl_runtime_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    pair_i, pair_j, dist = _sample_voxel_pairs(data.mask, _stable_seed(data.subject, data.regime, "fc"), n_pairs=6000)
    clean_fc = fc_distribution(data.true_4d, data.mask, pair_i, pair_j)
    corrupted_fc = fc_distribution(data.corrupted_4d, data.mask, pair_i, pair_j)
    oracle_mae = [float(np.mean(np.abs(data.oracle_4d[i][data.mask] - data.true_4d[i][data.mask]))) for i in range(data.true_4d.shape[0])]
    rows: list[dict[str, Any]] = []
    fc_rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []
    by_method_frames: dict[str, list[dict[str, Any]]] = {}
    for row in frame_rows:
        by_method_frames.setdefault(str(row["method"]), []).append(row)
    for method, vol4d in corrected_by_method.items():
        if vol4d.shape[0] != data.true_4d.shape[0]:
            continue
        fc = fc_distribution(vol4d, data.mask, pair_i, pair_j)
        fc_summary = distance_bin_metrics(fc, dist)
        fc_rows.extend(
            {
                "subject": data.subject,
                "motion_regime": data.regime,
                "method": method,
                "fc": float(r),
                "distance_vox": float(d),
            }
            for r, d in zip(fc[:: max(1, len(fc) // 3000)], dist[:: max(1, len(dist) // 3000)])
        )
        for bin_name, mask_bin in {"short": dist < 30, "medium": (dist >= 30) & (dist < 70), "long": dist >= 70}.items():
            dist_rows.append(
                {
                    "subject": data.subject,
                    "motion_regime": data.regime,
                    "method": method,
                    "distance_bin": bin_name,
                    "mean_abs_fc": float(np.mean(np.abs(fc[mask_bin]))) if np.any(mask_bin) else float("nan"),
                    "n_pairs": int(np.count_nonzero(mask_bin)),
                }
            )
        am = activation_preservation_metrics(vol4d, data.clean_4d, data.activation_4d, data.h, data.mask, data.activation_cluster)
        mass = activation_mass_trajectory(vol4d - data.clean_4d, data.activation_4d, data.mask, data.activation_cluster)
        fr = by_method_frames.get(method, [])
        ref_cond = str(fr[0].get("reference_condition", "")) if fr else ""
        basis_size = int(float(fr[0].get("basis_size", 0) or 0)) if fr else 0
        pass_count = int(float(fr[0].get("pass_count", 0) or 0)) if fr else 0
        runtime = float(np.sum([float(r.get("runtime", 0.0) or 0.0) for r in fr]))
        if method == "fsl_refmean":
            runtime = float(np.sum([float(r.get("runtime_per_frame", 0.0) or 0.0) for r in fsl_runtime_rows if r.get("status") == "success"])) * data.true_4d.shape[0]
        maes = [float(r.get("MAE", "nan")) for r in fr if np.isfinite(float(r.get("MAE", "nan")))] if fr else [float(np.mean(np.abs(vol4d[i][data.mask] - data.true_4d[i][data.mask]))) for i in range(vol4d.shape[0])]
        mae_ratio = float(np.mean(maes) / (np.mean(oracle_mae) + 1e-8)) if maes else float("nan")
        row = {
            "subject": data.subject,
            "motion_regime": data.regime,
            "method": method,
            "method_label": METHOD_LABELS.get(method, method),
            "method_family": _method_family(method),
            "reference_condition": ref_cond,
            "basis_size": basis_size,
            "pass_count": pass_count,
            "SSIM": float(np.mean([float(r.get("SSIM", "nan")) for r in fr])) if fr else float(np.mean([ssim_3d(data.true_4d[i], vol4d[i], mask=data.mask, strict=True) for i in range(vol4d.shape[0])])),
            "PSNR": float(np.mean([float(r.get("PSNR", "nan")) for r in fr])) if fr else float(np.mean([psnr(data.true_4d[i], vol4d[i], mask=data.mask, strict=True) for i in range(vol4d.shape[0])])),
            "MAE": float(np.mean(maes)) if maes else float("nan"),
            "MAE_oracle_floor": float(np.mean(oracle_mae)),
            "MAE_ratio_to_oracle": mae_ratio,
            "rho_beta": float(am.get("activation_map_corr", float("nan"))),
            "rhoC": float(am.get("activation_map_corr_cluster", float("nan"))),
            "rhoC_dilated": float(am.get("activation_map_corr_dilated", float("nan"))),
            "AttenC": float(am.get("beta_attenuation", float("nan"))),
            "FNm": float(am.get("false_activation_outside_cluster_mean_norm", float("nan"))),
            "false_outside": float(am.get("false_activation_outside_cluster", float("nan"))),
            **fc_summary,
            "wasserstein_to_clean": float(stats.wasserstein_distance(fc, clean_fc)) if fc.size and clean_fc.size else float("nan"),
            "wasserstein_to_corrupted": float(stats.wasserstein_distance(fc, corrupted_fc)) if fc.size and corrupted_fc.size else float("nan"),
            "KS_vs_corrupted": float(stats.ks_2samp(fc, corrupted_fc).statistic) if fc.size and corrupted_fc.size else float("nan"),
            "JS_vs_corrupted": js_distance(fc, corrupted_fc) if fc.size and corrupted_fc.size else float("nan"),
            "pairwise_MI": mean_pairwise_mi(vol4d, data.mask, seed=_stable_seed(data.subject, data.regime, method, "mi")),
            "MI_to_first_clean": mi_to_first_clean(vol4d, data.true_4d[0], data.mask),
            "runtime": runtime,
            "convergence_flag": "ok" if all(str(r.get("convergence_flag", "ok")) == "ok" for r in fr) else "warning",
            "number_active_basis": float(np.mean([float(r.get("number_active_basis", 0) or 0) for r in fr])) if fr else 0.0,
            "weight_entropy": float(np.mean([float(r.get("weight_entropy", 0) or 0) for r in fr])) if fr else 0.0,
            **mass,
        }
        rows.append(row)
    return rows, fc_rows, dist_rows


def pilot_method_specs() -> list[dict[str, Any]]:
    return [
        {"method": "corrupted"},
        {"method": "oracle_motion"},
        {"method": "baseline_mcica"},
        {"method": "baseline_mcica_tuned"},
        {"method": "adaptive_static"},
        {"method": "adaptive_direct_refine"},
        {"method": "adaptive_hybrid"},
        {"method": "direct_refine_v2_mi"},
        {"method": "DRB_B64"},
        {"method": "DRB_B128"},
        {"method": "DRB_2pass_B64"},
        {"method": "DRB_MI_prefilter_128_to32"},
        {"method": "DirectRefine_K20", "reference_condition": "K20_medoid"},
        {"method": "DRB_K20", "reference_condition": "K20_medoid"},
        {"method": "DRB_tasklow", "reference_condition": "K_task_low"},
        {"method": "DRB_activation_aware_diagnostic"},
    ]


def full_control_specs(selected_methods: list[str]) -> list[dict[str, Any]]:
    specs = [
        {"method": "corrupted"},
        {"method": "oracle_motion"},
        {"method": "adaptive_direct_refine"},
        {"method": "adaptive_hybrid"},
        {"method": "direct_refine_v2_mi"},
    ]
    for method in selected_methods[:3]:
        ref_cond = "K10_medoid_current"
        if method.endswith("_K20") or method == "DRB_K20":
            ref_cond = "K20_medoid"
        if method.endswith("tasklow") or method == "DRB_tasklow":
            ref_cond = "K_task_low"
        specs.append({"method": method, "reference_condition": ref_cond})
    return specs


def smoke_method_specs() -> list[dict[str, Any]]:
    return [
        {"method": "corrupted"},
        {"method": "oracle_motion"},
        {"method": "adaptive_direct_refine"},
        {"method": "DRB_B64"},
        {"method": "DRB_MI_prefilter_128_to32"},
        {"method": "DRB_activation_aware_diagnostic"},
    ]


def run_subject_regime(
    subject: str,
    regime: str,
    method_specs: list[dict[str, Any]],
    output_root: Path,
    dataset_root: Path,
    task: str,
    n_timepoints: int,
    enable_fsl: bool,
    stage: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print(f"[figure75:{stage}] {subject} {regime}: building stress data", flush=True)
    data = build_stress_subject_data(subject, regime, dataset_root=dataset_root, task=task, n_timepoints=n_timepoints, output_root=output_root)
    corrected_4d: dict[str, list[np.ndarray]] = {spec["method"]: [] for spec in method_specs if spec["method"] != "fsl_refmean"}
    frame_rows: list[dict[str, Any]] = []
    sweep_rows: list[dict[str, Any]] = []
    for frame_idx in range(data.corrupted_4d.shape[0]):
        print(f"[figure75:{stage}] {subject} {regime} frame {frame_idx + 1}/{data.corrupted_4d.shape[0]}", flush=True)
        frame_corrected, rows, sweeps, _ = _run_frame_methods(data, frame_idx, method_specs, output_root, enable_fsl=enable_fsl, stage=stage)
        frame_rows.extend(rows)
        sweep_rows.extend(sweeps)
        for method, vol in frame_corrected.items():
            corrected_4d.setdefault(method, []).append(vol.astype(np.float32))
    method_vols = {method: np.stack(vols, axis=0).astype(np.float32) for method, vols in corrected_4d.items() if len(vols) == data.corrupted_4d.shape[0]}
    fsl_rows: list[dict[str, Any]] = []
    if any(str(spec["method"]) == "fsl_refmean" for spec in method_specs) or enable_fsl:
        fsl_vol, fsl_rows = _run_fsl_refmean(data, output_root, "K10_medoid_current", enable_fsl)
        if fsl_vol is not None:
            method_vols["fsl_refmean"] = fsl_vol
            for i in range(fsl_vol.shape[0]):
                row = {
                    "subject": subject,
                    "motion_regime": regime,
                    "frame_index": int(i),
                    "time_index": int(data.time_indices[i]),
                    "method": "fsl_refmean",
                    "method_label": METHOD_LABELS["fsl_refmean"],
                    "method_family": "FSL",
                    "reference_condition": "K10_medoid_current",
                    "basis_size": 0,
                    "pass_count": 1,
                    "runtime": float(fsl_rows[0].get("runtime_per_frame", 0.0)) if fsl_rows else 0.0,
                    "convergence_flag": "ok",
                    "number_active_basis": 0,
                    "weight_entropy": 0.0,
                    "objective": "",
                }
                row.update(_case_metrics(data.true_4d[i], fsl_vol[i], None, data.inverse_params[i], data.mask))
                frame_rows.append(row)
                sweep_rows.append({**row, "status": "success", "top_weights": "[]", "optimization_meta": json.dumps(fsl_rows[0] if fsl_rows else {})})
    for method, vol in method_vols.items():
        save_4d_nifti_txyz(vol, data.affine, output_root / "corrected_outputs" / f"{subject}_{regime}_{method}.nii.gz")
    metric_rows, fc_rows, dist_rows = summarize_subject_regime(data, method_vols, frame_rows, fsl_rows)
    return metric_rows, frame_rows, sweep_rows, fc_rows, dist_rows


def _append_stage_rows(output_root: Path, stage: str, rows: list[dict[str, Any]], frame_rows: list[dict[str, Any]], sweep_rows: list[dict[str, Any]], fc_rows: list[dict[str, Any]], dist_rows: list[dict[str, Any]]) -> None:
    metrics_dir = output_root / "metrics"
    _write_csv(rows, metrics_dir / f"{stage}_dynamic_basis_method_metrics_by_subject.csv")
    _write_csv(frame_rows, metrics_dir / f"{stage}_dynamic_basis_frame_metrics.csv")
    _write_csv(sweep_rows, metrics_dir / f"{stage}_dynamic_basis_hyperparameter_sweep_log.csv")
    _write_csv(fc_rows, metrics_dir / f"{stage}_dynamic_basis_fc_distribution_samples.csv")
    _write_csv(dist_rows, metrics_dir / f"{stage}_dynamic_basis_distance_binned_fc.csv")
    if stage in {"full-selected", "all"}:
        _write_csv(rows, metrics_dir / "dynamic_basis_method_metrics_by_subject.csv")
        _write_csv(sweep_rows, metrics_dir / "dynamic_basis_hyperparameter_sweep_log.csv")
        _write_csv(fc_rows, metrics_dir / "dynamic_basis_fc_distribution_samples.csv")
        _write_csv(dist_rows, metrics_dir / "dynamic_basis_distance_binned_fc.csv")
    elif stage in {"pilot", "smoke"} and not (metrics_dir / "dynamic_basis_method_metrics_by_subject.csv").exists():
        _write_csv(rows, metrics_dir / "dynamic_basis_method_metrics_by_subject.csv")
        _write_csv(sweep_rows, metrics_dir / "dynamic_basis_hyperparameter_sweep_log.csv")
        _write_csv(fc_rows, metrics_dir / "dynamic_basis_fc_distribution_samples.csv")
        _write_csv(dist_rows, metrics_dir / "dynamic_basis_distance_binned_fc.csv")


def _load_stage_rows(output_root: Path, stage: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    metrics_dir = output_root / "metrics"
    return (
        [dict(r) for r in _read_csv(metrics_dir / f"{stage}_dynamic_basis_method_metrics_by_subject.csv")],
        [dict(r) for r in _read_csv(metrics_dir / f"{stage}_dynamic_basis_frame_metrics.csv")],
        [dict(r) for r in _read_csv(metrics_dir / f"{stage}_dynamic_basis_hyperparameter_sweep_log.csv")],
        [dict(r) for r in _read_csv(metrics_dir / f"{stage}_dynamic_basis_fc_distribution_samples.csv")],
        [dict(r) for r in _read_csv(metrics_dir / f"{stage}_dynamic_basis_distance_binned_fc.csv")],
    )


def _expected_methods(method_specs: list[dict[str, Any]]) -> list[str]:
    methods: list[str] = []
    seen: set[str] = set()
    for spec in method_specs:
        method = str(spec.get("method", "")).strip()
        if method and method not in seen:
            methods.append(method)
            seen.add(method)
    return methods


def _corrected_output_exists(output_root: Path, subject: str, regime: str, method: str) -> bool:
    return (output_root / "corrected_outputs" / f"{subject}_{regime}_{method}.nii.gz").exists()


def _subject_regime_complete(
    output_root: Path,
    rows: list[dict[str, Any]],
    subject: str,
    regime: str,
    expected_methods: list[str],
) -> bool:
    rr = [r for r in rows if str(r.get("subject")) == str(subject) and str(r.get("motion_regime")) == str(regime)]
    methods_present = {str(r.get("method")) for r in rr}
    if not expected_methods or not set(expected_methods).issubset(methods_present):
        return False
    missing_outputs = [m for m in expected_methods if not _corrected_output_exists(output_root, subject, regime, m)]
    return len(missing_outputs) == 0


def run_stage_dataset(
    output_root: Path,
    subjects: list[str],
    regimes: list[str],
    method_specs: list[dict[str, Any]],
    dataset_root: Path,
    task: str,
    n_timepoints: int,
    enable_fsl: bool,
    stage: str,
) -> None:
    ensure_output_tree(output_root)
    all_metrics, all_frames, all_sweeps, all_fc, all_dist = _load_stage_rows(output_root, stage)
    expected = _expected_methods(method_specs)
    if all_metrics:
        completed_pairs = sorted({(str(r.get("subject")), str(r.get("motion_regime"))) for r in all_metrics})
        print(f"[figure75:{stage}] resume mode: loaded {len(all_metrics)} metric rows across {len(completed_pairs)} subject/regime pair(s)", flush=True)
    for subject in subjects:
        for regime in regimes:
            if _subject_regime_complete(output_root, all_metrics, subject, regime, expected):
                print(f"[figure75:{stage}] skipping completed {subject} {regime}", flush=True)
                continue
            rows, frames, sweeps, fc_rows, dist_rows = run_subject_regime(
                subject,
                regime,
                method_specs,
                output_root,
                dataset_root,
                task,
                n_timepoints,
                enable_fsl=enable_fsl,
                stage=stage,
            )
            all_metrics.extend(rows)
            all_frames.extend(frames)
            all_sweeps.extend(sweeps)
            all_fc.extend(fc_rows)
            all_dist.extend(dist_rows)
            _append_stage_rows(output_root, stage, all_metrics, all_frames, all_sweeps, all_fc, all_dist)
    _append_stage_rows(output_root, stage, all_metrics, all_frames, all_sweeps, all_fc, all_dist)
    write_reference_ablation(output_root)
    write_stats_tables(output_root)


def _float(row: dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except Exception:
        return float("nan")


def _bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray([p if np.isfinite(p) else 1.0 for p in pvals], dtype=np.float64)
    n = arr.size
    order = np.argsort(arr)
    out = np.ones(n, dtype=np.float64)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        i = n - rank + 1
        val = min(prev, arr[idx] * n / max(i, 1))
        out[idx] = val
        prev = val
    return out.tolist()


def _paired_stats(rows: list[dict[str, Any]], baseline_method: str, out_name: str, output_root: Path) -> None:
    metrics = ["SSIM", "MAE", "rhoC", "AttenC", "FNm", "short_abs_FC", "short_minus_long_FC", "wasserstein_to_clean", "runtime"]
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        by_key[(str(row.get("subject")), str(row.get("motion_regime")), str(row.get("method")))] = row
    methods = sorted({str(r.get("method")) for r in rows if str(r.get("method")) != baseline_method})
    out_rows: list[dict[str, Any]] = []
    pvals: list[float] = []
    pval_positions: list[int] = []
    for method in methods:
        for metric in metrics:
            pairs = []
            for subject in sorted({str(r.get("subject")) for r in rows}):
                for regime in sorted({str(r.get("motion_regime")) for r in rows}):
                    a = by_key.get((subject, regime, method))
                    b = by_key.get((subject, regime, baseline_method))
                    if a and b:
                        av = _float(a, metric)
                        bv = _float(b, metric)
                        if np.isfinite(av) and np.isfinite(bv):
                            pairs.append((av, bv))
            if len(pairs) >= 2:
                arr_a = np.asarray([p[0] for p in pairs], dtype=np.float64)
                arr_b = np.asarray([p[1] for p in pairs], dtype=np.float64)
                delta = arr_a - arr_b
                try:
                    pval = float(stats.wilcoxon(delta).pvalue) if np.any(np.abs(delta) > 1e-12) else 1.0
                except Exception:
                    pval = float(stats.ttest_rel(arr_a, arr_b, nan_policy="omit").pvalue)
                row = {
                    "comparison": f"{method}_vs_{baseline_method}",
                    "method": method,
                    "baseline": baseline_method,
                    "metric": metric,
                    "n_pairs": int(len(pairs)),
                    "method_mean": float(np.mean(arr_a)),
                    "baseline_mean": float(np.mean(arr_b)),
                    "mean_delta": float(np.mean(delta)),
                    "sd_delta": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
                    "p_subject_paired": pval,
                }
                pval_positions.append(len(out_rows))
                pvals.append(pval)
                out_rows.append(row)
    qvals = _bh_fdr(pvals)
    for pos, q in zip(pval_positions, qvals):
        out_rows[pos]["q_fdr"] = float(q)
    _write_csv(out_rows, output_root / "metrics" / out_name)


def write_stats_tables(output_root: Path) -> None:
    rows = _rows_for_plot(output_root)
    if not rows:
        return
    _paired_stats(rows, "corrupted", "dynamic_basis_stats_vs_corrupted.csv", output_root)
    _paired_stats(rows, "adaptive_direct_refine", "dynamic_basis_stats_vs_direct_refine.csv", output_root)


def write_reference_ablation(output_root: Path) -> None:
    rows = _rows_for_plot(output_root)
    out = []
    for row in rows:
        ref = str(row.get("reference_condition", ""))
        if ref and ref != "K10_medoid_current":
            out.append({k: row.get(k, "") for k in ["subject", "motion_regime", "method", "reference_condition", "SSIM", "MAE", "rhoC", "AttenC", "FNm", "short_minus_long_FC", "short_abs_FC", "runtime"]})
    _write_csv(out, output_root / "metrics" / "reference_condition_ablation.csv")


def select_methods(output_root: Path) -> list[str]:
    rows = _read_csv(output_root / "metrics" / "pilot_dynamic_basis_method_metrics_by_subject.csv")
    if not rows:
        rows = _read_csv(output_root / "metrics" / "dynamic_basis_method_metrics_by_subject.csv")
    if not rows:
        rows = _read_csv(output_root / "metrics" / "smoke_dynamic_basis_method_metrics_by_subject.csv")
    by_method: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(str(row.get("method")), []).append(row)
    direct = by_method.get("adaptive_direct_refine", [])
    direct_by_sr = {(r["subject"], r["motion_regime"]): r for r in direct}
    candidates = [m for m in by_method if m.startswith("DRB") or m.startswith("DirectRefine")]
    selected: list[dict[str, Any]] = []
    for method in candidates:
        deltas = []
        keep_flags = []
        for row in by_method[method]:
            base = direct_by_sr.get((row.get("subject"), row.get("motion_regime")))
            if not base:
                continue
            fc_improve = (_float(base, "short_abs_FC") - _float(row, "short_abs_FC")) > 1e-6 or (_float(base, "wasserstein_to_clean") - _float(row, "wasserstein_to_clean")) > 1e-6
            ssim_ok = _float(row, "SSIM") >= _float(base, "SSIM") - 0.01
            rho_ok = _float(row, "rhoC") >= _float(base, "rhoC") - 0.03
            atten = _float(row, "AttenC")
            atten_ok = 0.85 <= atten <= 1.15
            fnm_ok = _float(row, "FNm") <= _float(base, "FNm") * 1.15 + 1e-8
            runtime_ok = _float(row, "runtime") <= max(_float(base, "runtime") * 8.0, 1.0)
            keep_flags.append(bool(fc_improve and ssim_ok and rho_ok and atten_ok and fnm_ok and runtime_ok))
            deltas.append(_float(base, "short_abs_FC") - _float(row, "short_abs_FC"))
        score = float(np.nanmean(deltas)) if deltas else -1e9
        if any(keep_flags):
            selected.append({"method": method, "score": score, "selected_reason": "passed_predefined_thresholds"})
    if not selected:
        fallback_scores = []
        for method in candidates:
            vals = [_float(r, "wasserstein_to_clean") for r in by_method[method]]
            fallback_scores.append({"method": method, "score": -float(np.nanmean(vals)) if vals else -1e9, "selected_reason": "fallback_best_dynamic_no_threshold_pass"})
        selected = sorted(fallback_scores, key=lambda x: x["score"], reverse=True)[:3]
    selected = sorted(selected, key=lambda x: x["score"], reverse=True)[:3]
    _write_csv(selected, output_root / "metrics" / "dynamic_basis_selected_methods.csv")
    _json_dump({"selected_methods": [s["method"] for s in selected], "selection_rows": selected}, output_root / "configs" / "selected_methods.json")
    return [str(s["method"]) for s in selected]


def _rows_for_plot(output_root: Path) -> list[dict[str, str]]:
    rows = _read_csv(output_root / "metrics" / "dynamic_basis_method_metrics_by_subject.csv")
    if not rows:
        rows = _read_csv(output_root / "metrics" / "pilot_dynamic_basis_method_metrics_by_subject.csv")
    if not rows:
        rows = _read_csv(output_root / "metrics" / "smoke_dynamic_basis_method_metrics_by_subject.csv")
    return rows


def _method_order(rows: list[dict[str, str]]) -> list[str]:
    preferred = ["corrupted", "oracle_motion", "adaptive_direct_refine", "adaptive_hybrid", "fsl_refmean", "direct_refine_v2_mi", "DRB_B64", "DRB_2pass_B64", "DRB_MI_prefilter_128_to32", "DRB_K20", "DRB_tasklow"]
    present = {str(r.get("method")) for r in rows}
    return [m for m in preferred if m in present] + sorted(present - set(preferred))


def make_figures(output_root: Path) -> None:
    fig_dir = output_root / "figures"
    rows = _rows_for_plot(output_root)
    fc_rows = _read_csv(output_root / "metrics" / "dynamic_basis_fc_distribution_samples.csv")
    if not fc_rows:
        fc_rows = _read_csv(output_root / "metrics" / "pilot_dynamic_basis_fc_distribution_samples.csv")
    if not fc_rows:
        fc_rows = _read_csv(output_root / "metrics" / "smoke_dynamic_basis_fc_distribution_samples.csv")
    dist_rows = _read_csv(output_root / "metrics" / "dynamic_basis_distance_binned_fc.csv")
    if not dist_rows:
        dist_rows = _read_csv(output_root / "metrics" / "pilot_dynamic_basis_distance_binned_fc.csv")
    if not dist_rows:
        dist_rows = _read_csv(output_root / "metrics" / "smoke_dynamic_basis_distance_binned_fc.csv")
    if not rows:
        return
    order = _method_order(rows)
    high_fc = [r for r in fc_rows if str(r.get("motion_regime")) == "high"]
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, max(1, len(order))))
    color_map = {m: colors[i] for i, m in enumerate(order)}

    fig, ax = plt.subplots(figsize=(9, 5))
    for method in order:
        vals = np.asarray([_float(r, "fc") for r in high_fc if str(r.get("method")) == method], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            ax.hist(vals, bins=60, range=(-1, 1), density=True, histtype="step", linewidth=1.5, label=METHOD_LABELS.get(method, method), color=color_map[method])
    ax.set_title("Figure 75F: Dynamic-basis FC distribution (high motion)")
    ax.set_xlabel("Voxel-pair FC r")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75F_dynamic_basis_fc_distribution.png", dpi=180)
    plt.close(fig)

    regimes_present = [r for r in ["moderate", "high"] if any(str(x.get("motion_regime")) == r for x in fc_rows)]
    if regimes_present:
        fig, axes = plt.subplots(1, len(regimes_present), figsize=(6.8 * len(regimes_present), 4.8), sharey=True)
        axes_arr = np.asarray(axes).reshape(-1)
        for ax, regime in zip(axes_arr, regimes_present):
            regime_rows = [r for r in fc_rows if str(r.get("motion_regime")) == regime]
            for method in order:
                vals = np.asarray([_float(r, "fc") for r in regime_rows if str(r.get("method")) == method], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    hist, edges = np.histogram(vals, bins=70, range=(-1, 1), density=True)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    ax.plot(centers, hist, label=METHOD_LABELS.get(method, method), color=color_map[method], linewidth=1.4)
            ax.axvline(0.0, color="black", linestyle=":", linewidth=0.8)
            ax.set_title(f"{regime.capitalize()} smooth-motion regime")
            ax.set_xlabel("Voxel-pair FC r")
            ax.grid(alpha=0.2)
        axes_arr[0].set_ylabel("Density")
        axes_arr[-1].legend(fontsize=7, ncol=1, loc="upper right")
        fig.suptitle("Figure 75F-supp: FC distribution by motion regime")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig75F_by_regime_fc_distribution.png", dpi=180)
        plt.close(fig)

    high_subjects = sorted({str(r.get("subject")) for r in high_fc if str(r.get("subject"))})
    if high_subjects:
        representative_subject = high_subjects[0]
        fig, ax = plt.subplots(figsize=(9, 5))
        rep_rows = [r for r in high_fc if str(r.get("subject")) == representative_subject]
        for method in order:
            vals = np.asarray([_float(r, "fc") for r in rep_rows if str(r.get("method")) == method], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                ax.hist(vals, bins=60, range=(-1, 1), density=True, histtype="step", linewidth=1.5, label=METHOD_LABELS.get(method, method), color=color_map[method])
        ax.axvline(0.0, color="black", linestyle=":", linewidth=0.8)
        ax.set_title(f"Figure 75F-case: representative high-motion FC distribution ({representative_subject})")
        ax.set_xlabel("Voxel-pair FC r")
        ax.set_ylabel("Density")
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig75F_representative_subject_fc_distribution.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for method in order:
        vals = np.asarray([_float(r, "fc") for r in fc_rows if str(r.get("method")) == method], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            hist, edges = np.histogram(vals, bins=80, range=(-1, 1), density=True)
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(centers, hist, label=METHOD_LABELS.get(method, method), color=color_map[method], linewidth=1.6)
    ax.set_title("Figure 75G: Group-level FC KDE/histogram")
    ax.set_xlabel("Voxel-pair FC r")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75G_dynamic_basis_group_fc_kde.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = ["short", "medium", "long"]
    x = np.arange(len(bins))
    for method in order:
        vals = []
        for b in bins:
            arr = [_float(r, "mean_abs_fc") for r in dist_rows if str(r.get("method")) == method and str(r.get("distance_bin")) == b]
            vals.append(float(np.nanmean(arr)) if arr else float("nan"))
        if np.any(np.isfinite(vals)):
            ax.plot(x, vals, marker="o", label=METHOD_LABELS.get(method, method), color=color_map[method])
    ax.set_xticks(x)
    ax.set_xticklabels(["short", "medium", "long"])
    ax.set_ylabel("Mean |FC|")
    ax.set_title("Figure 75H: Distance-binned FC")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75H_dynamic_basis_distance_binned_fc.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for method in order:
        rr = [r for r in rows if str(r.get("method")) == method]
        if not rr:
            continue
        xval = float(np.nanmean([_float(r, "short_minus_long_FC") for r in rr]))
        yval = float(np.nanmean([_float(r, "rhoC") for r in rr]))
        size = 30.0 + min(300.0, 15.0 * float(np.nanmean([_float(r, "runtime") for r in rr])))
        ax.scatter(xval, yval, s=size, color=color_map[method], alpha=0.75, label=METHOD_LABELS.get(method, method))
        ax.text(xval, yval, method.replace("_", "\n"), fontsize=6)
    ax.set_xlabel("Short-minus-long |FC| inflation")
    ax.set_ylabel("rhoC")
    ax.set_title("Figure 75I: Activation-vs-FC trade-off")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75I_activation_fc_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    vals = [float(np.nanmean([_float(r, "MAE_ratio_to_oracle") for r in rows if str(r.get("method")) == m])) for m in order]
    ax.bar(np.arange(len(order)), vals, color=[color_map[m] for m in order])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("MAE / oracle floor")
    ax.set_title("Figure 75J: Dynamic-basis interpolation-floor ratio")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75J_dynamic_basis_interpolation_floor_ratio.png", dpi=180)
    plt.close(fig)

    ref_rows = _read_csv(output_root / "metrics" / "reference_condition_ablation.csv")
    fig, axes = plt.subplots(1, 5, figsize=(15, 4), sharex=True)
    metrics = ["rhoC", "AttenC", "FNm", "short_minus_long_FC", "MAE"]
    refs = sorted({str(r.get("reference_condition")) for r in ref_rows if str(r.get("reference_condition"))})
    for ax, metric in zip(axes, metrics):
        vals = [float(np.nanmean([_float(r, metric) for r in ref_rows if str(r.get("reference_condition")) == ref])) for ref in refs]
        ax.bar(np.arange(len(refs)), vals, color="#4c78a8")
        ax.set_title(metric)
        ax.set_xticks(np.arange(len(refs)))
        ax.set_xticklabels(refs, rotation=50, ha="right", fontsize=6)
    fig.suptitle("Figure 75K: Reference-condition ablation")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75K_reference_condition_ablation.png", dpi=180)
    plt.close(fig)

    drb_rows = [r for r in rows if str(r.get("method")).startswith("DRB")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ["number_active_basis", "weight_entropy", "short_abs_FC"]):
        data = [[_float(r, metric) for r in drb_rows if str(r.get("method")) == method] for method in order if method.startswith("DRB")]
        labels = [method for method in order if method.startswith("DRB")]
        if data:
            ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(metric)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    fig.suptitle("Figure 75L: Dynamic-basis weight diagnostics")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig75L_dynamic_basis_weight_diagnostics.png", dpi=180)
    plt.close(fig)


def _tex_escape(text: object) -> str:
    s = str(text)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in s)


def _tex_num(value: float, digits: int = 3) -> str:
    try:
        val = float(value)
    except Exception:
        return "--"
    if not np.isfinite(val):
        return "--"
    return f"{val:.{digits}f}"


def _summarize_methods(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for method in _method_order(rows):
        rr = [r for r in rows if str(r.get("method")) == method]
        if not rr:
            continue
        out.append(
            {
                "method": method,
                "label": METHOD_LABELS.get(method, method),
                "n": len(rr),
                "SSIM": float(np.nanmean([_float(r, "SSIM") for r in rr])),
                "PSNR": float(np.nanmean([_float(r, "PSNR") for r in rr])),
                "MAE": float(np.nanmean([_float(r, "MAE") for r in rr])),
                "MAE_ratio_to_oracle": float(np.nanmean([_float(r, "MAE_ratio_to_oracle") for r in rr])),
                "rhoC": float(np.nanmean([_float(r, "rhoC") for r in rr])),
                "AttenC": float(np.nanmean([_float(r, "AttenC") for r in rr])),
                "FNm": float(np.nanmean([_float(r, "FNm") for r in rr])),
                "short_abs_FC": float(np.nanmean([_float(r, "short_abs_FC") for r in rr])),
                "short_minus_long_FC": float(np.nanmean([_float(r, "short_minus_long_FC") for r in rr])),
                "wasserstein_to_clean": float(np.nanmean([_float(r, "wasserstein_to_clean") for r in rr])),
                "runtime": float(np.nanmean([_float(r, "runtime") for r in rr])),
                "active_basis": float(np.nanmean([_float(r, "number_active_basis") for r in rr])),
                "weight_entropy": float(np.nanmean([_float(r, "weight_entropy") for r in rr])),
            }
        )
    return out


def _stats_digest(stats_rows: list[dict[str, str]], metric: str, max_rows: int = 10) -> list[dict[str, str]]:
    rr = [r for r in stats_rows if str(r.get("metric")) == metric]
    return sorted(rr, key=lambda r: _float(r, "q_fdr"))[:max_rows]


def _completion_note(rows: list[dict[str, str]]) -> str:
    expected = {(f"sub-xp{i:03d}", reg) for i in range(101, 111) for reg in ("moderate", "high")}
    present = {(str(r.get("subject")), str(r.get("motion_regime"))) for r in rows}
    missing = sorted(expected - present)
    if not missing:
        return "The full-selected table contains all 20 planned subject/regime pairs."
    miss = ", ".join(f"{s}/{r}" for s, r in missing)
    return f"The current table contains {len(present)}/20 planned subject/regime pairs; missing pair(s): {miss}. A resume job can fill these without recomputing completed pairs."


def write_report(output_root: Path, compile_pdf: bool = False) -> None:
    make_figures(output_root)
    rows = _rows_for_plot(output_root)
    fc_rows = _read_csv(output_root / "metrics" / "dynamic_basis_fc_distribution_samples.csv")
    if not fc_rows:
        fc_rows = _read_csv(output_root / "metrics" / "full-selected_dynamic_basis_fc_distribution_samples.csv")
    stats_direct = _read_csv(output_root / "metrics" / "dynamic_basis_stats_vs_direct_refine.csv")
    stats_corrupt = _read_csv(output_root / "metrics" / "dynamic_basis_stats_vs_corrupted.csv")
    selected = _read_csv(output_root / "metrics" / "dynamic_basis_selected_methods.csv")
    sweep_rows = _read_csv(output_root / "metrics" / "dynamic_basis_hyperparameter_sweep_log.csv")
    method_summary = _summarize_methods(rows)
    stamp = _now_stamp()
    tex_path = output_root / "report" / f"figure75_dynamic_basis_report_{stamp}.tex"
    latest_tex = output_root / "report" / "figure75_dynamic_basis_report.tex"
    figures = [
        "fig75F_dynamic_basis_fc_distribution.png",
        "fig75F_by_regime_fc_distribution.png",
        "fig75F_representative_subject_fc_distribution.png",
        "fig75G_dynamic_basis_group_fc_kde.png",
        "fig75H_dynamic_basis_distance_binned_fc.png",
        "fig75I_activation_fc_tradeoff.png",
        "fig75J_dynamic_basis_interpolation_floor_ratio.png",
        "fig75K_reference_condition_ablation.png",
        "fig75L_dynamic_basis_weight_diagnostics.png",
    ]
    summary_lines = [
        f"{_tex_escape(r['label'])} & {int(r['n'])} & {_tex_num(r['SSIM'], 4)} & {_tex_num(r['MAE_ratio_to_oracle'], 3)} & {_tex_num(r['rhoC'], 4)} & {_tex_num(r['AttenC'], 3)} & {_tex_num(r['FNm'], 3)} & {_tex_num(r['short_minus_long_FC'], 4)} & {_tex_num(r['wasserstein_to_clean'], 4)} \\\\"
        for r in method_summary
    ]
    runtime_lines = [
        f"{_tex_escape(r['label'])} & {_tex_num(r['runtime'], 2)} & {_tex_num(r['active_basis'], 1)} & {_tex_num(r['weight_entropy'], 3)} \\\\"
        for r in method_summary
        if str(r["method"]).startswith("DRB") or str(r["method"]) in {"adaptive_direct_refine", "adaptive_hybrid", "fsl_refmean"}
    ]
    stats_lines = []
    for r in _stats_digest(stats_direct, "short_minus_long_FC", max_rows=8):
        stats_lines.append(
            f"{_tex_escape(METHOD_LABELS.get(str(r.get('method')), str(r.get('method'))))} & {_tex_escape(r.get('metric', ''))} & {_tex_num(_float(r, 'mean_delta'), 4)} & {_tex_num(_float(r, 'p_subject_paired'), 4)} & {_tex_num(_float(r, 'q_fdr'), 4)} \\\\"
        )
    corrupt_stats_lines = []
    for r in _stats_digest(stats_corrupt, "wasserstein_to_clean", max_rows=8):
        corrupt_stats_lines.append(
            f"{_tex_escape(METHOD_LABELS.get(str(r.get('method')), str(r.get('method'))))} & {_tex_escape(r.get('metric', ''))} & {_tex_num(_float(r, 'mean_delta'), 4)} & {_tex_num(_float(r, 'p_subject_paired'), 4)} & {_tex_num(_float(r, 'q_fdr'), 4)} \\\\"
        )
    selected_text = ", ".join(_tex_escape(str(r.get("method"))) for r in selected) if selected else "No dynamic method passed all thresholds; fallback best dynamic methods are reported."
    subjects = sorted({str(r.get("subject")) for r in rows})
    regimes = sorted({str(r.get("motion_regime")) for r in rows})
    methods = _method_order(rows)
    fc_sample_count = len(fc_rows)
    sweep_count = len(sweep_rows)
    completion_note = _tex_escape(_completion_note(rows))
    fig_captions = {
        "fig75F_dynamic_basis_fc_distribution.png": "Figure 75F. High-motion voxel-pair FC distribution for controls and dynamic-basis methods. This is the primary stress-test distribution panel: useful separation should narrow corrupted FC while staying close to oracle/clean behaviour.",
        "fig75F_by_regime_fc_distribution.png": "Supplement to Figure 75F. Same FC-distribution calculation split by moderate versus high temporally smooth motion, showing whether separation only appears in the stronger regime.",
        "fig75F_representative_subject_fc_distribution.png": "Representative-subject FC distribution for one high-motion case. This panel makes the per-case distribution shape visible rather than relying only on pooled group curves.",
        "fig75G_dynamic_basis_group_fc_kde.png": "Figure 75G. Group-level FC density/histogram pooled over the fixed subject-level voxel-pair samples.",
        "fig75H_dynamic_basis_distance_binned_fc.png": "Figure 75H. Distance-binned mean absolute FC. Short-distance FC is the main motion-inflation target, while long-distance FC helps detect broad artefactual structure.",
        "fig75I_activation_fc_tradeoff.png": "Figure 75I. Activation-vs-FC trade-off. Methods moving left without dropping rhoC are preferred; large points indicate higher runtime.",
        "fig75J_dynamic_basis_interpolation_floor_ratio.png": "Figure 75J. MAE relative to oracle interpolation floor. Ratios near one are close to interpolation-only inverse-motion error.",
        "fig75K_reference_condition_ablation.png": "Figure 75K. Reference-condition ablation. Empty or flat panels indicate no completed non-default reference condition in the selected full run.",
        "fig75L_dynamic_basis_weight_diagnostics.png": "Figure 75L. Dynamic-basis weight diagnostics: active basis count, entropy, and relation to FC behaviour.",
    }
    tex = r"""\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{float}
\usepackage{xcolor}
\usepackage{longtable}
\usepackage{array}
\title{Figure 75 Dynamic Recomputed-Basis FC Stress Test}
\author{MCICA Step 2}
\date{""" + stamp + r"""}
\begin{document}
\maketitle
\section{Executive summary}
This report is the standalone Figure~75 FC stress-test rerun under \texttt{Results/figure75\_fc\_stress/dynamic\_basis\_v1}. It does not overwrite the main Step~2 report. The original Figure~75 was weakly separated because the default synthetic motion was mild, so this experiment uses moderate/high temporally smooth motion and adds dynamic recomputed-basis MCICA (DRB-MCICA) variants seeded by Adaptive Direct Refine.

\paragraph{Current completion.} """ + completion_note + r"""

\paragraph{Main reading rule.} Voxel pairs are not independent subjects. The FC curves and histograms estimate distribution shape; inferential claims should come from paired subject/regime summaries. A method is not considered better just because its FC distribution narrows: SSIM, MAE, $\rho_C$, Atten$_C$, FN$_m$, and runtime must remain acceptable.

\paragraph{Selected/fallback dynamic candidates.} """ + selected_text + r""" .

\section{Experimental design}
\begin{itemize}
\item \textbf{Subjects/regimes currently represented:} """ + _tex_escape(", ".join(subjects)) + r""" across """ + _tex_escape(", ".join(regimes)) + r""" motion regimes.
\item \textbf{Methods currently represented:} """ + _tex_escape(", ".join(methods)) + r""".
\item \textbf{FC distribution samples:} """ + str(fc_sample_count) + r""" sampled voxel-pair rows using fixed subject/regime/method sampling.
\item \textbf{Hyperparameter log rows:} """ + str(sweep_count) + r""" attempted frame-level settings, including status flags.
\item \textbf{Motion model:} deterministic AR(1)-smooth trajectories; moderate clips translations to $\pm0.75$ vox and rotations to $\pm3^\circ$, high clips translations to $\pm1.5$ vox and rotations to $\pm4^\circ$.
\end{itemize}

\section{Methods being compared}
Adaptive Direct Refine is the practical continuous-transform seed. DRB-MCICA builds a local transform cloud around that seed, recomputes basis images per subject/frame, and solves constrained nonnegative weights. DRB-MCICA-2pass repeats the basis construction once around the first-pass effective transform. DRB-MI-prefilter scores candidate basis images by MI/NCC against references before convex mixing. The activation-aware diagnostic is explicitly synthetic-only and not deployable because it can use ground-truth activation information.

\section{Primary numerical summary}
\begin{table}[H]\centering\scriptsize
\begin{tabular}{lrrrrrrrr}
\toprule
Method & N & SSIM & MAE/oracle & $\rho_C$ & Atten$_C$ & FN$_m$ & Short--long FC & Wdist clean\\
\midrule
""" + "\n".join(summary_lines) + r"""
\bottomrule
\end{tabular}
\caption{Subject/regime-level means. Lower MAE/oracle, FN$_m$, short--long FC, and Wasserstein distance to clean are better; higher SSIM and $\rho_C$ are better; Atten$_C$ should remain near one rather than simply becoming large.}
\end{table}

\begin{table}[H]\centering\small
\begin{tabular}{lrrr}
\toprule
Method & Runtime / subject-regime & Active basis & Weight entropy\\
\midrule
""" + "\n".join(runtime_lines) + r"""
\bottomrule
\end{tabular}
\caption{Runtime and dynamic-basis diagnostics. Active-basis and entropy columns are most meaningful for DRB methods; direct/FSL rows are included as practical runtime anchors.}
\end{table}

\section{FC distribution figures}
The following distribution panels are intentionally placed before the remaining diagnostics because Figure~75 is the focus of this rerun. Good FC cleaning should move the corrupted distribution toward oracle/clean without collapsing activation preservation.
"""
    for fig in figures:
        if (output_root / "figures" / fig).exists():
            tex += "\n\\begin{figure}[H]\\centering\n"
            tex += f"\\includegraphics[width=0.96\\linewidth]{{../figures/{fig}}}\n"
            tex += f"\\caption{{{_tex_escape(fig_captions.get(fig, fig.replace('_', ' ').replace('.png', '')))}}}\n"
            tex += "\\end{figure}\n"
    tex += r"""
\section{Paired subject/regime statistics}
These tables summarize paired subject/regime tests. They are intentionally not voxel-pair tests.

\begin{table}[H]\centering\small
\begin{tabular}{lrrrr}
\toprule
Method & Metric & Mean delta vs Direct & paired p & FDR q\\
\midrule
""" + ("\n".join(stats_lines) if stats_lines else r"\multicolumn{5}{c}{No paired direct-refine statistics available yet.}\\") + r"""
\bottomrule
\end{tabular}
\caption{Paired comparisons against Adaptive Direct Refine for short--long FC. Negative deltas mean the method has lower short--long FC inflation than Adaptive Direct Refine.}
\end{table}

\begin{table}[H]\centering\small
\begin{tabular}{lrrrr}
\toprule
Method & Metric & Mean delta vs Corrupted & paired p & FDR q\\
\midrule
""" + ("\n".join(corrupt_stats_lines) if corrupt_stats_lines else r"\multicolumn{5}{c}{No paired corrupted-input statistics available yet.}\\") + r"""
\bottomrule
\end{tabular}
\caption{Paired comparisons against corrupted input for Wasserstein distance to clean FC distribution. Negative deltas mean closer-to-clean FC distribution than corrupted input.}
\end{table}

\section{Interpretation and limitations}
\begin{itemize}
\item The FC distribution figures now directly show the high-motion and regime-specific distribution shapes requested for Figure~75.
\item Dynamic recomputed-basis methods can improve anatomy-like metrics relative to corrupted input, but they must be judged jointly with $\rho_C$, Atten$_C$, FN$_m$, and runtime.
\item The activation-aware diagnostic is useful only as a synthetic upper diagnostic; it is not deployable on real data.
\item If the pending resume job adds the remaining subject/regime pair, rerun the report stage to refresh every table and figure without recomputing completed corrections.
\end{itemize}
\end{document}
"""
    tex_path.write_text(tex)
    latest_tex.write_text(tex)
    if compile_pdf:
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", tex_path.name], cwd=tex_path.parent, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False, timeout=120)
            pdf = tex_path.with_suffix(".pdf")
            if pdf.exists():
                shutil.copy2(pdf, output_root / "report" / "figure75_dynamic_basis_report.pdf")
        except Exception as exc:
            (output_root / "report" / "pdf_compile_error.txt").write_text(str(exc) + "\n")


def write_readme(output_root: Path, command: str) -> None:
    rows = _rows_for_plot(output_root)
    stats_corrupt = _read_csv(output_root / "metrics" / "dynamic_basis_stats_vs_corrupted.csv")
    stats_direct = _read_csv(output_root / "metrics" / "dynamic_basis_stats_vs_direct_refine.csv")
    selected = _read_csv(output_root / "metrics" / "dynamic_basis_selected_methods.csv")
    methods = _method_order(rows)
    best_fig = "fig75I_activation_fc_tradeoff.png"
    lines = [
        "# Dynamic-Basis Figure 75 FC Stress Test",
        "",
        "## Commands used",
        f"- `{command}`",
        "",
        "## Scripts changed",
        "- `Code/figure75_dynamic_basis.py`",
        "- `Code/mcica/methods/dynamic_recomputed_basis.py`",
        "- `Code/tests/test_figure75_dynamic_basis.py`",
        "",
        "## New methods added",
        "- Dynamic Recomputed-Basis MCICA (`DRB-MCICA`)",
        "- `DRB-MCICA-2pass`",
        "- `DRB-MI-prefilter`",
        "- `DRB activation-aware diagnostic, not deployable`",
        "- Reference-adaptive direct/dynamic basis ablations",
        "",
        "## Motion regimes",
        "- Moderate: translations clipped to ±0.75 vox and rotations to ±3 deg.",
        "- High: translations clipped to ±1.5 vox and rotations to ±4 deg.",
        "- Both use deterministic AR(1)-smooth trajectories with rho=0.85.",
        "",
        "## Reference conditions",
        "- `K10_medoid_current`, `K20_medoid`, `K40_medoid`, `K_task_low`, `K_motion_low_task_low`, `K_subject_adaptive`.",
        "",
        "## Hyperparameters tested",
        "- Local basis sizes 64 and 128; 2-pass DRB; MI prefilter 128-to-32; K20 and task-low references.",
        "",
        "## Main numerical results",
    ]
    for method in methods:
        rr = [r for r in rows if str(r.get("method")) == method]
        if not rr:
            continue
        lines.append(f"- `{method}`: SSIM={np.nanmean([_float(r, 'SSIM') for r in rr]):.4f}, rhoC={np.nanmean([_float(r, 'rhoC') for r in rr]):.4f}, short-minus-long FC={np.nanmean([_float(r, 'short_minus_long_FC') for r in rr]):.4f}, MAE/oracle={np.nanmean([_float(r, 'MAE_ratio_to_oracle') for r in rr]):.3f}")
    lines.extend(
        [
            "",
            f"## Best presentation figure",
            f"- `{best_fig}` is the most compact activation-vs-FC trade-off view.",
            "",
            "## Significance summary",
            f"- Paired comparisons vs corrupted are in `metrics/dynamic_basis_stats_vs_corrupted.csv` ({len(stats_corrupt)} rows).",
            f"- Paired comparisons vs Adaptive Direct Refine are in `metrics/dynamic_basis_stats_vs_direct_refine.csv` ({len(stats_direct)} rows).",
            f"- Selected/fallback methods: {', '.join(str(r.get('method')) for r in selected) if selected else 'none recorded'}.",
            "",
            "## Limitations and next steps",
            "- Voxel pairs are sampled to estimate FC distributions; subject-level paired summaries are the inferential unit.",
            "- Activation-aware diagnostic methods use synthetic ground truth and are not deployable on real data.",
            "- If DRB does not beat Adaptive Direct Refine under paired summaries, the strongest conclusion is that the stress test and reference ablation are more informative than the original mild-motion Figure 75.",
        ]
    )
    (output_root / "README_DYNAMIC_BASIS_FC_STRESS.md").write_text("\n".join(lines) + "\n")


def parse_csv_list(text: str | None, default: list[str]) -> list[str]:
    if not text:
        return list(default)
    return [x.strip() for x in str(text).split(",") if x.strip()]


def run_stage(args: argparse.Namespace) -> None:
    output_root = Path(args.output_root)
    ensure_output_tree(output_root)
    dataset_root = Path(args.dataset_root)
    subjects = parse_csv_list(args.subjects, DEFAULT_SUBJECTS)
    pilot_subjects = parse_csv_list(args.pilot_subjects, DEFAULT_PILOT_SUBJECTS)
    regimes = parse_csv_list(args.motion_regimes, ["moderate", "high"])
    stage = str(args.stage)
    cfg = {
        "stage": stage,
        "subjects": subjects,
        "pilot_subjects": pilot_subjects,
        "motion_regimes": regimes,
        "n_timepoints": int(args.n_timepoints),
        "dataset_root": str(dataset_root),
        "enable_fsl": bool(args.enable_fsl),
        "command": " ".join(sys.argv),
    }
    _json_dump(cfg, output_root / "configs" / f"figure75_dynamic_basis_config_{_now_stamp()}.json")
    _json_dump(cfg, output_root / "configs" / "figure75_dynamic_basis_config_latest.json")

    if stage == "smoke":
        run_stage_dataset(output_root, pilot_subjects[:1], regimes[-1:], smoke_method_specs(), dataset_root, args.task, min(3, int(args.n_timepoints)), bool(args.enable_fsl), "smoke")
        select_methods(output_root)
        write_report(output_root, compile_pdf=bool(args.compile_pdf))
        write_readme(output_root, " ".join(sys.argv))
        return
    if stage == "pilot":
        specs = pilot_method_specs()
        if bool(args.enable_fsl):
            specs.append({"method": "fsl_refmean"})
        run_stage_dataset(output_root, pilot_subjects, regimes, specs, dataset_root, args.task, int(args.n_timepoints), bool(args.enable_fsl), "pilot")
        select_methods(output_root)
        write_report(output_root, compile_pdf=bool(args.compile_pdf))
        write_readme(output_root, " ".join(sys.argv))
        return
    if stage == "select":
        select_methods(output_root)
        write_report(output_root, compile_pdf=bool(args.compile_pdf))
        write_readme(output_root, " ".join(sys.argv))
        return
    if stage == "full-selected":
        selected_path = output_root / "configs" / "selected_methods.json"
        if selected_path.exists():
            selected = json.loads(selected_path.read_text()).get("selected_methods", [])
        else:
            selected = select_methods(output_root)
        specs = full_control_specs([str(x) for x in selected])
        if bool(args.enable_fsl):
            specs.append({"method": "fsl_refmean"})
        run_stage_dataset(output_root, subjects, regimes, specs, dataset_root, args.task, int(args.n_timepoints), bool(args.enable_fsl), "full-selected")
        write_stats_tables(output_root)
        write_reference_ablation(output_root)
        write_report(output_root, compile_pdf=bool(args.compile_pdf))
        write_readme(output_root, " ".join(sys.argv))
        return
    if stage == "report":
        write_stats_tables(output_root)
        write_reference_ablation(output_root)
        select_methods(output_root)
        write_report(output_root, compile_pdf=bool(args.compile_pdf))
        write_readme(output_root, " ".join(sys.argv))
        return
    if stage == "all":
        specs = pilot_method_specs()
        if bool(args.enable_fsl):
            specs.append({"method": "fsl_refmean"})
        run_stage_dataset(output_root, pilot_subjects, regimes, specs, dataset_root, args.task, int(args.n_timepoints), bool(args.enable_fsl), "pilot")
        selected = select_methods(output_root)
        full_specs = full_control_specs(selected)
        if bool(args.enable_fsl):
            full_specs.append({"method": "fsl_refmean"})
        run_stage_dataset(output_root, subjects, regimes, full_specs, dataset_root, args.task, int(args.n_timepoints), bool(args.enable_fsl), "full-selected")
        write_stats_tables(output_root)
        write_reference_ablation(output_root)
        write_report(output_root, compile_pdf=bool(args.compile_pdf))
        write_readme(output_root, " ".join(sys.argv))
        return
    raise ValueError(f"Unknown stage: {stage}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Figure 75 dynamic recomputed-basis FC stress test")
    ap.add_argument("--stage", choices=["smoke", "pilot", "select", "full-selected", "report", "all"], default="smoke")
    ap.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    ap.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    ap.add_argument("--subjects", default=",".join(DEFAULT_SUBJECTS))
    ap.add_argument("--pilot-subjects", default=",".join(DEFAULT_PILOT_SUBJECTS))
    ap.add_argument("--motion-regimes", default="moderate,high")
    ap.add_argument("--n-timepoints", type=int, default=24)
    ap.add_argument("--task", default="motorloc")
    ap.add_argument("--enable-fsl", action="store_true")
    ap.add_argument("--compile-pdf", action="store_true")
    args = ap.parse_args()
    run_stage(args)


if __name__ == "__main__":
    main()
