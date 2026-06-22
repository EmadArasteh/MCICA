#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import resource
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import yaml

from mcica.activation_mass_metrics import activation_mass_trajectory
from mcica.activation_metric_sanity import render_activation_metric_sanity_report, run_activation_metric_sanity_suite
from mcica.activation_metrics import activation_beta_maps, activation_metric_diagnostics, activation_preservation_metrics
from mcica.amortized_feature_extraction import FeatureConfig, FeatureNormalizer, expanded_feature
from mcica.basis_interpretability import plot_adaptive_ancestry, write_topk_basis_csv
from mcica.brain_mask import (
    BrainMaskConfig,
    apply_display_brain_mask,
    crop_to_bbox,
    display_slice_bbox,
    make_brain_mask,
    make_display_mask,
    masked_slice_for_display,
    plot_mask_diagnostic,
    save_mask_nifti,
)
from mcica.fsl_integration import require_mcflirt, run_mcflirt, save_4d_nifti_txyz
from mcica.io_utils import load_bold_4d, load_events_tsv, tr_and_duration_from_json_and_data
from mcica.metrics import mse, psnr, ssim_3d
from mcica.objective import CEMConfig, mcica_entropy_score, sample_voxels_for_objective
from mcica.regression_leakage_analysis import regression_leakage_summary
from mcica.synthetic import build_basis_from_corrupted, select_reference_timepoints_paper
from mcica.synthetic_activation import ActivationConfig, build_activation_run, save_activation_ground_truth, task_regressor_from_events
from mcica.transforms import apply_transform_from_array, invert_params_exact
from mcica.variance_scatter_analysis import (
    variance_scatter_outside_cluster_only,
    variance_scatter_outside_corrected_vs_clean,
    variance_scatter_outside_corrupted_vs_clean,
    variance_scatter_summary,
)
from mcica.methods import (
    AdaptiveBasisConfig,
    AdaptiveIterativeConfig,
    AmortizedConfig,
    AmortizedMCICA,
    BaselineMCICAConfig,
    BaselineMCICALiaoConfig,
    DirectRefineConfig,
    FlowConfig,
    prepare_amortized_item,
    run_adaptive_basis_mcica,
    run_adaptive_hybrid_mcica,
    run_adaptive_iterative_mcica,
    run_baseline_mcica,
    run_baseline_mcica_liao,
    run_direct_theta_refine,
    run_flow_mcica,
)


STEP_ROOT = Path(__file__).resolve().parents[1]


DEFAULT_METHODS = [
    "corrupted",
    "oracle_motion",
    "baseline_mcica",
    "amortized_current",
    "amortized_expanded",
    "flow_mcica",
    "adaptive_static",
    "adaptive_iterative",
    "adaptive_direct_refine",
    "adaptive_hybrid",
]


METHOD_LABELS = {
    "corrupted": "Corrupted input",
    "oracle_motion": "Oracle inverse motion",
    "baseline_mcica": "Baseline MCICA",
    "baseline_mcica_liao": "Baseline MCICA (Liao-faithful)",
    "amortized_current": "Amortized MCICA (current features)",
    "amortized_expanded": "Amortized MCICA (expanded features)",
    "flow_mcica": "Flow MCICA",
    "adaptive_static": "Adaptive Basis MCICA (static)",
    "adaptive_iterative": "Adaptive Basis MCICA (iterative)",
    "adaptive_direct_refine": "Adaptive Basis MCICA (direct refine)",
    "adaptive_hybrid": "Adaptive Basis MCICA (hybrid)",
    "fsl_mcflirt": "FSL MCFLIRT",
    "fsl_mcflirt_refmean": "FSL MCFLIRT refmean",
    "fsl_mcflirt_refmean_sinc": "FSL MCFLIRT refmean+sinc",
    "adaptive_direct_refine_v2_ncc": "Adaptive Direct Refine V2 NCC",
    "adaptive_direct_refine_v2_mi": "Adaptive Direct Refine V2 MI",
    "adaptive_direct_refine_v2_activation_aware": "Adaptive Direct Refine V2 activation-aware diagnostic",
}


REPORT_METHOD_ORDER = [
    "corrupted",
    "oracle_motion",
    "baseline_mcica",
    "baseline_mcica_liao",
    "amortized_current",
    "amortized_expanded",
    "flow_mcica",
    "adaptive_static",
    "adaptive_iterative",
    "adaptive_direct_refine",
    "adaptive_hybrid",
    "fsl_mcflirt",
    "fsl_mcflirt_refmean",
    "fsl_mcflirt_refmean_sinc",
    "adaptive_direct_refine_v2_ncc",
    "adaptive_direct_refine_v2_mi",
    "adaptive_direct_refine_v2_activation_aware",
]


REPORT_METHOD_COLORS = {
    "corrupted": "#6b7280",
    "oracle_motion": "#111827",
    "baseline_mcica": "#1f77b4",
    "baseline_mcica_liao": "#0f4c81",
    "amortized_current": "#2ca02c",
    "amortized_expanded": "#17becf",
    "flow_mcica": "#ff7f0e",
    "adaptive_static": "#9467bd",
    "adaptive_iterative": "#8c564b",
    "adaptive_direct_refine": "#d62728",
    "adaptive_hybrid": "#e377c2",
    "fsl_mcflirt": "#7f7f7f",
    "fsl_mcflirt_refmean": "#4d4d4d",
    "fsl_mcflirt_refmean_sinc": "#9edae5",
    "adaptive_direct_refine_v2_ncc": "#b2182b",
    "adaptive_direct_refine_v2_mi": "#ef8a62",
    "adaptive_direct_refine_v2_activation_aware": "#fddbc7",
}

# Scatter-plot abbreviations reduce label overlap when placed next to markers.
REPORT_METHOD_ABBREV = {
    "corrupted": "Corrupt",
    "oracle_motion": "Oracle",
    "baseline_mcica": "BaseICA",
    "baseline_mcica_liao": "LiaoICA",
    "amortized_current": "AmoCur",
    "amortized_expanded": "AmoExp",
    "flow_mcica": "Flow",
    "adaptive_static": "AdSt",
    "adaptive_iterative": "AdIt",
    "adaptive_direct_refine": "AdDR",
    "adaptive_hybrid": "AdHy",
    "fsl_mcflirt": "FSL",
    "fsl_mcflirt_refmean": "FSLref",
    "fsl_mcflirt_refmean_sinc": "FSLsinc",
    "adaptive_direct_refine_v2_ncc": "V2NCC",
    "adaptive_direct_refine_v2_mi": "V2MI",
    "adaptive_direct_refine_v2_activation_aware": "V2Act",
}

REPRESENTATIVE_CASE_LABELS = ["low_motion", "medium_motion", "high_motion"]
REPORT_ACTIVATION_H_THRESHOLD = 0.9
PARAM_COMPONENT_NAMES = ("tx", "ty", "tz", "rx_deg", "ry_deg", "rz_deg")
ITERATIVE_DIAG_FILE = "adaptive_iterative_diagnostics_v2.csv"

PRESENTATION_METHOD_LABELS = {
    "clean": "Clean",
    "activation_only": "Activation only",
    "true": "Truth reference",
    "corrupted": "Corrupted input",
    "oracle_motion": "Oracle",
    "baseline_mcica": "Baseline MCICA",
    "baseline_mcica_liao": "Liao-faithful MCICA",
    "adaptive_static": "Adaptive static",
    "adaptive_direct_refine": "Adaptive direct refine",
    "adaptive_hybrid": "Adaptive hybrid",
    "adaptive_iterative": "Adaptive iterative",
    "fsl_mcflirt": "FSL MCFLIRT",
}


V1_REFERENCE_ROWS = [
    {"method": "baseline_mcica", "label": "Baseline MCICA", "ssim": 0.822, "psnr": 27.041, "param_l2": 2.042, "runtime": 174.818},
    {"method": "amortized_mcica", "label": "Amortized MCICA", "ssim": 0.809, "psnr": 26.960, "param_l2": 2.207, "runtime": 0.155},
    {"method": "flow_mcica", "label": "Flow MCICA", "ssim": 0.777, "psnr": 25.490, "param_l2": 2.504, "runtime": 0.490},
    {"method": "adaptive_basis_mcica", "label": "Adaptive Basis MCICA", "ssim": 0.918, "psnr": 31.700, "param_l2": 0.638, "runtime": 55.046},
]


@dataclass
class V2Config:
    dataset_root: str = "/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs"
    subjects: list[str] = field(default_factory=lambda: ["sub-xp101"])
    task: str = "motorloc"
    seed: int = 13
    n_timepoints: int = 6
    all_timepoints: bool = False
    k_ref: int = 10
    reference_max_voxels: int = 6000
    n_basis: int = 32
    objective_voxel_mode: str = "full_brain_mask"
    objective_voxels: int = 0
    use_gpu_if_available: bool = True
    require_gpu: bool = False
    enable_fsl: bool = False
    fsl_cost: str = "normcorr"
    methods: list[str] = field(default_factory=lambda: list(DEFAULT_METHODS))
    basis_mode: str = "legacy"
    compile_pdf: bool = True
    save_corrected_outputs: bool = True
    resume_completed: bool = False
    mask: dict = field(default_factory=dict)
    activation: dict = field(default_factory=dict)
    amortized: dict = field(default_factory=dict)
    baseline: dict = field(default_factory=dict)
    baseline_liao: dict = field(default_factory=dict)
    flow: dict = field(default_factory=dict)
    adaptive_static: dict = field(default_factory=dict)
    adaptive_iterative: dict = field(default_factory=dict)
    direct_refine: dict = field(default_factory=dict)
    cem: dict = field(default_factory=dict)


def _read_config(path: str | Path) -> V2Config:
    p = Path(path)
    data = yaml.safe_load(p.read_text()) if p.suffix.lower() in {".yaml", ".yml"} else json.loads(p.read_text())
    data = data or {}
    if "subjects" in data and isinstance(data["subjects"], str):
        data["subjects"] = [s.strip() for s in data["subjects"].split(",") if s.strip()]
    return V2Config(**data)


def _write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _current_rss_mb() -> float | None:
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    if not np.isfinite(rss) or rss <= 0:
        return None
    if os.uname().sysname.lower() == "darwin":
        return float(rss / (1024.0 * 1024.0))
    return float(rss / 1024.0)


def _params6(params: np.ndarray | list[float] | None) -> np.ndarray:
    out = np.full(6, np.nan, dtype=np.float32)
    if params is None:
        return out
    try:
        flat = np.asarray(params, dtype=np.float32).reshape(-1)
    except Exception:
        return out
    if flat.size == 0:
        return out
    out[: min(6, flat.size)] = flat[: min(6, flat.size)]
    return out


def _params_to_row(prefix: str, params: np.ndarray | list[float] | None) -> dict[str, object]:
    arr = _params6(params)
    row = {f"{prefix}_{name}": float(arr[i]) if np.isfinite(arr[i]) else None for i, name in enumerate(PARAM_COMPONENT_NAMES)}
    row[f"{prefix}_params_json"] = json.dumps(
        [float(x) if np.isfinite(x) else None for x in arr.tolist()],
        separators=(",", ":"),
    )
    return row


def _params_from_row(row: dict, prefix: str) -> np.ndarray | None:
    vals: list[float] = []
    ok = True
    for name in PARAM_COMPONENT_NAMES:
        try:
            v = float(row.get(f"{prefix}_{name}"))
        except Exception:
            ok = False
            break
        if not np.isfinite(v):
            ok = False
            break
        vals.append(v)
    if ok:
        return np.asarray(vals, dtype=np.float32)
    raw = row.get(f"{prefix}_params_json")
    if raw not in (None, ""):
        try:
            data = json.loads(str(raw))
            arr = _params6(data)
            if np.all(np.isfinite(arr)):
                return arr
        except Exception:
            pass
    return None


def _case_row_complete(row: dict) -> bool:
    required_scalars = ("param_l2_error", "runtime_sec")
    for key in required_scalars:
        try:
            val = float(row.get(key))
        except Exception:
            return False
        if not np.isfinite(val):
            return False
    if not str(row.get("status_flag", "")).strip():
        return False
    if _params_from_row(row, "estimated") is None:
        return False
    if _params_from_row(row, "true_inv") is None:
        return False
    return True


def _method_status_fields(method: str, out: dict, est_params: np.ndarray | list[float] | None) -> dict[str, object]:
    status = "success"
    notes: list[str] = []
    est = _params6(est_params)
    if not np.all(np.isfinite(est)):
        status = "warning"
        notes.append("estimated_params_missing_or_nonfinite")
    meta = out.get("optimization_meta", {})
    if isinstance(meta, dict):
        direct_meta = meta.get("direct") if isinstance(meta.get("direct"), dict) else None
        direct_src = direct_meta if direct_meta is not None else meta
        if isinstance(direct_src, dict):
            mode = str(direct_src.get("mode", "")).strip()
            if mode:
                notes.append(mode)
            if "success" in direct_src and not bool(direct_src.get("success")):
                status = "warning"
                notes.append("optimizer_reported_unsuccessful")
        iterative_meta = meta.get("iterative") if isinstance(meta.get("iterative"), dict) else None
        if method in {"adaptive_iterative", "adaptive_hybrid"}:
            rounds = meta.get("rounds") if isinstance(meta.get("rounds"), list) else (iterative_meta.get("rounds") if iterative_meta else [])
            if not rounds:
                status = "warning"
                notes.append("missing_iterative_rounds")
    if method == "fsl_mcflirt" and not str(out.get("par_path") or "").strip():
        status = "warning"
        notes.append("mcflirt_par_missing")
    objective = out.get("objective")
    if objective is not None:
        try:
            obj = float(objective)
        except Exception:
            obj = float("nan")
        if not np.isfinite(obj):
            status = "warning"
            notes.append("nonfinite_objective")
    return {
        "status_flag": status,
        "success_bool": bool(status == "success"),
        "status_note": ";".join(dict.fromkeys(n for n in notes if n)) if notes else "ok",
    }


def _flat_method_meta(out: dict) -> dict[str, object]:
    meta = out.get("optimization_meta", {})
    if not isinstance(meta, dict):
        return {}
    keep = {
        "basis_mode",
        "n_pool",
        "n_pca_components",
        "pca_variance_explained",
        "pca_variance_threshold",
        "pca_component_scaling",
        "p_constraint",
        "basis_source",
        "basis_transform_direction",
        "objective_initial",
        "objective_final",
        "objective_best",
        "objective_trace_len",
        "step_of_best",
        "lambda_final",
        "p_entropy",
        "p_l2_norm",
        "p_sum",
        "p_min",
        "p_max",
        "effective_basis_count",
        "rescale_mode",
        "rescale_gain",
        "rescale_offset",
        "include_oracle_candidate",
        "estimated_params_source",
        "estimated_params_pool_ncc",
        "objective_voxels_used",
        "pca_voxels_used",
        "coarse_displacement",
        "w_shape_0",
        "w_shape_1",
        "diagnostic_notes",
    }
    row: dict[str, object] = {}
    for key in keep:
        if key not in meta:
            continue
        val = meta.get(key)
        if isinstance(val, (str, int, float, bool)) or val is None:
            row[key] = val
        elif isinstance(val, np.generic):
            row[key] = val.item()
    trace = meta.get("objective_trace")
    if isinstance(trace, list) and trace:
        row["objective_trace_json"] = json.dumps([float(x) for x in trace], separators=(",", ":"))
    return row


def _iterative_round_rows(subject: str, case_id: str, time_index: int, method: str, optimization_meta: dict, true_inv: np.ndarray) -> list[dict]:
    rows: list[dict] = []

    def _emit(rounds: list[dict], method_name: str, family: str) -> None:
        for round_info in rounds:
            params = np.asarray(round_info.get("params", []), dtype=np.float32)
            mu = _params6(round_info.get("mean"))
            sigma = _params6(round_info.get("sigma"))
            if params.ndim == 1 and params.size == 6:
                params = params.reshape(1, 6)
            dist = None
            if params.ndim == 2 and params.shape[1] >= 6 and params.shape[0] > 0:
                dist = float(np.min(np.linalg.norm(params[:, :6] - _params6(true_inv)[None, :], axis=1)))
            mean_trace = round_info.get("mean_trace", []) or []
            try:
                best_obj = float(round_info.get("best_score"))
            except Exception:
                best_obj = float("nan")
            finite_sigma = sigma[np.isfinite(sigma)]
            rows.append(
                {
                    "subject": subject,
                    "case_id": case_id,
                    "time_index": int(time_index),
                    "method": method_name,
                    "diagnostic_family": family,
                    "round": int(round_info.get("round", len(rows))),
                    "candidate_count": int(params.shape[0]) if params.ndim == 2 else 0,
                    "best_objective": best_obj if np.isfinite(best_obj) else None,
                    "mean_objective_trace_last": float(mean_trace[-1]) if mean_trace else None,
                    "mean_translation_norm": float(np.linalg.norm(mu[:3])) if np.all(np.isfinite(mu[:3])) else None,
                    "mean_rotation_norm": float(np.linalg.norm(mu[3:])) if np.all(np.isfinite(mu[3:])) else None,
                    "sigma_translation_mean": float(np.mean(finite_sigma[:3])) if finite_sigma.size >= 3 else None,
                    "sigma_rotation_mean": float(np.mean(finite_sigma[3:6])) if finite_sigma.size >= 6 else None,
                    "elite_weight_concentration": float(round_info.get("elite_weight_concentration")) if round_info.get("elite_weight_concentration") is not None else None,
                    "distance_to_true_inverse": dist,
                    "round_failure_flag": bool(not np.isfinite(best_obj)),
                }
            )

    if not isinstance(optimization_meta, dict):
        return rows
    rounds = optimization_meta.get("rounds")
    if isinstance(rounds, list):
        _emit(rounds, method, "iterative")
    iterative_meta = optimization_meta.get("iterative")
    if isinstance(iterative_meta, dict) and isinstance(iterative_meta.get("rounds"), list):
        _emit(iterative_meta.get("rounds", []), method, "hybrid_iterative_seed")
    return rows


def _aggregate(rows: list[dict], group_key: str = "method") -> list[dict]:
    out = []
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(str(r.get(group_key, "")), []).append(r)
    metrics = [
        "mse",
        "psnr",
        "ssim",
        "param_l2_error",
        "runtime_sec",
        "activation_map_corr",
        "activation_map_corr_cluster",
        "activation_map_corr_dilated",
        "activation_dice",
        "activation_percent_retained",
        "false_activation_outside_cluster",
        "false_activation_outside_cluster_mean_norm",
        "beta_attenuation",
    ]
    for key, rr in by.items():
        row = {group_key: key, "n_rows": len(rr)}
        for m in metrics:
            vals = []
            for x in rr:
                try:
                    v = float(x.get(m))
                except Exception:
                    continue
                if np.isfinite(v):
                    vals.append(v)
            row[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{m}_std"] = float(np.std(vals)) if vals else None
        out.append(row)
    return out


def _refresh_summary_aggregates_from_metrics_csv(summary: dict) -> dict:
    """Recompute aggregate tables from on-disk CSVs so reports pick up metric column changes."""
    out = dict(summary)
    root = out.get("results_root")
    if not root:
        return out
    base = Path(str(root))
    case_csv = base / "metrics" / "case_metrics.csv"
    act_csv = base / "metrics" / "activation_preservation_summary.csv"
    if case_csv.exists():
        out["global_summary"] = _aggregate(_read_csv_dicts(case_csv))
    if act_csv.exists():
        out["activation_summary"] = _aggregate(_read_csv_dicts(act_csv))
    return out


def _implementation_audit(summary: dict) -> list[dict]:
    methods = set(summary.get("methods", []) or [])
    return [
        {"area": "Copy v1 code and reference artifacts", "status": "done", "evidence": "Step 2/Code and Step 2/reference_v1 are populated."},
        {"area": "Brain-mask restriction", "status": "done", "evidence": "brain_mask.py creates masks; metrics/objective calls consume mask indices; masks saved as NIfTI with diagnostics."},
        {"area": "Full-brain objective mode", "status": "done", "evidence": "Default config uses objective_voxel_mode=full_brain_mask; debug intentionally uses a bounded subset for smoke testing."},
        {"area": "Synthetic activation ground truth", "status": "done", "evidence": "synthetic_activation.py builds A_spatial, h(t), A_4d, true_4d, corrupted_4d, motion/inverse params and saves them."},
        {"area": "Activation preservation metrics", "status": "done", "evidence": "activation_metrics.py and activation_mass_metrics.py report map correlation, Dice, centroid, beta attenuation, false outside-cluster activation, mass/centroid trajectory."},
        {"area": "Frequency-domain task-power preservation", "status": "partial", "evidence": "Not yet a separate PSD CSV/figure; activation GLM and temporal correlation are implemented."},
        {"area": "Activation-amplitude ROC", "status": "deferred", "evidence": "Listed in Improvementv2 as a sweep; not part of current debug/full core run."},
        {"area": "Variance scatter inside/outside activation", "status": "done", "evidence": "variance_scatter_analysis.py writes inside/outside-cluster variance reduction CSVs and figures."},
        {"area": "FSL MCFLIRT comparison", "status": "done" if "fsl_mcflirt" in methods else "available", "evidence": "fsl_integration.py runs mcflirt when enabled; launcher loads fsl/6.0.7.20 and fails early if missing."},
        {"area": "Regression leakage / GLM variance partitioning", "status": "done", "evidence": "regression_leakage_analysis.py implements NumPy GLM R2/task-motion partitioning without statsmodels."},
        {"area": "Compositional nuisance regression (CNR)", "status": "deferred", "evidence": "Creative extension in Improvementv2; not implemented in this core v2 pass."},
        {"area": "Basis/source interpretability", "status": "partial", "evidence": "Top-k weights, transforms, distance to true inverse, effective basis count, and adaptive ancestry are saved; decomposition images/trust maps are not yet generated."},
        {"area": "Adaptive static/iterative/direct/hybrid", "status": "done", "evidence": "adaptive_static, adaptive_iterative, adaptive_direct_refine, and adaptive_hybrid methods are runnable."},
        {"area": "Expanded amortized features", "status": "done", "evidence": "amortized_feature_extraction.py builds expanded reference features; current and expanded amortized variants are reported."},
        {"area": "Held-out activation generalisation", "status": "partial", "evidence": "Current/expanded amortized variants are separated; explicit held-out no-activation vs activation KL test is not yet implemented."},
        {"area": "Reference-contamination test", "status": "deferred", "evidence": "Same-run activated references are used; clean-baseline reference mode sweep is not yet implemented."},
        {"area": "Bootstrap CIs", "status": "deferred", "evidence": "Mean/std summaries are generated; bootstrap confidence intervals are not yet implemented."},
        {"area": "Consensus and fixed-budget runtime parity", "status": "deferred", "evidence": "Improvementv2 marks these as creative ablations; not implemented in core v2."},
        {"area": "Quality-control tests", "status": "done", "evidence": "Code/tests/test_step2_v2_core.py covers masks, activation, transforms, objectives, features, adaptive/refine, GLM, and FSL detection; Code/tests/test_activation_metrics_sanity.py exercises activation metric identities on synthetic volumes."},
        {"area": "Dedicated Step 2/Report LaTeX/PDF", "status": "done", "evidence": "Each run writes latest and timestamped LaTeX/PDF files into Step 2/Report."},
    ]


def _safe_tex_number(value: object, digits: int = 4) -> str:
    try:
        v = float(value)
    except Exception:
        return "--"
    if not np.isfinite(v):
        return "--"
    return f"{v:.{digits}f}"


def _build_summary_figures(summary: dict, out_root: Path) -> list[Path]:
    fig_dir = out_root / "figures" / "report_summary"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = summary.get("global_summary", [])
    act_rows = summary.get("activation_summary", [])
    made: list[Path] = []

    def _bar(rows_: list[dict], value_key: str, ylabel: str, filename: str) -> None:
        vals = []
        labels = []
        for row in rows_:
            try:
                val = float(row.get(value_key))
            except Exception:
                continue
            if np.isfinite(val):
                vals.append(val)
                labels.append(str(row.get("method", "")))
        if not vals:
            return
        fig, ax = plt.subplots(figsize=(max(6.5, 0.8 * len(vals)), 3.8))
        ax.bar(np.arange(len(vals)), vals, color="#4c78a8")
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = fig_dir / filename
        fig.savefig(path, dpi=180)
        plt.close(fig)
        made.append(path)

    _bar(rows, "ssim_mean", "Mean masked SSIM vs truth (motion fidelity)", "motion_ssim_summary.png")
    _bar(rows, "param_l2_error_mean", "Parameter L2 vs known inverse (oracle/corrupted)", "motion_param_l2_summary.png")
    _bar(act_rows, "activation_map_corr_mean", "Mean whole-mask beta-map correlation", "activation_map_corr_summary.png")
    _bar(act_rows, "beta_attenuation_mean", "Mean beta attenuation in true cluster", "activation_beta_attenuation_summary.png")

    _build_v2_report_visual_figures(summary, out_root, fig_dir, made)

    by_method = {str(r.get("method")): r for r in rows}
    by_act = {str(r.get("method")): r for r in act_rows}

    def _float(row: dict | None, key: str) -> float | None:
        if not row:
            return None
        try:
            v = float(row.get(key))
        except Exception:
            return None
        return v if np.isfinite(v) else None

    methods = [m for m in by_method if m in by_act]
    if methods:
        methods_ordered = sorted(methods, key=lambda mm: REPORT_METHOD_ORDER.index(mm) if mm in REPORT_METHOD_ORDER else 999)
        _offsets_mot = [(8, 6), (-12, -11), (11, -8), (-15, 10), (-10, -13), (13, 11), (-17, -7), (9, -14)]
        _offsets_act = [(8, 6), (-12, -12), (13, -9), (-16, 10), (-11, -13), (14, 12), (-18, -8), (10, -14)]
        labels_legend_mot: list[str] = []
        labels_legend_act: list[str] = []
        fig, ax = plt.subplots(figsize=(11.4, 7.6))
        for mi, m in enumerate(methods_ordered):
            x = _float(by_method.get(m), "ssim_mean")
            y = _float(by_act.get(m), "activation_map_corr_mean")
            if x is None or y is None:
                continue
            color = REPORT_METHOD_COLORS.get(m, "#333333")
            ax.scatter(x, y, s=110, color=color, edgecolors="white", linewidths=0.65, zorder=3)
            ax.annotate(
                REPORT_METHOD_ABBREV.get(m, m[:8]),
                (x, y),
                xytext=_offsets_mot[mi % len(_offsets_mot)],
                textcoords="offset points",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.45", lw=0.28, alpha=0.92),
                zorder=4,
            )
            labels_legend_mot.append(f"{REPORT_METHOD_ABBREV.get(m, m)}: {METHOD_LABELS.get(m, m)}")
        base = _float(by_method.get("baseline_mcica"), "ssim_mean")
        if base is not None:
            ax.axvline(base, color="black", lw=1.0, ls="--", alpha=0.55, label="Baseline SSIM")
        ax.set_xlabel(r"Masked SSIM vs $v^{true}$ (higher $\rightarrow$ better motion fidelity)")
        ax.set_ylabel(r"Whole-mask $\rho_\beta$: beta-map correlation (higher $\rightarrow$ better pattern match)")
        ax.set_title(r"Figure: motion fidelity vs activation-map recovery (orthogonal axes)" + "\n" + r"Top-right is best; right+low means good SSIM but distorted $\hat\beta(x)$ map")
        ax.grid(alpha=0.25)
        if base is not None:
            ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.subplots_adjust(bottom=min(0.28 + 0.008 * len(labels_legend_mot), 0.52))
        fig.text(0.02, 0.01, "Abbreviations: " + "; ".join(labels_legend_mot), ha="left", va="bottom", fontsize=6.35)
        path = fig_dir / "motion_activation_tradeoff_scatter.png"
        fig.savefig(path, dpi=210)
        plt.close(fig)
        made.append(path)

        fig, ax = plt.subplots(figsize=(11.4, 7.6))
        for mi, m in enumerate(methods_ordered):
            x = _float(by_act.get(m), "false_activation_outside_cluster_mean")
            y = _float(by_act.get(m), "beta_attenuation_mean")
            if x is None or y is None:
                continue
            color = REPORT_METHOD_COLORS.get(m, "#333333")
            ax.scatter(x, y, s=110, color=color, edgecolors="white", linewidths=0.65, zorder=3)
            ax.annotate(
                REPORT_METHOD_ABBREV.get(m, m[:8]),
                (x, y),
                xytext=_offsets_act[mi % len(_offsets_act)],
                textcoords="offset points",
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.45", lw=0.28, alpha=0.92),
                zorder=4,
            )
            labels_legend_act.append(f"{REPORT_METHOD_ABBREV.get(m, m)}: {METHOD_LABELS.get(m, m)}")
        ax.axhline(1.0, color="black", lw=1.0, ls="--", alpha=0.55, label=r"$\mathrm{Atten}_C = 1$ (no amplitude change)")
        ax.set_xlabel(r"False-outside mass ratio: $\sum_{\Omega\setminus C}|\hat\beta| / \sum_{C}|\beta^{true}|$ (lower is better)")
        ax.set_ylabel(r"Beta attenuation $\mathrm{Atten}_C$ inside true cluster (near 1 preferred; $>1$ is amplification)")
        ax.set_title(r"Figure: activation washing vs.\ task-like leakage outside the cluster" + "\n" + r"Ideal: upper-left $(\mathrm{Atten}_C\!\approx\!1$, low false-outside mass)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right")
        fig.tight_layout()
        fig.subplots_adjust(bottom=min(0.28 + 0.008 * len(labels_legend_act), 0.52))
        fig.text(0.02, 0.01, "Abbreviations: " + "; ".join(labels_legend_act), ha="left", va="bottom", fontsize=6.35)
        path = fig_dir / "activation_washing_scatter.png"
        fig.savefig(path, dpi=210)
        plt.close(fig)
        made.append(path)

    current_methods = {"baseline_mcica", "amortized_current", "flow_mcica", "adaptive_static"}
    if any(m in by_method for m in current_methods):
        v1_map = {
            "baseline_mcica": V1_REFERENCE_ROWS[0],
            "amortized_current": V1_REFERENCE_ROWS[1],
            "flow_mcica": V1_REFERENCE_ROWS[2],
            "adaptive_static": V1_REFERENCE_ROWS[3],
        }
        labels = []
        v1_vals = []
        v2_vals = []
        for m in ["baseline_mcica", "amortized_current", "flow_mcica", "adaptive_static"]:
            v = _float(by_method.get(m), "ssim_mean")
            if v is None:
                continue
            labels.append(METHOD_LABELS.get(m, m).replace(" MCICA", ""))
            v1_vals.append(float(v1_map[m]["ssim"]))
            v2_vals.append(v)
        if labels:
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(max(7.0, 1.0 * len(labels)), 4.0))
            ax.bar(x - 0.18, v1_vals, width=0.36, label="Version 1 no-activation benchmark", color="#9aa3ad")
            ax.bar(x + 0.18, v2_vals, width=0.36, label="Step 2 activation-aware run", color="#4c78a8")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("Mean SSIM")
            ax.set_title("Historical baseline retained, Step 2 added")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)
            fig.tight_layout()
            path = fig_dir / "v1_v2_ssim_comparison.png"
            fig.savefig(path, dpi=200)
            plt.close(fig)
            made.append(path)
    _plot_methodology_v3_figures(summary, out_root)
    return made


def _load_4d_txyz(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    return data.transpose(3, 0, 1, 2).astype(np.float32)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        return {}


def _norm2d(arr: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(x)
    if not np.any(finite):
        return np.zeros_like(x, dtype=np.float32)
    lo = float(np.percentile(x[finite], lo_pct))
    hi = float(np.percentile(x[finite], hi_pct))
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _read_csv_dicts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _configured_methods_for_run(cfg: V2Config) -> list[str]:
    methods = list(cfg.methods)
    if cfg.enable_fsl and "fsl_mcflirt" not in methods:
        methods.append("fsl_mcflirt")
    return methods


def _load_completed_subject_checkpoint(out_root: Path, subject: str, methods: list[str]) -> dict | None:
    subject_dir = out_root / subject
    checkpoint_paths = {
        "summary": subject_dir / "summary_v2.json",
        "case_rows": subject_dir / "case_metrics_v2.csv",
        "activation_rows": subject_dir / "activation_preservation_summary_v2.csv",
        "basis_rows": subject_dir / "basis_interpretability_summary_v2.csv",
        "leakage_rows": subject_dir / "fsl_regression_leakage_summary_v2.csv",
        "variance_rows": subject_dir / "variance_scatter_summary_v2.csv",
        "iterative_rows": subject_dir / ITERATIVE_DIAG_FILE,
    }
    required = [checkpoint_paths[k] for k in ("summary", "case_rows", "activation_rows", "leakage_rows", "variance_rows")]
    if any(m in {"adaptive_iterative", "adaptive_hybrid"} for m in methods):
        required.append(checkpoint_paths["iterative_rows"])
    if any(not p.exists() for p in required):
        return None

    case_rows = _read_csv_dicts(checkpoint_paths["case_rows"])
    activation_rows = _read_csv_dicts(checkpoint_paths["activation_rows"])
    leakage_rows = _read_csv_dicts(checkpoint_paths["leakage_rows"])
    variance_rows = _read_csv_dicts(checkpoint_paths["variance_rows"])
    basis_rows = _read_csv_dicts(checkpoint_paths["basis_rows"])
    iterative_rows = _read_csv_dicts(checkpoint_paths["iterative_rows"])
    if not case_rows or not activation_rows:
        return None

    found_case_methods = {str(r.get("method", "")) for r in case_rows}
    missing_methods = [m for m in methods if m not in found_case_methods]
    if missing_methods or "baseline_mcica" not in found_case_methods:
        return None
    if any(not _case_row_complete(r) for r in case_rows if str(r.get("method", "")) in found_case_methods):
        return None
    if "adaptive_iterative" in methods and not any(str(r.get("method", "")) == "adaptive_iterative" for r in iterative_rows):
        return None
    if "adaptive_hybrid" in methods and not any(str(r.get("method", "")) == "adaptive_hybrid" for r in iterative_rows):
        return None

    corrected_dir = out_root / "corrected_outputs"
    missing_outputs = [m for m in methods if not (corrected_dir / f"{subject}_{m}.nii.gz").exists()]
    if missing_outputs:
        return None

    try:
        subject_summary = json.loads(checkpoint_paths["summary"].read_text())
    except Exception:
        return None
    subject_summary.setdefault("subject", subject)
    subject_summary["loaded_from_checkpoint"] = True

    for rows in (case_rows, activation_rows, basis_rows, leakage_rows, variance_rows, iterative_rows):
        for row in rows:
            row.setdefault("subject", subject)

    return {
        "summary": subject_summary,
        "case_rows": case_rows,
        "activation_rows": activation_rows,
        "basis_rows": basis_rows,
        "leakage_rows": leakage_rows,
        "variance_rows": variance_rows,
        "iterative_rows": iterative_rows,
    }


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def _subject_payload_paths(out_root: Path, subject: str) -> dict[str, Path]:
    gt = out_root / "activation_ground_truth"
    return {
        "clean": gt / f"{subject}_clean_4d.nii.gz",
        "true": gt / f"{subject}_true_4d.nii.gz",
        "corrupted": gt / f"{subject}_corrupted_4d.nii.gz",
        "activation": gt / f"{subject}_activation_4d.nii.gz",
        "activation_spatial": gt / f"{subject}_activation_spatial.nii.gz",
        "cluster": gt / f"{subject}_activation_cluster.nii.gz",
        "sidecar": gt / f"{subject}_activation_ground_truth.json",
        "mask": out_root / "masks" / f"{subject}_brain_mask.nii.gz",
    }


def _load_cluster_mask(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32) > 0.5


def _choose_report_subject(summary: dict, out_root: Path) -> str | None:
    for subject in summary.get("subjects", []) or []:
        paths = _subject_payload_paths(out_root, str(subject))
        if paths["true"].exists() and paths["corrupted"].exists():
            return str(subject)
    return None


def _choose_activation_time(sidecar: dict, n_t: int) -> int:
    h = np.asarray(sidecar.get("h", []), dtype=np.float32)
    if h.size == n_t and h.size > 0:
        return int(np.argmax(h))
    return int(max(0, n_t // 2))


def _motion_norms(sidecar: dict, n_t: int) -> np.ndarray:
    inv = np.asarray(sidecar.get("inverse_params", []), dtype=np.float32)
    if inv.ndim != 2 or inv.shape[0] != n_t or inv.shape[1] < 6:
        return np.arange(n_t, dtype=np.float32)
    trans = np.linalg.norm(inv[:, :3], axis=1)
    rot = np.linalg.norm(inv[:, 3:6], axis=1) / 2.5
    return (trans + rot).astype(np.float32)


def _case_metric_lookup(out_root: Path) -> dict[tuple[str, int, str], dict]:
    rows = _read_csv_dicts(out_root / "metrics" / "case_metrics.csv")
    out: dict[tuple[str, int, str], dict] = {}
    for r in rows:
        try:
            t = int(float(r.get("time_index", -1)))
        except Exception:
            continue
        out[(str(r.get("subject", "")), t, str(r.get("method", "")))] = r
    return out


def _activation_metric_lookup(out_root: Path) -> dict[tuple[str, str], dict]:
    rows = _read_csv_dicts(out_root / "metrics" / "activation_preservation_summary.csv")
    return {(str(r.get("subject", "")), str(r.get("method", ""))): r for r in rows}


def _load_bool_mask(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32) > 0.5


def _display_mask_from_analysis(mask: np.ndarray) -> np.ndarray:
    return make_display_mask(np.asarray(mask, dtype=bool), erosion_iters=1)


def _display_bbox_for_slices(display_mask: np.ndarray, z_values: int | list[int], padding: int = 8) -> tuple[int, int, int, int] | None:
    zs = [int(z_values)] if isinstance(z_values, (int, np.integer)) else [int(z) for z in z_values]
    if not zs:
        return None
    if len(zs) == 1:
        return display_slice_bbox(display_mask, zs[0], padding=padding, transpose=True)
    union_mask = np.any(np.asarray(display_mask[:, :, zs], dtype=bool), axis=2)
    return display_slice_bbox(union_mask, padding=padding, transpose=True)


def _cluster_focus_bbox_for_slices(
    cluster: np.ndarray,
    display_mask: np.ndarray,
    z_values: int | list[int],
    padding: int = 18,
    fallback_padding: int = 8,
) -> tuple[int, int, int, int] | None:
    zs = [int(z_values)] if isinstance(z_values, (int, np.integer)) else [int(z) for z in z_values]
    if not zs:
        return None
    union_cluster = np.any(np.asarray(cluster[:, :, zs], dtype=bool), axis=2)
    bbox = display_slice_bbox(union_cluster, padding=padding, transpose=True)
    if bbox is not None:
        return bbox
    return _display_bbox_for_slices(display_mask, zs, padding=fallback_padding)


def _display_mask_slice(display_mask: np.ndarray, z: int, crop_bbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
    return masked_slice_for_display(display_mask.astype(np.float32), display_mask, z, transpose=True, crop_bbox=crop_bbox) > 0.5


def _norm2d_masked(arr: np.ndarray, mask2d: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    mm = np.asarray(mask2d, dtype=bool)
    vals = x[np.isfinite(x) & mm]
    out = np.zeros_like(x, dtype=np.float32)
    if vals.size == 0:
        return out
    lo = float(np.percentile(vals, lo_pct))
    hi = float(np.percentile(vals, hi_pct))
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    out[~mm] = 0.0
    return out


def _time_index_position(sidecar: dict, time_index: int) -> int | None:
    time_indices = [int(x) for x in sidecar.get("time_indices", [])]
    try:
        return time_indices.index(int(time_index))
    except ValueError:
        return None


def _subject_h_lookup(out_root: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    gt_root = out_root / "activation_ground_truth"
    for path in sorted(gt_root.glob("*_activation_ground_truth.json")):
        subject = path.name.split("_")[0]
        sidecar = json.loads(path.read_text())
        out[subject] = {
            int(t): float(h)
            for t, h in zip(sidecar.get("time_indices", []), sidecar.get("h", []))
        }
    return out


def _pick_representative_case(rows: list[dict], target_idx: int, used_subjects: set[str]) -> dict:
    if not rows:
        raise ValueError("No candidate representative cases were provided.")
    target_idx = int(np.clip(target_idx, 0, len(rows) - 1))
    offsets = list(range(len(rows)))
    for delta in offsets:
        for idx in {target_idx - delta, target_idx + delta}:
            if 0 <= idx < len(rows):
                subject = str(rows[idx].get("subject", ""))
                if subject not in used_subjects:
                    used_subjects.add(subject)
                    return rows[idx]
    subject = str(rows[target_idx].get("subject", ""))
    used_subjects.add(subject)
    return rows[target_idx]


def _choose_representative_activation_cases(out_root: Path) -> list[dict]:
    h_lookup = _subject_h_lookup(out_root)
    rows = [r for r in _read_csv_dicts(out_root / "metrics" / "case_metrics.csv") if str(r.get("method", "")) == "corrupted"]
    candidates: list[dict] = []
    for row in rows:
        subject = str(row.get("subject", ""))
        try:
            time_index = int(float(row.get("time_index", -1)))
            param_l2 = float(row.get("param_l2_error"))
            ssim = float(row.get("ssim"))
        except Exception:
            continue
        h_val = float(h_lookup.get(subject, {}).get(time_index, 0.0))
        candidates.append(
            {
                "subject": subject,
                "time_index": time_index,
                "param_l2_error": param_l2,
                "ssim": ssim,
                "h_value": h_val,
            }
        )
    candidates = [r for r in candidates if r["h_value"] >= REPORT_ACTIVATION_H_THRESHOLD] or [r for r in candidates if r["h_value"] >= 0.5] or candidates
    candidates = sorted(candidates, key=lambda r: float(r["param_l2_error"]))
    if not candidates:
        return []
    target_positions = [0, len(candidates) // 2, len(candidates) - 1]
    used_subjects: set[str] = set()
    selected: list[dict] = []
    for label, idx in zip(REPRESENTATIVE_CASE_LABELS, target_positions):
        chosen = dict(_pick_representative_case(candidates, idx, used_subjects))
        chosen["motion_label"] = label
        selected.append(chosen)
    return selected


def _select_cluster_slices(cluster: np.ndarray, n_slices: int = 3) -> list[int]:
    active_z = np.flatnonzero(np.any(cluster, axis=(0, 1)))
    if active_z.size == 0:
        return [int(cluster.shape[2] // 2)]
    if active_z.size <= n_slices:
        return [int(z) for z in active_z.tolist()]
    q = np.linspace(0, active_z.size - 1, n_slices)
    idx = np.unique(np.round(q).astype(int))
    chosen = [int(active_z[i]) for i in idx.tolist()]
    while len(chosen) < n_slices:
        mid = int(active_z[len(active_z) // 2])
        if mid not in chosen:
            chosen.append(mid)
        else:
            break
    return sorted(chosen[:n_slices])


def _load_3d_float(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32), dtype=np.float32)


def _choose_story_timepoints(sidecar: dict) -> list[dict]:
    time_indices = [int(x) for x in sidecar.get("time_indices", [])]
    h_vals = [float(x) for x in sidecar.get("h", [])]
    if not time_indices or not h_vals or len(time_indices) != len(h_vals):
        return []
    peak_pos = int(np.argmax(h_vals))
    pre_candidates = [i for i, h in enumerate(h_vals) if h <= 0.05 and i < peak_pos]
    if pre_candidates:
        pre_pos = int(pre_candidates[-1])
    else:
        pre_pos = int(np.argmin(np.asarray(h_vals[: peak_pos + 1], dtype=np.float32)))
    rising_candidates = [i for i, h in enumerate(h_vals) if 0.15 <= h < max(h_vals[peak_pos] - 1e-6, 0.2) and i < peak_pos]
    if rising_candidates:
        rising_pos = min(rising_candidates, key=lambda i: abs(h_vals[i] - 0.6))
    else:
        rising_pos = int(max(0, peak_pos - 1))
    falling_candidates = [i for i, h in enumerate(h_vals) if 0.01 < h <= 0.35 and i > peak_pos]
    if falling_candidates:
        falling_pos = min(falling_candidates, key=lambda i: abs(h_vals[i] - 0.1))
    else:
        tail = [i for i in range(peak_pos + 1, len(h_vals))]
        falling_pos = int(tail[-1] if tail else peak_pos)
    chosen_positions: list[int] = []
    for pos in [pre_pos, rising_pos, peak_pos, falling_pos]:
        if pos not in chosen_positions:
            chosen_positions.append(int(pos))
    labels_by_pos = {
        pre_pos: "Pre / low",
        rising_pos: "Rising",
        peak_pos: "Peak",
        falling_pos: "Falling",
    }
    out: list[dict] = []
    for pos in chosen_positions:
        out.append(
            {
                "position": int(pos),
                "time_index": int(time_indices[pos]),
                "h_value": float(h_vals[pos]),
                "label": labels_by_pos.get(pos, f"tp{int(time_indices[pos])}"),
            }
        )
    return out


def _make_panel_montage(panels: list[np.ndarray], gap: int = 8, fill_value: float = 0.0) -> np.ndarray:
    if not panels:
        return np.zeros((1, 1), dtype=np.float32)
    arrays = [np.asarray(p, dtype=np.float32) for p in panels]
    height = max(arr.shape[0] for arr in arrays)
    width = sum(arr.shape[1] for arr in arrays) + max(len(arrays) - 1, 0) * int(gap)
    out = np.full((height, width), float(fill_value), dtype=np.float32)
    cursor = 0
    for arr in arrays:
        top = (height - arr.shape[0]) // 2
        out[top : top + arr.shape[0], cursor : cursor + arr.shape[1]] = arr
        cursor += arr.shape[1] + int(gap)
    return out


def _slice_montage(
    volume: np.ndarray,
    display_mask: np.ndarray,
    slices: list[int],
    crop_bbox: tuple[int, int, int, int] | None,
    *,
    gap: int = 8,
    fill_value: float = 0.0,
) -> np.ndarray:
    panels = [
        masked_slice_for_display(volume, display_mask, int(z), transpose=True, crop_bbox=crop_bbox, fill_value=fill_value)
        for z in slices
    ]
    return _make_panel_montage(panels, gap=gap, fill_value=fill_value)


def _mask_montage(
    display_mask: np.ndarray,
    slices: list[int],
    crop_bbox: tuple[int, int, int, int] | None,
    *,
    gap: int = 8,
) -> np.ndarray:
    panels = [_display_mask_slice(display_mask, int(z), crop_bbox).astype(np.float32) for z in slices]
    return _make_panel_montage(panels, gap=gap, fill_value=0.0) > 0.5


def _cluster_montage(cluster: np.ndarray, slices: list[int], crop_bbox: tuple[int, int, int, int] | None, *, gap: int = 8) -> np.ndarray:
    panels = [crop_to_bbox(np.asarray(cluster[:, :, int(z)], dtype=np.float32).T, crop_bbox) for z in slices]
    return _make_panel_montage(panels, gap=gap, fill_value=0.0)


def _draw_cluster_contour_2d(ax: plt.Axes, cluster_2d: np.ndarray | None) -> None:
    if cluster_2d is None:
        return
    sl = np.asarray(cluster_2d, dtype=np.float32)
    if sl.ndim != 2 or np.max(sl) <= 0:
        return
    ax.contour(sl, levels=[0.5], colors=["black"], linewidths=2.3, alpha=0.92, origin="lower")
    ax.contour(sl, levels=[0.5], colors=["#ffd400"], linewidths=1.45, alpha=0.98, origin="lower")


def _plot_gray_panel(ax: plt.Axes, background_2d: np.ndarray, mask_2d: np.ndarray, title: str | None = None) -> None:
    ax.imshow(_norm2d_masked(background_2d, mask_2d, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.5)


def _presentation_method_title(method: str) -> str:
    return PRESENTATION_METHOD_LABELS.get(method, METHOD_LABELS.get(method, method))


def _draw_activation_overlay(
    ax: plt.Axes,
    background_sl: np.ndarray,
    overlay_sl: np.ndarray,
    display_mask_sl: np.ndarray,
    vmax: float,
    cmap: str = "RdYlBu_r",
) -> None:
    bg = _norm2d_masked(background_sl, display_mask_sl, lo_pct=1.0, hi_pct=99.5)
    ov = np.asarray(overlay_sl, dtype=np.float32).copy()
    ov[~np.asarray(display_mask_sl, dtype=bool)] = 0.0
    alpha = np.clip(np.abs(ov) / max(vmax, 1e-6), 0.0, 0.9)
    alpha[~np.asarray(display_mask_sl, dtype=bool)] = 0.0
    ax.imshow(bg, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax.imshow(ov, cmap=cmap, vmin=-vmax, vmax=vmax, alpha=alpha, origin="lower")


def _draw_positive_activation_overlay(
    ax: plt.Axes,
    background_sl: np.ndarray,
    overlay_sl: np.ndarray,
    display_mask_sl: np.ndarray,
    vmax: float,
    cmap: str = "YlOrRd",
) -> None:
    bg = _norm2d_masked(background_sl, display_mask_sl, lo_pct=1.0, hi_pct=99.5)
    ov = np.maximum(np.asarray(overlay_sl, dtype=np.float32), 0.0)
    ov[~np.asarray(display_mask_sl, dtype=bool)] = 0.0
    vmax = max(float(vmax), 1e-6)
    alpha = np.zeros_like(ov, dtype=np.float32)
    positive = ov > 0.0
    alpha[positive] = np.clip(0.18 + 0.72 * np.sqrt(ov[positive] / vmax), 0.0, 0.9)
    alpha[~np.asarray(display_mask_sl, dtype=bool)] = 0.0
    ax.imshow(bg, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax.imshow(ov, cmap=cmap, vmin=0.0, vmax=vmax, alpha=alpha, origin="lower")


def _method_header(method: str, act_lookup: dict[tuple[str, str], dict], subject: str) -> str:
    if method == "clean":
        return r"Clean anatomy $v^{clean}$"
    if method == "activation_only":
        return r"Imposed activation $A_t$"
    if method == "true":
        return r"Truth $v^{true}=v^{clean}+A_t$"
    row = act_lookup.get((subject, method), {})
    atten = _float_or_nan(row.get("beta_attenuation"))
    fnm = _float_or_nan(row.get("false_activation_outside_cluster_mean_norm"))
    if np.isfinite(atten) and np.isfinite(fnm):
        return f"{METHOD_LABELS.get(method, method)}\nAtt {atten:.2f} | FNm {fnm:.2f}"
    return METHOD_LABELS.get(method, method)


def _plot_representative_activation_figure(
    out_root: Path,
    act_lookup: dict[tuple[str, str], dict],
    case_info: dict,
    activation_vmax: float,
    beta_vmax: float,
    activation_dir: Path,
    beta_dir: Path,
) -> tuple[Path | None, Path | None]:
    subject = str(case_info["subject"])
    time_index = int(case_info["time_index"])
    paths = _subject_payload_paths(out_root, subject)
    if not all(paths[key].exists() for key in ("clean", "true", "activation", "corrupted", "cluster", "sidecar", "mask")):
        return None, None
    sidecar = json.loads(paths["sidecar"].read_text())
    pos = _time_index_position(sidecar, time_index)
    if pos is None:
        return None, None

    clean_4d = _load_4d_txyz(paths["clean"])
    true_4d = _load_4d_txyz(paths["true"])
    activation_4d = _load_4d_txyz(paths["activation"])
    corrupted_4d = _load_4d_txyz(paths["corrupted"])
    cluster = _load_bool_mask(paths["cluster"])
    mask = _load_bool_mask(paths["mask"])
    if cluster is None or mask is None:
        return None, None
    display_mask = _display_mask_from_analysis(mask)
    slices = _select_cluster_slices(cluster, n_slices=3)
    crop_bbox = _display_bbox_for_slices(display_mask, slices, padding=10)

    activation_main_methods = [
        "clean",
        "activation_only",
        "true",
        "corrupted",
        "oracle_motion",
        "baseline_mcica",
        "adaptive_static",
        "adaptive_direct_refine",
        "adaptive_hybrid",
        "fsl_mcflirt",
    ]
    activation_supp_methods = [
        "amortized_current",
        "amortized_expanded",
        "flow_mcica",
        "adaptive_iterative",
    ]
    beta_main_methods = [
        "true_beta",
        "corrupted",
        "oracle_motion",
        "baseline_mcica",
        "adaptive_static",
        "adaptive_direct_refine",
        "adaptive_hybrid",
        "fsl_mcflirt",
    ]
    beta_supp_methods = [
        "amortized_current",
        "amortized_expanded",
        "flow_mcica",
        "adaptive_iterative",
    ]
    corrected_payload: dict[str, np.ndarray | None] = {
        "corrupted": corrupted_4d,
        "true": true_4d,
    }
    for method in sorted(
        set(activation_main_methods + activation_supp_methods + beta_main_methods + beta_supp_methods)
    ):
        if method in {"clean", "activation_only", "true", "corrupted"}:
            continue
        p = out_root / "corrected_outputs" / f"{subject}_{method}.nii.gz"
        corrected_payload[method] = _load_4d_txyz(p) if p.exists() else None

    activation_dir.mkdir(parents=True, exist_ok=True)
    activation_path = activation_dir / f"imposed_vs_recovered_subject_{subject}_tp{time_index:03d}_{case_info['motion_label']}.png"
    beta_true = activation_beta_maps(true_4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_true"]
    beta_payload_by_method: dict[str, np.ndarray | None] = {"true_beta": beta_true}
    for method in sorted(set(beta_main_methods + beta_supp_methods + ["corrupted", "oracle_motion", "baseline_mcica", "adaptive_static", "adaptive_direct_refine", "adaptive_hybrid", "fsl_mcflirt"])):
        if method == "true_beta":
            continue
        vol4d = corrected_payload.get(method)
        if vol4d is None:
            beta_payload_by_method[method] = None
            continue
        beta_payload_by_method[method] = activation_beta_maps(vol4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_hat"]

    def _chunks(items: list[str], chunk_size: int) -> list[list[str]]:
        return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)] if items else []

    def _plot_case_grid(
        columns: list[str],
        *,
        beta_mode: bool,
        chunk_size: int,
        out_path: Path,
        figure_title: str,
        colorbar_label: str,
        row_prefix: str,
    ) -> None:
        chunks = _chunks(columns, chunk_size)
        if not chunks:
            return
        n_rows = len(chunks) * len(slices)
        n_cols = max(len(chunk) for chunk in chunks)
        fig_w = 1.2 + 3.45 * n_cols + 0.9
        fig_h = 1.3 + 2.95 * n_rows
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
        for chunk_idx, chunk in enumerate(chunks):
            for slice_idx, z in enumerate(slices):
                row_idx = chunk_idx * len(slices) + slice_idx
                display_mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
                anatomy = masked_slice_for_display(clean_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
                for col_idx in range(n_cols):
                    ax = axes[row_idx, col_idx]
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if col_idx >= len(chunk):
                        ax.axis("off")
                        continue
                    method = chunk[col_idx]
                    if beta_mode:
                        beta_map = beta_payload_by_method.get(method)
                        if beta_map is None:
                            ax.imshow(_norm2d_masked(anatomy, display_mask_sl, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
                            ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=11, transform=ax.transAxes)
                        else:
                            overlay = masked_slice_for_display(beta_map, display_mask, z, transpose=True, crop_bbox=crop_bbox)
                            _draw_activation_overlay(ax, anatomy, overlay, display_mask_sl, beta_vmax)
                    else:
                        if method == "clean":
                            zeros = np.zeros_like(anatomy, dtype=np.float32)
                            _draw_activation_overlay(ax, anatomy, zeros, display_mask_sl, activation_vmax)
                        elif method == "activation_only":
                            zero_bg = np.zeros_like(display_mask_sl, dtype=np.float32)
                            overlay = masked_slice_for_display(activation_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
                            _draw_activation_overlay(ax, zero_bg, overlay, display_mask_sl, activation_vmax)
                        elif method == "true":
                            overlay = masked_slice_for_display(activation_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
                            _draw_activation_overlay(ax, anatomy, overlay, display_mask_sl, activation_vmax)
                        else:
                            vol4d = corrected_payload.get(method)
                            if vol4d is None:
                                ax.imshow(_norm2d_masked(anatomy, display_mask_sl, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
                                ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=11, transform=ax.transAxes)
                            else:
                                recovered = vol4d[pos] - clean_4d[pos]
                                background = masked_slice_for_display(vol4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
                                overlay = masked_slice_for_display(recovered, display_mask, z, transpose=True, crop_bbox=crop_bbox)
                                _draw_activation_overlay(ax, background, overlay, display_mask_sl, activation_vmax)
                    _draw_activation_contour(ax, cluster, z, crop_bbox=crop_bbox)
                    if slice_idx == 0:
                        title = "True beta map" if (beta_mode and method == "true_beta") else _method_header(method, act_lookup, subject)
                        ax.set_title(title, fontsize=10.2)
                    if col_idx == 0:
                        block_name = f"{row_prefix} {chr(ord('A') + chunk_idx)}"
                        ax.set_ylabel(f"{block_name}\naxial z={z}", fontsize=10.0)
        fig.suptitle(figure_title, fontsize=15.2, y=0.997)
        cax = fig.add_axes([0.92, 0.11, 0.018, 0.78])
        sm = plt.cm.ScalarMappable(
            cmap="RdYlBu_r",
            norm=plt.Normalize(vmin=-(beta_vmax if beta_mode else activation_vmax), vmax=(beta_vmax if beta_mode else activation_vmax)),
        )
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(colorbar_label, fontsize=11.2)
        cb.ax.tick_params(labelsize=10.0)
        fig.tight_layout(rect=[0.0, 0.0, 0.91, 0.982])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=245)
        plt.close(fig)

    _plot_case_grid(
        activation_main_methods,
        beta_mode=False,
        chunk_size=5,
        out_path=activation_path,
        figure_title=f"Imposed and recovered activation overlays for {subject} ({case_info['motion_label'].replace('_', ' ')}, time={time_index}, h={case_info['h_value']:.2f}, motion L2={case_info['param_l2_error']:.2f})",
        colorbar_label=r"Recovered activation $\hat a_t$ / imposed $A_t$",
        row_prefix="Main",
    )
    if activation_supp_methods:
        _plot_case_grid(
            activation_supp_methods,
            beta_mode=False,
            chunk_size=4,
            out_path=activation_dir / f"imposed_vs_recovered_subject_{subject}_tp{time_index:03d}_{case_info['motion_label']}_supplementary.png",
            figure_title=f"Supplementary activation overlays for {subject} ({case_info['motion_label'].replace('_', ' ')}, time={time_index})",
            colorbar_label=r"Recovered activation $\hat a_t$ / imposed $A_t$",
            row_prefix="Supp.",
        )

    beta_dir.mkdir(parents=True, exist_ok=True)
    beta_path = beta_dir / f"beta_maps_subject_{subject}_tp{time_index:03d}_{case_info['motion_label']}.png"
    _plot_case_grid(
        beta_main_methods,
        beta_mode=True,
        chunk_size=4,
        out_path=beta_path,
        figure_title=f"Recovered beta maps for {subject} ({case_info['motion_label'].replace('_', ' ')}, time={time_index})",
        colorbar_label=r"Voxelwise beta map $\hat\beta_A(x)$ / $\beta_A^{true}(x)$",
        row_prefix="Main",
    )
    if beta_supp_methods:
        _plot_case_grid(
            beta_supp_methods,
            beta_mode=True,
            chunk_size=4,
            out_path=beta_dir / f"beta_maps_subject_{subject}_tp{time_index:03d}_{case_info['motion_label']}_supplementary.png",
            figure_title=f"Supplementary beta maps for {subject} ({case_info['motion_label'].replace('_', ' ')}, time={time_index})",
            colorbar_label=r"Voxelwise beta map $\hat\beta_A(x)$ / $\beta_A^{true}(x)$",
            row_prefix="Supp.",
        )
    return activation_path, beta_path


def _plot_activation_visualization_figures(summary: dict, out_root: Path, made: list[Path]) -> list[dict]:
    act_lookup = _activation_metric_lookup(out_root)
    cases = _choose_representative_activation_cases(out_root)
    if not cases:
        return []

    activation_samples: list[np.ndarray] = []
    beta_samples: list[np.ndarray] = []
    for case_info in cases:
        subject = str(case_info["subject"])
        time_index = int(case_info["time_index"])
        paths = _subject_payload_paths(out_root, subject)
        if not all(paths[key].exists() for key in ("clean", "true", "activation", "corrupted", "cluster", "sidecar", "mask")):
            continue
        sidecar = json.loads(paths["sidecar"].read_text())
        pos = _time_index_position(sidecar, time_index)
        if pos is None:
            continue
        clean_4d = _load_4d_txyz(paths["clean"])
        true_4d = _load_4d_txyz(paths["true"])
        activation_4d = _load_4d_txyz(paths["activation"])
        mask = _load_bool_mask(paths["mask"])
        if mask is None:
            continue
        display_mask = _display_mask_from_analysis(mask)
        activation_samples.append(activation_4d[pos][display_mask])
        beta_true = activation_beta_maps(true_4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_true"]
        beta_samples.append(beta_true[display_mask])
        for method in ["corrupted", "oracle_motion", "baseline_mcica", "amortized_current", "amortized_expanded", "flow_mcica", "adaptive_static", "adaptive_iterative", "adaptive_direct_refine", "adaptive_hybrid", "fsl_mcflirt"]:
            vol_path = out_root / "corrected_outputs" / f"{subject}_{method}.nii.gz"
            if not vol_path.exists():
                continue
            vol4d = _load_4d_txyz(vol_path)
            activation_samples.append((vol4d[pos] - clean_4d[pos])[display_mask])
            beta_hat = activation_beta_maps(vol4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_hat"]
            beta_samples.append(beta_hat[display_mask])

    if not activation_samples or not beta_samples:
        return []
    activation_vmax = float(np.percentile(np.abs(np.concatenate(activation_samples)), 99.0))
    beta_vmax = float(np.percentile(np.abs(np.concatenate(beta_samples)), 99.0))
    activation_vmax = max(activation_vmax, 1e-4)
    beta_vmax = max(beta_vmax, 1e-4)

    activation_dir = out_root / "figures" / "activation_visualization"
    beta_dir = out_root / "figures" / "beta_map_visualization"
    written_cases: list[dict] = []
    for case_info in cases:
        activation_path, beta_path = _plot_representative_activation_figure(out_root, act_lookup, case_info, activation_vmax, beta_vmax, activation_dir, beta_dir)
        if activation_path is not None:
            made.append(activation_path)
        if beta_path is not None:
            made.append(beta_path)
        if activation_path is not None or beta_path is not None:
            written_cases.append(case_info)
    return written_cases


def _draw_activation_contour(ax: plt.Axes, cluster: np.ndarray | None, z: int, crop_bbox: tuple[int, int, int, int] | None = None) -> None:
    if cluster is None or z < 0 or z >= cluster.shape[2]:
        return
    sl = np.asarray(cluster[:, :, z], dtype=np.float32).T
    if np.max(sl) <= 0:
        return
    sl = crop_to_bbox(sl, crop_bbox)
    ax.contour(sl, levels=[0.5], colors=["black"], linewidths=2.3, alpha=0.92, origin="lower")
    ax.contour(sl, levels=[0.5], colors=["#ffd400"], linewidths=1.45, alpha=0.98, origin="lower")


def _draw_residual_overlay(ax: plt.Axes, true_sl: np.ndarray, vol_sl: np.ndarray, display_mask_sl: np.ndarray, vmax: float) -> None:
    base = _norm2d_masked(true_sl, display_mask_sl, lo_pct=1.0, hi_pct=99.5)
    corrected = _norm2d_masked(vol_sl, display_mask_sl, lo_pct=1.0, hi_pct=99.5)
    err = np.abs(corrected - base)
    alpha = np.clip(err / max(vmax, 1e-6), 0.0, 0.86)
    alpha[~np.asarray(display_mask_sl, dtype=bool)] = 0.0
    err[~np.asarray(display_mask_sl, dtype=bool)] = 0.0
    ax.imshow(base, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
    ax.imshow(err, cmap="magma", vmin=0.0, vmax=max(vmax, 1e-6), alpha=alpha, origin="lower")


def _load_presentation_payload(out_root: Path, subject: str) -> dict | None:
    paths = _subject_payload_paths(out_root, subject)
    required = ("clean", "true", "activation", "activation_spatial", "corrupted", "cluster", "sidecar", "mask")
    if not all(paths[key].exists() for key in required):
        return None
    cluster = _load_cluster_mask(paths["cluster"])
    mask = _load_bool_mask(paths["mask"])
    if cluster is None or mask is None:
        return None
    return {
        "paths": paths,
        "sidecar": json.loads(paths["sidecar"].read_text()),
        "clean_4d": _load_4d_txyz(paths["clean"]),
        "true_4d": _load_4d_txyz(paths["true"]),
        "activation_4d": _load_4d_txyz(paths["activation"]),
        "activation_spatial": _load_3d_float(paths["activation_spatial"]),
        "corrupted_4d": _load_4d_txyz(paths["corrupted"]),
        "cluster": cluster,
        "mask": mask,
        "display_mask": _display_mask_from_analysis(mask),
    }


def _load_resolved_config(out_root: Path) -> dict:
    path = out_root / "configs" / "config_resolved.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _load_full_activation_timecourse(out_root: Path, subject: str) -> dict | None:
    cfg = _load_resolved_config(out_root)
    dataset_root = Path(str(cfg.get("dataset_root", "")).strip())
    task = str(cfg.get("task", "motorloc"))
    activation_cfg = dict(cfg.get("activation", {}) or {})
    if not dataset_root.exists():
        return None
    bold_path = dataset_root / subject / "func" / f"{subject}_task-{task}_bold.nii.gz"
    bold_json = dataset_root / subject / "func" / f"{subject}_task-{task}_bold.json"
    task_json = dataset_root / f"task-{task}_bold.json"
    events_path = dataset_root / f"task-{task}_events.tsv"
    if not (bold_path.exists() and events_path.exists()):
        return None
    img = nib.load(str(bold_path))
    n_t = int(img.shape[-1])
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    tr = float(timing["tr"])
    h_full = task_regressor_from_events(
        events_path,
        n_t,
        tr,
        mode=str(activation_cfg.get("mode", "event_hrf")),
        task_label_contains=str(activation_cfg.get("task_label_contains", "Task")),
    )
    return {
        "h_full": np.asarray(h_full, dtype=np.float32),
        "time_seconds": np.arange(n_t, dtype=np.float32) * tr,
        "tr": tr,
        "events_path": str(events_path),
        "mode": str(activation_cfg.get("mode", "event_hrf")),
        "task_label_contains": str(activation_cfg.get("task_label_contains", "Task")),
    }


def _task_event_spans(events_path: str | Path, task_label_contains: str) -> list[tuple[float, float]]:
    needle = str(task_label_contains).lower().strip()
    spans: list[tuple[float, float]] = []
    try:
        events = load_events_tsv(events_path)
    except Exception:
        return spans
    for ev in events:
        label = str(ev.get("trial_type", ""))
        if needle and needle not in label.lower():
            continue
        onset = float(ev.get("onset", 0.0))
        duration = max(float(ev.get("duration", 0.0)), 0.0)
        spans.append((onset, onset + duration))
    return spans


def _choose_simple_story_timepoints(h_full: np.ndarray, time_seconds: np.ndarray, preferred_peak_idx: int) -> list[dict]:
    h = np.asarray(h_full, dtype=np.float32).reshape(-1)
    t = np.asarray(time_seconds, dtype=np.float32).reshape(-1)
    if h.size == 0 or t.size != h.size:
        return []
    preferred_peak_idx = int(np.clip(preferred_peak_idx, 0, h.size - 1))
    positive = np.flatnonzero(h > 0.02)
    if positive.size == 0:
        return []

    segments: list[tuple[int, int]] = []
    seg_start = int(positive[0])
    prev = int(positive[0])
    for idx in positive[1:]:
        idx = int(idx)
        if idx == prev + 1:
            prev = idx
            continue
        segments.append((seg_start, prev))
        seg_start = idx
        prev = idx
    segments.append((seg_start, prev))

    containing = [seg for seg in segments if seg[0] <= preferred_peak_idx <= seg[1]]
    if containing:
        seg_lo, seg_hi = containing[0]
    else:
        seg_lo, seg_hi = min(segments, key=lambda seg: min(abs(preferred_peak_idx - seg[0]), abs(preferred_peak_idx - seg[1])))

    seg_idx = np.arange(seg_lo, seg_hi + 1, dtype=int)
    peak_idx = int(seg_idx[int(np.argmax(h[seg_idx]))])
    baseline_window = np.arange(max(0, seg_lo - 8), seg_lo + 1, dtype=int)
    baseline_candidates = baseline_window[h[baseline_window] <= 0.03] if baseline_window.size else np.array([], dtype=int)
    baseline_idx = int(baseline_candidates[-1]) if baseline_candidates.size else int(max(0, seg_lo - 2))

    before_peak = np.arange(seg_lo, peak_idx, dtype=int)
    after_peak = np.arange(peak_idx + 1, min(h.size, seg_hi + 5), dtype=int)
    rising_candidates = before_peak[(h[before_peak] >= 0.15) & (h[before_peak] <= 0.55)] if before_peak.size else np.array([], dtype=int)
    rising_idx = int(rising_candidates[np.argmin(np.abs(h[rising_candidates] - 0.35))]) if rising_candidates.size else int(max(baseline_idx + 1, seg_lo + 1))

    near_peak_candidates = before_peak[(h[before_peak] >= 0.70) & (h[before_peak] < 0.98)] if before_peak.size else np.array([], dtype=int)
    near_peak_idx = int(near_peak_candidates[np.argmin(np.abs(h[near_peak_candidates] - 0.82))]) if near_peak_candidates.size else int(max(rising_idx + 1, peak_idx - 1))

    falling_candidates = after_peak[(h[after_peak] >= 0.10) & (h[after_peak] <= 0.45)] if after_peak.size else np.array([], dtype=int)
    falling_idx = int(falling_candidates[np.argmin(np.abs(h[falling_candidates] - 0.20))]) if falling_candidates.size else int(min(h.size - 1, seg_hi))

    chosen = [baseline_idx, rising_idx, near_peak_idx, peak_idx, falling_idx]
    for ii in range(1, len(chosen)):
        if chosen[ii] <= chosen[ii - 1]:
            chosen[ii] = min(h.size - 1, chosen[ii - 1] + 1)

    labels = [
        ("$t_0$", "baseline"),
        ("$t_1$", "rising"),
        ("$t_2$", "near peak"),
        ("$t_3$", "peak"),
        ("$t_4$", "falling"),
    ]
    out: list[dict] = []
    for (short_label, phase_label), idx in zip(labels, chosen):
        idx = int(np.clip(idx, 0, h.size - 1))
        out.append(
            {
                "index": int(idx),
                "time_seconds": float(t[idx]),
                "h_value": float(h[idx]),
                "label": f"{short_label}: {phase_label}",
                "short_label": short_label,
                "phase_label": phase_label,
            }
        )
    return out


def _plot_overlay_panel(
    ax: plt.Axes,
    background_2d: np.ndarray,
    overlay_2d: np.ndarray,
    mask_2d: np.ndarray,
    contour_2d: np.ndarray | None,
    *,
    vmax: float,
    title: str | None = None,
    zoom_bbox: tuple[int, int, int, int] | None = None,
    cmap: str = "RdYlBu_r",
) -> None:
    bg = crop_to_bbox(background_2d, zoom_bbox)
    ov = crop_to_bbox(overlay_2d, zoom_bbox)
    mm = crop_to_bbox(np.asarray(mask_2d, dtype=np.float32), zoom_bbox) > 0.5
    contour = crop_to_bbox(contour_2d, zoom_bbox) if contour_2d is not None else None
    _draw_activation_overlay(ax, bg, ov, mm, vmax=max(float(vmax), 1e-6), cmap=cmap)
    _draw_cluster_contour_2d(ax, contour)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.8)


def _plot_positive_activation_panel(
    ax: plt.Axes,
    background_2d: np.ndarray,
    overlay_2d: np.ndarray,
    mask_2d: np.ndarray,
    contour_2d: np.ndarray | None,
    *,
    vmax: float,
    title: str | None = None,
    zoom_bbox: tuple[int, int, int, int] | None = None,
    cmap: str = "YlOrRd",
) -> None:
    bg = crop_to_bbox(background_2d, zoom_bbox)
    ov = crop_to_bbox(overlay_2d, zoom_bbox)
    mm = crop_to_bbox(np.asarray(mask_2d, dtype=np.float32), zoom_bbox) > 0.5
    contour = crop_to_bbox(contour_2d, zoom_bbox) if contour_2d is not None else None
    _draw_positive_activation_overlay(ax, bg, ov, mm, vmax=max(float(vmax), 1e-6), cmap=cmap)
    _draw_cluster_contour_2d(ax, contour)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.6)


def _plot_gray_panel_with_contour(
    ax: plt.Axes,
    background_2d: np.ndarray,
    mask_2d: np.ndarray,
    contour_2d: np.ndarray | None,
    *,
    title: str | None = None,
    zoom_bbox: tuple[int, int, int, int] | None = None,
) -> None:
    bg = crop_to_bbox(background_2d, zoom_bbox)
    mm = crop_to_bbox(np.asarray(mask_2d, dtype=np.float32), zoom_bbox) > 0.5
    contour = crop_to_bbox(contour_2d, zoom_bbox) if contour_2d is not None else None
    _plot_gray_panel(ax, bg, mm, title=title)
    _draw_cluster_contour_2d(ax, contour)


def _plot_formula_pipeline(ax: plt.Axes) -> None:
    ax.axis("off")
    ax.set_title("A1. Synthetic activation pipeline", fontsize=13, loc="left", pad=8)
    box = dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#64748b", lw=1.3)
    formula_box = dict(boxstyle="round,pad=0.55", fc="#eff6ff", ec="#2563eb", lw=1.5)
    ax.text(0.12, 0.78, "Spatial activation map\n$A(x)$", ha="center", va="center", fontsize=11.2, bbox=box)
    ax.text(0.12, 0.30, "Task / HRF time course\n$h(t)$", ha="center", va="center", fontsize=11.2, bbox=box)
    ax.text(0.44, 0.54, "Activation field over time\n$A_t(x)=h(t)A(x)$", ha="center", va="center", fontsize=11.5, bbox=formula_box)
    ax.text(0.72, 0.54, "Activation-containing truth\n$v^{true}_t(x)=v^{clean}_t(x)+A_t(x)$", ha="center", va="center", fontsize=11.0, bbox=formula_box)
    ax.text(0.91, 0.54, "Motion-corrupted volume\n$v^{corr}_t=T(\\delta_t)v^{true}_t$", ha="center", va="center", fontsize=10.8, bbox=formula_box)
    ax.text(0.58, 0.82, "Known clean anatomy $v^{clean}_t$", ha="center", va="center", fontsize=10.6, color="#334155")
    ax.annotate("", xy=(0.30, 0.60), xytext=(0.19, 0.75), arrowprops=dict(arrowstyle="->", lw=2.0, color="#475569"))
    ax.annotate("", xy=(0.30, 0.48), xytext=(0.19, 0.34), arrowprops=dict(arrowstyle="->", lw=2.0, color="#475569"))
    ax.annotate("", xy=(0.61, 0.54), xytext=(0.52, 0.54), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2563eb"))
    ax.annotate("", xy=(0.84, 0.54), xytext=(0.80, 0.54), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2563eb"))
    ax.annotate("", xy=(0.60, 0.72), xytext=(0.60, 0.79), arrowprops=dict(arrowstyle="->", lw=1.8, color="#64748b"))
    ax.text(0.02, 0.04, "Known spatial footprint and known task time course give exact activation ground truth.", fontsize=10.3, color="#334155", ha="left")


def _story_activation_vmax(payload: dict) -> float:
    activation_4d = np.asarray(payload["activation_4d"], dtype=np.float32)
    positive = activation_4d[np.isfinite(activation_4d) & (activation_4d > 0)]
    if positive.size == 0:
        return 1.0
    return max(float(np.percentile(positive, 99.5)), 1e-4)


def _story_time_window_indices(story_points: list[dict], n_t: int, tr: float) -> tuple[int, int]:
    if not story_points or n_t <= 0:
        return 0, max(0, int(n_t) - 1)
    idxs = sorted(int(point["index"]) for point in story_points)
    pad = max(2, int(round(8.0 / max(float(tr), 1e-6))))
    lo = max(0, idxs[0] - pad)
    hi = min(int(n_t) - 1, idxs[-1] + pad)
    return lo, hi


def _plot_presentation_figure_a(out_root: Path, story_case: dict, activation_vmax: float, presentation_dir: Path) -> tuple[Path | None, list[dict]]:
    subject = str(story_case["subject"])
    payload = _load_presentation_payload(out_root, subject)
    full_tc = _load_full_activation_timecourse(out_root, subject)
    if payload is None or full_tc is None:
        return None, []
    preferred_peak_idx = int(story_case["time_index"])
    story_points = _choose_simple_story_timepoints(full_tc["h_full"], full_tc["time_seconds"], preferred_peak_idx)
    if not story_points:
        return None, []
    cluster = payload["cluster"]
    display_mask = payload["display_mask"]
    story_activation_vmax = _story_activation_vmax(payload)
    clean_reference = np.mean(payload["clean_4d"], axis=0).astype(np.float32)
    activation_spatial = np.asarray(payload["activation_spatial"], dtype=np.float32)
    slices = _select_cluster_slices(cluster, n_slices=3)
    crop_bbox = _cluster_focus_bbox_for_slices(cluster, display_mask, slices, padding=20, fallback_padding=8)
    fig = plt.figure(figsize=(15.6, 8.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.65], wspace=0.16)
    ax_time = fig.add_subplot(gs[0, 0])
    gs_slices = gs[0, 1].subgridspec(len(slices), len(story_points), hspace=0.06, wspace=0.05)
    time_axes = [[fig.add_subplot(gs_slices[r, c]) for c in range(len(story_points))] for r in range(len(slices))]

    ax_time.set_title("A. Activation time course around one representative task block", fontsize=13.8, loc="left", pad=10)
    window_lo, window_hi = _story_time_window_indices(story_points, len(full_tc["h_full"]), float(full_tc["tr"]))
    time_window = np.asarray(full_tc["time_seconds"][window_lo : window_hi + 1], dtype=np.float32)
    h_window = np.asarray(full_tc["h_full"][window_lo : window_hi + 1], dtype=np.float32)
    task_spans = _task_event_spans(full_tc["events_path"], full_tc.get("task_label_contains", "Task"))
    plotted_task_span = False
    for t0, t1 in task_spans:
        if t1 < float(time_window[0]) or t0 > float(time_window[-1]):
            continue
        ax_time.axvspan(t0, t1, color="#cbd5e1", alpha=0.35, lw=0.0, label=("Task block" if not plotted_task_span else None))
        plotted_task_span = True
    ax_time.plot(time_window, h_window, color="#1d4ed8", lw=3.0)
    marker_colors = ["#475569", "#0ea5e9", "#f59e0b", "#dc2626", "#16a34a"]
    for idx, point in enumerate(story_points):
        color = marker_colors[idx % len(marker_colors)]
        ax_time.axvline(float(point["time_seconds"]), color=color, lw=1.8, ls="--", alpha=0.9)
        ax_time.scatter([float(point["time_seconds"])], [float(point["h_value"])], s=82, color=color, zorder=4)
        y_offset = 0.07 if idx % 2 else -0.08
        y_text = float(np.clip(point["h_value"] + y_offset, 0.04, 1.08))
        ax_time.text(
            float(point["time_seconds"]),
            y_text,
            point["short_label"],
            ha="center",
            va=("bottom" if y_offset >= 0 else "top"),
            fontsize=10.2,
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc=color, ec="white", lw=0.8, alpha=0.95),
        )
    ax_time.set_xlim(float(time_window[0]), float(time_window[-1]))
    ax_time.set_xlabel(f"Time (s)    [TR = {full_tc['tr']:.1f} s]", fontsize=11.2)
    ax_time.set_ylabel("Relative activation amplitude", fontsize=11.2)
    ax_time.grid(alpha=0.25)
    ax_time.set_ylim(-0.02, max(1.08, float(np.max(h_window)) + 0.12))
    if plotted_task_span:
        ax_time.legend(loc="upper right", fontsize=9.2, frameon=True)
    ax_time.text(
        0.03,
        0.97,
        "Blue curve: canonical HRF-convolved block regressor.\nSelected timepoints are the slice columns on the right.",
        transform=ax_time.transAxes,
        ha="left",
        va="top",
        fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.75", alpha=0.93),
    )

    for row_idx, z in enumerate(slices):
        for col_idx, point in enumerate(story_points):
            ax = time_axes[row_idx][col_idx]
            display_mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
            clean_sl = masked_slice_for_display(clean_reference, display_mask, z, transpose=True, crop_bbox=crop_bbox)
            act_vol = activation_spatial * float(point["h_value"])
            act_sl = masked_slice_for_display(act_vol, display_mask, z, transpose=True, crop_bbox=crop_bbox)
            contour_sl = crop_to_bbox(np.asarray(cluster[:, :, z], dtype=np.float32).T, crop_bbox)
            _plot_positive_activation_panel(
                ax,
                clean_sl,
                act_sl,
                display_mask_sl,
                contour_sl,
                vmax=story_activation_vmax,
                title=(
                    f"{point['short_label']}: {point['phase_label']}\n"
                    f"{point['time_seconds']:.0f} s | h(t)={point['h_value']:.2f}"
                    if row_idx == 0
                    else None
                ),
            )
            if col_idx == 0:
                ax.set_ylabel(f"Slice {row_idx + 1}\naxial z={z}", fontsize=10.8)

    cax = fig.add_axes([0.94, 0.17, 0.016, 0.28])
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=0.0, vmax=story_activation_vmax))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"Activation-only field $A_t(x)$", fontsize=11.6)
    cb.ax.tick_params(labelsize=10.2)
    fig.text(0.63, 0.965, "B. Activation field on the same three axial slices over time", ha="center", va="top", fontsize=13.8)
    fig.suptitle(f"Representative subject: {subject}", fontsize=15.2, y=0.992)
    fig.tight_layout(rect=[0.0, 0.0, 0.93, 0.96])
    out_path = presentation_dir / "figureA_synthetic_activation_story.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=245)
    plt.close(fig)
    return out_path, story_points


def _plot_presentation_figure_b(out_root: Path, story_case: dict, activation_vmax: float, presentation_dir: Path) -> Path | None:
    subject = str(story_case["subject"])
    payload = _load_presentation_payload(out_root, subject)
    if payload is None:
        return None
    full_tc = _load_full_activation_timecourse(out_root, subject)
    cluster = payload["cluster"]
    display_mask = payload["display_mask"]
    sidecar = payload["sidecar"]
    clean_4d = payload["clean_4d"]
    true_4d = payload["true_4d"]
    activation_4d = payload["activation_4d"]
    corrupted_4d = payload["corrupted_4d"]
    pos = _time_index_position(sidecar, int(story_case["time_index"]))
    if pos is None:
        return None
    peak_time_seconds = float(story_case["time_index"]) * float(full_tc["tr"]) if full_tc is not None else float(story_case["time_index"])
    story_activation_vmax = _story_activation_vmax(payload)
    slices = _select_cluster_slices(cluster, n_slices=3)
    crop_bbox = _cluster_focus_bbox_for_slices(cluster, display_mask, slices, padding=20, fallback_padding=8)
    contour_panels = {int(z): crop_to_bbox(np.asarray(cluster[:, :, z], dtype=np.float32).T, crop_bbox) for z in slices}
    fig, axes = plt.subplots(len(slices), 4, figsize=(13.8, 10.2), squeeze=False)
    col_titles = [
        "Clean",
        "Activation only",
        "Truth",
        "Corrupted",
    ]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11.4)
    for row_idx, z in enumerate(slices):
        mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
        clean_sl = masked_slice_for_display(clean_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
        act_sl = masked_slice_for_display(activation_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
        true_sl = masked_slice_for_display(true_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
        corr_sl = masked_slice_for_display(corrupted_4d[pos], display_mask, z, transpose=True, crop_bbox=crop_bbox)
        contour_sl = contour_panels[int(z)]
        _plot_gray_panel_with_contour(axes[row_idx, 0], clean_sl, mask_sl, contour_sl)
        _plot_positive_activation_panel(axes[row_idx, 1], clean_sl, act_sl, mask_sl, contour_sl, vmax=story_activation_vmax)
        _plot_positive_activation_panel(axes[row_idx, 2], true_sl, act_sl, mask_sl, contour_sl, vmax=story_activation_vmax)
        _plot_gray_panel_with_contour(axes[row_idx, 3], corr_sl, mask_sl, contour_sl)
        axes[row_idx, 0].set_ylabel(f"Slice {row_idx + 1}\naxial z={z}", fontsize=10.8)

    cax = fig.add_axes([0.93, 0.22, 0.017, 0.56])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=0.0, vmax=story_activation_vmax)), cax=cax)
    cb.set_label(r"Activation-only amplitude $A_t(x)$", fontsize=11.2)
    cb.ax.tick_params(labelsize=10.0)
    fig.suptitle(
        f"Same subject and slices at one peak-activation timepoint ({subject}, {peak_time_seconds:.0f} s, h(t)={float(story_case['h_value']):.2f})",
        fontsize=15.2,
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 0.92, 0.96])
    out_path = presentation_dir / "figureB_clean_true_corrupted_story.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=245)
    plt.close(fig)
    return out_path


def _plot_presentation_method_figure(
    out_root: Path,
    case_info: dict,
    activation_vmax: float,
    beta_vmax: float,
    out_path: Path,
    *,
    supplementary: bool = False,
) -> Path | None:
    subject = str(case_info["subject"])
    time_index = int(case_info["time_index"])
    payload = _load_presentation_payload(out_root, subject)
    if payload is None:
        return None
    sidecar = payload["sidecar"]
    pos = _time_index_position(sidecar, time_index)
    if pos is None:
        return None
    cluster = payload["cluster"]
    display_mask = payload["display_mask"]
    clean_4d = payload["clean_4d"]
    true_4d = payload["true_4d"]
    activation_4d = payload["activation_4d"]
    corrupted_4d = payload["corrupted_4d"]
    slices = _select_cluster_slices(cluster, n_slices=3)
    crop_bbox = _display_bbox_for_slices(display_mask, slices, padding=10)
    mask_m = _mask_montage(display_mask, slices, crop_bbox)
    cluster_m = _cluster_montage(cluster, slices, crop_bbox)
    zoom_bbox = display_slice_bbox(cluster_m > 0.5, padding=18, transpose=False)
    clean_m = _slice_montage(clean_4d[pos], display_mask, slices, crop_bbox)
    true_overlay_m = _slice_montage(activation_4d[pos], display_mask, slices, crop_bbox)
    true_m = _slice_montage(true_4d[pos], display_mask, slices, crop_bbox)
    beta_true = activation_beta_maps(true_4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_true"]
    beta_true_m = _slice_montage(beta_true, display_mask, slices, crop_bbox)

    methods = [
        "true",
        "corrupted",
        "oracle_motion",
        "baseline_mcica",
        "adaptive_static",
        "adaptive_direct_refine",
        "adaptive_hybrid",
        "fsl_mcflirt",
    ]
    title_suffix = case_info["motion_label"].replace("_", " ")
    fig, axes = plt.subplots(3, len(methods), figsize=(3.15 * len(methods), 10.8), squeeze=False)
    for col_idx, method in enumerate(methods):
        if method == "true":
            anatomy_m = true_m
            overlay_m = true_overlay_m
            beta_m = beta_true_m
        elif method == "corrupted":
            anatomy_m = _slice_montage(corrupted_4d[pos], display_mask, slices, crop_bbox)
            overlay_m = _slice_montage(corrupted_4d[pos] - clean_4d[pos], display_mask, slices, crop_bbox)
            beta_hat = activation_beta_maps(corrupted_4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_hat"]
            beta_m = _slice_montage(beta_hat, display_mask, slices, crop_bbox)
        else:
            vol_path = out_root / "corrected_outputs" / f"{subject}_{method}.nii.gz"
            if not vol_path.exists():
                anatomy_m = clean_m
                overlay_m = np.zeros_like(clean_m, dtype=np.float32)
                beta_m = np.zeros_like(clean_m, dtype=np.float32)
            else:
                vol4d = _load_4d_txyz(vol_path)
                anatomy_m = _slice_montage(vol4d[pos], display_mask, slices, crop_bbox)
                overlay_m = _slice_montage(vol4d[pos] - clean_4d[pos], display_mask, slices, crop_bbox)
                beta_hat = activation_beta_maps(vol4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32))["beta_hat"]
                beta_m = _slice_montage(beta_hat, display_mask, slices, crop_bbox)
        _plot_overlay_panel(
            axes[0, col_idx],
            clean_m if method == "true" else anatomy_m,
            overlay_m,
            mask_m,
            cluster_m,
            vmax=activation_vmax,
            title=_presentation_method_title(method),
        )
        _plot_overlay_panel(
            axes[1, col_idx],
            clean_m,
            beta_m,
            mask_m,
            cluster_m,
            vmax=beta_vmax,
        )
        _plot_overlay_panel(
            axes[2, col_idx],
            clean_m if method == "true" else anatomy_m,
            overlay_m,
            mask_m,
            cluster_m,
            vmax=activation_vmax,
            zoom_bbox=zoom_bbox,
        )

    axes[0, 0].set_ylabel(r"C1. Recovered activation $\hat a_t$", fontsize=10.8)
    axes[1, 0].set_ylabel(r"C2. Recovered beta map $\hat\beta_A$", fontsize=10.8)
    axes[2, 0].set_ylabel("C3. Zoom on cluster", fontsize=10.8)
    cax1 = fig.add_axes([0.93, 0.57, 0.014, 0.24])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(vmin=-activation_vmax, vmax=activation_vmax)), cax=cax1)
    cb1.set_label(r"Recovered activation $\hat a_t$", fontsize=10.6)
    cb1.ax.tick_params(labelsize=9.2)
    cax2 = fig.add_axes([0.93, 0.26, 0.014, 0.24])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(vmin=-beta_vmax, vmax=beta_vmax)), cax=cax2)
    cb2.set_label(r"Recovered beta map $\hat\beta_A(x)$", fontsize=10.6)
    cb2.ax.tick_params(labelsize=9.2)
    fig.suptitle(
        (
            "Supplementary method comparison: "
            if supplementary
            else "Which methods preserve activation while removing motion? "
        )
        + f"{subject} at tp{time_index:03d} ({title_suffix}, h={case_info['h_value']:.2f})",
        fontsize=15.6,
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 0.92, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=245)
    plt.close(fig)
    return out_path


def _plot_storyboard_figure(out_root: Path, case_info: dict, activation_vmax: float, presentation_dir: Path) -> Path | None:
    subject = str(case_info["subject"])
    time_index = int(case_info["time_index"])
    payload = _load_presentation_payload(out_root, subject)
    if payload is None:
        return None
    sidecar = payload["sidecar"]
    pos = _time_index_position(sidecar, time_index)
    if pos is None:
        return None
    cluster = payload["cluster"]
    display_mask = payload["display_mask"]
    clean_4d = payload["clean_4d"]
    true_4d = payload["true_4d"]
    activation_4d = payload["activation_4d"]
    corrupted_4d = payload["corrupted_4d"]
    slices = _select_cluster_slices(cluster, n_slices=3)
    crop_bbox = _display_bbox_for_slices(display_mask, slices, padding=10)
    mask_m = _mask_montage(display_mask, slices, crop_bbox)
    cluster_m = _cluster_montage(cluster, slices, crop_bbox)
    zoom_bbox = display_slice_bbox(cluster_m > 0.5, padding=18, transpose=False)
    clean_m = _slice_montage(clean_4d[pos], display_mask, slices, crop_bbox)
    true_m = _slice_montage(true_4d[pos], display_mask, slices, crop_bbox)
    act_m = _slice_montage(activation_4d[pos], display_mask, slices, crop_bbox)
    methods = [
        ("clean", clean_m, np.zeros_like(clean_m, dtype=np.float32)),
        ("activation_only", clean_m, act_m),
        ("true", true_m, act_m),
        ("corrupted", _slice_montage(corrupted_4d[pos], display_mask, slices, crop_bbox), _slice_montage(corrupted_4d[pos] - clean_4d[pos], display_mask, slices, crop_bbox)),
    ]
    for method in ["oracle_motion", "adaptive_direct_refine", "adaptive_iterative"]:
        vol_path = out_root / "corrected_outputs" / f"{subject}_{method}.nii.gz"
        if not vol_path.exists():
            continue
        vol4d = _load_4d_txyz(vol_path)
        methods.append(
            (
                method,
                _slice_montage(vol4d[pos], display_mask, slices, crop_bbox),
                _slice_montage(vol4d[pos] - clean_4d[pos], display_mask, slices, crop_bbox),
            )
        )
    title_map = {
        "clean": "Clean",
        "activation_only": "Activation only",
        "true": "Truth",
        "corrupted": "Corrupted",
        "oracle_motion": "Oracle",
        "adaptive_direct_refine": "Best practical\n(direct refine)",
        "adaptive_iterative": "Weak example\n(iterative)",
    }
    fig, axes = plt.subplots(2, len(methods), figsize=(2.95 * len(methods), 6.8), squeeze=False)
    for col_idx, (method, anatomy_m, overlay_m) in enumerate(methods):
        _plot_overlay_panel(
            axes[0, col_idx],
            clean_m if method in {"clean", "activation_only", "true"} else anatomy_m,
            overlay_m,
            mask_m,
            cluster_m,
            vmax=activation_vmax,
            title=title_map.get(method, _presentation_method_title(method)),
        )
        _plot_overlay_panel(
            axes[1, col_idx],
            clean_m if method in {"clean", "activation_only", "true"} else anatomy_m,
            overlay_m,
            mask_m,
            cluster_m,
            vmax=activation_vmax,
            zoom_bbox=zoom_bbox,
        )
    axes[0, 0].set_ylabel("Whole-brain view", fontsize=10.6)
    axes[1, 0].set_ylabel("Zoom on cluster", fontsize=10.6)
    inset = fig.add_axes([0.75, 0.74, 0.18, 0.18])
    time_indices = np.asarray(sidecar.get("time_indices", []), dtype=np.int32)
    h_vals = np.asarray(sidecar.get("h", []), dtype=np.float32)
    inset.plot(time_indices, h_vals, color="#1d4ed8", lw=2.0, marker="o", ms=4.0)
    inset.scatter([time_index], [float(case_info["h_value"])], color="#dc2626", s=48, zorder=4)
    inset.axvline(time_index, color="#dc2626", ls="--", lw=1.4)
    inset.set_title("HRF / task time course", fontsize=9.2)
    inset.set_xlabel("Frame", fontsize=8.2)
    inset.set_ylabel("Amp.", fontsize=8.2)
    inset.tick_params(labelsize=7.8)
    inset.grid(alpha=0.25)
    cax = fig.add_axes([0.94, 0.20, 0.014, 0.54])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="RdYlBu_r", norm=plt.Normalize(vmin=-activation_vmax, vmax=activation_vmax)), cax=cax)
    cb.set_label(r"Activation overlay / recovered $\hat a_t$", fontsize=10.2)
    cb.ax.tick_params(labelsize=9.0)
    fig.suptitle(f"Storyboard: activation induction, motion corruption, and method preservation ({subject}, tp{time_index:03d})", fontsize=15.0, y=0.992)
    fig.tight_layout(rect=[0.0, 0.0, 0.93, 0.97])
    out_path = presentation_dir / "storyboard_activation_motion_methods.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=245)
    plt.close(fig)
    return out_path


def _plot_presentation_figures(summary: dict, out_root: Path, made: list[Path]) -> list[dict]:
    cases = _choose_representative_activation_cases(out_root)
    if not cases:
        return []
    case_by_label = {str(case.get("motion_label", "")): case for case in cases}
    story_case = case_by_label.get("medium_motion") or case_by_label.get("low_motion") or cases[0]
    unique_cases = [story_case]

    activation_samples: list[np.ndarray] = []
    beta_samples: list[np.ndarray] = []
    for case in unique_cases:
        payload = _load_presentation_payload(out_root, str(case["subject"]))
        if payload is None:
            continue
        pos = _time_index_position(payload["sidecar"], int(case["time_index"]))
        if pos is None:
            continue
        display_mask = payload["display_mask"]
        clean_4d = payload["clean_4d"]
        true_4d = payload["true_4d"]
        activation_4d = payload["activation_4d"]
        activation_samples.append(payload["activation_spatial"][display_mask])
        activation_samples.append(activation_4d[pos][display_mask])
        beta_true = activation_beta_maps(true_4d, clean_4d, activation_4d, np.asarray(payload["sidecar"].get("h", []), dtype=np.float32))["beta_true"]
        beta_samples.append(beta_true[display_mask])
        for method in ["corrupted", "oracle_motion", "baseline_mcica", "adaptive_static", "adaptive_direct_refine", "adaptive_hybrid", "adaptive_iterative", "fsl_mcflirt"]:
            if method == "corrupted":
                vol4d = payload["corrupted_4d"]
            else:
                vol_path = out_root / "corrected_outputs" / f"{case['subject']}_{method}.nii.gz"
                if not vol_path.exists():
                    continue
                vol4d = _load_4d_txyz(vol_path)
            activation_samples.append((vol4d[pos] - clean_4d[pos])[display_mask])
            beta_hat = activation_beta_maps(vol4d, clean_4d, activation_4d, np.asarray(payload["sidecar"].get("h", []), dtype=np.float32))["beta_hat"]
            beta_samples.append(beta_hat[display_mask])

    if not activation_samples:
        return []
    activation_vmax = max(float(np.percentile(np.abs(np.concatenate(activation_samples)), 99.0)), 1e-4)
    presentation_dir = out_root / "figures" / "presentation"
    presentation_dir.mkdir(parents=True, exist_ok=True)
    for stale in presentation_dir.glob("figureC_method_preservation*.png"):
        stale.unlink()
    storyboard = presentation_dir / "storyboard_activation_motion_methods.png"
    if storyboard.exists():
        storyboard.unlink()
    written: list[dict] = []

    fig_a_path, story_points = _plot_presentation_figure_a(out_root, story_case, activation_vmax, presentation_dir)
    if fig_a_path is not None:
        made.append(fig_a_path)
        written.append({"kind": "figureA", "path": str(fig_a_path), "subject": story_case["subject"]})
    fig_b_path = _plot_presentation_figure_b(out_root, story_case, activation_vmax, presentation_dir)
    if fig_b_path is not None:
        made.append(fig_b_path)
        written.append({"kind": "figureB", "path": str(fig_b_path), "subject": story_case["subject"]})
    return written


def _build_v2_report_visual_figures(summary: dict, out_root: Path, fig_dir: Path, made: list[Path]) -> None:
    summary["presentation_figures"] = _plot_presentation_figures(summary, out_root, made)
    _plot_subject_method_heatmap(
        out_root / "metrics" / "case_metrics.csv",
        "ssim",
        "Masked SSIM",
        fig_dir / "subject_method_ssim_heatmap_v2.png",
        made,
    )
    _plot_subject_method_heatmap(
        out_root / "metrics" / "case_metrics.csv",
        "psnr",
        "Masked PSNR",
        fig_dir / "subject_method_psnr_heatmap_v2.png",
        made,
    )
    _plot_subject_method_heatmap(
        out_root / "metrics" / "activation_preservation_summary.csv",
        "activation_map_corr",
        "Activation beta-map correlation",
        fig_dir / "subject_method_activation_corr_heatmap_v2.png",
        made,
    )
    _plot_subject_method_heatmap(
        out_root / "metrics" / "activation_preservation_summary.csv",
        "beta_attenuation",
        "Activation beta attenuation",
        fig_dir / "subject_method_beta_attenuation_heatmap_v2.png",
        made,
    )
    if _plot_v2_motion_intuition(summary, out_root, fig_dir / "figure03_v2_synthetic_motion_intuition.png"):
        made.append(fig_dir / "figure03_v2_synthetic_motion_intuition.png")
    if _plot_v2_residual_grid(summary, out_root, fig_dir / "figure07_v2_residual_grid.png"):
        made.append(fig_dir / "figure07_v2_residual_grid.png")
    if _plot_v2_slice_comparison(summary, out_root, fig_dir / "figure20_v2_representative_slice_comparison.png"):
        made.append(fig_dir / "figure20_v2_representative_slice_comparison.png")
    summary["activation_visualization_cases"] = _plot_activation_visualization_figures(summary, out_root, made)


def _plot_subject_method_heatmap(csv_path: Path, metric: str, title: str, out_path: Path, made: list[Path]) -> None:
    rows = _read_csv_dicts(csv_path)
    if not rows:
        return
    subjects = sorted({str(r.get("subject", "")) for r in rows if r.get("subject")})
    methods = [m for m in REPORT_METHOD_ORDER if any(str(r.get("method", "")) == m for r in rows)]
    if not subjects or not methods:
        return
    mat = np.full((len(subjects), len(methods)), np.nan, dtype=np.float32)
    for i, subject in enumerate(subjects):
        for j, method in enumerate(methods):
            vals = [_float_or_nan(r.get(metric)) for r in rows if str(r.get("subject", "")) == subject and str(r.get("method", "")) == method]
            vals = [v for v in vals if np.isfinite(v)]
            if vals:
                mat[i, j] = float(np.mean(vals))
    if not np.any(np.isfinite(mat)):
        return
    fig, ax = plt.subplots(figsize=(max(9.0, 0.78 * len(methods)), max(4.5, 0.42 * len(subjects))))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(subjects)))
    ax.set_yticklabels(subjects, fontsize=8)
    ax.set_title(title)
    metric_label_map = {"ssim": "Masked SSIM", "psnr": "Masked PSNR (dB)", "activation_map_corr": r"Whole-mask ρ$_\Omega$ correlation", "beta_attenuation": r"$\mathrm{Atten}_C$ (cluster amplitude ratio)"}
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(metric_label_map.get(metric, metric.replace("_", " ")))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=6.6, color="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    made.append(out_path)


def _plot_v2_motion_intuition(summary: dict, out_root: Path, out_path: Path) -> bool:
    subject = _choose_report_subject(summary, out_root)
    if not subject:
        return False
    paths = _subject_payload_paths(out_root, subject)
    if not paths["clean"].exists() or not paths["sidecar"].exists() or not paths["mask"].exists():
        return False
    clean_4d = _load_4d_txyz(paths["clean"])
    mask = _load_bool_mask(paths["mask"])
    if mask is None:
        return False
    display_mask = _display_mask_from_analysis(mask)
    sidecar = json.loads(paths["sidecar"].read_text())
    ti = _choose_activation_time(sidecar, clean_4d.shape[0])
    clean = clean_4d[ti]
    z = int(clean.shape[2] // 2)
    crop_bbox = _display_bbox_for_slices(display_mask, z, padding=10)
    display_mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
    base_raw = masked_slice_for_display(clean, display_mask, z, transpose=True, crop_bbox=crop_bbox)
    base = _norm2d_masked(base_raw, display_mask_sl, lo_pct=1.0, hi_pct=99.5)
    motions = [
        ("Translation", np.array([2.0, -1.2, 0.6, 0.0, 0.0, 0.0], dtype=np.float32)),
        ("Rotation", np.array([0.0, 0.0, 0.0, 1.5, -2.0, 1.0], dtype=np.float32)),
        ("Combined", np.array([1.3, -0.9, 0.4, 1.2, -1.0, 1.8], dtype=np.float32)),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(13.8, 9.2))
    for i, (name, p) in enumerate(motions):
        corr = apply_transform_from_array(clean, p, order=3)
        corr_sl_raw = masked_slice_for_display(corr, display_mask, z, transpose=True, crop_bbox=crop_bbox)
        corr_sl = _norm2d_masked(corr_sl_raw, display_mask_sl, lo_pct=1.0, hi_pct=99.5)
        diff_abs = np.abs(corr_sl - base)
        diff_abs[~display_mask_sl] = 0.0
        diff_signed = corr_sl - base
        diff_signed[~display_mask_sl] = 0.0
        den = float(np.percentile(np.abs(diff_signed[display_mask_sl]), 99.0)) if np.any(display_mask_sl) else 1e-6
        alpha = np.clip(np.abs(diff_signed) / (den + 1e-6), 0.0, 0.92)
        alpha[~display_mask_sl] = 0.0
        axes[i, 0].imshow(base, cmap="gray", vmin=0, vmax=1, origin="lower")
        axes[i, 1].imshow(corr_sl, cmap="gray", vmin=0, vmax=1, origin="lower")
        axes[i, 2].imshow(diff_abs, cmap="magma", origin="lower")
        axes[i, 3].imshow(base, cmap="gray", vmin=0, vmax=1, origin="lower")
        axes[i, 3].imshow(diff_signed, cmap="coolwarm", alpha=alpha, origin="lower", vmin=-0.35, vmax=0.35)
        axes[i, 0].set_ylabel(name, fontsize=10.2)
        for j, title in enumerate(["Clean", "Corrupted", "|Corrupted-Clean|", "Signed mismatch overlay"]):
            axes[i, j].set_title(title, fontsize=10.0)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 3].text(
            0.02,
            0.98,
            f"params=[{p[0]:+.1f},{p[1]:+.1f},{p[2]:+.1f},{p[3]:+.1f},{p[4]:+.1f},{p[5]:+.1f}]",
            transform=axes[i, 3].transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            color="white",
            bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=2.0),
        )
    fig.suptitle("Synthetic motion intuition in Step 2: mismatch patterns before correction", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=230)
    plt.close(fig)
    return True


def _plot_v2_residual_grid(summary: dict, out_root: Path, out_path: Path) -> bool:
    subject = _choose_report_subject(summary, out_root)
    if not subject:
        return False
    paths = _subject_payload_paths(out_root, subject)
    if not paths["true"].exists() or not paths["corrupted"].exists() or not paths["sidecar"].exists() or not paths["mask"].exists():
        return False
    true_4d = _load_4d_txyz(paths["true"])
    mask = _load_bool_mask(paths["mask"])
    if mask is None:
        return False
    display_mask = _display_mask_from_analysis(mask)
    sidecar = json.loads(paths["sidecar"].read_text())
    norms = _motion_norms(sidecar, true_4d.shape[0])
    picks = np.unique(np.asarray([int(np.argmin(norms)), int(np.argsort(norms)[len(norms) // 2]), int(np.argmax(norms))], dtype=int))
    if picks.size < 3:
        picks = np.arange(min(3, true_4d.shape[0]), dtype=int)
    methods = [m for m in ["corrupted", "baseline_mcica", "amortized_expanded", "flow_mcica", "adaptive_static", "adaptive_direct_refine", "adaptive_hybrid", "fsl_mcflirt"] if (out_root / "corrected_outputs" / f"{subject}_{m}.nii.gz").exists()]
    if not methods:
        return False
    vols = {m: _load_4d_txyz(out_root / "corrected_outputs" / f"{subject}_{m}.nii.gz") for m in methods}
    metric_lookup = _case_metric_lookup(out_root)
    z = int(true_4d.shape[3] // 2)
    crop_bbox = _display_bbox_for_slices(display_mask, z, padding=10)
    err_samples = []
    for ti in picks:
        display_mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
        true_sl = _norm2d_masked(masked_slice_for_display(true_4d[ti], display_mask, z, transpose=True, crop_bbox=crop_bbox), display_mask_sl, lo_pct=1.0, hi_pct=99.5)
        for m in methods:
            method_sl = _norm2d_masked(masked_slice_for_display(vols[m][ti], display_mask, z, transpose=True, crop_bbox=crop_bbox), display_mask_sl, lo_pct=1.0, hi_pct=99.5)
            err = np.abs(method_sl - true_sl)
            err[~display_mask_sl] = 0.0
            err_samples.append(err[display_mask_sl].reshape(-1))
    vmax = float(np.percentile(np.concatenate(err_samples), 99.0)) if err_samples else 0.2
    fig, axes = plt.subplots(len(picks), len(methods), figsize=(2.45 * len(methods), 2.8 * len(picks)))
    if len(picks) == 1:
        axes = np.expand_dims(axes, axis=0)
    labels = ["Low motion", "Medium motion", "High motion"]
    for i, ti in enumerate(picks):
        true_sl = masked_slice_for_display(true_4d[ti], display_mask, z, transpose=True, crop_bbox=crop_bbox)
        display_mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
        for j, m in enumerate(methods):
            ax = axes[i, j]
            method_sl = masked_slice_for_display(vols[m][ti], display_mask, z, transpose=True, crop_bbox=crop_bbox)
            _draw_residual_overlay(ax, true_sl, method_sl, display_mask_sl, vmax)
            row = metric_lookup.get((subject, int(sidecar.get("time_indices", list(range(true_4d.shape[0])))[ti]), m), {})
            ssim = _float_or_nan(row.get("ssim"))
            psnr_v = _float_or_nan(row.get("psnr"))
            ax.text(
                0.02,
                0.98,
                f"SSIM {ssim:.3f}\nPSNR {psnr_v:.2f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7.2,
                color="white",
                bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.6),
            )
            if i == 0:
                ax.set_title(METHOD_LABELS.get(m, m), fontsize=8.8)
            if j == 0:
                ax.set_ylabel(f"{labels[min(i, 2)]}\ncase {ti}, motion score {norms[ti]:.2f}", fontsize=8.8)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Residual left after correction: true anatomy underlay, |method - true| color overlay", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=230)
    plt.close(fig)
    return True


def _plot_v2_slice_comparison(summary: dict, out_root: Path, out_path: Path) -> bool:
    subject = _choose_report_subject(summary, out_root)
    if not subject:
        return False
    paths = _subject_payload_paths(out_root, subject)
    if not paths["true"].exists() or not paths["sidecar"].exists() or not paths["mask"].exists():
        return False
    true_4d = _load_4d_txyz(paths["true"])
    mask = _load_bool_mask(paths["mask"])
    if mask is None:
        return False
    display_mask = _display_mask_from_analysis(mask)
    sidecar = json.loads(paths["sidecar"].read_text())
    norms = _motion_norms(sidecar, true_4d.shape[0])
    ti = int(np.argmax(norms))
    methods = ["true", "corrupted", "baseline_mcica", "amortized_expanded", "flow_mcica", "adaptive_static", "adaptive_direct_refine", "adaptive_hybrid", "fsl_mcflirt"]
    vols: dict[str, np.ndarray] = {"true": true_4d}
    for m in methods[1:]:
        p = out_root / "corrected_outputs" / f"{subject}_{m}.nii.gz"
        if p.exists():
            vols[m] = _load_4d_txyz(p)
    methods = [m for m in methods if m in vols]
    if len(methods) < 3:
        return False
    cluster = _load_cluster_mask(paths["cluster"])
    metric_lookup = _case_metric_lookup(out_root)
    act_lookup = _activation_metric_lookup(out_root)
    zs = [int(true_4d.shape[3] * 0.35), int(true_4d.shape[3] * 0.50), int(true_4d.shape[3] * 0.65)]
    crop_bbox = _display_bbox_for_slices(display_mask, zs, padding=10)
    fig, axes = plt.subplots(len(zs), len(methods), figsize=(2.25 * len(methods), 2.65 * len(zs)))
    for i, z in enumerate(zs):
        display_mask_sl = _display_mask_slice(display_mask, z, crop_bbox)
        for j, m in enumerate(methods):
            ax = axes[i, j]
            sl = _norm2d_masked(
                masked_slice_for_display(vols[m][ti], display_mask, z, transpose=True, crop_bbox=crop_bbox),
                display_mask_sl,
                lo_pct=1.0,
                hi_pct=99.5,
            )
            ax.imshow(sl, cmap="gray", vmin=0.0, vmax=1.0, origin="lower")
            _draw_activation_contour(ax, cluster, z, crop_bbox=crop_bbox)
            if i == 0:
                if m == "true":
                    title = "Activation truth"
                else:
                    row = metric_lookup.get((subject, int(sidecar.get("time_indices", list(range(true_4d.shape[0])))[ti]), m), {})
                    act = act_lookup.get((subject, m), {})
                    title = f"{METHOD_LABELS.get(m, m)}\nSSIM {_float_or_nan(row.get('ssim')):.3f} | beta {_float_or_nan(act.get('beta_attenuation')):.2f}"
                ax.set_title(title, fontsize=8.4)
            if j == 0:
                ax.set_ylabel(f"Axial z={z}", fontsize=9.0)
            ax.set_xticks([])
            ax.set_yticks([])
    ref_idx = sidecar.get("reference_indices", [])
    fig.suptitle(
        f"Representative slice comparison for {subject}; yellow contour is true activation cluster; case index={ti}",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=230)
    plt.close(fig)
    return True


def _select_report_figures(out_root: Path, max_figures: int = 100) -> list[tuple[str, str]]:
    # Keep summary visuals first; include per-subject variance scatter before other diagnostics
    # so truncated runs still retain the scientifically critical trade-off plots. A previous
    # default cap of twelve dropped every file after the curated report_summary set.
    preferred = [
        "figures/presentation/figureA_synthetic_activation_story.png",
        "figures/presentation/figureB_clean_true_corrupted_story.png",
        "figures/methodology_v3/figure_v3_activation_timecourse_and_slices.png",
        "figures/methodology_v3/figure_v3_clean_true_corrupt_grid.png",
        "figures/methodology_v3/figure_v3_oracle_residual_diagnostic.png",
        "figures/report_summary/figure03_v2_synthetic_motion_intuition.png",
        "figures/report_summary/figure07_v2_residual_grid.png",
        "figures/report_summary/figure20_v2_representative_slice_comparison.png",
        "figures/report_summary/subject_method_ssim_heatmap_v2.png",
        "figures/report_summary/subject_method_psnr_heatmap_v2.png",
        "figures/report_summary/subject_method_activation_corr_heatmap_v2.png",
        "figures/report_summary/subject_method_beta_attenuation_heatmap_v2.png",
        "figures/report_summary/motion_activation_tradeoff_scatter.png",
        "figures/report_summary/activation_washing_scatter.png",
        "figures/report_summary/v1_v2_ssim_comparison.png",
        "figures/report_summary/motion_ssim_summary.png",
        "figures/report_summary/activation_beta_attenuation_summary.png",
        "figures/expanded/fig_fc_all_methods_overlay.png",
        "figures/expanded/fig_fc_group_level.png",
        "figures/expanded/fig_mae_aggregate_bar.png",
        "figures/expanded/fig_motion_stratified.png",
        "figures/expanded/fig_signed_residuals.png",
        "figures/expanded/fig_pareto_ssim_runtime.png",
        "figures/expanded/fig_pareto_rhoC_runtime.png",
        "figures/expanded/fig13b_ssim_vs_rhoC_bootstrap.png",
        "figures/expanded/fig14b_washing_leakage_bootstrap.png",
        "figures/expanded/fig_multicriteria_ranking.png",
        "figures/expanded/mi_over_time_mean_sem.png",
        "figures/expanded/mean_pairwise_mi_v6.png",
        "figures/expanded/motion_trace_sub-xp101_v6.png",
        "figures/expanded/mae_vs_interpolation_floor_scatter_v6.png",
        "figures/expanded/mae_ratio_to_oracle_floor_v6.png",
        "figures/expanded/distance_binned_fc_v6.png",
        "figures/expanded/subject_qc_violins_v6.png",
        "figures/expanded/convergence_baseline_mcica_v6.png",
        "figures/expanded/convergence_adaptive_iterative_v6.png",
        "figures/expanded/convergence_adaptive_direct_v6.png",
        "figures/expanded/objective_failure_flags_v6.png",
        "figures/expanded/reference_count_sweep_v6.png",
        "figures/expanded/adaptive_direct_v2_tradeoff.png",
        "figures/expanded/adaptive_direct_v2_beta_maps.png",
        "figures/expanded/adaptive_iterative_v2_ancestry.png",
        "figures/expanded/high_motion_stress_v6.png",
        "figures/activation_visualization/*.png",
        "figures/beta_map_visualization/*.png",
        "figures/variance_scatter/*.png",
        "figures/mask_diagnostics/*.png",
        "figures/adaptive_iterative_diagnostics/*.png",
    ]
    caption_map = {
        "figures/presentation/figureA_synthetic_activation_story.png": "\\textbf{Simple visual explanation of the imposed activation.} Left: a local view of the canonical HRF-convolved task regressor $h(t)$ for one representative task block, shown in seconds with selected timepoints $t_0$--$t_4$ marked; grey shading shows the underlying task block. Right: the activation-only field $A_t(x)=h(t)A(x)$ overlaid on the same three axial slices of one representative subject at those timepoints. The yellow contour marks the true activation cluster. The figure shows how the imposed activation starts at baseline, rises, peaks, and then falls.",
        "figures/presentation/figureB_clean_true_corrupted_story.png": "\\textbf{Clean anatomy, activation-only field, activation-containing truth, and motion-corrupted image at one representative peak-activation timepoint.} The same three slices are shown for the clean baseline image $v^{clean}_t$, the activation-only field $A_t(x)$, the activation-containing truth $v^{true}_t=v^{clean}_t+A_t$, and the motion-corrupted image $v^{corr}_t$. This figure separates activation induction from the additional effect of rigid motion corruption.",
        "figures/methodology_v3/figure_v3_activation_timecourse_and_slices.png": "\\textbf{Improvement v3 activation story (large format).} Full-run normalized task regressor $h(t)$ in seconds with vertical markers for subsampled benchmark frames used as columns. Rows show three axial slices through the cluster with $|A_t|$ overlaid; yellow contour is $C$.",
        "figures/methodology_v3/figure_v3_clean_true_corrupt_grid.png": "\\textbf{Clean, activation-only, true, corrupted, and difference panels.} Peak-$h$ frame; columns are $v^{clean}$, $A_t$, $v^{true}$, $v^{corr}$, $v^{true}-v^{clean}$, and $v^{corr}-v^{true}$.",
        "figures/methodology_v3/figure_v3_oracle_residual_diagnostic.png": "\\textbf{Oracle inverse residual diagnostic.} Clean, $A_t$, truth, corruption, oracle, residuals, recovered activation, and reference $A_t$ on a mid-axial slice; suptitle lists SSIM/MSE and aggregate oracle activation metrics.",
        "figures/presentation/figureC_method_preservation_medium_motion.png": "\\textbf{Which methods preserve activation while removing motion?} Presentation-style comparison at a representative medium-motion peak-activation case. Row C1 overlays the recovered activation component $\\hat a_t=\\hat v_t-v^{clean}_t$ on anatomy, Row C2 shows the recovered beta map $\\hat\\beta_A$, and Row C3 zooms into the activation cluster. Good preservation appears as strong overlap and similar intensity inside the contour; washing appears as reduced in-contour signal; shifting appears as displaced peaks; false activation appears outside the contour.",
        "figures/presentation/storyboard_activation_motion_methods.png": "\\textbf{Slide-friendly storyboard summary.} Compact visual summary of clean anatomy, synthetic activation, activation-containing truth, motion corruption, oracle correction, a strong practical method, and a weaker comparison method at a peak-activation timepoint. The inset shows the task / HRF time course used to generate the activation field.",
        "figures/report_summary/figure03_v2_synthetic_motion_intuition.png": "\\textbf{Rigid-motion intuition figure.} Each row contrasts clean anatomy, corrupted anatomy, absolute mismatch $|T(v^{clean})-v^{clean}|$, and signed overlay before any MCICA/FSL correction. For visual clarity these panels use the brain-only display mask, so extracranial voxels are rendered black while the geometry remains unchanged.",
        "figures/report_summary/figure07_v2_residual_grid.png": "\\textbf{Residual diagnostic grid.} True activation-bearing volume is grayscale underlay; colour encodes $| \\hat{v} - v^{truth}| $ after correction for curated motion categories (columns are algorithms). All panels are rendered with the brain-only display mask, so residuals are shown only inside brain tissue.",
        "figures/report_summary/figure20_v2_representative_slice_comparison.png": "\\textbf{Axial anatomical carousel.} Yellow contour marks the implanted cluster; grayscale anatomy is shown brain-only using the display mask so extracranial halo does not distract from motion-correction and activation-preservation comparisons.",
        "figures/report_summary/subject_method_ssim_heatmap_v2.png": "\\textbf{Subject--method masked SSIM.} Rows index participants, columns index algorithms; brighter cells imply higher similarity to simulator truth inside brain mask $\\Omega$. Use to detect outliers rather than microscopic ordering.",
        "figures/report_summary/subject_method_psnr_heatmap_v2.png": "\\textbf{Subject--method masked PSNR.} Highlights decibel-scale reconstruction energy; orthogonal to leakage diagnostics but complementary for assessing gross fidelity.",
        "figures/report_summary/subject_method_activation_corr_heatmap_v2.png": "\\textbf{Whole-mask $\\rho_\\Omega$ correlation of regression betas.} Higher cells indicate voxelwise $\\hat{\\beta}_A(x)$ morphology closer to implanted $\\beta^{true}(x)$; compare with $\\rho_C$ columns in Activation table.",
        "figures/report_summary/subject_method_beta_attenuation_heatmap_v2.png": "\\textbf{Cluster beta attenuation $\\mathrm{Atten}_C$.} Values $\\approx 1$ preserve mean cluster amplitude; $>1$ amplification; $<1$ washing. May disagree with $\\rho_\\Omega$ when false $\\hat{\\beta}$ appears outside cluster.",
        "figures/report_summary/motion_activation_tradeoff_scatter.png": "\\textbf{Motion fidelity vs activation-map recovery scatter.} $x$ is masked SSIM versus the activation-containing truth $v^{true}$, so moving right means better motion/anatomical fidelity. $y$ is whole-brain beta-map correlation $\\rho_\\beta$, so moving up means the recovered activation map better matches the true imposed spatial pattern. The desirable region is top-right. High-$x$/low-$y$ methods correct motion but distort the activation map; low-$x$/high-$y$ methods partly preserve activation structure while leaving anatomy poorly corrected; bottom-left is poor on both axes.",
        "figures/report_summary/activation_washing_scatter.png": "\\textbf{Activation amplitude preservation vs false outside-cluster activation.} $x$ is false activation outside the true cluster (lower is better) and $y$ is cluster beta attenuation $\\mathrm{Atten}_C$ (values near 1 preserve amplitude, below 1 indicate washing, above 1 indicate amplification). The ideal region is upper-left: preserve the true cluster while minimizing task-like activation outside it.",
        "figures/report_summary/v1_v2_ssim_comparison.png": "\\textbf{Version~1 vs Step~2 SSIM juxtaposition.} Grey bars recount historical inactive-benchmark scores; teal bars denote current activation-bearing simulation--not intended for apples-to-pears superiority claims absent matched noise models.",
        "figures/report_summary/motion_ssim_summary.png": "\\textbf{Mean masked SSIM by method.} Higher SSIM indicates better agreement with the activation-containing ground truth inside the brain mask.",
        "figures/report_summary/activation_beta_attenuation_summary.png": "\\textbf{Mean beta attenuation inside the true activation cluster by method.} Values near 1 indicate preserved activation amplitude; values below 1 indicate washing; values above 1 indicate amplification.",
        "figures/expanded/fig_fc_all_methods_overlay.png": "\\textbf{Primary thesis-style FC comparison figure.} Each panel compares the corrupted voxel-pair waterfall cloud and FC-density curve with one corrected method on the same representative subject. Good cleaning narrows the FC distribution and suppresses inflated short-distance correlations toward $r=0$ without inventing long-distance structure.",
        "figures/expanded/fig_fc_group_level.png": "\\textbf{Group-level FC distribution.} KDE curves pool sampled voxel-pair correlations across subjects for each method. Narrower distributions with means closer to zero indicate less motion-inflated functional connectivity.",
        "figures/expanded/fig_mae_aggregate_bar.png": "\\textbf{MAE vs interpolation floor.} Bars summarize per-method masked MAE against the activation-bearing truth, while dashed references show the corrupted-input mean and the oracle interpolation floor.",
        "figures/expanded/fig_motion_stratified.png": "\\textbf{Motion-severity stratified benchmark metrics.} Each panel groups frames into low, medium, and high motion bins and reports how motion fidelity and activation preservation evolve with severity.",
        "figures/expanded/fig_signed_residuals.png": "\\textbf{Signed residual maps.} Unlike absolute residuals, these panels reveal whether a method systematically over- or under-estimates activation-bearing signal inside the true cluster across motion regimes.",
        "figures/expanded/fig_pareto_ssim_runtime.png": "\\textbf{Runtime--SSIM Pareto scatter.} Points on the Pareto frontier offer the best observed trade-off between post hoc runtime and masked SSIM.",
        "figures/expanded/fig_pareto_rhoC_runtime.png": "\\textbf{Runtime--$\\rho_C$ Pareto scatter.} This view emphasizes activation preservation in the true cluster rather than whole-image fidelity.",
        "figures/expanded/fig13b_ssim_vs_rhoC_bootstrap.png": "\\textbf{Bootstrap SSIM vs $\\rho_C$ scatter.} Subject-bootstrap confidence ellipses replace the earlier whole-mask-$\\rho_\\beta$ emphasis and show uncertainty in the motion-vs-activation trade-off.",
        "figures/expanded/fig14b_washing_leakage_bootstrap.png": "\\textbf{Bootstrap washing vs leakage scatter.} Subject-bootstrap ellipses compare attenuation inside the true cluster with false outside-cluster activation.",
        "figures/expanded/fig_multicriteria_ranking.png": "\\textbf{Multi-criteria ranking heatmap.} Lower ranks are better; the final column averages the rank positions across fidelity, activation preservation, and FC-cleaning criteria.",
        "figures/expanded/mi_over_time_mean_sem.png": "\\textbf{ImprovementV6 MI over time.} Mean $\\pm$ SEM mutual information between each corrected frame and the first clean benchmark frame using fixed bins inside the brain mask.",
        "figures/expanded/mean_pairwise_mi_v6.png": "\\textbf{ImprovementV6 mean pairwise MI.} Subject-level mean pairwise frame MI with bootstrap confidence intervals across subjects.",
        "figures/expanded/motion_trace_sub-xp101_v6.png": "\\textbf{ImprovementV6 six-parameter motion traces.} Injected forward motion and method residual parameter traces for a representative subject; residuals are estimated-transform minus true inverse where transforms are available.",
        "figures/expanded/mae_vs_interpolation_floor_scatter_v6.png": "\\textbf{ImprovementV6 interpolation-floor scatter.} Each point compares oracle inverse interpolation MAE with a practical method's MAE on the same frame.",
        "figures/expanded/mae_ratio_to_oracle_floor_v6.png": "\\textbf{ImprovementV6 ratio to oracle interpolation floor.} Ratios near one indicate performance close to the interpolation-only lower bound under this voxelwise metric.",
        "figures/expanded/distance_binned_fc_v6.png": "\\textbf{ImprovementV6 distance-binned ROI FC.} Reproducible grid parcels inside the brain mask are used to summarize mean absolute ROI--ROI functional connectivity by distance.",
        "figures/expanded/subject_qc_violins_v6.png": "\\textbf{ImprovementV6 subject-level QC.} Violin/strip summaries for valid scans, injected motion, global-signal changes, and DVARS expose subject-level instability.",
        "figures/expanded/convergence_baseline_mcica_v6.png": "\\textbf{ImprovementV6 baseline convergence diagnostic.} Saved final objectives are used as a lightweight convergence proxy when full objective logs are unavailable.",
        "figures/expanded/convergence_adaptive_iterative_v6.png": "\\textbf{ImprovementV6 adaptive-iterative convergence diagnostic.} Iterative ancestry logs show whether best objective stabilizes or drifts across rounds.",
        "figures/expanded/convergence_adaptive_direct_v6.png": "\\textbf{ImprovementV6 direct-refine convergence diagnostic.} Saved final objectives summarize direct refinement behaviour pending full Powell callback traces.",
        "figures/expanded/objective_failure_flags_v6.png": "\\textbf{ImprovementV6 objective/failure flags.} Frame-level failure flags include SSIM below corrupted input, implausible transforms, and failed status markers.",
        "figures/expanded/reference_count_sweep_v6.png": "\\textbf{ImprovementV6 reference-count sensitivity.} Current low-cost screen varies reference count $K$ and measures similarity to $R_{mean}(K)$; rows are labelled when not a full method rerun.",
        "figures/expanded/adaptive_direct_v2_tradeoff.png": "\\textbf{ImprovementV6 Adaptive Direct Refine V2 sweep.} NCC, MI, and activation-aware diagnostic variants are compared by anatomy and cluster activation recovery.",
        "figures/expanded/adaptive_direct_v2_beta_maps.png": "\\textbf{ImprovementV6 Adaptive Direct Refine V2 beta maps.} Representative beta maps compare current direct refine with selected V2 diagnostic variants.",
        "figures/expanded/adaptive_iterative_v2_ancestry.png": "\\textbf{ImprovementV6 Adaptive Iterative V2 diagnostic.} The V2 repair settings are documented while the current ancestry curves justify deprecating standalone iterative unless the repaired runtime-guarded rerun succeeds.",
        "figures/expanded/high_motion_stress_v6.png": "\\textbf{ImprovementV6 high-motion controls.} Low- versus high-motion corrupted/oracle controls confirm the stress-test regime shift before making full FC-cleaning claims.",
        "figures/report_summary/activation_map_corr_summary.png": "\\textbf{(Supplementary diagnostics when generated.)} Narrative analogous to $\\rho_\\Omega$ heatmap aggregator.",
        "figures/report_summary/motion_param_l2_summary.png": "\\textbf{Parameter L2 means.} Highlights residual rigid-parameter drift relative to oracle; blank for methods lacking saved transforms.",
    }
    selected: list[Path] = []
    for pattern in preferred:
        selected.extend([p for p in sorted(out_root.glob(pattern)) if p.is_file()])
    out: list[tuple[str, str]] = []
    seen = set()
    for path in selected:
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".pdf"}:
            continue
        rel = path.relative_to(out_root).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        caption = caption_map.get(rel)
        if caption is None and "/variance_scatter/" in rel and rel.endswith("_variance_scatter.png"):
            stem = Path(rel).stem
            subj = stem[: -len("_variance_scatter")] if stem.endswith("_variance_scatter") else stem
            caption = (
                f"Per-subject temporal-variance scatter for {subj}. Each panel compares corrupted versus corrected voxelwise temporal variance inside and outside the true activation cluster. Points below the identity line indicate variance reduction. The larger multi-row layout is intended for direct method-by-method inspection rather than thumbnail viewing."
            )
        if caption is None and "/variance_scatter/" in rel and rel.endswith("_variance_case_study.png"):
            stem = Path(rel).stem
            subj = stem[: -len("_variance_case_study")] if stem.endswith("_variance_case_study") else stem
            caption = (
                f"Readable variance case study for {subj}. The top row shows the full variance scatter and an inside-cluster zoom for a representative method; the bottom row summarizes variance-reduction distributions and median inside/outside reductions by method."
            )
        if caption is None and "/variance_scatter/" in rel and rel.endswith("_variance_scatter_outside_cluster.png"):
            stem = Path(rel).stem
            subj = stem[: -len("_variance_scatter_outside_cluster")] if stem.endswith("_variance_scatter_outside_cluster") else stem
            caption = (
                f"Outside-cluster temporal variance for {subj}: corrupted ($x$) versus corrected ($y$) across methods Voxel subset matches highest corrupted-variance selections outside true cluster $C$; identity line denotes equal variance."
            )
        if caption is None and "/variance_scatter/" in rel and rel.endswith("_variance_scatter_outside_corrected_vs_clean.png"):
            stem = Path(rel).stem
            subj = stem[: -len("_variance_scatter_outside_corrected_vs_clean")] if stem.endswith("_variance_scatter_outside_corrected_vs_clean") else stem
            caption = (
                f"Outside-cluster temporal variance for {subj}: clean baseline ($x$) fixed to 0--5000 versus corrected ($y$, auto-scale). "
                f"Voxels beyond the clamp are hidden; plotted points omit marginal outliers (percentile trims before and inside the clamp). Corrected-axis span uses the bulk of retained $y$-values rather than extremes."
            )
        if caption is None and "/variance_scatter/" in rel and rel.endswith("_variance_scatter_outside_corrupted_vs_clean.png"):
            stem = Path(rel).stem
            subj = stem[: -len("_variance_scatter_outside_corrupted_vs_clean")] if stem.endswith("_variance_scatter_outside_corrupted_vs_clean") else stem
            caption = (
                f"Outside-cluster temporal variance for {subj}: clean baseline ($x$) versus corrupted ($y$). Points above the identity line highlight voxels whose temporal variability increases under rigid motion corruption outside $C$."
            )
        if caption is None and "/mask_diagnostics/" in rel:
            stem = Path(rel).stem
            caption = (
                "\\textbf{Mask diagnostic and display-mask preview.} "
                "The left panel shows the analysis brain mask contour on a brain-only reference view; the right panel shows the stricter visualization-only display mask used for report image panels to suppress extracranial boundary voxels. "
                f"({stem.replace('_', ' ')})"
            )
        if caption is None and "/activation_visualization/" in rel:
            stem = Path(rel).stem
            is_supp = stem.endswith("_supplementary")
            caption = (
                ("\\textbf{Supplementary imposed and recovered activation maps across additional methods.} " if is_supp else "\\textbf{Imposed activation and recovered activation maps across methods.} ")
                +
                "Grayscale shows anatomy; the color overlay shows the imposed activation $A_t$ or recovered activation component "
                "$\\hat a_t=\\hat v_t-v^{clean}_t$ using a shared color scale across methods; all panels are rendered with the brain-only display mask and the yellow contour is the true imposed activation cluster $C$. "
                "Good preservation appears as strong overlap and similar intensity inside the contour. Reduced color inside the contour indicates washing, displaced peaks indicate shifting, and colored signal outside the contour indicates motion masquerading as activation. "
                f"({stem.replace('_', ' ')})"
            )
        if caption is None and "/beta_map_visualization/" in rel:
            stem = Path(rel).stem
            is_supp = stem.endswith("_supplementary")
            caption = (
                ("\\textbf{Supplementary true and recovered beta maps across additional methods.} " if is_supp else "\\textbf{True and recovered beta maps across methods.} ")
                +
                "These panels visualize the voxelwise beta maps used for the activation-preservation metrics. The grayscale underlay is brain-only using the display mask. A good method should recover beta inside the true cluster while minimizing beta outside the cluster. Whole-mask beta-map correlation is therefore sensitive both to in-cluster recovery and to false outside-cluster beta. "
                f"({stem.replace('_', ' ')})"
            )
        if caption is None and "/presentation/" in rel:
            stem = Path(rel).stem
            if stem.endswith("_supplementary"):
                motion_tag = stem.replace("figureC_method_preservation_", "").replace("_supplementary", "").replace("_", " ")
                caption = (
                    "\\textbf{Supplementary method-preservation comparison.} "
                    "Presentation-style comparison for an additional representative motion regime. Rows show recovered activation overlays, recovered beta maps, and a zoom on the true cluster. "
                    f"({motion_tag})"
                )
        if caption is None and "/adaptive_iterative_diagnostics/" in rel:
            stem = Path(rel).stem
            parts = stem.split("_")
            subject = parts[0] if parts else stem
            case_id = next((p for p in parts if p.startswith("case")), "case")
            caption = (
                f"Adaptive iterative ancestry diagnostic for {subject} ({case_id}). "
                "The panel shows candidate evolution across search iterations and is used to assess whether the adaptive search converges smoothly or becomes unstable."
            )
        if caption is None:
            caption = rel.replace("_", " ").replace("/", " / ")
        out.append((rel, caption))
        if len(out) >= int(max_figures):
            break
    return out


def _copy_report_figures(out_root: Path, report_dir: Path, figure_entries: list[tuple[str, str]]) -> None:
    for rel, _ in figure_entries:
        src = out_root / rel
        dst = report_dir / rel
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _collect_activation_metric_diagnostics(out_root: Path, subjects: list[str]) -> dict:
    rows: list[dict] = []
    for subject in subjects:
        paths = _subject_payload_paths(out_root, str(subject))
        if not all(paths[key].exists() for key in ("clean", "activation", "cluster", "mask", "sidecar")):
            continue
        oracle_path = out_root / "corrected_outputs" / f"{subject}_oracle_motion.nii.gz"
        corrected_path = oracle_path if oracle_path.exists() else paths["true"]
        if not corrected_path.exists():
            continue
        clean_4d = _load_4d_txyz(paths["clean"])
        activation_4d = _load_4d_txyz(paths["activation"])
        corrected_4d = _load_4d_txyz(corrected_path)
        sidecar = json.loads(paths["sidecar"].read_text())
        mask = _load_bool_mask(paths["mask"])
        cluster = _load_bool_mask(paths["cluster"])
        if mask is None or cluster is None:
            continue
        diag = activation_metric_diagnostics(corrected_4d, clean_4d, activation_4d, np.asarray(sidecar.get("h", []), dtype=np.float32), mask, cluster)
        rows.append({"subject": subject, **diag})

    out_csv = out_root / "metrics" / "activation_metric_diagnostics.csv"
    if rows:
        _write_csv(rows, out_csv)
    issue_subjects = [
        str(r.get("subject"))
        for r in rows
        if not bool(r.get("corrected_clean_shape_match"))
        or not bool(r.get("corrected_activation_shape_match"))
        or not bool(r.get("beta_grid_shape_match"))
        or not bool(r.get("cluster_within_mask"))
        or int(r.get("nan_beta_hat_masked", 0)) > 0
        or int(r.get("nan_beta_true_masked", 0)) > 0
    ]
    return {
        "n_subjects_checked": len(rows),
        "glm_input": "recovered_activation_component",
        "same_voxel_space_all_subjects": all(bool(r.get("beta_grid_shape_match")) for r in rows) if rows else False,
        "cluster_within_mask_all_subjects": all(bool(r.get("cluster_within_mask")) for r in rows) if rows else False,
        "same_mask_used_for_true_and_recovered_beta": all(bool(r.get("same_mask_used_for_true_and_recovered_beta")) for r in rows) if rows else False,
        "nan_beta_hat_total": int(sum(int(r.get("nan_beta_hat_masked", 0)) for r in rows)),
        "nan_beta_true_total": int(sum(int(r.get("nan_beta_true_masked", 0)) for r in rows)),
        "zero_var_masked_subjects_hat": int(sum(bool(r.get("zero_var_beta_hat_masked")) for r in rows)),
        "zero_var_masked_subjects_true": int(sum(bool(r.get("zero_var_beta_true_masked")) for r in rows)),
        "h_centered_mean_max_abs": float(max((abs(float(r.get("h_mean_centered", 0.0))) for r in rows), default=0.0)),
        "subjects_with_issues": issue_subjects,
        "diagnostics_csv": str(out_csv),
    }


def _shape_text(shape: object) -> str:
    try:
        vals = [int(x) for x in tuple(shape)]
    except Exception:
        return "--"
    return "(" + ", ".join(str(v) for v in vals) + ")"


def _compact_subject_shape_text(subject_shape_rows: list[dict]) -> str:
    groups: dict[tuple[int, ...], list[str]] = {}
    for row in subject_shape_rows:
        shape = row.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) != 4:
            continue
        key = tuple(int(x) for x in shape)
        groups.setdefault(key, []).append(str(row.get("subject", "")))
    parts = []
    for shape, subjs in groups.items():
        parts.append(f"{', '.join(subjs)}: {_shape_text(shape)}")
    return "; ".join(parts) if parts else "--"


def _collect_methodology_meta(out_root: Path, subjects: list[str]) -> dict:
    cfg = _load_resolved_config(out_root)
    dataset_root = str(cfg.get("dataset_root", "")).strip()
    dataset_root_path = Path(dataset_root) if dataset_root else Path()
    task = str(cfg.get("task", "motorloc"))
    dataset_desc = {}
    dataset_readme = ""
    consistency = {}
    task_bold_meta = {}
    try:
        if dataset_root_path and (dataset_root_path / "dataset_description.json").exists():
            dataset_desc = json.loads((dataset_root_path / "dataset_description.json").read_text())
    except Exception:
        dataset_desc = {}
    try:
        if dataset_root_path and (dataset_root_path / "README.md").exists():
            dataset_readme = (dataset_root_path / "README.md").read_text().strip()
    except Exception:
        dataset_readme = ""
    try:
        if dataset_root_path and (dataset_root_path / "data_consistency_report.json").exists():
            consistency = json.loads((dataset_root_path / "data_consistency_report.json").read_text())
    except Exception:
        consistency = {}
    try:
        if dataset_root_path and (dataset_root_path / f"task-{task}_bold.json").exists():
            task_bold_meta = json.loads((dataset_root_path / f"task-{task}_bold.json").read_text())
    except Exception:
        task_bold_meta = {}
    dataset_name = str(dataset_desc.get("Name", "ds002336"))
    dataset_blob = " ".join(
        [
            dataset_root,
            dataset_name,
            str(dataset_desc.get("Description", "")),
            dataset_readme,
        ]
    ).lower()
    is_synthetic_pseudo3d = any(token in dataset_blob for token in ("simtb", "pseudo-3d", "pseudo3d", "controlled synthetic voxelwise bold benchmark"))
    if is_synthetic_pseudo3d:
        preprocessing_caveat = (
            "Local files confirm that this Step 2 benchmark reads pseudo-3D SimTB BOLD NIfTI volumes and BIDS JSON/TSV sidecars only. "
            "The runner itself adds no extra smoothing, normalization, skull stripping, or detrending. "
            "These inputs are controlled synthetic pseudo-3D embeddings, not fully realistic real-motion fMRI acquisitions."
        )
        clean_bold_definition = (
            "pre-motion SimTB-derived pseudo-3D BOLD loaded from the dataset root before Step 2 injects synthetic activation or synthetic rigid motion. "
            "For noisy_nomotion datasets it already contains SimTB observation noise; for clean_noiseless datasets it does not."
        )
        dataset_source_description = "Local pseudo-3D SimTB embedding used as a controlled synthetic voxelwise BOLD benchmark"
        realism_note = "This is a controlled synthetic voxelwise BOLD benchmark, not a fully realistic real-motion fMRI benchmark."
    else:
        preprocessing_caveat = (
            "Local files confirm that this Step 2 benchmark reads BOLD NIfTI volumes and BIDS JSON/TSV sidecars only. "
            "The runner itself adds no extra smoothing, normalization, skull stripping, or detrending. "
            "Upstream preprocessing provenance of the copied 'clean' dataset is not fully encoded in the included files."
        )
        clean_bold_definition = (
            "an observed low-motion BOLD frame from that local copy before synthetic activation or synthetic rigid motion is injected."
        )
        dataset_source_description = "Local copy of OpenNeuro ds002336 motor localizer"
        realism_note = "It still contains natural physiological and task-related variation and is not a motion-free phantom."
    meta_out: dict = {
        "dataset_root": dataset_root,
        "task": task,
        "config": cfg,
        "dataset_name": dataset_name,
        "dataset_doi": str(dataset_desc.get("DatasetDOI", "")),
        "dataset_readme": dataset_readme,
        "preprocessing_caveat": preprocessing_caveat,
        "clean_bold_definition": clean_bold_definition,
        "dataset_source_description": dataset_source_description,
        "realism_note": realism_note,
        "is_synthetic_pseudo3d": bool(is_synthetic_pseudo3d),
        "mask_table": [],
        "subject_shape_table": [],
        "full_run_shape_summary": "--",
        "reference_table": [],
        "bold_shape_xyz_t": None,
        "sampled_bold_shape_xyz_t": None,
        "tr_seconds": None,
        "n_volumes_full_run": None,
        "voxel_size_mm": None,
        "representative_subject": None,
        "psc_cluster_pct": None,
        "snr_activation_cluster": None,
        "motion_param_summary": {},
        "reference_k": int(cfg.get("k_ref", 0) or 0),
        "n_basis": int(cfg.get("n_basis", 0) or 0),
        "amortized_feature_dim_note": "See per-subject \texttt{subject\_summaries} in JSON (expanded amortized feature metadata).",
        "activation_properties": {},
        "feature_dims": {},
        "fsl_command": f"mcflirt -in <input> -out <output> -cost {str(cfg.get('fsl_cost', 'normcorr'))} -plots -mats",
    }
    mask_table: list[dict] = []
    subject_shape_table: list[dict] = []
    reference_table: list[dict] = []
    trans_l2: list[float] = []
    rot_l2: list[float] = []
    rep_raw_bold: np.ndarray | None = None
    rep_ref_idx: np.ndarray | None = None
    rep_time_indices: np.ndarray | None = None
    for subj in subjects:
        subject_json = ((consistency or {}).get("subjects", {}) or {}).get(subj, {})
        shape = subject_json.get("nifti_shape")
        tr_sub = subject_json.get("nifti_tr_seconds")
        if isinstance(shape, list) and len(shape) == 4:
            subject_shape_table.append(
                {
                    "subject": subj,
                    "shape": [int(x) for x in shape],
                    "tr_seconds": float(tr_sub) if tr_sub is not None else None,
                }
            )
        mp = out_root / "masks" / f"{subj}_brain_mask.nii.gz"
        if not mp.exists():
            continue
        m = _load_bool_mask(mp)
        if m is None:
            continue
        disp = make_display_mask(np.asarray(m, dtype=bool), erosion_iters=1)
        na = int(np.count_nonzero(m))
        nd = int(np.count_nonzero(disp))
        mask_table.append({"subject": subj, "analysis": na, "display": nd, "ratio": float(nd / max(na, 1))})
        scp = out_root / "activation_ground_truth" / f"{subj}_activation_ground_truth.json"
        if scp.exists():
            try:
                sidecar = json.loads(scp.read_text())
                mpv = np.asarray(sidecar.get("motion_params", []), dtype=np.float32)
                if mpv.ndim == 2 and mpv.shape[1] >= 6:
                    trans_l2.extend(np.linalg.norm(mpv[:, :3], axis=1).astype(float).tolist())
                    rot_l2.extend(np.linalg.norm(mpv[:, 3:6], axis=1).astype(float).tolist())
            except Exception:
                pass
        subj_summary = _load_json(out_root / subj / "summary_v2.json")
        selected = np.asarray(subj_summary.get("reference_indices", []), dtype=int).reshape(-1)
        if selected.size:
            reference_table.append(
                {
                    "subject": subj,
                    "medoid_index": int(selected[0]),
                    "selected_indices": selected.astype(int).tolist(),
                    "selected_indices_text": ",".join(str(int(x)) for x in selected.tolist()),
                    "selected_mean_discrepancy": None,
                }
            )
    meta_out["mask_table"] = mask_table
    meta_out["subject_shape_table"] = subject_shape_table
    meta_out["full_run_shape_summary"] = _compact_subject_shape_text(subject_shape_table)
    meta_out["reference_table"] = reference_table

    rep = None
    for subj in subjects:
        paths = _subject_payload_paths(out_root, str(subj))
        if paths["clean"].exists():
            rep = str(subj)
            break
    meta_out["representative_subject"] = rep
    if rep:
        paths = _subject_payload_paths(out_root, rep)
        img = None
        try:
            img = nib.load(str(paths["clean"]))
            sh = tuple(int(x) for x in img.shape)
            meta_out["sampled_bold_shape_xyz_t"] = sh
            zooms = [float(z) for z in img.header.get_zooms()[:4]]
            if len(zooms) >= 4:
                meta_out["voxel_size_mm"] = tuple(zooms[:3])
                meta_out["tr_seconds"] = float(zooms[3]) if zooms[3] > 0 else None
            dataset_path = Path(dataset_root) if dataset_root else Path()
            bold_path = dataset_path / rep / "func" / f"{rep}_task-{task}_bold.nii.gz"
            bold_json = dataset_path / rep / "func" / f"{rep}_task-{task}_bold.json"
            task_json_path = dataset_path / f"task-{task}_bold.json"
            if bold_path.exists():
                full_img = nib.load(str(bold_path))
                meta_out["bold_shape_xyz_t"] = tuple(int(x) for x in full_img.shape)
                nfull = int(full_img.shape[-1])
                meta_out["n_volumes_full_run"] = nfull
                if bold_json.exists() and task_json_path.exists():
                    timing = tr_and_duration_from_json_and_data(bold_json, task_json_path, nfull)
                    meta_out["tr_seconds"] = float(timing.get("tr", meta_out["tr_seconds"] or 0.0) or meta_out["tr_seconds"] or 0.0)
        except Exception:
            pass

        clean_4d = _load_4d_txyz(paths["clean"])
        act_4d = _load_4d_txyz(paths["activation"])
        act_spatial = np.asarray(nib.load(str(paths["activation_spatial"])).get_fdata(dtype=np.float32), dtype=np.float32) if paths["activation_spatial"].exists() else None
        cluster = _load_cluster_mask(paths["cluster"])
        mask = _load_bool_mask(paths["mask"])
        sidecar = json.loads(paths["sidecar"].read_text()) if paths["sidecar"].exists() else {}
        rep_time_indices = np.asarray(sidecar.get("time_indices", []), dtype=int)
        meta_act = (((sidecar.get("meta") or {}).get("activation") or {}))
        centers_vox = [tuple(float(v) for v in center) for center in meta_act.get("centers_vox", [])]
        centers_world = []
        if centers_vox:
            for center in centers_vox:
                try:
                    centers_world.append(np.asarray(nib.affines.apply_affine(img.affine, center), dtype=np.float64).round(3).tolist())
                except Exception:
                    centers_world.append([])
        if cluster is not None and mask is not None and cluster.shape == mask.shape:
            cl = np.asarray(cluster, dtype=bool) & np.asarray(mask, dtype=bool)
            eps = 1e-6
            if np.any(cl):
                flat_clean = np.concatenate([clean_4d[t][cl].reshape(-1) for t in range(clean_4d.shape[0])])
                flat_act = np.concatenate([act_4d[t][cl].reshape(-1) for t in range(act_4d.shape[0])])
                mean_clean_c = float(np.mean(flat_clean))
                peak_a = float(np.max(np.abs(flat_act)))
                std_bg = float(np.std(flat_clean))
                mean_amp = float(np.mean(np.abs(act_spatial[cl]))) if act_spatial is not None else float(np.mean(np.abs(flat_act)))
            else:
                mean_clean_c = float("nan")
                peak_a = float("nan")
                std_bg = float("nan")
                mean_amp = float("nan")
            if np.isfinite(mean_clean_c) and abs(mean_clean_c) > eps:
                meta_out["psc_cluster_pct"] = float(100.0 * peak_a / (abs(mean_clean_c) + eps))
            if np.any(cl) and std_bg > 0:
                meta_out["snr_activation_cluster"] = float(peak_a / (std_bg + eps))
            xmid = 0.5 * (mask.shape[0] - 1.0)
            hemi_tags = []
            for center in centers_vox:
                hemi_tags.append("left" if center[0] < xmid else "right")
            if set(hemi_tags) == {"left", "right"}:
                hemisphere = "bilateral"
            elif hemi_tags:
                hemisphere = hemi_tags[0]
            else:
                hemisphere = "--"
            meta_out["activation_properties"] = {
                "centers_vox": [list(c) for c in centers_vox],
                "centers_world": centers_world,
                "hemisphere": hemisphere,
                "anatomy": "bilateral motor-like peri-Rolandic cortex (synthetic placement)" if hemisphere == "bilateral" else "motor-like cortical patch (synthetic placement)",
                "sigma_vox": list((cfg.get("activation") or {}).get("sigma_vox", [4.0, 4.0, 3.0])),
                "cluster_voxels": int(np.count_nonzero(cl)),
                "peak_amplitude": peak_a if np.isfinite(peak_a) else None,
                "mean_cluster_amplitude": mean_amp if np.isfinite(mean_amp) else None,
                "percent_signal_change_cluster": meta_out.get("psc_cluster_pct"),
                "visualization_time_indices": rep_time_indices.astype(int).tolist() if rep_time_indices.size else [],
                "visualization_h_values": np.asarray(sidecar.get("h", []), dtype=np.float32).round(6).tolist(),
            }
        if rep_raw_bold is None:
            bold_path = dataset_root_path / rep / "func" / f"{rep}_task-{task}_bold.nii.gz"
            if bold_path.exists():
                try:
                    rep_raw_bold, _ = load_bold_4d(bold_path)
                except Exception:
                    rep_raw_bold = None
        if rep_raw_bold is not None and (rep_ref_idx is None or rep_ref_idx.size == 0):
            try:
                rep_ref_idx, _ = select_reference_timepoints_paper(
                    rep_raw_bold,
                    k_ref=int(cfg.get("k_ref", 0) or 0),
                    downsample_stride=4,
                    max_voxels=int(cfg.get("reference_max_voxels", 6000) or 6000),
                )
            except Exception:
                rep_ref_idx = None
        if rep_raw_bold is not None and rep_ref_idx is not None and rep_ref_idx.size > 0:
            try:
                refs = rep_raw_bold[..., rep_ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
                current_feat = AmortizedMCICA._feature(rep_raw_bold[..., int(rep_ref_idx[0])], refs, stride=int((cfg.get("amortized") or {}).get("downsample_stride", 4) or 4))
                expanded_feat, expanded_meta = expanded_feature(
                    rep_raw_bold[..., int(rep_ref_idx[0])],
                    refs,
                    mask=mask,
                    cfg=FeatureConfig(stride=int((cfg.get("amortized") or {}).get("downsample_stride", 4) or 4)),
                )
                meta_out["feature_dims"] = {
                    "current_feature_dim": int(np.asarray(current_feat).size),
                    "expanded_feature_dim": int(np.asarray(expanded_feat).size),
                    "expanded_reference_to_corrupted_ratio": float(expanded_meta.get("reference_to_corrupted_ratio", float("nan"))),
                }
            except Exception:
                pass

    if trans_l2:
        meta_out["motion_param_summary"] = {
            "translation_l2_min": float(np.min(trans_l2)),
            "translation_l2_max": float(np.max(trans_l2)),
            "translation_l2_mean": float(np.mean(trans_l2)),
            "rotation_l2_deg_min": float(np.min(rot_l2)),
            "rotation_l2_deg_max": float(np.max(rot_l2)),
            "rotation_l2_deg_mean": float(np.mean(rot_l2)),
            "n_framewise_samples": int(len(trans_l2)),
        }
    if meta_out.get("tr_seconds") is None and task_bold_meta.get("RepetitionTime") is not None:
        meta_out["tr_seconds"] = float(task_bold_meta.get("RepetitionTime"))
    return meta_out


def _metrics_row_compact(m: dict) -> dict:
    return {
        "rho_beta": float(m.get("activation_map_corr", float("nan"))),
        "rho_C": float(m.get("activation_map_corr_cluster", float("nan"))),
        "rho_Cd": float(m.get("activation_map_corr_dilated", float("nan"))),
        "atten": float(m.get("beta_attenuation", float("nan"))),
        "fnm": float(m.get("false_activation_outside_cluster_mean_norm", float("nan"))),
    }


def _run_oracle_ablation_study(out_root: Path, subject: str | None) -> list[dict]:
    if not subject:
        return []
    paths = _subject_payload_paths(out_root, subject)
    req = ("clean", "true", "corrupted", "activation", "cluster", "sidecar", "mask")
    if not all(paths[k].exists() for k in req):
        return []
    clean_4d = _load_4d_txyz(paths["clean"])
    true_4d = _load_4d_txyz(paths["true"])
    corr_4d = _load_4d_txyz(paths["corrupted"])
    act_4d = _load_4d_txyz(paths["activation"])
    mask = _load_bool_mask(paths["mask"])
    cluster = _load_cluster_mask(paths["cluster"])
    sidecar = json.loads(paths["sidecar"].read_text())
    h = np.asarray(sidecar.get("h", []), dtype=np.float32)
    motion = np.asarray(sidecar.get("motion_params", []), dtype=np.float32)
    inv_motion = np.asarray(sidecar.get("inverse_params", []), dtype=np.float32)
    if mask is None or cluster is None or motion.ndim != 2 or inv_motion.ndim != 2:
        return []
    cl = np.asarray(cluster, dtype=bool) & np.asarray(mask, dtype=bool)
    rows: list[dict] = []

    def add_row(
        name: str,
        real_bold: str,
        mot: str,
        oracle: str,
        interp: str,
        m: dict,
    ) -> None:
        r = _metrics_row_compact(m)
        rows.append(
            {
                "ablation": name,
                "real_bold": real_bold,
                "motion": mot,
                "oracle": oracle,
                "interpolation": interp,
                **r,
            }
        )

    # (1) Activation on zero background; same motion / inverse as benchmark
    zclean = np.zeros_like(clean_4d, dtype=np.float32)
    zcorr = np.stack(
        [apply_transform_from_array(act_4d[t], motion[t], order=3) for t in range(act_4d.shape[0])],
        axis=0,
    ).astype(np.float32)
    zoracle = np.stack(
        [apply_transform_from_array(zcorr[t], inv_motion[t], order=3) for t in range(zcorr.shape[0])],
        axis=0,
    ).astype(np.float32)
    add_row(
        "activation only (zero BOLD)",
        "no",
        "yes",
        "yes",
        "cubic (3)",
        activation_preservation_metrics(zoracle, zclean, act_4d, h, mask, cl),
    )

    # (2) Real BOLD + activation, no motion — identity ``correction''
    add_row(
        "BOLD + activation, no motion",
        "yes",
        "no",
        "n/a",
        "n/a",
        activation_preservation_metrics(true_4d, clean_4d, act_4d, h, mask, cl),
    )

    # (3) Full benchmark oracle (cubic)
    oracle_nat = np.stack(
        [apply_transform_from_array(corr_4d[t], inv_motion[t], order=3) for t in range(corr_4d.shape[0])],
        axis=0,
    ).astype(np.float32)
    add_row(
        "BOLD + motion + oracle inverse",
        "yes",
        "yes",
        "yes",
        "cubic (3)",
        activation_preservation_metrics(oracle_nat, clean_4d, act_4d, h, mask, cl),
    )

    # (4) Interpolation orders for oracle
    for order, label in [(1, "linear (1)"), (5, "quintic (5)")]:
        oracle_o = np.stack(
            [apply_transform_from_array(corr_4d[t], inv_motion[t], order=int(order)) for t in range(corr_4d.shape[0])],
            axis=0,
        ).astype(np.float32)
        add_row(
            f"oracle inverse, order {order}",
            "yes",
            "yes",
            "yes",
            label,
            activation_preservation_metrics(oracle_o, clean_4d, act_4d, h, mask, cl),
        )

    return rows


def _pick_h_percentile_indices(h: np.ndarray, n_pick: int = 5) -> list[int]:
    hh = np.asarray(h, dtype=np.float32).reshape(-1)
    if hh.size == 0:
        return []
    if hh.size <= n_pick:
        return list(range(int(hh.size)))
    order = np.argsort(hh)
    idxs = [int(order[int(round((n_pick - 1 - k) / max(n_pick - 1, 1) * (order.size - 1)))]) for k in range(n_pick)]
    return sorted(set(idxs), key=lambda i: float(hh[i]))


def _plot_methodology_v3_figures(summary: dict, out_root: Path) -> None:
    fig_root = out_root / "figures" / "methodology_v3"
    fig_root.mkdir(parents=True, exist_ok=True)
    subject = _choose_report_subject(summary, out_root)
    if not subject:
        return
    pay = _load_presentation_payload(out_root, subject)
    if pay is None:
        return
    clean_4d = pay["clean_4d"]
    act_4d = pay["activation_4d"]
    true_4d = pay["true_4d"]
    corr_4d = pay["corrupted_4d"]
    cluster = pay["cluster"]
    display_mask = pay["display_mask"]
    sidecar = pay["sidecar"]
    h = np.asarray(sidecar.get("h", []), dtype=np.float32)
    inv_p = np.asarray(sidecar.get("inverse_params", []), dtype=np.float32)

    tc = _load_full_activation_timecourse(out_root, subject)
    if tc is None:
        return
    h_full = tc["h_full"]
    t_sec_full = tc["time_seconds"]
    tr = float(tc["tr"])
    time_idx = np.asarray(sidecar.get("time_indices", []), dtype=int)
    if time_idx.size == 0 or h.size != clean_4d.shape[0]:
        return

    # --- Figure: activation timeline + slice grid ---
    pick_local = _pick_h_percentile_indices(h, 5)
    fig_a = plt.figure(figsize=(14.0, 10.2))
    ax_curve = fig_a.add_axes([0.07, 0.72, 0.88, 0.22])
    if time_idx.size > 0:
        t_markers = [float(time_idx[int(pk)]) * tr for pk in pick_local if int(pk) < len(time_idx)]
        for x in t_markers:
            ax_curve.axvline(x, color="grey", lw=0.9, alpha=0.55)
    ax_curve.plot(t_sec_full, h_full, color="#0f766e", lw=2.0)
    ax_curve.fill_between(t_sec_full, 0.0, h_full, color="#5eead4", alpha=0.22)
    ax_curve.set_xlabel("Time (s)")
    ax_curve.set_ylabel(r"Normalized $h(t)$")
    ax_curve.set_title(
        rf"Task regressor for {subject} (TR={tr:g}s); vertical lines mark columns below",
        fontsize=12,
    )

    coords = np.argwhere(np.asarray(cluster, dtype=bool))
    cz = int(np.clip(np.mean(coords[:, 2]) if coords.size else clean_4d.shape[3] // 2, 0, clean_4d.shape[3] - 1))
    zs = [int(np.clip(cz + d, 0, clean_4d.shape[3] - 1)) for d in (-6, 0, 6)]
    gs = fig_a.add_gridspec(3, len(pick_local), left=0.06, right=0.99, top=0.68, bottom=0.06, hspace=0.35, wspace=0.12)

    for ri, z in enumerate(zs):
        crop_bbox = _display_bbox_for_slices(display_mask, z, padding=12)
        display_sl = _display_mask_slice(display_mask, z, crop_bbox)
        for ci, pk in enumerate(pick_local):
            if pk >= clean_4d.shape[0]:
                continue
            ax = fig_a.add_subplot(gs[ri, ci])
            bg = masked_slice_for_display(clean_4d[pk], display_mask, z, transpose=True, crop_bbox=crop_bbox)
            ov = masked_slice_for_display(act_4d[pk], display_mask, z, transpose=True, crop_bbox=crop_bbox)
            ax.imshow(_norm2d_masked(bg, display_sl, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0, vmax=1, origin="lower")
            ovn = _norm2d_masked(np.abs(ov), display_sl, lo_pct=0.0, hi_pct=99.5)
            ax.imshow(ovn, cmap="inferno", alpha=0.62, vmin=0, vmax=1.0, origin="lower")
            _draw_activation_contour(ax, cluster, z, crop_bbox=crop_bbox)
            ax.set_axis_off()
            if ri == 0:
                tcol = float(time_idx[int(pk)]) * tr if int(pk) < len(time_idx) else float(pk) * tr
                ax.set_title(f"$t={tcol:.2f}$ s\n$h={float(h[pk]):.2f}$", fontsize=10.5)
            if ci == 0:
                ax.set_ylabel(f"slice z={z}", fontsize=10.0)
    fig_a.text(
        0.07,
        0.02,
        r"Rows: axial slices through the cluster; columns: selected benchmark frames. Yellow contour: true cluster $C$. Overlay: $|A_t(x)|$.",
        fontsize=10,
    )
    fig_a.savefig(fig_root / "figure_v3_activation_timecourse_and_slices.png", dpi=200)
    plt.close(fig_a)

    # --- Figure: clean / activation / true / corrupted / differences ---
    peak_t = int(np.argmax(h)) if h.size else 0
    fig_b, axes_b = plt.subplots(3, 6, figsize=(17.5, 9.2))
    cols = [
        ("clean $v^{clean}$", clean_4d[peak_t]),
        (r"activation $A_t$", act_4d[peak_t]),
        (r"true $v^{true}$", true_4d[peak_t]),
        (r"corrupted $v^{corr}$", corr_4d[peak_t]),
        (r"$v^{true}-v^{clean}$", true_4d[peak_t] - clean_4d[peak_t]),
        (r"$v^{corr}-v^{true}$", corr_4d[peak_t] - true_4d[peak_t]),
    ]
    for ri, z in enumerate(zs):
        crop_bbox = _display_bbox_for_slices(display_mask, z, padding=12)
        display_sl = _display_mask_slice(display_mask, z, crop_bbox)
        for ci, (title, vol) in enumerate(cols):
            ax = axes_b[ri, ci]
            sl = masked_slice_for_display(vol, display_mask, z, transpose=True, crop_bbox=crop_bbox)
            if ci in (4, 5):
                v = float(np.percentile(np.abs(sl[display_sl]), 99.0)) if np.any(display_sl) else 1e-6
                ax.imshow(_norm2d_masked(sl, display_sl, lo_pct=2.0, hi_pct=98.0), cmap="coolwarm", vmin=-v, vmax=v, origin="lower")
            else:
                ax.imshow(_norm2d_masked(sl, display_sl, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0, vmax=1, origin="lower")
            _draw_activation_contour(ax, cluster, z, crop_bbox=crop_bbox)
            ax.set_axis_off()
            if ri == 0:
                ax.set_title(title, fontsize=10.5)
    fig_b.suptitle(
        rf"Peak-activation frame (subject {subject}, $h={float(h[peak_t]):.2f}$): induction vs.\ motion corruption",
        fontsize=13,
    )
    fig_b.tight_layout(rect=[0, 0, 1, 0.96])
    fig_b.savefig(fig_root / "figure_v3_clean_true_corrupt_grid.png", dpi=200)
    plt.close(fig_b)

    # --- Oracle diagnostic ---
    oracle_4d = np.stack(
        [apply_transform_from_array(corr_4d[t], inv_p[t], order=3) for t in range(corr_4d.shape[0])],
        axis=0,
    ).astype(np.float32)
    ti = peak_t
    diag_specs = [
        (r"$v^{clean}$", clean_4d[ti]),
        (r"$A_t$", act_4d[ti]),
        (r"$v^{true}$", true_4d[ti]),
        (r"$v^{corr}$", corr_4d[ti]),
        (r"oracle $\hat v$", oracle_4d[ti]),
        (r"oracle$-v^{true}$", oracle_4d[ti] - true_4d[ti]),
        (r"oracle$-v^{clean}$", oracle_4d[ti] - clean_4d[ti]),
        (r"$A_t$ (ref.)", act_4d[ti]),
    ]
    fig_c, axes_c = plt.subplots(2, 4, figsize=(16.4, 8.6))
    zmid = zs[1]
    mask_b = np.asarray(pay["mask"], dtype=bool)
    cl_oracle = np.asarray(cluster, dtype=bool) & mask_b
    for ax, (title, vol) in zip(axes_c.reshape(-1), diag_specs):
        z = zmid
        crop_bbox = _display_bbox_for_slices(display_mask, z, padding=12)
        display_sl = _display_mask_slice(display_mask, z, crop_bbox)
        sl = masked_slice_for_display(vol, display_mask, z, transpose=True, crop_bbox=crop_bbox)
        if "oracle" in title and "$-$" in title:
            v = float(np.percentile(np.abs(sl[display_sl]), 99.0)) if np.any(display_sl) else 1e-6
            ax.imshow(_norm2d_masked(sl, display_sl, lo_pct=2.0, hi_pct=98.0), cmap="coolwarm", vmin=-v, vmax=v, origin="lower")
        elif title.startswith(r"$A_t$"):
            bg0 = masked_slice_for_display(clean_4d[ti], display_mask, z, transpose=True, crop_bbox=crop_bbox)
            ax.imshow(_norm2d_masked(bg0, display_sl, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0, vmax=1, origin="lower")
            ovm = masked_slice_for_display(vol, display_mask, z, transpose=True, crop_bbox=crop_bbox)
            denom = float(np.percentile(np.abs(ovm[display_sl]), 99.0)) if np.any(display_sl) else 1e-6
            ax.imshow(np.clip(np.abs(ovm) / max(denom, 1e-6), 0, 1), cmap="inferno", alpha=0.65, origin="lower")
        else:
            ax.imshow(_norm2d_masked(sl, display_sl, lo_pct=1.0, hi_pct=99.5), cmap="gray", vmin=0, vmax=1, origin="lower")
        _draw_activation_contour(ax, cluster, z, crop_bbox=crop_bbox)
        ax.set_title(title + f"\nz={z}, frame {ti}", fontsize=10.5)
        ax.set_axis_off()
    m_oracle = activation_preservation_metrics(oracle_4d, clean_4d, act_4d, h, mask_b, cl_oracle)
    ssim_o = float(ssim_3d(oracle_4d[ti], true_4d[ti], mask=mask_b, strict=True))
    mse_o = float(mse(true_4d[ti], oracle_4d[ti], mask=mask_b, strict=True))
    fig_c.suptitle(
        f"Oracle diagnostic ({subject}): SSIM vs truth {ssim_o:.3f}, frame MSE {mse_o:.4f}, "
        + rf"$\rho_\beta$={m_oracle['activation_map_corr']:.3f}, $\rho_C$={m_oracle['activation_map_corr_cluster']:.3f}, "
        + rf"Atten$_C$={m_oracle['beta_attenuation']:.3f}, FN$_m$={m_oracle['false_activation_outside_cluster_mean_norm']:.3f}",
        fontsize=11.5,
    )
    fig_c.tight_layout(rect=[0, 0, 1, 0.94])
    fig_c.savefig(fig_root / "figure_v3_oracle_residual_diagnostic.png", dpi=200)
    plt.close(fig_c)


def _augment_report_diagnostics(summary: dict, out_root: Path) -> dict:
    augmented = dict(summary)
    metrics_dir = out_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    try:
        sanity = run_activation_metric_sanity_suite(seed=0)
        sanity_log = render_activation_metric_sanity_report(sanity)
    except Exception as exc:
        sanity = {
            "seed": 0,
            "all_passed": False,
            "cases": [],
            "diagnostic_note": f"Sanity suite execution failed: {exc}",
        }
        sanity_log = f"Activation metric sanity suite failed to execute.\nReason: {exc}\n"
    (metrics_dir / "activation_metric_sanity_summary.json").write_text(json.dumps(sanity, indent=2, default=str) + "\n")
    (metrics_dir / "activation_metric_sanity.log").write_text(sanity_log)
    augmented["activation_metric_sanity"] = sanity
    augmented["activation_metric_diagnostics"] = _collect_activation_metric_diagnostics(out_root, list(augmented.get("subjects", []) or []))
    subjects_list = list(augmented.get("subjects", []) or [])
    augmented["methodology_meta"] = _collect_methodology_meta(out_root, subjects_list)
    rep_sub = _choose_report_subject(augmented, out_root)
    ablation = _run_oracle_ablation_study(out_root, rep_sub)
    augmented["oracle_ablation_rows"] = ablation
    (metrics_dir / "oracle_ablation_summary.json").write_text(json.dumps(ablation, indent=2, default=str) + "\n")
    return augmented


def _choose_time_indices(n_t: int, n_timepoints: int, all_timepoints: bool) -> np.ndarray:
    if all_timepoints:
        return np.arange(n_t, dtype=int)
    n = int(max(2, min(n_timepoints, n_t)))
    return np.unique(np.linspace(0, n_t - 1, n, dtype=int)).astype(int)


def _ref_volumes_with_activation(
    bold_4d: np.ndarray,
    ref_idx: np.ndarray,
    activation_spatial: np.ndarray,
    all_h: np.ndarray,
) -> np.ndarray:
    refs = bold_4d[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)
    refs = refs + all_h[ref_idx].astype(np.float32)[:, None, None, None] * activation_spatial[None, ...]
    return refs.astype(np.float32)


def _case_metrics(true_vol: np.ndarray, corrected: np.ndarray, est_params: np.ndarray | None, true_inv: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    if est_params is None:
        p_err = float("nan")
    else:
        p_err = float(np.linalg.norm(np.asarray(est_params, dtype=np.float32).reshape(-1)[:6] - np.asarray(true_inv, dtype=np.float32).reshape(-1)[:6]))
    return {
        "mse": mse(true_vol, corrected, mask=mask, strict=True),
        "psnr": psnr(true_vol, corrected, mask=mask, strict=True),
        "ssim": ssim_3d(true_vol, corrected, mask=mask, strict=True),
        "param_l2_error": p_err,
    }


def _apply_over_time(corrupted_4d: np.ndarray, params: np.ndarray) -> np.ndarray:
    return np.stack(
        [apply_transform_from_array(corrupted_4d[t], params[t], order=3) for t in range(corrupted_4d.shape[0])],
        axis=0,
    ).astype(np.float32)


def _train_amortized_models(
    payload: Dict[str, object],
    reference_volumes: np.ndarray,
    mask: np.ndarray,
    cfg: V2Config,
    device: str,
    rng: np.random.Generator,
) -> tuple[AmortizedMCICA | None, AmortizedMCICA | None, FeatureNormalizer | None, dict]:
    if "amortized_current" not in cfg.methods and "amortized_expanded" not in cfg.methods:
        return None, None, None, {}
    amort_cfg = AmortizedConfig(**cfg.amortized)
    train_items_current = []
    train_items_expanded_raw = []
    feature_meta = []
    corr_4d = np.asarray(payload["corrupted_4d"], dtype=np.float32)
    n_train = min(max(2, corr_4d.shape[0] // 2), corr_4d.shape[0])
    for t in range(n_train):
        basis_params, basis_mat = build_basis_from_corrupted(
            corr_4d[t],
            rng,
            n_basis=cfg.n_basis,
            t_range=(-2.5, 2.5),
            r_range_deg=(-2.5, 2.5),
            reference_volumes=reference_volumes,
            include_identity=True,
        )
        vox_idx = sample_voxels_for_objective(
            reference_volumes,
            cfg.objective_voxels,
            rng,
            mask=mask,
            mode=cfg.objective_voxel_mode,
        )
        if "amortized_current" in cfg.methods:
            train_items_current.append(
                prepare_amortized_item(
                    corrupted_volume=corr_4d[t],
                    reference_volumes=reference_volumes,
                    basis_matrix=basis_mat,
                    voxel_idx=vox_idx,
                    cfg=amort_cfg,
                )
            )
        if "amortized_expanded" in cfg.methods:
            feat, meta = expanded_feature(corr_4d[t], reference_volumes, mask=mask, cfg=FeatureConfig(stride=amort_cfg.downsample_stride))
            train_items_expanded_raw.append({"feature": feat, "basis_sub": basis_mat[:, vox_idx].astype(np.float32), "ref_sub": reference_volumes.reshape(reference_volumes.shape[0], -1)[:, vox_idx].astype(np.float32)})
            feature_meta.append(meta)

    current_model = None
    expanded_model = None
    normalizer = None
    info: dict = {"current": None, "expanded": None, "expanded_feature_meta": feature_meta[:1]}
    if train_items_current:
        current_model = AmortizedMCICA(cfg.n_basis, cfg.k_ref, int(train_items_current[0]["feature"].shape[0]), device=device, cfg=amort_cfg)
        info["current"] = current_model.fit(train_items_current)
    if train_items_expanded_raw:
        normalizer = FeatureNormalizer().fit([x["feature"] for x in train_items_expanded_raw])
        train_items_expanded = []
        for x in train_items_expanded_raw:
            train_items_expanded.append({**x, "feature": normalizer.transform(x["feature"])})
        expanded_model = AmortizedMCICA(cfg.n_basis, cfg.k_ref, int(train_items_expanded[0]["feature"].shape[0]), device=device, cfg=amort_cfg)
        info["expanded"] = expanded_model.fit(train_items_expanded)
    return current_model, expanded_model, normalizer, info


def run_subject(cfg: V2Config, subject: str, out_root: Path) -> dict:
    rng = np.random.default_rng(int(cfg.seed) + sum(ord(c) for c in subject))
    dataset_root = Path(cfg.dataset_root)
    subject_dir = out_root / subject
    metrics_dir = out_root / "metrics"
    fig_dir = out_root / "figures"
    corrected_dir = out_root / "corrected_outputs"
    subject_dir.mkdir(parents=True, exist_ok=True)

    bold_path = dataset_root / subject / "func" / f"{subject}_task-{cfg.task}_bold.nii.gz"
    bold_json = dataset_root / subject / "func" / f"{subject}_task-{cfg.task}_bold.json"
    task_json = dataset_root / f"task-{cfg.task}_bold.json"
    events_path = dataset_root / f"task-{cfg.task}_events.tsv"
    bold_4d, affine = load_bold_4d(bold_path)
    n_t = bold_4d.shape[-1]
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    tr = float(timing["tr"])
    time_idx = _choose_time_indices(n_t, cfg.n_timepoints, cfg.all_timepoints)

    print(f"[v2:{subject}] selecting references (max_voxels={int(cfg.reference_max_voxels)})", flush=True)
    ref_idx, ref_info = select_reference_timepoints_paper(
        bold_4d,
        k_ref=cfg.k_ref,
        downsample_stride=4,
        max_voxels=int(cfg.reference_max_voxels),
    )
    ref_mean = np.mean(bold_4d[..., ref_idx], axis=-1).astype(np.float32)
    mask, mask_meta = make_brain_mask(ref_mean, clean_volume=bold_4d[..., time_idx[0]], cfg=BrainMaskConfig(**cfg.mask))
    save_mask_nifti(mask, affine, out_root / "masks" / f"{subject}_brain_mask.nii.gz")
    plot_mask_diagnostic(ref_mean, mask, fig_dir / "mask_diagnostics" / f"{subject}_mask.png", title=f"{subject} brain mask")

    activation_cfg = ActivationConfig(seed=int(cfg.seed), **cfg.activation)
    payload = build_activation_run(bold_4d, time_idx, mask, events_path, tr, rng, activation_cfg)
    save_activation_ground_truth(payload, affine, out_root / "activation_ground_truth", subject)
    all_h = task_regressor_from_events(events_path, n_t, tr, mode=activation_cfg.mode, task_label_contains=activation_cfg.task_label_contains)
    reference_volumes = _ref_volumes_with_activation(bold_4d, ref_idx, np.asarray(payload["activation_spatial"]), all_h)

    use_cuda = bool(cfg.use_gpu_if_available and torch.cuda.is_available())
    if cfg.require_gpu and not use_cuda:
        raise RuntimeError("GPU was requested but CUDA is not available.")
    device = "cuda" if use_cuda else "cpu"

    print(f"[v2:{subject}] training amortized variants if requested", flush=True)
    current_model, expanded_model, expanded_norm, amort_info = _train_amortized_models(payload, reference_volumes, mask, cfg, device, rng)

    cem_cfg = CEMConfig(**cfg.cem)
    baseline_cfg = BaselineMCICAConfig(**cfg.baseline)
    baseline_cfg.no_basis = int(min(max(8, baseline_cfg.no_basis), cfg.n_basis))
    baseline_liao_cfg = BaselineMCICALiaoConfig(**cfg.baseline_liao)
    flow_cfg = FlowConfig(**cfg.flow)
    static_cfg = AdaptiveBasisConfig(**cfg.adaptive_static)
    iterative_cfg = AdaptiveIterativeConfig(**cfg.adaptive_iterative)
    direct_cfg = DirectRefineConfig(**cfg.direct_refine)

    clean_4d = np.asarray(payload["clean_4d"], dtype=np.float32)
    true_4d = np.asarray(payload["true_4d"], dtype=np.float32)
    corr_4d = np.asarray(payload["corrupted_4d"], dtype=np.float32)
    inv_params = np.asarray(payload["inverse_params"], dtype=np.float32)
    corrected_by_method: dict[str, list[np.ndarray]] = {m: [] for m in cfg.methods if m != "fsl_mcflirt"}
    est_params_by_method: dict[str, list[np.ndarray | None]] = {m: [] for m in cfg.methods if m != "fsl_mcflirt"}
    case_rows: list[dict] = []
    basis_rows: list[dict] = []
    iterative_diag_rows: list[dict] = []

    for ti in range(corr_4d.shape[0]):
        print(f"[v2:{subject}] case {ti + 1}/{corr_4d.shape[0]} timepoint={int(time_idx[ti])}")
        vox_idx = sample_voxels_for_objective(reference_volumes, cfg.objective_voxels, rng, mask=mask, mode=cfg.objective_voxel_mode)
        basis_params, basis_mat = build_basis_from_corrupted(
            corr_4d[ti],
            rng,
            n_basis=cfg.n_basis,
            t_range=(-2.5, 2.5),
            r_range_deg=(-2.5, 2.5),
            reference_volumes=reference_volumes,
            include_identity=True,
        )

        method_outputs: dict[str, dict] = {}
        if "corrupted" in cfg.methods:
            method_outputs["corrupted"] = {"corrected_volume": corr_4d[ti], "estimated_params": np.zeros(6, dtype=np.float32), "objective": None, "runtime_sec": 0.0}
        if "oracle_motion" in cfg.methods:
            t0 = time.time()
            method_outputs["oracle_motion"] = {
                "corrected_volume": apply_transform_from_array(corr_4d[ti], inv_params[ti], order=3),
                "estimated_params": inv_params[ti],
                "objective": None,
                "runtime_sec": time.time() - t0,
            }
        if "baseline_mcica" in cfg.methods:
            t0 = time.time()
            out = run_baseline_mcica(corr_4d[ti], reference_volumes, basis_params, basis_mat, vox_idx, rng, cem_config=cem_cfg, t_range=(-2.5, 2.5), r_range_deg=(-2.5, 2.5), baseline_config=baseline_cfg)
            out["runtime_sec"] = time.time() - t0
            method_outputs["baseline_mcica"] = out
        if "baseline_mcica_liao" in cfg.methods:
            t0 = time.time()
            out = run_baseline_mcica_liao(
                corr_4d[ti],
                reference_volumes,
                mask if cfg.objective_voxel_mode == "full_brain_mask" else vox_idx,
                rng,
                cfg=baseline_liao_cfg,
                true_inverse_params=inv_params[ti] if bool(baseline_liao_cfg.include_oracle_candidate) else None,
            )
            out["runtime_sec"] = time.time() - t0
            method_outputs["baseline_mcica_liao"] = out
        if "amortized_current" in cfg.methods and current_model is not None:
            t0 = time.time()
            out = current_model.infer(corr_4d[ti], reference_volumes, basis_params, basis_mat)
            out["method"] = "amortized_current"
            out["runtime_sec"] = time.time() - t0
            ref_sub = reference_volumes.reshape(reference_volumes.shape[0], -1)[:, vox_idx]
            out["objective"] = float(mcica_entropy_score(out["corrected_volume"].reshape(-1)[vox_idx], ref_sub))
            method_outputs["amortized_current"] = out
        if "amortized_expanded" in cfg.methods and expanded_model is not None and expanded_norm is not None:
            t0 = time.time()
            feat, _ = expanded_feature(corr_4d[ti], reference_volumes, mask=mask, cfg=FeatureConfig(stride=AmortizedConfig(**cfg.amortized).downsample_stride))
            out = expanded_model.infer_with_feature(corr_4d[ti], basis_params, basis_mat, expanded_norm.transform(feat), method_name="amortized_expanded")
            out["runtime_sec"] = time.time() - t0
            ref_sub = reference_volumes.reshape(reference_volumes.shape[0], -1)[:, vox_idx]
            out["objective"] = float(mcica_entropy_score(out["corrected_volume"].reshape(-1)[vox_idx], ref_sub))
            method_outputs["amortized_expanded"] = out
        if "flow_mcica" in cfg.methods:
            t0 = time.time()
            out = run_flow_mcica(corr_4d[ti], reference_volumes, basis_params, basis_mat, vox_idx, device=device, cfg=flow_cfg)
            out["runtime_sec"] = time.time() - t0
            method_outputs["flow_mcica"] = out
        static_out = None
        if "adaptive_static" in cfg.methods or "adaptive_direct_refine" in cfg.methods:
            t0 = time.time()
            static_out = run_adaptive_basis_mcica(corr_4d[ti], reference_volumes, vox_idx, rng, basis_cfg=static_cfg, cem_config=cem_cfg)
            static_out["runtime_sec"] = time.time() - t0
            if "adaptive_static" in cfg.methods:
                static_out = dict(static_out)
                static_out["method"] = "adaptive_static"
                method_outputs["adaptive_static"] = static_out
        if "adaptive_direct_refine" in cfg.methods:
            init = static_out["estimated_params"] if static_out is not None else np.zeros(6, dtype=np.float32)
            t0 = time.time()
            out = run_direct_theta_refine(corr_4d[ti], reference_volumes, init, mask, cfg=direct_cfg, method_name="adaptive_direct_refine")
            out["runtime_sec"] = time.time() - t0
            method_outputs["adaptive_direct_refine"] = out
        if "adaptive_iterative" in cfg.methods:
            t0 = time.time()
            out = run_adaptive_iterative_mcica(corr_4d[ti], reference_volumes, vox_idx, rng, cfg=iterative_cfg, cem_config=cem_cfg, method_name="adaptive_iterative")
            out["runtime_sec"] = time.time() - t0
            method_outputs["adaptive_iterative"] = out
            if ti == 0:
                rounds = out.get("optimization_meta", {}).get("rounds", [])
                plot_adaptive_ancestry(rounds, inv_params[ti], fig_dir / "adaptive_iterative_diagnostics" / f"{subject}_case{ti:03d}_ancestry.png")
        if "adaptive_hybrid" in cfg.methods:
            t0 = time.time()
            out = run_adaptive_hybrid_mcica(corr_4d[ti], reference_volumes, vox_idx, mask, rng, iterative_cfg=iterative_cfg, cem_config=cem_cfg, direct_cfg=direct_cfg)
            out["runtime_sec"] = time.time() - t0
            method_outputs["adaptive_hybrid"] = out

        for method, out in method_outputs.items():
            corrected = np.asarray(out["corrected_volume"], dtype=np.float32)
            corrected_by_method.setdefault(method, []).append(corrected)
            est = out.get("estimated_params")
            est_params_by_method.setdefault(method, []).append(est)
            case_id = f"{subject}_tp{int(time_idx[ti]):03d}"
            row = {
                "subject": subject,
                "case_id": case_id,
                "time_index": int(time_idx[ti]),
                "method": method,
                "objective": out.get("objective"),
                "runtime_sec": float(out.get("runtime_sec", 0.0)),
                "n_basis": int(out.get("n_basis", 0) or 0),
                "n_objective_voxels": int(len(vox_idx)),
                "cpu_rss_mb": _current_rss_mb(),
            }
            row.update(_case_metrics(true_4d[ti], corrected, est, inv_params[ti], mask))
            row.update(_params_to_row("estimated", est))
            row.update(_params_to_row("true_inv", inv_params[ti]))
            row.update(_method_status_fields(method, out, est))
            row.update(_flat_method_meta(out))
            case_rows.append(row)
            if ti == 0 and out.get("p_hat") is not None:
                rows = write_topk_basis_csv(method, out.get("p_hat"), out.get("basis_params"), inv_params[ti], fig_dir / "basis_interpretability" / f"{subject}_{method}_topk.csv")
                basis_rows.extend([{"subject": subject, **r} for r in rows])
            iterative_diag_rows.extend(_iterative_round_rows(subject, case_id, int(time_idx[ti]), method, out.get("optimization_meta", {}), inv_params[ti]))

    corrected_4d_by_method = {m: np.stack(v, axis=0).astype(np.float32) for m, v in corrected_by_method.items() if len(v) == corr_4d.shape[0]}
    if cfg.enable_fsl or "fsl_mcflirt" in cfg.methods:
        t0 = time.time()
        fsl_out = run_mcflirt(corr_4d, affine, corrected_dir, subject, cost=cfg.fsl_cost)
        fsl_4d = np.asarray(fsl_out["corrected_4d"], dtype=np.float32)
        corrected_4d_by_method["fsl_mcflirt"] = fsl_4d
        fsl_params = fsl_out.get("motion_params")
        for ti in range(fsl_4d.shape[0]):
            est = fsl_params[ti] if isinstance(fsl_params, np.ndarray) and fsl_params.ndim == 2 and fsl_params.shape[0] > ti and fsl_params.shape[1] >= 6 else None
            case_id = f"{subject}_tp{int(time_idx[ti]):03d}"
            runtime_sec = float((time.time() - t0) / max(1, fsl_4d.shape[0]))
            fsl_case_meta = {
                "method": "fsl_mcflirt",
                "estimated_params": est,
                "par_path": fsl_out.get("par_path"),
                "objective": None,
                "runtime_sec": runtime_sec,
            }
            row = {
                "subject": subject,
                "case_id": case_id,
                "time_index": int(time_idx[ti]),
                "method": "fsl_mcflirt",
                "objective": None,
                "runtime_sec": runtime_sec,
                "n_basis": 0,
                "n_objective_voxels": int(np.count_nonzero(mask)),
                "cpu_rss_mb": _current_rss_mb(),
            }
            row.update(_case_metrics(true_4d[ti], fsl_4d[ti], est, inv_params[ti], mask))
            row.update(_params_to_row("estimated", est))
            row.update(_params_to_row("true_inv", inv_params[ti]))
            row.update(_method_status_fields("fsl_mcflirt", fsl_case_meta, est))
            case_rows.append(row)

    if cfg.save_corrected_outputs:
        for method, vol in corrected_4d_by_method.items():
            save_4d_nifti_txyz(vol, affine, corrected_dir / f"{subject}_{method}.nii.gz")

    activation_rows: list[dict] = []
    for method, vol4d in corrected_4d_by_method.items():
        am = activation_preservation_metrics(vol4d, clean_4d, np.asarray(payload["activation_4d"]), np.asarray(payload["h"]), mask, np.asarray(payload["activation_cluster"]))
        mass = activation_mass_trajectory(vol4d - clean_4d, np.asarray(payload["activation_4d"]), mask, np.asarray(payload["activation_cluster"]))
        activation_rows.append({"subject": subject, "method": method, **am, **mass})
        for r in case_rows:
            if r["subject"] == subject and r["method"] == method:
                r.update(am)

    variance_rows = variance_scatter_summary(
        corr_4d,
        corrected_4d_by_method,
        mask,
        np.asarray(payload["activation_cluster"]),
        metrics_dir / f"{subject}_variance_scatter_summary.csv",
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter.png",
        fig_dir / "variance_scatter" / f"{subject}_variance_case_study.png",
    )
    variance_scatter_outside_cluster_only(
        corr_4d,
        corrected_4d_by_method,
        mask,
        np.asarray(payload["activation_cluster"]),
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter_outside_cluster.png",
    )
    variance_scatter_outside_corrected_vs_clean(
        clean_4d,
        corrected_4d_by_method,
        corr_4d,
        mask,
        np.asarray(payload["activation_cluster"]),
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter_outside_corrected_vs_clean.png",
    )
    variance_scatter_outside_corrupted_vs_clean(
        clean_4d,
        corr_4d,
        mask,
        np.asarray(payload["activation_cluster"]),
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter_outside_corrupted_vs_clean.png",
    )
    leakage_rows = regression_leakage_summary(
        corrected_4d_by_method,
        np.asarray(payload["activation_4d"]),
        np.asarray(payload["h"]),
        np.asarray(payload["motion_params"]),
        mask,
        np.asarray(payload["activation_cluster"]),
        metrics_dir / f"{subject}_fsl_regression_leakage_summary.csv",
    )

    subject_summary = {
        "subject": subject,
        "n_timepoints": int(len(time_idx)),
        "time_indices": time_idx.astype(int).tolist(),
        "reference_indices": ref_idx.astype(int).tolist(),
        "mask": mask_meta,
        "activation": payload.get("meta", {}),
        "device": device,
        "amortized_training": amort_info,
        "case_rows": len(case_rows),
        "activation_rows": activation_rows,
        "variance_rows": variance_rows,
        "leakage_rows": leakage_rows,
        "basis_rows": basis_rows,
        "iterative_rows": iterative_diag_rows,
    }
    _write_csv(case_rows, subject_dir / "case_metrics_v2.csv")
    _write_csv(activation_rows, subject_dir / "activation_preservation_summary_v2.csv")
    _write_csv(basis_rows, subject_dir / "basis_interpretability_summary_v2.csv")
    _write_csv([{"subject": subject, **r} for r in leakage_rows], subject_dir / "fsl_regression_leakage_summary_v2.csv")
    _write_csv([{"subject": subject, **r} for r in variance_rows], subject_dir / "variance_scatter_summary_v2.csv")
    _write_csv(iterative_diag_rows, subject_dir / ITERATIVE_DIAG_FILE)
    (subject_dir / "summary_v2.json").write_text(json.dumps(subject_summary, indent=2, default=str) + "\n")
    return {
        "summary": subject_summary,
        "case_rows": case_rows,
        "activation_rows": activation_rows,
        "basis_rows": basis_rows,
        "leakage_rows": [{"subject": subject, **r} for r in leakage_rows],
        "variance_rows": [{"subject": subject, **r} for r in variance_rows],
        "iterative_rows": iterative_diag_rows,
    }


def _report_tex_content(summary: dict, figure_entries: list[tuple[str, str]] | None = None) -> str:
    rows = summary.get("global_summary", [])
    act_rows = summary.get("activation_summary", [])
    leakage_rows = summary.get("leakage_rows", [])
    variance_rows = summary.get("variance_rows", [])
    audit_rows = summary.get("implementation_audit", [])
    subjects = summary.get("subjects", [])
    methods = summary.get("methods", [])
    figure_entries = figure_entries or []
    expanded_report = summary.get("expanded_report", {}) or {}

    def esc(x: object) -> str:
        return str(x).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

    def caption_for_tex(caption: str, rel: str) -> str:
        if "/variance_scatter/" in rel:
            return esc(caption)
        return caption.replace("%", "\\%").replace("&", "\\&")

    def label(method: object) -> str:
        return METHOD_LABELS.get(str(method), str(method))

    def finite_float(value: object) -> float | None:
        try:
            v = float(value)
        except Exception:
            return None
        return v if np.isfinite(v) else None

    def mean_std(row: dict, key: str, digits: int = 3) -> str:
        m = finite_float(row.get(f"{key}_mean"))
        s = finite_float(row.get(f"{key}_std"))
        if m is None:
            return "--"
        if s is None:
            return f"{m:.{digits}f}"
        return f"{m:.{digits}f}\\,$\\pm$\\,{s:.{digits}f}"

    by_method = {str(r.get("method")): r for r in rows}
    baseline = by_method.get("baseline_mcica")
    baseline_ssim = finite_float((baseline or {}).get("ssim_mean"))
    baseline_psnr = finite_float((baseline or {}).get("psnr_mean"))
    baseline_beta = None
    by_act = {str(r.get("method")): r for r in act_rows}
    if "baseline_mcica" in by_act:
        baseline_beta = finite_float(by_act["baseline_mcica"].get("beta_attenuation_mean"))

    def delta(value: object, base: float | None, digits: int = 3) -> str:
        v = finite_float(value)
        if v is None or base is None:
            return "--"
        d = v - base
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:.{digits}f}"

    table_lines = []
    for r in rows:
        table_lines.append(
            f"{esc(label(r.get('method')))} & {mean_std(r, 'ssim', 4)} & {delta(r.get('ssim_mean'), baseline_ssim, 4)} & {mean_std(r, 'psnr', 3)} & {delta(r.get('psnr_mean'), baseline_psnr, 3)} & {mean_std(r, 'param_l2_error', 3)} & {mean_std(r, 'runtime_sec', 3)} \\\\"
        )
    act_lines = []
    for r in act_rows:
        act_lines.append(
            f"{esc(label(r.get('method')))} & {mean_std(r, 'activation_map_corr', 4)} & {mean_std(r, 'activation_map_corr_cluster', 4)} & "
            f"{mean_std(r, 'activation_map_corr_dilated', 4)} & {mean_std(r, 'activation_dice', 4)} & {mean_std(r, 'activation_percent_retained', 3)} & "
            f"{mean_std(r, 'beta_attenuation', 3)} & {delta(r.get('beta_attenuation_mean'), baseline_beta, 3)} & {mean_std(r, 'false_activation_outside_cluster', 3)} & "
            f"{mean_std(r, 'false_activation_outside_cluster_mean_norm', 3)} \\\\"
        )
    v1_lines = [
        f"{esc(r['label'])} & {r['ssim']:.3f} & {r['psnr']:.3f} & {r['param_l2']:.3f} & {r['runtime']:.3f} \\\\"
        for r in V1_REFERENCE_ROWS
    ]

    def aggregate_group(rows_: list[dict], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict]:
        groups: dict[tuple[str, ...], list[dict]] = {}
        for row in rows_:
            group = tuple(str(row.get(k, "")) for k in keys)
            groups.setdefault(group, []).append(row)
        out = []
        for group, rr in sorted(groups.items()):
            row = {k: v for k, v in zip(keys, group)}
            for metric in metrics:
                vals = [finite_float(x.get(metric)) for x in rr]
                vals = [v for v in vals if v is not None]
                row[f"{metric}_mean"] = float(np.mean(vals)) if vals else None
                row[f"{metric}_std"] = float(np.std(vals)) if vals else None
            out.append(row)
        return out

    leakage_agg = aggregate_group(
        leakage_rows,
        ("method", "region"),
        ("r2_task", "r2_motion", "r2_task_given_motion", "r2_motion_given_task", "r2_shared", "leakage_glm_beta_ratio", "beta_attenuation_vs_true"),
    )
    leakage_lines = []
    for r in leakage_agg:
        if str(r.get("region")) not in {"cluster", "brain"}:
            continue
        leakage_lines.append(
            f"{esc(label(r.get('method')))} & {esc(r.get('region'))} & {mean_std(r, 'r2_task', 4)} & {mean_std(r, 'r2_motion', 4)} & {mean_std(r, 'r2_task_given_motion', 4)} & {mean_std(r, 'r2_motion_given_task', 4)} & {mean_std(r, 'leakage_glm_beta_ratio', 3) if finite_float(r.get('leakage_glm_beta_ratio_mean')) is not None else mean_std(r, 'beta_attenuation_vs_true', 3)} \\\\"
        )
    variance_agg = aggregate_group(
        variance_rows,
        ("method",),
        ("median_variance_reduction", "inside_cluster_median_variance_reduction", "outside_cluster_median_variance_reduction", "pct_voxels_below_identity"),
    )
    variance_lines = [
        f"{esc(label(r.get('method')))} & {mean_std(r, 'median_variance_reduction', 3)} & {mean_std(r, 'inside_cluster_median_variance_reduction', 3)} & {mean_std(r, 'outside_cluster_median_variance_reduction', 3)} & {mean_std(r, 'pct_voxels_below_identity', 3)} \\\\"
        for r in variance_agg
    ]
    audit_lines = [
        f"{esc(r.get('area'))} & {esc(r.get('status'))} & {esc(r.get('evidence'))} \\\\"
        for r in audit_rows
    ]
    subject_text = ", ".join(esc(s) for s in subjects) if subjects else "--"
    method_text = ", ".join(esc(m) for m in methods) if methods else "--"
    results_root = esc(summary.get("results_root", "--"))
    n_subjects = int(summary.get("n_subjects", 0) or 0)
    completed_text = esc(summary.get("completed_subject_note", ""))
    rebuild_note = esc(summary.get("rebuild_note", ""))
    param_note = esc(summary.get("param_l2_note", ""))
    sanity = summary.get("activation_metric_sanity", {}) or {}
    sanity_cases = sanity.get("cases", []) or []
    sanity_status = "passed" if sanity.get("all_passed") else "failed or incomplete"
    sanity_lines = []
    for case in sanity_cases:
        metrics = case.get("metrics", {}) or {}
        sanity_lines.append(
            f"{esc(case.get('name'))} & {esc('PASS' if case.get('passed') else 'FAIL')} & "
            f"{_safe_tex_number(metrics.get('activation_map_corr'), 4)} & "
            f"{_safe_tex_number(metrics.get('beta_attenuation'), 3)} & "
            f"{_safe_tex_number(metrics.get('false_activation_outside_cluster_mean_norm'), 3)} & "
            f"{esc(case.get('diagnostic_note', ''))} \\\\"
        )
    sanity_text = "\n".join(sanity_lines) if sanity_lines else "\\multicolumn{6}{l}{Sanity suite output unavailable.} \\\\"
    act_diag = summary.get("activation_metric_diagnostics", {}) or {}
    act_diag_text = (
        f"Subjects checked: {int(act_diag.get('n_subjects_checked', 0) or 0)}. "
        f"Same voxel space across checked subjects: {esc(act_diag.get('same_voxel_space_all_subjects', False))}. "
        f"Cluster within brain mask for all checked subjects: {esc(act_diag.get('cluster_within_mask_all_subjects', False))}. "
        f"NaN beta counts (hat/true): {int(act_diag.get('nan_beta_hat_total', 0) or 0)}/{int(act_diag.get('nan_beta_true_total', 0) or 0)}. "
        f"GLM input: {esc(act_diag.get('glm_input', 'unknown'))}. "
        f"Maximum absolute centered-regressor mean across checks: {_safe_tex_number(act_diag.get('h_centered_mean_max_abs'), 4)}."
    )
    rep_cases = summary.get("activation_visualization_cases", []) or []
    rep_case_text = "; ".join(
        f"{esc(str(c.get('subject')))} tp{int(c.get('time_index', 0)):03d} ({esc(str(c.get('motion_label', '')).replace('_', ' '))}, h={float(c.get('h_value', 0.0)):.2f}, L2={float(c.get('param_l2_error', 0.0)):.2f})"
        for c in rep_cases
    )
    mm = summary.get("methodology_meta") or {}
    cfg_m = mm.get("config") or {}
    ds_esc = esc(str(mm.get("dataset_root", "--")))
    task_te = esc(str(mm.get("task", "motorloc")))
    rep_s = esc(str(mm.get("representative_subject", "--")))
    dataset_name_tex = esc(str(mm.get("dataset_name", "ds002336")))
    dataset_doi_tex = esc(str(mm.get("dataset_doi", "")))
    preprocessing_caveat_tex = esc(str(mm.get("preprocessing_caveat", "")))
    clean_bold_definition_tex = esc(
        str(
            mm.get(
                "clean_bold_definition",
                "an observed low-motion BOLD frame from that local copy before synthetic activation or synthetic rigid motion is injected. It still contains natural physiological and task-related variation and is not a motion-free phantom.",
            )
        )
    )
    dataset_source_desc_tex = esc(str(mm.get("dataset_source_description", "Local copy of OpenNeuro ds002336 motor localizer")))
    realism_note_tex = esc(str(mm.get("realism_note", "")))
    is_synthetic_pseudo3d = bool(mm.get("is_synthetic_pseudo3d", False))
    sh = mm.get("bold_shape_xyz_t")
    shape_txt = esc(_shape_text(sh)) if sh else "--"
    sampled_shape = mm.get("sampled_bold_shape_xyz_t")
    sampled_shape_txt = esc(_shape_text(sampled_shape)) if sampled_shape else "--"
    tr_s = mm.get("tr_seconds")
    tr_txt = f"{float(tr_s):.4f}" if finite_float(tr_s) is not None else "--"
    nv = mm.get("n_volumes_full_run")
    nv_txt = str(int(nv)) if nv is not None else "--"
    vx = mm.get("voxel_size_mm")
    if vx and len(vx) >= 3:
        vx_txt = esc(f"({float(vx[0]):.3f}, {float(vx[1]):.3f}, {float(vx[2]):.3f}) mm")
    else:
        vx_txt = "--"
    psc_txt = _safe_tex_number(mm.get("psc_cluster_pct"), 2) if finite_float(mm.get("psc_cluster_pct")) is not None else "--"
    snra_txt = _safe_tex_number(mm.get("snr_activation_cluster"), 2) if finite_float(mm.get("snr_activation_cluster")) is not None else "--"
    mask_rows = mm.get("mask_table") or []
    mask_tex = "\n".join(
        f"{esc(r['subject'])} & {int(r['analysis'])} & {int(r['display'])} & {float(r['ratio']):.3f} \\\\"
        for r in mask_rows
    ) or "\\multicolumn{4}{l}{No mask rows were computed.} \\\\"
    subject_shape_rows = mm.get("subject_shape_table") or []
    shape_table_tex = "\n".join(
        f"{esc(str(r.get('subject')))} & {esc(_shape_text(r.get('shape')))} & {_safe_tex_number(r.get('tr_seconds'), 3)} \\\\"
        for r in subject_shape_rows
    ) or "\\multicolumn{3}{l}{No subject shape rows were available.} \\\\"
    full_shape_summary_txt = esc(str(mm.get("full_run_shape_summary", "--")))
    ref_rows = mm.get("reference_table") or []
    ref_tex = "\n".join(
        f"{esc(str(r.get('subject')))} & {int(r.get('medoid_index', -1))} & {esc(str(r.get('selected_indices_text', '--')))} & {_safe_tex_number(r.get('selected_mean_discrepancy'), 3)} \\\\"
        for r in ref_rows
    ) or "\\multicolumn{4}{l}{Reference-selection rows unavailable.} \\\\"
    mot = mm.get("motion_param_summary") or {}
    mot_tr = _safe_tex_number(mot.get("translation_l2_min"), 3) + "--" + _safe_tex_number(mot.get("translation_l2_max"), 3) if mot else "--"
    mot_rr = _safe_tex_number(mot.get("rotation_l2_deg_min"), 3) + "--" + _safe_tex_number(mot.get("rotation_l2_deg_max"), 3) if mot else "--"
    n_basis = int(cfg_m.get("n_basis", 0) or 0)
    k_ref = int(cfg_m.get("k_ref", 0) or 0)
    ref_stride = int((cfg_m.get("amortized") or {}).get("downsample_stride", 4) or 4)
    amp_frac = float((cfg_m.get("activation") or {}).get("amplitude_fraction", 0.05) or 0.05)
    sig = (cfg_m.get("activation") or {}).get("sigma_vox", [4, 4, 3])
    sig_txt = esc(str(sig))
    coupling = esc(str((cfg_m.get("activation") or {}).get("coupling", "low")))
    bc = cfg_m.get("baseline") or {}
    adapt_s = cfg_m.get("adaptive_static") or {}
    adapt_i = cfg_m.get("adaptive_iterative") or {}
    dr = cfg_m.get("direct_refine") or {}
    amort_cfg = cfg_m.get("amortized") or {}
    act_props = mm.get("activation_properties") or {}
    centers_vox = act_props.get("centers_vox") or []
    centers_world = act_props.get("centers_world") or []
    centers_vox_txt = esc("; ".join("(" + ", ".join(f"{float(v):.1f}" for v in center) + ")" for center in centers_vox)) if centers_vox else "--"
    centers_world_txt = esc("; ".join("(" + ", ".join(f"{float(v):.2f}" for v in center) + ")" for center in centers_world if center)) if centers_world else "--"
    activation_tex = (
        f"Cluster center voxel(s) & {centers_vox_txt} \\\\\n"
        f"Cluster center world coord(s) & {centers_world_txt} \\\\\n"
        f"Hemisphere & {esc(str(act_props.get('hemisphere', '--')))} \\\\\n"
        f"Approximate anatomy & {esc(str(act_props.get('anatomy', '--')))} \\\\\n"
        f"Radius / shape & Gaussian mixture with $\\sigma={sig_txt}$ voxels; evaluation cluster is half-max support $C$ \\\\\n"
        f"Cluster voxel count & {int(act_props.get('cluster_voxels', 0) or 0)} \\\\\n"
        f"Peak amplitude & {_safe_tex_number(act_props.get('peak_amplitude'), 3)} \\\\\n"
        f"Mean amplitude in $C$ & {_safe_tex_number(act_props.get('mean_cluster_amplitude'), 3)} \\\\\n"
        f"Percent signal change in $C$ & {psc_txt}\\,\\% \\\\"
    )
    feature_dims = mm.get("feature_dims") or {}
    current_feat_txt = str(int(feature_dims.get("current_feature_dim", 0) or 0)) if feature_dims else "--"
    expanded_feat_txt = str(int(feature_dims.get("expanded_feature_dim", 0) or 0)) if feature_dims else "--"
    feature_ratio_txt = _safe_tex_number(feature_dims.get("expanded_reference_to_corrupted_ratio"), 3) if feature_dims else "--"
    fsl_cmd_tex = esc(str(mm.get("fsl_command", "mcflirt -in <input> -out <output> -cost normcorr -plots -mats")))
    ab_rows = summary.get("oracle_ablation_rows") or []
    ab_tex = "\n".join(
        (
            f"{esc(str(r.get('ablation', '')))} & {esc(str(r.get('real_bold', '')))} & {esc(str(r.get('motion', '')))} & "
            f"{esc(str(r.get('oracle', '')))} & {esc(str(r.get('interpolation', '')))} & {_safe_tex_number(r.get('rho_beta'), 4)} & "
            f"{_safe_tex_number(r.get('rho_C'), 4)} & {_safe_tex_number(r.get('rho_Cd'), 4)} & {_safe_tex_number(r.get('atten'), 3)} & "
            f"{_safe_tex_number(r.get('fnm'), 3)} \\\\"
        )
        for r in ab_rows
    ) or "\\multicolumn{10}{l}{Oracle ablation table unavailable (missing ground-truth payloads).} \\\\"

    methodology_detail_tex = (
        r"\subsection{Dataset and preprocessing level of clean BOLD data}"
        "\nThe benchmark uses the dataset rooted at \\texttt{"
        + ds_esc
        + "} and identified by local metadata as \\textit{"
        + dataset_name_tex
        + ("} (OpenNeuro dataset ds002336" if not is_synthetic_pseudo3d else "}")
        + (", DOI \\texttt{" + dataset_doi_tex + "}" if dataset_doi_tex != "--" and dataset_doi_tex else "")
        + (")." if not is_synthetic_pseudo3d else ".")
        + " The Step~2 runner reads BOLD NIfTI volumes plus BIDS JSON/TSV sidecars only; it does not read T1/anatomical images, surface models, or atlas labels. "
        + "In this report, $v^{clean}_t$ means "
        + clean_bold_definition_tex
        + " "
        + realism_note_tex
        + "\n\n\\begin{center}\\small\n\\begin{tabular}{@{}ll@{}}\n\\toprule\nDataset property & Value \\\\\n\\midrule\n"
        + "Data source & " + dataset_source_desc_tex + " \\\\\n"
        + "Subjects & " + subject_text + " \\\\\n"
        + "Representative full-run shape & " + shape_txt + " \\\\\n"
        + "All configured full-run shapes & " + full_shape_summary_txt + " \\\\\n"
        + "TR (s) & " + tr_txt + " \\\\\n"
        + "Voxel size & " + vx_txt + " \\\\\n"
        + "Preprocessing status & " + preprocessing_caveat_tex + " \\\\\n"
        + "T1 used? & No \\\\\n"
        + "Clean BOLD definition & " + clean_bold_definition_tex + " \\\\\n"
        + "\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\begin{center}\\small\n\\begin{tabular}{@{}lcc@{}}\n\\toprule\nSubject & Full-run BOLD shape & TR (s) \\\\\n\\midrule\n"
        + shape_table_tex
        + "\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\paragraph{Preprocessing caveat.} "
        + preprocessing_caveat_tex
        + "\n\n\\subsection{Analysis mask and display mask construction}"
        + "\nThe analysis mask is constructed before synthetic activation or synthetic motion are applied. Let $\\bar v_R(x)$ be the mean of the selected clean reference frames and let $v^{clean}_{t_0}(x)$ be the first clean benchmark frame. The code thresholds both volumes with the configured Otsu rule and forms their union:"
        + "\n\\[\n\\bar v_R(x)=\\frac{1}{|R|}\\sum_{t\\in R} v^{clean}_t(x), \\qquad\n\\Omega_0 = \\big(\\bar v_R(x)>\\tau_{\\mathrm{Otsu}}\\big) \\cup \\big(v^{clean}_{t_0}(x)>\\tau_{\\mathrm{Otsu}}\\big).\n\\]"
        + "\nIt then applies the morphology used in \\texttt{mcica/brain\\_mask.py}: keep the largest connected component, fill holes, and optionally erode/dilate (both zero iterations in the current resolved config). The stricter display mask is a visualization-only erosion/cleanup of the saved analysis mask:"
        + "\n\\[\n\\Omega = \\mathrm{MorphClean}(\\Omega_0), \\qquad \\Omega_{disp}=\\mathrm{DisplayErode}(\\Omega).\n\\]"
        + "\n\\begin{quote}\\textbf{Metrics are computed on the analysis mask $\\Omega$; figures are rendered with a stricter visualization-only display mask to suppress skull/extracranial halo.}\\end{quote}"
        + "\n\n\\begin{center}\\small\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nSubject & $|\\Omega|$ & Display voxels & Display/$|\\Omega|$ \\\\\n\\midrule\n"
        + mask_tex
        + "\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\subsection{Low-motion reference selection with Version~1 medoid-neighbour logic}"
        + "\nReference frames are selected on each subject's original clean BOLD run before synthetic activation or synthetic motion are applied. The selection is subject-specific. Using the downsampled run (stride $s="
        + str(ref_stride)
        + "$ voxels), the code computes weighted principal-axis features $(c_i,U_i)$ for every timepoint inside a coarse intensity mask. For every pair of timepoints $(i,j)$ it searches right-handed axis sign flips, estimates the rigid map implied by the principal axes, and records mean masked coordinate displacement:"
        + "\n\\[\n d(i,j)=\\frac{1}{|\\mathcal{S}|}\\sum_{x\\in\\mathcal{S}}\\left\\|R_{ij}x+t_{ij}-x\\right\\|_2.\n\\]"
        + "\nThe medoid index is"
        + "\n\\[\n m=\\arg\\min_i \\sum_j d(i,j),\n\\]"
        + "\nand the final reference set keeps the $K="
        + str(k_ref)
        + "$ nearest neighbours to that medoid:"
        + "\n\\[\nR=\\{v^{clean}_{j}: j\\in \\mathrm{nearestK}(m; d(m,\\cdot))\\}.\n\\]"
        + "\nBecause Step~2 later contaminates those references with the same synthetic activation field and full-run task timing, reference contamination by task-like signal is possible by construction."
        + "\n\n\\begin{center}\\small\n\\begin{tabular}{@{}lp{0.10\\linewidth}p{0.46\\linewidth}p{0.20\\linewidth}@{}}\n\\toprule\nSubject & Medoid & Selected reference indices & Mean selected discrepancy \\\\\n\\midrule\n"
        + ref_tex
        + "\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\subsection{Synthetic activation field construction}"
        + "\nFor the default \\texttt{motor\\_like} setting, the simulator builds $A(x)$ as a bilateral Gaussian mixture inside the functional mask, with center locations saved in the activation sidecar. The evaluation cluster $C$ is the half-maximum support of that smooth field, so $A(x)$ is generally nonzero outside $C$ within the brain mask because of Gaussian tails. With $h(t)$ the normalized task regressor, the synthetic benchmark is"
        + "\n\\[\nA_t(x)=h(t)A(x), \\qquad v^{true}_t(x)=v^{clean}_t(x)+A_t(x), \\qquad v^{corr}_t=T(\\delta_t)v^{true}_t.\n\\]"
        + "\n\\begin{quote}The activation is controlled and BOLD-like, not a full physiological simulation. It is designed to create known ground truth for testing whether correction methods preserve task-like signal.\\end{quote}"
        + "\n\n\\begin{center}\\small\n\\begin{tabular}{@{}ll@{}}\n\\toprule\nActivation property & Value \\\\\n\\midrule\n"
        + activation_tex
        + "\n\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\subsection{Activation amplitude and realism}"
        + "\nFor representative subject \\texttt{"
        + rep_s
        + "}, the saved synthetic field yields cluster-level percent signal change $PSC_C="
        + psc_txt
        + "\\,\\%$ and an effect-to-noise ratio $SNR_A="
        + snra_txt
        + "$ when compared with natural clean-BOLD variation inside $C$. These magnitudes are intentionally BOLD-like rather than biologically exact. They should be interpreted as an activation-preservation stress test, not as a full physiological motor-cortex simulator."
        + "\n\n\\subsection{Task regressor and HRF construction}"
        + "\nTask timing comes from \\texttt{task-motorloc\\_events.tsv}. Frames are mapped to seconds with the run TR (" + tr_txt + " s). The implementation first builds a binary boxcar $s(t)$ from events whose \\texttt{trial\\_type} contains the configured label substring, then convolves it with the canonical difference-of-gamma HRF from \\texttt{synthetic\\_activation.py}:"
        + "\n\\[\ns(t)=\\sum_k \\mathbf{1}_{[on_k,\,off_k]}(t), \\qquad h(t)=\\frac{(s * \\mathrm{HRF})(t)-\\min_t (s * \\mathrm{HRF})(t)}{\\max_t (s * \\mathrm{HRF})(t)-\\min_t (s * \\mathrm{HRF})(t)+\\epsilon}.\n\\]"
        + "\nThe simulator uses this non-centred normalized $h(t)$ directly for activation injection; centering is only applied later inside GLM diagnostics. Representative visualization frames in the current saved run were the subsampled benchmark indices "
        + esc(", ".join(str(int(x)) for x in (act_props.get("visualization_time_indices") or [])))
        + "."
        + "\n\n\\subsection{Synthetic motion generation}"
        + "\nTranslations are sampled uniformly in $[-0.25,0.25]$ voxels per axis and rotations are sampled from $\\{-2^\\circ,-1^\\circ,0,1^\\circ,2^\\circ\\}$ per Euler axis. A coupling level of \\texttt{"
        + coupling
        + "} adds a directed component proportional to $h(t)$ before clipping. Forward motion parameters are stored in voxel / degree units, and exact inverse parameters are saved framewise for oracle evaluation. Across the current saved benchmark frames, translation L2 ranged from "
        + mot_tr
        + " voxels and rotation L2 ranged from "
        + mot_rr
        + " degrees."
        + "\n\n\\subsection{Interpolation and resampling choices}"
        + "\n\\begin{center}\\small\n\\begin{tabular}{@{}p{0.30\\linewidth}p{0.18\\linewidth}p{0.44\\linewidth}@{}}\n\\toprule\nOperation & Order / tool & Notes \\\\\n\\midrule\nSynthetic forward motion & cubic (3) & \\texttt{apply\\_transform\\_from\\_array}(\\ldots, order=3) \\\\\nOracle inverse & 1 / 3 / 5 in ablation & Same routine as simulator; interpolation order is an explicit oracle-ablation factor \\\\\nBaseline / amortized / flow reconstruction & cubic (3) & Candidate corrected images come from transformed copies of the corrupted frame \\\\\nAdaptive direct refine & Powell + masked MSE & Continuous rigid warp optimized on cubic-resampled images \\\\\nFSL MCFLIRT & \\texttt{mcflirt} & Actual command: \\texttt{"
        + fsl_cmd_tex
        + "} with no explicit \\texttt{-refvol} in the current wrapper \\\\\n\\bottomrule\\end{tabular}\\end{center}"
        + "\nDifferences in interpolation can alter partial-volume mixing and therefore shift SSIM, $\\rho_C$, and outside-cluster leakage even when motion parameters are otherwise favourable."
        + "\n\n\\subsection{Candidate transform basis construction}"
        + "\nThe shared helper \\texttt{build\\_basis\\_from\\_corrupted} first computes a gross principal-axes prealignment of the corrupted frame to the mean reference, then builds a transform pool from a paper-style rotation grid plus small random translations around that prealignment. Identity is retained, duplicate candidates are removed, and the pool is clipped to the configured motion bounds. In the current run the nominal target size was $M="
        + str(n_basis)
        + "$ candidates."
        + "\n\n\\begin{center}\\small\n\\begin{tabular}{@{}p{0.22\\linewidth}p{0.20\\linewidth}p{0.48\\linewidth}@{}}\n\\toprule\nMethod family & Candidate basis & Notes \\\\\n\\midrule\nBaseline MCICA & Fixed transformed-copy pool & Uses principal-axes prealignment plus paper-style transform pool; current baseline config "
        + esc(str(bc))
        + " \\\\\nAmortized current / expanded & Same transformed-copy pool & Different feature encoders; reconstruction uses weighted transform-space estimate \\\\\nFlow MCICA & Same transformed-copy pool & Optimizes a flow-based objective over the same corrected-volume basis \\\\\nAdaptive static & Coarse + local refined pool & Current config "
        + esc(str(adapt_s))
        + " \\\\\nAdaptive iterative & Roundwise candidate populations & Current config "
        + esc(str(adapt_i))
        + " \\\\\nAdaptive direct refine & No discrete basis after seeding & Starts from adaptive-static seed, then optimizes a continuous transform \\\\\nAdaptive hybrid & Iterative seed + direct refine & Reuses iterative seed before continuous refinement \\\\\nFSL MCFLIRT & None & Conventional registration baseline rather than MCICA basis mixing \\\\\n\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\subsection{Data dimensions and tensors}"
        + "\n\\begin{center}\\small\n\\begin{tabular}{@{}lll@{}}\n\\toprule\nQuantity & Meaning & Typical shape \\\\\n\\midrule\n$v_t$ & Full 3D BOLD frame & $N_x\\times N_y\\times N_z$ \\\\\n$v_\\Omega$ & Masked vector used by metrics/objectives & $|\\Omega|$ \\\\\n$R$ & Reference stack & $K\\times |\\Omega|$ \\\\\n$B$ & Candidate corrected-volume basis & $M\\times |\\Omega|$ \\\\\n$p$ & Basis weights & $M$ \\\\\n$X(p)$ & Target-plus-reference stack for baseline MCICA & $(K+1)\\times |\\Omega|$ \\\\\nCurrent amortized feature & Downsampled corrupted + mean/std of references & $"
        + current_feat_txt
        + "$ dims in representative case \\\\\nExpanded amortized feature & Current feature + robust stats + spatial filters + PCA + histograms & $"
        + expanded_feat_txt
        + "$ dims; reference/corrupted ratio "
        + feature_ratio_txt
        + " \\\\\nBenchmark sampled clean stack & Report-time subset used for simulation/evaluation & "
        + sampled_shape_txt
        + " \\\\\n\\bottomrule\\end{tabular}\\end{center}"
        + "\n\n\\subsection{Baseline, adaptive, amortized, flow, and FSL implementation details}"
        + "\nBaseline MCICA uses the manual Eq.~11--13 style joint updates implemented in \\texttt{baseline\\_mcica.py}: it alternates explicit updates of the square unmixing matrix $W$, basis weights $p$, and Lagrange multiplier $\\lambda$ under the norm constraint on $p$. The current resolved baseline config is "
        + esc(str(bc))
        + "."
        + "\nAmortized MCICA replaces per-case optimization of $p$ with a learned one-pass predictor. The current feature encoder uses downsampled corrupted intensities plus reference mean/std; the expanded encoder adds robust statistics, PCA summaries, spatial filters, and histograms."
        + "\nFlow MCICA keeps the transformed-copy basis but swaps the linear Infomax-style scoring family for a small invertible-flow objective."
        + "\nAdaptive static uses a coarse candidate scan followed by local refinement; adaptive iterative repeats candidate-generation rounds; adaptive direct refine runs Powell search on masked MSE between the transformed corrupted frame and the mean reference, with no correlation term in the current implementation; adaptive hybrid applies that same direct refinement after iterative seeding."
        + "\nFSL MCFLIRT is invoked through the exact command shown above and evaluated on the same saved corrupted 4D series, with no explicit \\texttt{-refvol} passed by the current wrapper."
        + "\n\n\\subsection{Oracle ablation and residual diagnostics}"
        + "\nControlled ablations on representative subject \\texttt{"
        + rep_s
        + "} are recomputed directly from saved activation/motion payloads during report generation. They isolate how much of the remaining oracle discrepancy arises from interpolation, real BOLD background structure, and sparse whole-mask correlation effects rather than from bookkeeping errors."
        + "\n\n\\begin{center}\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}p{0.22\\linewidth}cccccrrrrr@{}}\n\\toprule\nAblation & Real BOLD? & Motion? & Oracle? & Interp. & $\\rho_\\beta$ & $\\rho_C$ & $\\rho_{C\\oplus}$ & $\\mathrm{Atten}_C$ & FN$_m$ \\\\\n\\midrule\n"
        + ab_tex
        + "\\bottomrule\\end{tabular}\\end{center}"
        + "\nThe zero-BOLD oracle ablation removes anatomical clutter, while the order-1/order-5 rows expose interpolation sensitivity. The dedicated oracle residual figure in the methodology section should be read together with this table."
        + "\n\n\\subsection{Variance-scatter methodology and readable case study}"
        + "\nVariance scatter computes voxelwise temporal variance on the corrupted 4D series and on each corrected 4D series, then compares those values inside and outside the known activation cluster. The main per-subject figure is a broad method-by-method diagnostic, while the new readable case-study panel zooms one representative method and adds reduction distributions by method so inside-cluster collapse and outside-cluster cleanup are easier to see."
        + "\n\n\\subsection{Limitations, fairness, and uncertainty}"
        + "\nThis benchmark is activation-aware and scientifically useful, but it is still a controlled synthetic study. Same-run references can contain task-like signal, transformed-volume methods and MCFLIRT do not share identical implicit reference choices or interpolation behaviour, and whole-mask activation metrics remain sensitive to sparse off-cluster leakage. Bootstrap confidence intervals, matched-runtime parity studies, and a deeper FSL interpolation/orientation audit remain future work."
    )
    def is_presentation_figure(rel: str) -> bool:
        return "/presentation/" in rel

    def is_expanded_figure(rel: str) -> bool:
        return "/expanded/" in rel

    def is_supplementary_figure(rel: str) -> bool:
        stem = Path(rel).stem
        return (
            "/variance_scatter/" in rel
            or "/mask_diagnostics/" in rel
            or "/adaptive_iterative_diagnostics/" in rel
            or ("/presentation/" in rel and stem.endswith("_supplementary"))
            or ("/activation_visualization/" in rel and stem.endswith("_supplementary"))
            or ("/beta_map_visualization/" in rel and stem.endswith("_supplementary"))
        )

    def figure_label(rel: str) -> str:
        label_map = {
            "figures/presentation/figureA_synthetic_activation_story.png": "\\label{fig:presentation_activation_story}",
            "figures/presentation/figureB_clean_true_corrupted_story.png": "\\label{fig:presentation_clean_true_corrupted_story}",
            "figures/presentation/figureC_method_preservation_medium_motion.png": "\\label{fig:presentation_method_preservation}",
            "figures/presentation/storyboard_activation_motion_methods.png": "\\label{fig:presentation_storyboard}",
            "figures/report_summary/motion_activation_tradeoff_scatter.png": "\\label{fig:motion_activation_tradeoff}",
            "figures/report_summary/activation_washing_scatter.png": "\\label{fig:activation_washing_scatter}",
            "figures/methodology_v3/figure_v3_activation_timecourse_and_slices.png": "\\label{fig:v3_activation_story}",
            "figures/methodology_v3/figure_v3_clean_true_corrupt_grid.png": "\\label{fig:v3_clean_corrupt_grid}",
            "figures/methodology_v3/figure_v3_oracle_residual_diagnostic.png": "\\label{fig:v3_oracle_diagnostic}",
            "figures/expanded/fig_fc_all_methods_overlay.png": "\\label{fig:expanded_fc_overlay}",
            "figures/expanded/fig_fc_group_level.png": "\\label{fig:expanded_fc_group}",
            "figures/expanded/fig_mae_aggregate_bar.png": "\\label{fig:expanded_mae_bar}",
            "figures/expanded/fig_motion_stratified.png": "\\label{fig:expanded_motion_bins}",
            "figures/expanded/fig_signed_residuals.png": "\\label{fig:expanded_signed_residuals}",
            "figures/expanded/fig_pareto_ssim_runtime.png": "\\label{fig:expanded_pareto_ssim}",
            "figures/expanded/fig_pareto_rhoC_runtime.png": "\\label{fig:expanded_pareto_rhoC}",
            "figures/expanded/fig13b_ssim_vs_rhoC_bootstrap.png": "\\label{fig:expanded_bootstrap_ssim_rhoC}",
            "figures/expanded/fig14b_washing_leakage_bootstrap.png": "\\label{fig:expanded_bootstrap_washing}",
            "figures/expanded/fig_multicriteria_ranking.png": "\\label{fig:expanded_ranking}",
            "figures/expanded/mi_over_time_mean_sem.png": "\\label{fig:v6_mi_time}",
            "figures/expanded/mean_pairwise_mi_v6.png": "\\label{fig:v6_pairwise_mi}",
            "figures/expanded/motion_trace_sub-xp101_v6.png": "\\label{fig:v6_motion_trace}",
            "figures/expanded/mae_vs_interpolation_floor_scatter_v6.png": "\\label{fig:v6_mae_floor_scatter}",
            "figures/expanded/mae_ratio_to_oracle_floor_v6.png": "\\label{fig:v6_mae_floor_ratio}",
            "figures/expanded/distance_binned_fc_v6.png": "\\label{fig:v6_distance_fc}",
            "figures/expanded/subject_qc_violins_v6.png": "\\label{fig:v6_subject_qc}",
            "figures/expanded/objective_failure_flags_v6.png": "\\label{fig:v6_failure_flags}",
            "figures/expanded/reference_count_sweep_v6.png": "\\label{fig:v6_reference_sweep}",
            "figures/expanded/adaptive_direct_v2_tradeoff.png": "\\label{fig:v6_direct_v2_tradeoff}",
            "figures/expanded/adaptive_direct_v2_beta_maps.png": "\\label{fig:v6_direct_v2_beta_maps}",
            "figures/expanded/adaptive_iterative_v2_ancestry.png": "\\label{fig:v6_iterative_v2}",
            "figures/expanded/high_motion_stress_v6.png": "\\label{fig:v6_high_motion}",
        }
        return label_map.get(rel, "")

    def build_presentation_figure_text(entries: list[tuple[str, str]]) -> str:
        blocks: list[str] = []
        for rel, caption in entries:
            if rel == "figures/presentation/figureA_synthetic_activation_story.png":
                blocks.append(
                    "\\paragraph{Synthetic activation definition.}\n"
                    "This figure defines the known synthetic activation field used in the benchmark for one representative subject. The left panel shows a local HRF-convolved task-block window in seconds rather than frame index; internally the benchmark still uses frame indices, which are converted to seconds by multiplying by the run TR. The marked points $t_0$--$t_4$ are the exact timepoints used for the slice columns on the right. Here $h(t)$ is the scalar activation amplitude over time, while $A_t(x)=h(t)A(x)$ is the spatial activation field at time $t$. Because the regressor is normalized, labels such as $h(t)=0$, $0.4$, and $1.0$ simply mean no activation, partial relative activation amplitude, and peak relative activation amplitude for the imposed field.\n\n"
                )
            elif rel == "figures/presentation/figureB_clean_true_corrupted_story.png":
                blocks.append(
                    "\\paragraph{Activation induction vs motion corruption.}\n"
                    "This figure visually separates activation induction from motion corruption at one representative peak-activation timepoint. The activation-containing truth differs from the clean image only because of the known synthetic activation, while the corrupted image further differs because of the applied rigid motion. This ordering is deliberate: correction methods should remove motion while preserving the imposed activation.\n\n"
                )
            elif rel == "figures/presentation/figureC_method_preservation_medium_motion.png":
                blocks.append(
                    "\\paragraph{Which methods keep activation while removing motion?}\n"
                    "This figure visually compares correction methods at a peak-activation timepoint. Good methods preserve the imposed activation inside the true cluster while minimizing motion-induced distortions and false outside-cluster signal. The oracle column is an upper-bound control, and the strongest practical methods should visually approach it.\n\n"
                )
            elif rel == "figures/presentation/storyboard_activation_motion_methods.png":
                blocks.append(
                    "\\paragraph{Slide-friendly storyboard.}\n"
                    "This compact asset condenses the whole benchmark story into one page for presentations: clean anatomy, synthetic activation, activation-bearing truth, motion corruption, oracle correction, a strong practical method, and a weak comparison method, plus an inset of the task time course.\n\n"
                )
            lbl = figure_label(rel)
            blocks.append(
                "\\begin{figure}[H]\n"
                "\\centering\n"
                f"\\includegraphics[width=0.98\\linewidth]{{\\detokenize{{{rel}}}}}\n"
                f"\\caption{{{caption_for_tex(caption, rel)}}}{lbl}\n"
                "\\end{figure}"
            )
        return "\n\n".join(blocks) if blocks else "No presentation figures were generated for this run."

    def build_figure_text(entries: list[tuple[str, str]], supplementary: bool) -> str:
        blocks: list[str] = []
        variance_intro_done = False
        activation_intro_done = False
        beta_intro_done = False
        mask_intro_done = False
        adaptive_intro_done = False
        presentation_intro_done = False
        methodology_v3_intro_done = False
        for rel, caption in entries:
            stem = Path(rel).stem
            if "/methodology_v3/" in rel and not methodology_v3_intro_done:
                blocks.append(
                    "\\subsection{Methodology clarification figures}\n"
                    "These large panels were added for \\texttt{Improvementv3.md}: they restate the activation time course in seconds, separate activation induction from motion corruption on the same slices, and visualize oracle residuals next to the known activation field.\n\n"
                )
                methodology_v3_intro_done = True
            if "/presentation/" in rel and supplementary and not presentation_intro_done:
                blocks.append(
                    "\\subsection{Supplementary presentation comparisons}\n"
                    "These extra presentation-style comparisons extend the main method-preservation figure to additional representative motion regimes while keeping the same brain-only display mask and visual conventions.\n\n"
                )
                presentation_intro_done = True
            if "/activation_visualization/" in rel and not activation_intro_done:
                if supplementary and stem.endswith("_supplementary"):
                    blocks.append(
                        "\\subsection{Supplementary activation overlays for additional methods}\n"
                        "These panels retain the same representative subject-cases and brain-only display mask as the main report, but show the additional amortized, flow, and adaptive-iterative variants on larger cropped slices for easier side-by-side comparison.\n\n"
                    )
                elif (not supplementary) and (not stem.endswith("_supplementary")):
                    blocks.append(
                        "\\subsection{Imposed activation and recovered activation maps across methods}\n"
                        "These subject-case panels answer the most direct visual question in the benchmark: where was activation imposed, and how much of it does each correction method keep? "
                        "Representative cases were chosen from high-activation time points and span low-, medium-, and high-motion settings. "
                        + (f"Current panels: {rep_case_text}. " if rep_case_text else "")
                        + "Within each panel the yellow contour is the true cluster $C$; color intensity inside the contour should resemble the imposed activation, fading indicates washing, displaced peaks indicate shifting, and colored signal outside the contour indicates motion masquerading as activation.\n\n"
                    )
                activation_intro_done = True
            if "/beta_map_visualization/" in rel and not beta_intro_done:
                if supplementary and stem.endswith("_supplementary"):
                    blocks.append(
                        "\\subsection{Supplementary beta-map panels for additional methods}\n"
                        "These supplementary beta-map panels show the same slices as the main report for the additional amortized, flow, and adaptive-iterative methods, again using the stricter brain-only display mask for visualization.\n\n"
                    )
                elif (not supplementary) and (not stem.endswith("_supplementary")):
                    blocks.append(
                        "\\subsection{True beta map vs. recovered beta maps}\n"
                        "These panels visualize the beta maps used for the activation-preservation metrics. They make the distinction between whole-mask beta-map correlation and cluster-only attenuation concrete: a method can preserve average amplitude inside $C$ yet still lose $\\rho_\\beta$ if it spreads task-like beta elsewhere in the mask.\n\n"
                    )
                beta_intro_done = True
            if "/variance_scatter/" in rel and not variance_intro_done:
                blocks.append(
                    "\\subsection{Per-subject variance scatter inside vs.\\ outside activation}\n"
                    "Each plot is \\emph{subject-specific}: voxelwise temporal variance of the corrupted versus corrected volumes "
                    "(stratified sample of masked voxels). Colors distinguish voxels inside versus outside the known synthetic "
                    "activation cluster (see legend); panels correspond to correction methods in a larger multi-row layout. The identity line marks unchanged temporal variance. In the current run, oracle and the adaptive direct/hybrid refinements push most points below identity, whereas adaptive iterative remains visibly unstable with many voxels at or above the identity line.\n\n"
                )
                variance_intro_done = True
            if "/mask_diagnostics/" in rel and not mask_intro_done:
                blocks.append(
                    "\\subsection{Mask diagnostics}\n"
                    "These QC figures compare the benchmark analysis mask with the stricter visualization-only display mask used for the report image panels. They are included so readers can verify that brain-only rendering removes extracranial halo without changing the metric mask.\n\n"
                )
                mask_intro_done = True
            if "/adaptive_iterative_diagnostics/" in rel and not adaptive_intro_done:
                blocks.append(
                    "\\subsection{Adaptive iterative ancestry diagnostics}\n"
                    "These QC panels summarize how the adaptive-iterative search evolves across candidate generations. They are supplementary diagnostics rather than primary benchmark figures and are used to judge whether the search stabilizes or drifts.\n\n"
                )
                adaptive_intro_done = True
            lbl = figure_label(rel)
            width = "0.98\\linewidth" if ("/presentation/" in rel or "/activation_visualization/" in rel or "/beta_map_visualization/" in rel or "/variance_scatter/" in rel) else "0.92\\linewidth"
            blocks.append(
                "\\begin{figure}[H]\n"
                + "\\centering\n"
                f"\\includegraphics[width={width}]{{\\detokenize{{{rel}}}}}\n"
                f"\\caption{{{caption_for_tex(caption, rel)}}}{lbl}\n"
                "\\end{figure}"
            )
        return "\n\n".join(blocks) if blocks else ("No supplementary diagnostic figures were generated for this run." if supplementary else "No main-report figures were generated for this run.")

    def build_expanded_figure_text(entries: list[tuple[str, str]]) -> str:
        blocks: list[str] = []
        for rel, caption in entries:
            lbl = figure_label(rel)
            width = "0.98\\linewidth" if ("fig_fc_all_methods_overlay" in rel or "fig_motion_stratified" in rel or "fig_signed_residuals" in rel) else "0.92\\linewidth"
            blocks.append(
                "\\begin{figure}[H]\n"
                "\\centering\n"
                f"\\includegraphics[width={width}]{{\\detokenize{{{rel}}}}}\n"
                f"\\caption{{{caption_for_tex(caption, rel)}}}{lbl}\n"
                "\\end{figure}"
            )
        return "\n\n".join(blocks) if blocks else "Expanded-comparison figures were not available for this rebuild."

    presentation_figure_entries = [(rel, caption) for rel, caption in figure_entries if is_presentation_figure(rel) and not is_supplementary_figure(rel)]
    expanded_figure_entries = [(rel, caption) for rel, caption in figure_entries if is_expanded_figure(rel)]
    main_figure_entries = [(rel, caption) for rel, caption in figure_entries if not is_supplementary_figure(rel) and not is_presentation_figure(rel) and not is_expanded_figure(rel)]
    supplementary_figure_entries = [(rel, caption) for rel, caption in figure_entries if is_supplementary_figure(rel) and not is_expanded_figure(rel)]
    presentation_figure_text = build_presentation_figure_text(presentation_figure_entries)
    main_figure_text = build_figure_text(main_figure_entries, supplementary=False)
    supplementary_figure_text = build_figure_text(supplementary_figure_entries, supplementary=True)
    expanded_figure_text = build_expanded_figure_text(expanded_figure_entries)
    leakage_text = "\n".join(leakage_lines) if leakage_lines else "\\multicolumn{7}{l}{No regression-leakage rows were available for this run.} \\\\"
    variance_text = "\n".join(variance_lines) if variance_lines else "\\multicolumn{5}{l}{No variance-scatter rows were available for this run.} \\\\"
    ranking_rows = list(expanded_report.get("ranking_rows", []) or [])
    try:
        ranking_rows.sort(key=lambda r: float(r.get("mean_rank")) if r.get("mean_rank") not in (None, "", "--") else float("inf"))
    except Exception:
        pass
    ranking_tex = "\n".join(
        f"{esc(METHOD_LABELS.get(str(r.get('method')), str(r.get('method'))))} & "
        f"{_safe_tex_number(r.get('ssim_mean'), 3)} & "
        f"{_safe_tex_number(r.get('rho_C_mean'), 3)} & "
        f"{_safe_tex_number(r.get('atten_C_mean'), 3)} & "
        f"{_safe_tex_number(r.get('FNm_mean'), 3)} & "
        f"{_safe_tex_number(r.get('fc_mean_abs'), 3)} & "
        f"{_safe_tex_number(r.get('runtime_mean'), 3)} & "
        f"{_safe_tex_number(r.get('mean_rank'), 2)} \\\\"
        for r in ranking_rows
    ) or "\\multicolumn{8}{l}{Expanded multi-criteria ranking table unavailable.} \\\\"
    expanded_log_lines = list(expanded_report.get("log_lines", []) or [])
    expanded_done = sum(1 for line in expanded_log_lines if "\tDONE\t" in line)
    expanded_skipped = [line for line in expanded_log_lines if "\tSKIPPED\t" in line]
    expanded_errors = [line for line in expanded_log_lines if "\tERROR\t" in line]
    expanded_status_text = (
        f"Completed sections: {expanded_done}. "
        + (f"Skipped: {esc('; '.join(expanded_skipped[:3]))}. " if expanded_skipped else "")
        + (f"Errors: {esc('; '.join(expanded_errors[:2]))}. " if expanded_errors else "")
    )
    expanded_section_text = (
        "\n\\section{Expanded Comparisons}"
        "\nThese additional diagnostics are post hoc analyses on the already-saved Step~2 outputs and keep the original method-comparison results intact. "
        "They follow the thesis-grounded evaluation chain requested in \\texttt{ImprovementV4}: mutual-information stability, interpolation-floor MAE, voxel-to-voxel FC cleaning, distance-dependent FC, subject-level QC, runtime--quality trade-offs, bootstrap uncertainty, and a combined ranking table. "
        "The most important new visual is the FC distribution overlay in Figure~\\ref{fig:expanded_fc_overlay}, which directly tests whether a method removes motion-inflated short-distance correlations without inventing broad FC structure."
        "\n\n\\paragraph{Run status.} "
        + expanded_status_text
        + "\n\n\\paragraph{Reading guide.} "
        "For activation-aware interpretation, prioritize cluster-local quantities such as $\\rho_C$, Atten$_C$, and FN$_m$; for residual motion and interpolation behaviour, compare the MAE floor figure, FC overlays, and the signed residual maps. "
        "Runtime-quality Pareto plots and the bootstrap ellipses are intended to preserve the existing headline comparison while making trade-offs and uncertainty explicit."
        "\n\n\\begin{longtable}{lrrrrrrr}\n\\toprule\nMethod & SSIM & $\\rho_C$ & Atten$_C$ & FN$_m$ & |FC mean| & Runtime (s) & Mean rank\\\\\n\\midrule\n\\endhead\n"
        + ranking_tex
        + "\n\\bottomrule\n\\end{longtable}\n\n"
        + expanded_figure_text
        + "\n\n\\paragraph{Supplementary expanded outputs.} "
        "Per-subject MI traces, MAE traces, FC panels, distance-binned FC curves, and cross-correlation traces are written to \\texttt{figures/expanded/*} and their matching CSVs are written to \\texttt{metrics/expanded/*}. "
        "They are generated for all completed subjects even when only the highest-signal aggregate figures are inlined here."
    )
    improvement_v6_report = dict(summary.get("improvement_v6_report", {}) or {})
    v6_markdown = str(improvement_v6_report.get("summary_markdown", "") or "").strip()

    def markdown_summary_to_tex(text: str) -> str:
        blocks: list[str] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("# "):
                continue
            if line.startswith("## "):
                blocks.append("\\subsection{" + esc(line[3:]) + "}")
            elif line.startswith("- "):
                blocks.append("\\noindent\\textbullet{} " + esc(line[2:]) + "\\\\")
            else:
                blocks.append(esc(line) + "\\\\")
        return "\n".join(blocks) if blocks else "ImprovementV6 summary markdown was not available."

    v6_section_text = (
        "\n\\section{Thesis-Grounded Feasibility and Stability Evaluation}"
        "\n\\subsection{Why thesis-style criteria are needed}"
        "\nHigh SSIM alone is not enough evidence that a method is feasible or stable. ImprovementV6 therefore adds mutual information stability, interpolation-floor MAE, six-parameter residual traces, distance-binned functional connectivity, subject-level QC, convergence/failure diagnostics, reference-count sensitivity, FSL reference fairness checks, and Adaptive Direct Refine V2 objective variants. These analyses preserve the existing activation-aware benchmark and should be read as additional feasibility evidence rather than as replacements for $\\rho_C$, Atten$_C$, FN$_m$, leakage, or variance-scatter diagnostics."
        "\n\\subsection{Mutual information over time}"
        "\nFigure~\\ref{fig:v6_mi_time} uses a fixed histogram convention inside $\\Omega$. If a correction is meaningful, MI should generally improve relative to corrupted input; if MI is flat while SSIM improves, the method may be smoothing or locally matching intensity without restoring temporal coherence. Because the simulation uses framewise, non-cumulative motion, a thesis-like monotonic decline is not expected."
        "\n\\subsection{Mean pairwise mutual information}"
        "\nFigure~\\ref{fig:v6_pairwise_mi} summarizes pairwise frame MI with subject bootstrap intervals. This is a temporal coherence criterion and should not be optimized in isolation."
        "\n\\subsection{Motion traces and residual parameter recovery}"
        "\nFigure~\\ref{fig:v6_motion_trace} plots injected forward motion and method residuals for a representative subject. For methods without native transforms, residuals are omitted unless an explicit saved estimate exists."
        "\n\\subsection{Interpolation-floor MAE}"
        "\nFigures~\\ref{fig:v6_mae_floor_scatter}--\\ref{fig:v6_mae_floor_ratio} compare practical methods against the oracle interpolation floor. Occasional points below the oracle line are interpreted as voxelwise interpolation/basis averaging effects, not as physically superior motion recovery."
        "\n\\subsection{Distance-dependent functional connectivity}"
        "\nFigure~\\ref{fig:v6_distance_fc} uses reproducible grid parcels when no atlas is available. The low-motion regime has translations around a fraction of a voxel, so similar FC curves are not by themselves method failures; they indicate that this simulation is underpowered for strong FC-cleaning claims."
        "\n\\subsection{Subject-level QC stability}"
        "\nFigure~\\ref{fig:v6_subject_qc} exposes subject-level instability through valid-scan fractions, injected motion summaries, global-signal changes, and DVARS."
        "\n\\subsection{Convergence and outlier/failure diagnostics}"
        "\nFigure~\\ref{fig:v6_failure_flags} and the convergence panels summarize objective/failure evidence from saved logs. Full callback-level Powell traces remain a future logging improvement when objective logs are not present."
        "\n\\subsection{Reference-count sensitivity}"
        "\nFigure~\\ref{fig:v6_reference_sweep} screens sensitivity to $K=5,10,20,30$. Rows are explicitly labelled when they are post-hoc reference-mean sensitivity checks rather than full method reruns."
        "\n\\subsection{High-motion stress test}"
        "\nFigure~\\ref{fig:v6_high_motion} separates the existing low-motion activation-preservation benchmark from a high-motion control regime. High-motion results should not be mixed with low-motion rows without the motion-regime label."
        "\n\\subsection{Method repair: FSL reference fairness and Adaptive Direct Refine V2}"
        "\nFSL refmean uses \\texttt{-reffile} with a clean $R_{mean}$ target, making it the fairer FSL comparator. Adaptive Direct Refine V2 sweeps NCC, MI, and a synthetic activation-aware diagnostic term; the activation-aware variant is not real-data deployable because it uses the known synthetic cluster mask."
        "\nAdaptive Iterative V2 settings are recorded in Figure~\\ref{fig:v6_iterative_v2}; because the current standalone iterative run is slow and unstable, it is deprecated unless the repaired seeded/diagonal V2 rerun succeeds under the same budget."
        "\n\\subsection{Conclusions after ImprovementV6}"
        "\n" + markdown_summary_to_tex(v6_markdown)
    ) if improvement_v6_report.get("available") else (
        "\n\\section{Thesis-Grounded Feasibility and Stability Evaluation}"
        "\nImprovementV6 outputs were not found when this report was rebuilt. Run \\texttt{Code/improvement\\_v6.py} and rebuild the report to populate this section."
    )

    return (
        r"""\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{graphicx}
\usepackage{float}
\usepackage{hyperref}
\usepackage{amsmath,amssymb}
\setlength{\LTleft}{0pt}
\setlength{\LTright}{0pt}
\title{Extended MCICA Step 2 v2 Benchmark Report\\Motion Correction vs. Activation Preservation}
\date{\today}
\begin{document}
\maketitle
\section{Scope and Executive Summary}
This report restores the extended Version 1 reporting style while adding the Step 2 v2 experiments requested in \texttt{Improvementv2.md}, then strengthens dataset, mask, reference, activation, motion, interpolation, basis, and oracle-ablation methodology prose per \texttt{Improvementv3.md}. The Version 1 benchmark compared Baseline MCICA, Amortized MCICA, Flow MCICA, and Adaptive Basis MCICA on synthetic rigid motion without synthetic task activation. Step 2 keeps that historical baseline, then adds brain-mask-restricted evaluation, synthetic activation ground truth, activation-preservation metrics, variance scatter, regression-leakage analysis, expanded amortized features, adaptive iterative/direct/hybrid variants, and FSL MCFLIRT when available.

\paragraph{Central question.}
The benchmark is no longer only ``which method makes the corrupted frame resemble the supervised reference anatomically?'' It now insists on evaluating \textbf{paired questions}: (i) fidelity to simulator truth $v^{truth}_t$ capturing motion artefacts, \textbf{and} (ii) whether $\hat{v}_t - v^\mathrm{clean}_t$ still reproduces the injected task profile under noise. A method can improve image similarity while washing out the activation pattern, or it can preserve average activation amplitude inside the true cluster while creating false task-like activation elsewhere.

\paragraph{Result root.} \texttt{"""
        + results_root
        + r"""}

\paragraph{Run status.} """
        + (completed_text if completed_text else "No special run-status note was recorded.")
        + r"""

\paragraph{Rebuild note.} """
        + (rebuild_note if rebuild_note else "This report was written from the runner's in-memory results.")
        + r"""

\paragraph{Subjects.} """
        + f"{n_subjects}: {subject_text}"
        + r"""

\paragraph{Methods.} """
        + method_text
        + r"""

\section{Historical Version 1 Anchor}
The following table is retained from the Version 1 extended report so that Step 2 is read as an extension rather than a replacement. Those values are the original no-activation, no-brain-mask aggregate benchmark numbers from \texttt{Version 1/Results/full\_multisub\_20260423\_193103}.

\begin{longtable}{lrrrr}
\toprule
Method & SSIM & PSNR & Param L2 & Runtime (s)\\
\midrule
\endhead
"""
        + "\n".join(v1_lines)
        + r"""
\bottomrule
\end{longtable}

\section{Data and Step 2 v2 Pipeline}
\begin{enumerate}
\item Load the clean ds002336 motor localizer BOLD run from \texttt{/scratch/earasteh/MCICA/Data}.
\item Select low-motion reference frames using the same medoid-neighbour logic as Version 1, then form a subject-specific brain mask $\Omega$.
\item Build a known activation field $A_t(x)$ inside $\Omega$ from the real motor-task timing and a compact motor-like spatial cluster.
\item Construct the synthetic 4D benchmark in the scientifically relevant order: $v^{true}_t=v^{clean}_t+A_t$, then $v^{corr}_t=T(\delta_t)v^{true}_t$.
\item Run the retained Version 1 method families plus the new Step 2 variants: Baseline MCICA, Amortized current/expanded, Flow MCICA, Adaptive static/iterative/direct/hybrid, corrupted/oracle controls, and FSL MCFLIRT when enabled.
\item Evaluate motion fidelity and activation preservation separately. The report deliberately avoids collapsing these into one number.
\end{enumerate}

"""
        + methodology_detail_tex
        + r"""

\section{Notation}
\small
\begin{longtable}{>{\raggedright\arraybackslash}p{0.18\linewidth}>{\raggedright\arraybackslash}p{0.52\linewidth}>{\raggedright\arraybackslash}p{0.20\linewidth}}
\toprule
Symbol & Meaning & Shape / Units\\
\midrule
\endhead
$v^{clean}_t$ & Clean observed BOLD frame before synthetic activation/motion & $N_x\times N_y\times N_z$\\
$A_t$ & Known synthetic task activation field inside the brain mask & $N_x\times N_y\times N_z$\\
$v^{true}_t$ & Activation-containing ground truth, $v^{clean}_t + A_t$ & $N_x\times N_y\times N_z$\\
$v^{corr}_t$ & Motion-corrupted activation-containing input, $T(\delta_t)v^{true}_t$ & $N_x\times N_y\times N_z$\\
$\Omega$ & Subject-specific brain mask & voxel set\\
$R$ & Reference ensemble, optionally activation-contaminated like the real run & $K\times N_v$\\
$B$ & MCICA basis of transformed copies of $v^{corr}_t$ & $M\times N_v$\\
$p$ & Basis weights & $M$\\
$\hat{v}_t$ & Corrected output volume & $N_x\times N_y\times N_z$\\
$h(t)$ & Task regressor from real events and HRF/block model & time series\\
$\delta_t,\delta_t^{-1}$ & Forward synthetic motion and true inverse correction parameters & 6 DoF\\
\bottomrule
\end{longtable}
\normalsize

\section{Methodology}
This section mirrors the mathematics-first style of the Version 1 extended report, but updates the notation for the Version 2 activation-aware benchmark. The key change is that every method is now judged against two truths: the corrected anatomy should match $v^{true}_t$, and the recovered activation component should match the known $A_t$.

\subsection{Common Version 2 data model}
For a selected target time point $t$, the clean observed BOLD frame is $v^{clean}_t$. Step 2 injects a known task field $A_t=h(t)A(x)$ inside the brain mask $\Omega$:
\[
v^{true}_t(x)=v^{clean}_t(x)+A_t(x), \qquad x\in\Omega.
\]
The synthetic corrupted input is produced after activation injection:
\[
v^{corr}_t = T(\delta_t)v^{true}_t,
\]
where $\delta_t=[t_x,t_y,t_z,r_x,r_y,r_z]$ is the sampled 6-DoF rigid transform. This ordering matters: methods must recover alignment without deleting $A_t$.

All Version 2 image metrics use the mask-restricted voxel set $\Omega$:
\[
\mathrm{MSE}_{\Omega}(\hat{v},v^{true}) =
\frac{1}{|\Omega|}\sum_{x\in\Omega}\left(\hat{v}(x)-v^{true}(x)\right)^2.
\]
The same mask is used for SSIM, PSNR, objective voxel selection, variance scatter, and activation summaries.

\paragraph{Display mask for figures.}
For visualization clarity, report image panels are rendered using a brain-only display mask so that extracranial voxels, skull-like bright rims, and interpolation boundary halos do not distract from motion-correction and activation-preservation comparisons. Metrics remain defined on the benchmark analysis mask $\Omega$. In the current implementation the display mask is a slightly stricter, visualization-only refinement of the saved subject brain mask.

\subsection{Oracle inverse motion (upper-bound control)}
The synthetic corrupted series is built with a known forward rigid transform:
\[
v^{corr}_t=T(\delta_t)\,v^{true}_t .
\]
Because motion is generated inside the benchmark, the simulator also stores the ground-truth inverse parameters $\delta_t^{-1}$ needed to undo that transform on the voxel grid. The \emph{Oracle inverse motion} control applies $T(\delta_t^{-1})$ to each corrupted frame $v^{corr}_t$ (after activation injection and corruption). Oracle is therefore the best kinematically attainable correction given perfect knowledge of the synthetic motion trajectory.

\textbf{Interpretation.}
Oracle is \emph{not} a competitor algorithm deployable on real resting-state or task data, where voxelwise motion is latent and heterogeneous. Readers should treat it as a sanity check and qualitative upper bound: other methods contextualize relative to oracle and corrupted input controls. Oracle achieves parameter L2 $=0$ in the benchmark tables whenever saved estimated parameters are compared against the injected inverse transforms (see Motion Metrics paragraph below).

\textbf{Difference vs.\ fidelity metrics.}
High SSIM/PSNR for oracle validates that resampling/interpolation dominates residual error versus $v^{true}$. Activation metrics for oracle nonetheless need careful reading: whole-brain beta-map correlation near one is desirable but not guaranteed unless interpolation is perfectly invertible on this grid and estimation noise is negligible; see Interpretation caveat after the Activation tables.

\subsection{Reference ensemble and basis construction}
The reference matrix $R\in\mathbb{R}^{K\times |\Omega|}$ is selected by the same medoid-neighbour low-discrepancy logic used in Version 1. For a target $v^{corr}_t$, candidate inverse rigid transforms $\{\theta_m\}_{m=1}^{M}$ produce the basis
\[
B=
\begin{bmatrix}
T(\theta_1)v^{corr}_t\\
T(\theta_2)v^{corr}_t\\
\vdots\\
T(\theta_M)v^{corr}_t
\end{bmatrix}_{\Omega}
\in\mathbb{R}^{M\times |\Omega|}.
\]
Thus every MCICA-family method is still constrained to synthesize or select from corrected copies of the input itself. The Version 2 report visualizes this idea with residual grids and activation-cluster overlays rather than only scalar metrics.

\subsection{Baseline MCICA retained}
Baseline MCICA remains the classical reference method. For each corrupted target frame, a fixed basis $B$ is built from candidate inverse rigid transforms of that same corrupted frame. The method then jointly optimizes the ICA unmixing matrix $W$, the basis weights $p$, and the Lagrange multiplier $\lambda$ under the norm constraint on $p$. Its reconstruction is the direct basis mixture
\[
\hat{v}=p^\top B.
\]
The stacked ICA data matrix is
\[
X(p)=
\begin{bmatrix}
(p^\top B)\\
R
\end{bmatrix}
\in\mathbb{R}^{(K+1)\times |\Omega|}.
\]
With $Y=\sigma(WX)$, the Infomax-style score is
\[
J_{\mathrm{MCICA}}(W,p)=
\log|\det W|+
\frac{1}{|\Omega|}\sum_{x\in\Omega}\sum_{i=1}^{K+1}
\log\left(Y_i(x)(1-Y_i(x))+\epsilon\right).
\]
The constrained optimization is written as
\[
\mathcal{L}(W,p,\lambda)
=J_{\mathrm{MCICA}}(W,p)-\lambda\left(\|p\|_2^2-1\right).
\]
In Step 2 the important change is not deletion of the baseline. The baseline is rerun under the new activation-aware benchmark, and its objective/metrics are restricted to the brain mask rather than background-dominated voxels.

\subsection{Amortized MCICA: current vs. expanded features}
The amortized method predicts per-case basis weights using a shared MLP:
\[
p_\phi(t)=\mathrm{softmax}\left(f_{\phi}(x_t)/\tau\right).
\]
Step 2 reports two variants. \textit{Amortized current} keeps the compact Version 1 feature vector
\[
x_t=[\mathrm{down}(v^{corr}_t),\mu_R,\sigma_R].
\]
\textit{Amortized expanded} adds reference quantiles, robust statistics, PCA-like reference summaries, multiscale corrupted-volume features, and mask-aware similarity descriptors. The expanded feature design is reported because one hypothesis in \texttt{Improvementv2.md} is that amortized MCICA was limited by poor reference representation rather than by the basis idea itself. At inference, the method forms a transform-space estimate from the top weighted candidates rather than directly hallucinating an image.

\subsection{Flow MCICA}
Flow MCICA keeps the basis-of-corrected-volumes idea but replaces the linear Infomax scoring family with a per-case invertible flow over voxel-channel vectors. For each voxel sample
\[
d_x=[\hat{v}(x), r_1(x), \ldots, r_K(x)]^\top,
\]
the flow maps $z=f_\psi(d_x)$ and uses a change-of-variables term:
\[
J_{\mathrm{flow}}(p,\psi)
\approx H(z)+\mathbb{E}_{x\in\Omega}\left[\log\left|\det \frac{\partial f_\psi}{\partial d_x}\right|\right].
\]
Objective magnitudes are still not numerically comparable to Baseline MCICA because the Jacobian families differ. The meaningful comparison is therefore image fidelity, transform recovery when saved, activation preservation, variance scatter, and regression leakage.

\subsection{Adaptive Basis MCICA variants}
The Version 1 adaptive method is retained as \textit{adaptive static}: coarse candidates are scored once, local candidates are sampled around the best centers, and MCICA is optimized on that refined basis. In notation:
\[
\Theta_{\mathrm{coarse}}\rightarrow
\Theta_{\mathrm{top}k}\rightarrow
\Theta_{\mathrm{refined}}\rightarrow
B_{\mathrm{refined}}\rightarrow p.
\]
Step 2 adds \textit{adaptive iterative}, a closed-loop population search inspired by the cross-entropy method:
\[
\mu_{s+1},\Sigma_{s+1}
\leftarrow
\mathrm{weighted\_elite}\left(\Theta_s,p_s,J_s\right),\qquad
\Theta_{s+1}\sim\mathcal{N}(\mu_{s+1},\Sigma_{s+1}).
\]
It also adds \textit{adaptive direct refine}, which starts from a basis-derived $\hat{\theta}$ and then applies Powell search to a masked mean-squared-error objective against the mean reference:
\[
\mathcal{L}(\theta)=
\mathrm{MSE}_{\Omega}\!\left(T(\theta)v^{corr}_t,\bar{R}\right).
\]
The current implementation does \emph{not} include a separate correlation term or an $\alpha/\beta$ trade-off. \textit{Adaptive hybrid} applies that same direct refinement after iterative adaptive search.

\subsection{FSL MCFLIRT comparator}
When FSL is enabled, \texttt{mcflirt} receives the \emph{same} activation-containing motion-corrupted series that seeds the MCICA-family methods (saved as a temporary NIfTI for the command line). The implementation does not hand MCFLIRT a ``clean'' phantom: it runs on the corrupted 4D benchmark in the same RAS grid and affine as the synthetic truth pipeline, and loads the corrected volume back with \texttt{nibabel} for identical evaluation code paths. The current wrapper calls
\[
\texttt{mcflirt -in <input> -out <output> -cost normcorr -plots -mats}
\]
with no explicit \texttt{-refvol}, so MCFLIRT uses its own default reference behaviour.

\paragraph{Interpretation caution.}
FSL is included as an honest conventional comparator, not a deliberately handicapped foil. Nonetheless, weaker masked SSIM/PSNR versus MCICA-derived outputs does \emph{not} by itself certify that FSL is globally inferior---this benchmark aligns every method against the simulator's $v^{truth}$ trajectory, interpolates aggressively, chooses same-run references for MCICA, and may penalize interpolators tuned for different regimes. Readers should prioritize the diagnostic bundle (motion fidelity versus activation-preservation plots, leakage table, residuals) alongside absolute SSIM deltas.

\subsubsection{Fairness diagnostics (what we checked)}
\textbf{Spatial alignment.}
Corrected arrays are stored and loaded in the identical XYZT ordering produced by synthetic construction; masking uses the saved subject brain mask in the simulator space.

\textbf{Reference choice.}
Unlike MCICA variants that draw from explicit reference ensembles, MCFLIRT defaults to aligning each frame to its middle volume internally; mismatches between that implicit registration target and the benchmark's supervised reference stack can mechanically affect residuals even when rotations are benign.

\textbf{Interpolation.}
Affine resampling mixes signal between voxels differently than discrete basis mixtures; atlas-free SSIM discrepancies partly reflect spline interpolation choices rather than only motion compensation quality.

\textbf{Recommendation.}
Treat FSL summaries as directional and pair them with leakage and activation panels; a dedicated orientation-/reference-/interpolation audit belongs on the backlog (see Narrative recommendations).

\subsection{How to read activation-preservation metrics}
\textbf{Notation.} Let $\Omega$ be the full brain mask, $C\subseteq\Omega$ the true imposed activation cluster, $h(t)$ the known task/HRF regressor, $A(x)$ the true imposed activation spatial map, $\hat{v}_t$ a corrected output frame, and $v^{clean}_t$ the clean BOLD frame before activation injection.

Define the recovered activation component by subtraction:
\[
\hat{a}_t(x)=\hat{v}_t(x)-v^{clean}_t(x).
\]
The voxelwise GLM is fit to this recovered activation component rather than to the full anatomy:
\[
\hat{a}_t(x)=\hat{\beta}_A(x)h(t)+\epsilon_t(x),\qquad
\beta_A^{true}(x)=A(x).
\]
The implementation uses the same saved voxel grid, the same brain mask, and the same cluster mask for true and recovered beta maps; the regressor is centered consistently before fitting the intercept-plus-task design.

\textbf{Whole-brain beta-map correlation.}
\[
\rho_\beta \equiv \rho_\Omega=
\mathrm{corr}_{x\in\Omega}\left(\hat{\beta}_A(x),\beta_A^{true}(x)\right).
\]
Beta-map correlation asks whether the \emph{whole-brain spatial pattern} of recovered activation matches the true imposed activation map. It is sensitive not only to recovery inside $C$, but also to noisy or false beta outside the cluster.

\textbf{Cluster mean beta attenuation.}
\[
\mathrm{Atten}_C=
\frac{
\frac{1}{|C|}\sum_{x\in C}\hat{\beta}_A(x)
}{
\frac{1}{|C|}\sum_{x\in C}\beta_A^{true}(x)+\epsilon
}.
\]
Beta attenuation asks whether the \emph{mean activation amplitude inside the true imposed cluster} was preserved. It is intentionally blind to whether the same activation was also spread elsewhere.

\textbf{Supplementary local correlations.}
\[
\rho_C=\mathrm{corr}_{x\in C}\big(\hat{\beta}_A,\beta_A^{true}\big),\qquad
\rho_{C^{\oplus}}=\mathrm{corr}_{x\in(\mathrm{dilate}_2(C)\cap\Omega)}\big(\hat{\beta}_A,\beta_A^{true}\big).
\]
These supplementary columns help distinguish a genuinely local recovery problem from the whole-mask sparsity problem that can suppress $\rho_\beta$.

\begin{center}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.22\linewidth}p{0.15\linewidth}p{0.28\linewidth}cp{0.23\linewidth}@{}}
\toprule
Metric & Region used & What it measures & Ideal value & Possible problem\\
\midrule
Beta-map correlation $\rho_\beta$ & Whole brain mask $\Omega$ & Spatial agreement between recovered and true activation maps & $1$ & Can be low if false or noisy beta appears outside the cluster\\
Beta attenuation $\mathrm{Atten}_C$ & True cluster $C$ & Mean amplitude preservation inside the true cluster & $1$ & Can look good even if activation is falsely spread elsewhere\\
False outside mass & Outside $C$ & Task-like activation outside the true cluster & $0$ or low & Large values suggest motion masquerading as activation\\
Mean false outside FN$_m$ & Outside $C$ & Mean-normalized outside-cluster absolute beta & $0$ or low & Easier to interpret than summed outside mass when $|\Omega\setminus C| \gg |C|$\\
\bottomrule
\end{tabular}
\end{center}

\textbf{Why $\mathrm{Atten}_C$ can exceed 1.}
Values greater than 1 are possible. They mean the recovered mean beta inside the true cluster is larger than the imposed ground-truth beta. This can happen because of over-amplification, task-correlated motion residuals, reference contamination, interpolation or basis-mixing effects, or noise divided by a small true beta amplitude. If $\mathrm{Atten}_C>1$ occurs together with high false activation outside the true cluster, it should \emph{not} be interpreted as superior activation preservation; it is more consistent with amplification of task-like artifact.

\textbf{Dice caveat.}
Binary Dice still appears in the tables, but it uses asymmetric thresholds and is therefore much cruder than $\rho_\beta$, $\rho_C$, or $\mathrm{Atten}_C$. Treat Dice as a supplementary overlay diagnostic rather than as the primary activation-preservation metric.

\subsection{Activation preservation vs.\ regression leakage}
\subsubsection{Activation preservation layer}
For each method we summarize how much injected activation survives after correction: whole/cluster/dilated $\rho$ metrics, Dice (with caveat above), centroid error, fractional mass retained inside $C$, $\mathrm{Atten}_C$, and false-outside mass plus mean-normalized variant. Together they discriminate \emph{activation washing} (low $\mathrm{Atten}_C$), \emph{false task-like leakage} off-cluster (elevated ``false outside''), and \emph{pattern distortion} visible in $\rho$.

\subsubsection{Regression leakage layer}
Residual motion traces can covary with the known task waveform: a voxel outside the physiological cluster might still appear ``task-explained'' if motion energy follows stimulus timing.

The leakage diagnostics fit voxelwise regressors for task amplitude and motion regressors sampled from simulator metadata, partitioning explained variance into task-, motion-, shared-, task$\mid$motion-, and motion$\mid$task-variance fractions (see Regression Leakage table). Rough guide:
\textit{(i)} high task-explained variance inside $C$ is expected;
\textit{(ii)} spike in task-explained variance outside $C$ flags possible false positives;
\textit{(iii)} large motion-explained residuals after correction point to incomplete motion suppression;
\textit{(iv)} high shared fractions warn that nuisance and regressors coincide temporally even when amplitude metrics look middling.

\subsection{Oracle beta-map correlation caveat}
\textbf{Observation.} In an idealized noiseless synthetic benchmark, oracle inverse motion would be expected to deliver beta-map correlation close to 1 together with attenuation near 1. In the current multisubject report, oracle inverse motion has excellent SSIM and beta attenuation near unity, but its whole-mask beta-map correlation remains much lower than expected.

\textbf{Honest hypotheses.}
\begin{itemize}
\item \textbf{Interpolation / resampling residue.} Repeated forward and backward warping mixes partial volumes so $\hat{v}-v^\mathrm{clean}$ is not exactly the analytic $A_th(t)$ convolution on the voxel lattice.
\item \textbf{Whole-brain sparsity.} Most mask voxels have near-zero true $\beta$, so even small structured residuals outside $C$ can strongly deflate whole-mask correlation.
\item \textbf{Residual real BOLD background structure.} True underlying anatomy and physiological fluctuations survive inside $\hat{v}-v^{clean}$ and may compete with the sparse imposed activation pattern.
\item \textbf{Task-like residuals outside the activation cluster.} Off-cluster beta leakage can lower $\rho_\beta$ even when in-cluster amplitude is close to correct.
\item \textbf{Mask / affine / alignment issues.} A small mismatch between the recovered beta map, the true beta map, the brain mask, or the saved cluster mask can disproportionately affect a sparse whole-brain metric.
\item \textbf{GLM beta-estimation implementation.} Regressor centering, interpolation side effects, or other implementation details can depress $\rho_\beta$ even when motion recovery itself is strong.
\end{itemize}

\textbf{Caveat.}
We therefore do \emph{not} claim perfect oracle activation recovery from this report. Oracle inverse confirms the upper bound for motion-parameter recovery and average cluster-amplitude preservation, but the low oracle beta-map correlation indicates that the activation-map metrics still require further sanity checking.

\textbf{Interpretation.}
If $\rho_\beta$ contradicts benign intuition even for oracle, readers should be cautious about over-interpreting small rank-order differences between weaker practical methods using the whole-mask correlation column alone. Cluster-restricted correlations ($\rho_C$, $\rho_{C^{\oplus}}$), mean-normalized false outside activation, and the standalone sanity suite are the intended audit tools for this discrepancy.

Variance scatter complements GLM overlays by inspecting temporal variance redistribution inside/outside clusters; see per-subject figures at the report end.

\subsection{Activation metric sanity test and implementation diagnostics}
\textbf{Sanity-suite status.} The lightweight activation-metric sanity suite in \texttt{Code/tests/test\_activation\_metrics\_sanity.py} was run during report regeneration; current status: \textbf{"""
        + esc(sanity_status)
        + r"""}. The detailed machine-readable outputs are written to \texttt{metrics/activation\_metric\_sanity\_summary.json} and \texttt{metrics/activation\_metric\_sanity.log}.

\begin{longtable}{>{\raggedright\arraybackslash}p{0.25\linewidth}lp{0.10\linewidth}p{0.10\linewidth}p{0.12\linewidth}>{\raggedright\arraybackslash}p{0.30\linewidth}}
\toprule
Case & Status & $\rho_\beta$ & $\mathrm{Atten}_C$ & FN$_m$ & Diagnostic note\\
\midrule
\endhead
"""
        + sanity_text
        + r"""
\bottomrule
\end{longtable}

\paragraph{Implementation checks.}
"""
        + act_diag_text
        + r"""

\paragraph{Interpretation.}
If the lightweight sanity suite passes while oracle remains low in the full benchmark, the discrepancy is more likely to reflect benchmark-specific interpolation, sparsity, residual background structure, or masking/alignment sensitivity than a trivial algebraic bug in the metric formulas themselves. If the sanity suite fails, the report should be read diagnostically rather than as a settled activation-preservation ranking.

\section{Main Results}
\subsection{Visual explanation of synthetic activation and motion benchmark}
The next figures are deliberately simple and presentation-oriented. Their job is to make the synthetic benchmark visually understandable before the report transitions into denser method tables and scatter plots. They answer four basic questions: what the activation time course looks like in seconds, how that time course changes a small brain region over time, how the clean image becomes activation-containing truth, and how motion corruption further changes that truth.

"""
        + presentation_figure_text
        + r"""

\subsection{What the Version 2 Figures Plot}
\textbf{Reminder.} Figure~\ref{fig:motion_activation_tradeoff} shows the trade-off between motion/anatomical fidelity and spatial activation-map recovery, while Figure~\ref{fig:activation_washing_scatter} shows the trade-off between preserving in-cluster activation amplitude and avoiding false task-like signal outside the true cluster.
\textbf{Display convention.} All anatomy-, activation-, residual-, and beta-map image panels use the brain-only display mask described above: outside-mask voxels are shown in black and overlays are suppressed outside the brain.
\begin{itemize}
\item \textbf{Simple activation-over-time story} (Figure~\ref{fig:presentation_activation_story}): shows one local HRF-convolved task-block window in seconds and the corresponding activation-only field on the same three axial slices over time.
\item \textbf{Clean / activation / truth / corrupted comparison} (Figure~\ref{fig:presentation_clean_true_corrupted_story}): separates clean anatomy, activation-only effect, activation-containing truth, and motion-corrupted image at one representative peak-activation timepoint using the same subject and slices.
\item \textbf{Synthetic motion intuition:} translation, rotation, and combined rigid demos before any correction.
\item \textbf{Residual grid:} $| \hat{v} - v^{true}|$ overlays for low/med/high synthetic motion frames across selected methods.
\item \textbf{Representative slices:} axial slices with contour of the injected cluster for ocular inspection of activation topography.
\item \textbf{Activation-overlay panels:} grayscale anatomy with imposed or recovered activation overlays for low-, medium-, and high-motion representative cases.
\item \textbf{Beta-map panels:} true beta map and recovered beta maps on the same slices and color scale across methods.
\item \textbf{SSIM / PSNR heatmaps:} masked subject-by-method motion fidelity.
\item \textbf{Beta-map correlation heatmap:} spatial pattern agreement ($\rho_\beta$).
\item \textbf{Beta attenuation heatmap:} $\mathrm{Atten}_C$ cluster amplitude ratio (not interchangeable with correlation).
\item \textbf{Motion fidelity vs activation preservation} (Figure~\ref{fig:motion_activation_tradeoff}): $x$-axis SSIM vs activation-bearing truth; $y$-axis $\rho_\beta$; right is better motion correction, up is better recovered $\hat{\beta}$ morphology; top-right is best trade space; right+low warns of activation-map failure; high+left warns of poor motion correction.
\item \textbf{Activation washing vs leakage} (Figure~\ref{fig:activation_washing_scatter}): $x$ false-outside mass ratio; $y$ $\mathrm{Atten}_C$ with unity reference line; upper-left is ideal; attenuation $<1$ implies washing, $>1$ amplification; elevated $x$ warns of task-like signal outside $C$.
\item \textbf{Historical Version~1 vs Step~2 SSIM:} anchor without activation vs current activation-aware stresses.
\item \textbf{Bar summaries:} global motion SSIM and beta attenuation for quick inspection.
\item \textbf{Supplementary per-subject variance scatter:} voxelwise temporal-variance trade diagnostic inside vs outside cluster columns by method.
\end{itemize}

\paragraph{How to read Figure~\ref{fig:motion_activation_tradeoff}.}
The $x$-axis is masked SSIM versus the activation-containing truth, so moving right means better motion/anatomical fidelity. The $y$-axis is whole-mask beta-map correlation, so moving up means better spatial recovery of the imposed activation map. The top-right corner is the best trade-off region. In the current run, oracle inverse motion is the upper-bound control, and adaptive direct refine plus adaptive hybrid sit closest to the desirable top-right region among practical methods. Baseline MCICA, both amortized variants, flow MCICA, and the corrupted input remain low on beta-map correlation, while FSL should be interpreted cautiously because its SSIM is also relatively low in this benchmark.

\paragraph{How to read Figure~\ref{fig:activation_washing_scatter}.}
The $x$-axis is false activation outside the true cluster and the $y$-axis is beta attenuation inside the true cluster. The ideal location is upper-left: preserve in-cluster amplitude while minimizing outside-cluster task-like signal. In the current run, oracle is closest to ideal, adaptive direct refine and adaptive hybrid are the strongest practical methods, baseline retains reasonable attenuation but with high false outside activation, amortized current shows attenuation above 1 together with high false outside activation and therefore should be read as amplification/artifact rather than clean preservation, and adaptive iterative looks unstable with both low attenuation and high false outside activation.

\subsection{Motion Metrics}
\paragraph{Parameter-error note.} """
        + (param_note if param_note else "Parameter L2 is available when a run writes estimated transform parameters to case-level metrics. Rebuilt reports from corrected NIfTI outputs may only recover this for corrupted/oracle controls.")
        + r"""

\paragraph{Oracle parameter recovery.} Rows labelled \textit{Oracle inverse motion} ingest the simulator's stored inverse rigid parameters and therefore register zero error vs.\ the ground-truth $\delta^{-1}_t$ used to build corrupted frames. Seeing Param L2 $=0$ for oracle while other methods exhibit finite errors corroborates the bookkeeping of synthetic motion quantities; oracle should \emph{not} be inferred to represent achievable clinical accuracies.

\begin{longtable}{lrrrrrr}
\toprule
Method & SSIM & $\Delta$SSIM vs Base & PSNR & $\Delta$PSNR vs Base & Param L2 & Runtime (s)\\
\midrule
\endhead
"""
        + "\n".join(table_lines)
        + r"""
\bottomrule
\end{longtable}

\subsection{Activation Preservation Metrics}
\small
\textbf{Primary interpretation.} The main activation-preservation claims should be based on $\rho_C$, $\rho_{C^{\oplus}}$, $\mathrm{Atten}_C$, and FN$_m$. Whole-mask $\rho_\beta$ and Dice are retained as supplementary global diagnostics because they are more sensitive to sparse off-cluster effects.

\textbf{Legend.} Columns are:
$\rho_\beta$ whole-mask correlation over $\Omega$;
$\rho_C$ correlation restricted to injected cluster $C$;
$\rho_\oplus$ correlation on the two-neighbourhood dilation of $C$ inside $\Omega$;
Dice (binary Dice with asymmetric thresholds documented in methodology);
fractional mass retained;
$\mathrm{Atten}_C$ attenuation versus injected cluster amplitude;
delta vs baseline attenuation when baseline row exists;
false-outside \emph{mass} ratio sums $|\hat\beta|$ outside $C$ vs.\ injected mass;
FN$_m$ mean-normalizes by voxel counts outside cluster for interpretability.

\noindent\fbox{\begin{minipage}{0.97\linewidth}\textbf{How to read activation panels.}
Beta-map correlation asks whether the recovered \emph{spatial pattern across the whole brain mask} matches the true imposed activation map. Beta attenuation asks whether the \emph{mean amplitude inside the true cluster} was preserved. These can disagree: a method can keep mean in-cluster amplitude near 1 while still spreading false beta outside the cluster and therefore losing $\rho_\beta$.

High masked SSIM/PSNR denotes image fidelity versus $v^{truth}$.
$\mathrm{Atten}_C\approx 1$ indicates cluster amplitude fidelity; $<1$ indicates washing or suppression; $>1$ indicates amplification/over-mixing.
Low false-outside metrics are better; FN$_m$ is often easier to interpret than the summed outside-cluster mass when the outside region contains many more voxels than the cluster.
\textbf{Strongest narratives} cite agreement across fidelity, spatial beta-map correlation, attenuation near unity, and low false-outsides simultaneously.
\textbf{Contrast} motion-only leaderboard winners that sacrifice $\rho$ metrics or inflate false-outsides versus balanced methods approaching oracle in Figures~\ref{fig:motion_activation_tradeoff}--\ref{fig:activation_washing_scatter}.

\end{minipage}}

\vspace{0.6em}
\begin{longtable}{p{2.05cm}rrrrrrrrr}
\toprule
Method & $\rho_\beta$ & $\rho_C$ & $\rho_{\oplus}$ & Dice & Ret. & $\mathrm{Atten}_C$ & $\Delta$A & FalseOut & FN$_m$\\
\midrule
\endhead
"""
        + "\n".join(act_lines)
        + r"""
\bottomrule
\end{longtable}
\normalsize

\paragraph{Qualitative synthesis (current multisubject run snapshot).}
\textit{(i)} Oracle inverse motion tracks the kinematic sanity ceiling with strong SSIM/PSNR and cluster attenuation near unity, but its lower-than-expected $\rho_\beta$ is an explicit warning that activation-map metrics still need validation.
\textit{(ii)} Adaptive direct refine and adaptive hybrid are currently the strongest practical methods because they approach oracle-level SSIM/PSNR while keeping relatively low false outside activation with attenuation near 1.
\textit{(iii)} Adaptive static improves motion fidelity but remains weaker than the direct/hybrid refinements on the activation-aware benchmark.
\textit{(iv)} Baseline MCICA is retained as the classical comparator but performs modestly once activation preservation is added to the evaluation.
\textit{(v)} Amortized expanded improves motion fidelity over the current-feature variant, but activation-map recovery remains limited and both amortized variants stay far below the adaptive refinements in $\rho_\beta$.
\textit{(vi)} Flow MCICA delivers modest improvements over corrupted input without becoming competitive with adaptive direct/hybrid refinement.
\textit{(vii)} Adaptive iterative appears unstable or poorly tuned in this run, with low attenuation, poor SSIM, and elevated false outside activation.
\textit{(viii)} FSL MCFLIRT requires careful fairness and orientation/reference interpretation rather than a verdict based on SSIM alone.

\paragraph{Caveat.}
This narrative is heuristic and \textbf{does not} replace paired statistical modelling or bootstrap error bars (still deferred work).

\subsection{Main Figures}
"""
        + main_figure_text
        + r"""

\subsection{Current interpretation of results}
\begin{itemize}
\item Oracle inverse confirms the expected upper bound for motion recovery and average cluster-amplitude preservation, but its low beta-map correlation means the activation-map metrics still need further validation.
\item Adaptive direct refine and adaptive hybrid are currently the strongest practical methods because they approach oracle-level SSIM/PSNR and maintain relatively low false outside activation with beta attenuation near 1.
\item Adaptive static improves motion fidelity but is weaker than direct/hybrid refinement under the activation-aware benchmark.
\item Baseline MCICA is retained as the classical comparator but performs modestly once activation preservation is evaluated explicitly.
\item Amortized expanded improves motion fidelity over amortized current features, but activation-map recovery remains limited.
\item Flow MCICA gives modest improvements but is not yet competitive with adaptive direct/hybrid refinement.
\item Adaptive iterative appears unstable or poorly tuned in this run.
\item FSL MCFLIRT requires careful interpretation together with fairness, orientation, reference, and interpolation caveats.
\end{itemize}

\subsection{Limitations and backlog}
\textbf{Interpretation.}
The Step~2 sandbox is scientifically informative but deliberately \textit{pre-publication-grade}.
Oracle inconsistencies in $\rho_\Omega$ are treated as actionable measurement-debt prompting regression sanity suites and dilated correlations.
\textbf{Recommendation checklist (next milestones).}
\textit{(1)} Lightweight synthetic activation harness (automatically exercised in \texttt{Code/tests/test\_activation\_metrics\_sanity.py}).
\textit{(2)} Alternate reference sweep (clean vs contaminated references).
\textit{(3)} Activation amplitude ROC curves for threshold-free sensitivity analyses.
\textit{(4)} Subject-level bootstrap / paired testing for leaderboard claims.
\textit{(5)} Alternative Dice formulations (quantile Dice, constrained thresholds).
\textit{(6)} Runtime parity studies for adaptive families.
\textit{(7)} FSL orientation \& interpolation audit as outlined above.
\textbf{Operational promise.}
\textbf{Deliverable tracking:} regenerate metrics CSV by running \texttt{rebuild\_v2\_report.py} whenever activation columns evolve; rerun \texttt{latexmk}/\_write\_report for PDF artefacts.

\section{Supplementary Diagnostics}
\subsection{Regression Leakage}
\begin{longtable}{llrrrrr}
\toprule
Method & Region & $R^2_{task}$ & $R^2_{motion}$ & Task given motion & Motion given task & Leakage GLM beta ratio\\
\midrule
\endhead
"""
        + leakage_text
        + r"""
\bottomrule
\end{longtable}

\paragraph{Column note.}
The ``Leakage GLM beta ratio'' column is a regression-based ratio from the leakage diagnostic and is \textbf{not} the same quantity as $\mathrm{Atten}_C$ from the activation-preservation table.

\subsection{Variance Scatter}
\begin{longtable}{lrrrr}
\toprule
Method & Median reduction & Inside-cluster reduction & Outside-cluster reduction & Pct below identity\\
\midrule
\endhead
"""
        + variance_text
        + r"""
\bottomrule
\end{longtable}

\paragraph{What these plots show.}
The variance-scatter summaries complement the GLM-based activation metrics by asking where temporal variance is being removed. A good method should reduce variance outside the activation cluster without aggressively collapsing the cluster itself. In the current run, oracle and adaptive direct/hybrid methods move most voxels below the identity line while preserving a more plausible inside-cluster cloud, whereas adaptive iterative often leaves voxels near or above identity and therefore looks unstable.

\subsection{Supplementary Figures}
"""
        + supplementary_figure_text
        + r"""

"""
        + expanded_section_text
        + "\n\n"
        + v6_section_text
        + r"""

\subsection{Supplementary Methodology and Liao-Style Feasibility Checks}
\paragraph{Brain mask restriction.}
All primary image metrics are computed inside $\Omega$. This prevents background padding and interpolation halos from dominating the comparison. The mask diagnostics included in the figure manifest show the temporal/reference mean slice, mask overlay, and voxel count for each completed subject.

\paragraph{Motion correction vs. signal preservation.}
The Step 2 design follows the feasibility logic of the original MCICA work but adapts it to modern fMRI concerns. A correction method should reduce motion-related variability and increase registration quality, but it should not erase the known activation component. The scatter plots therefore show both a motion-fidelity axis and an activation-preservation axis.

\paragraph{Reference contamination and honest limitations.}
The current core run uses same-run references, so references may contain task-locked activation. That is intentional for the first stress test, because real fMRI references are rarely perfectly activation-free. A clean-baseline reference sweep, activation-amplitude ROC, bootstrap confidence intervals, APP/two-stream MCICA, and consensus/fixed-budget ablations remain listed as deferred extensions in the audit table.

\subsection{Implementation Audit Against Improvementv2.md}
\small
\begin{longtable}{>{\raggedright\arraybackslash}p{0.25\linewidth}>{\raggedright\arraybackslash}p{0.12\linewidth}>{\raggedright\arraybackslash}p{0.57\linewidth}}
\toprule
Area & Status & Evidence\\
\midrule
\endhead
"""
        + "\n".join(audit_lines)
        + r"""
\bottomrule
\end{longtable}
\normalsize

\section{Outputs Written}
\begin{itemize}
\item \texttt{configs/config\_resolved.json}
\item \texttt{masks/*.nii.gz}
\item \texttt{activation\_ground\_truth/*.nii.gz} and JSON sidecars
\item \texttt{corrected\_outputs/*.nii.gz}
\item \texttt{metrics/case\_metrics.csv}, \texttt{global\_summary.csv}, \texttt{activation\_preservation\_summary.csv}
\item \texttt{metrics/activation\_metric\_diagnostics.csv}, \texttt{activation\_metric\_sanity\_summary.json}, \texttt{activation\_metric\_sanity.log}
\item \texttt{metrics/fsl\_regression\_leakage\_summary.csv}, \texttt{variance\_scatter\_summary.csv}, \texttt{basis\_interpretability\_summary.csv}
\item \texttt{metrics/expanded/*.csv}, \texttt{metrics/expanded/multicriteria\_ranking\_table.tex}, \texttt{metrics/expanded/expanded\_comparisons\_log.txt}
\item \texttt{metrics/expanded/*\_v6.csv}, \texttt{metrics/expanded/improvement\_v6\_summary.md}, and \texttt{IMPROVEMENTV6\_AUDIT.md}
\item \texttt{figures/presentation}, \texttt{mask\_diagnostics}, \texttt{variance\_scatter}, \texttt{activation\_visualization}, \texttt{beta\_map\_visualization}, \texttt{adaptive\_iterative\_diagnostics}, and \texttt{basis\_interpretability}
\item \texttt{figures/expanded/*\_v6.png} plus Adaptive Direct Refine V2 and FSL fairness figures
\item \texttt{figures/expanded} including FC overlays, MAE/floor summaries, motion-stratified plots, bootstrap scatters, Pareto plots, and ranking heatmap
\end{itemize}

\section{Limitations and Honest Caveats}
The core v2 implementation covers the main brain-mask, activation-aware, adaptive, FSL, leakage, and reporting requirements. Some creative extensions in \texttt{Improvementv2.md} are recorded as deferred or partial in the audit table: activation-amplitude ROC, CNR, trust maps, APP, two-stream decomposition, clean-baseline reference sweeps, bootstrap CIs, consensus voting, and fixed-runtime parity.

\paragraph{Risk register.}
\textbf{(R1)} Metrics such as Dice and sparse whole-brain $\rho_\Omega$ inflate false alarms without companion diagnostics (\texttt{FN}$_m$, cluster-local correlations).\textbf{(R2)} Same-run references contain plausible task residuals that leak into regressors.\textbf{(R3)} Summaries quoting mean$\pm$std across subjects summarise dispersion but conceal subject-level crossings without inferential modelling.\textbf{(R4)} Oracle regression anomalies remain an explicit warning flare until reproducible high-rho behaviour is asserted on minimalist synthetic canvases.


\section{Conclusions}
\begin{itemize}
\item Baseline MCICA is now explicitly retained as the non-resampling/classical comparator in the Step 2 report.
\item The new methods are reported as additions to the Version 1 benchmark, not replacements for it.
\item Motion fidelity, activation preservation, variance scatter, and regression leakage are shown as separate axes so that activation washing and motion masquerading are visible.
\item Any incomplete or rebuilt run is labelled in the run-status note rather than silently mixed with stale debug aggregates.
\end{itemize}

\end{document}
"""
    )


def _compile_tex(tex: Path) -> None:
    for suffix in (".aux", ".bbl", ".bcf", ".blg", ".fdb_latexmk", ".fls", ".log", ".out", ".toc"):
        sidecar = tex.with_suffix(suffix)
        if sidecar.exists():
            sidecar.unlink()
    subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", tex.name],
        cwd=tex.parent,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _write_report(out_root: Path, summary: dict, compile_pdf: bool) -> Path:
    tex = out_root / "mcica_multisubject_v2_report.tex"
    summary_for_report = _augment_report_diagnostics(_refresh_summary_aggregates_from_metrics_csv(summary), out_root)
    try:
        from expanded_comparisons import load_expanded_report_payload, run_all_expanded_comparisons

        run_all_expanded_comparisons(out_root, subjects=list(summary_for_report.get("subjects", []) or []), method_keys=list(summary_for_report.get("methods", []) or []))
        summary_for_report["expanded_report"] = load_expanded_report_payload(out_root)
    except Exception as exc:
        print(f"[v2][WARN] Expanded comparisons failed during report build: {exc}")
        summary_for_report["expanded_report"] = {"available": False, "error": str(exc)}
    try:
        from improvement_v6 import load_improvement_v6_report_payload

        summary_for_report["improvement_v6_report"] = load_improvement_v6_report_payload(out_root)
    except Exception as exc:
        print(f"[v2][WARN] ImprovementV6 report payload failed during report build: {exc}")
        summary_for_report["improvement_v6_report"] = {"available": False, "error": str(exc)}
    _build_summary_figures(summary_for_report, out_root)
    figure_entries = _select_report_figures(out_root)
    content = _report_tex_content(summary_for_report, figure_entries=figure_entries)
    tex.write_text(content)
    out_pdf = tex.with_suffix(".pdf")
    if compile_pdf:
        try:
            _compile_tex(tex)
        except Exception as exc:
            print(f"[v2][WARN] PDF compilation failed in result folder: {exc}")

    report_dir = STEP_ROOT / "Report"
    report_dir.mkdir(parents=True, exist_ok=True)
    _copy_report_figures(out_root, report_dir, figure_entries)
    current_report_dir = report_dir / "current"
    if current_report_dir.exists():
        shutil.rmtree(current_report_dir)
    current_report_dir.mkdir(parents=True, exist_ok=True)
    _copy_report_figures(out_root, current_report_dir, figure_entries)
    stamp = Path(out_root).name.replace("full_multisub_activation_brainmask_", "")
    latest_tex = report_dir / "mcica_multisubject_v2_report.tex"
    stamped_tex = report_dir / f"mcica_multisubject_v2_report_{stamp}.tex"
    latest_tex.write_text(content)
    if stamp != "current":
        stamped_tex.write_text(content)
    ts_tex = report_dir / f"mcica_multisubject_v2_report_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.tex"
    ts_tex.write_text(content)
    summary_text = json.dumps(summary_for_report, indent=2, default=str) + "\n"
    manifest_text = "\n".join(rel for rel, _ in figure_entries) + ("\n" if figure_entries else "")
    (out_root / "mcica_multisubject_v2_summary.json").write_text(summary_text)
    (out_root / "figure_manifest.txt").write_text(manifest_text)
    (report_dir / "mcica_multisubject_v2_summary.json").write_text(summary_text)
    (report_dir / "figure_manifest.txt").write_text(manifest_text)
    (current_report_dir / "mcica_multisubject_v2_report.tex").write_text(content)
    shutil.copy2(ts_tex, current_report_dir / ts_tex.name)
    (current_report_dir / "mcica_multisubject_v2_summary.json").write_text(summary_text)
    (current_report_dir / "figure_manifest.txt").write_text(manifest_text)
    for rel_path in [
        out_root / "metrics" / "activation_metric_sanity_summary.json",
        out_root / "metrics" / "activation_metric_sanity.log",
        out_root / "metrics" / "activation_metric_diagnostics.csv",
        out_root / "metrics" / "expanded" / "multicriteria_ranking_table.csv",
        out_root / "metrics" / "expanded" / "multicriteria_ranking_table.tex",
        out_root / "metrics" / "expanded" / "expanded_comparisons_log.txt",
    ]:
        if rel_path.exists():
            shutil.copy2(rel_path, report_dir / rel_path.name)
            shutil.copy2(rel_path, current_report_dir / rel_path.name)
    audit_md = ["# MCICA Step 2 v2 Implementation Audit", ""]
    for row in summary.get("implementation_audit", []):
        audit_md.append(f"- **{row.get('area')}**: `{row.get('status')}` — {row.get('evidence')}")
    audit_text = "\n".join(audit_md) + "\n"
    (report_dir / "implementation_audit.md").write_text(audit_text)
    (current_report_dir / "implementation_audit.md").write_text(audit_text)
    if compile_pdf:
        if out_pdf.exists():
            latest_pdf = report_dir / "mcica_multisubject_v2_report.pdf"
            shutil.copy2(out_pdf, latest_pdf)
            if stamp != "current":
                shutil.copy2(out_pdf, stamped_tex.with_suffix(".pdf"))
            shutil.copy2(out_pdf, current_report_dir / "mcica_multisubject_v2_report.pdf")
            ts_name = f"mcica_multisubject_v2_report_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            shutil.copy2(out_pdf, report_dir / ts_name)
            shutil.copy2(out_pdf, current_report_dir / ts_name)
        else:
            print("[v2][WARN] Result-folder PDF was not created; report copies remain TeX-only.")
    return tex


def run_v2(cfg: V2Config, output_root: str | Path) -> dict:
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for subdir in [
        "configs",
        "masks",
        "activation_ground_truth",
        "corrected_outputs",
        "metrics",
        "figures/mask_diagnostics",
        "figures/activation_preservation",
        "figures/variance_scatter",
        "figures/fsl_regression_leakage",
        "figures/adaptive_iterative_diagnostics",
        "figures/basis_interpretability",
    ]:
        (out_root / subdir).mkdir(parents=True, exist_ok=True)
    if cfg.enable_fsl or "fsl_mcflirt" in cfg.methods:
        require_mcflirt()
    (out_root / "configs" / "config_resolved.json").write_text(json.dumps(cfg.__dict__, indent=2, default=str) + "\n")

    methods_for_run = _configured_methods_for_run(cfg)
    all_case_rows: list[dict] = []
    all_activation_rows: list[dict] = []
    all_basis_rows: list[dict] = []
    all_leakage_rows: list[dict] = []
    all_variance_rows: list[dict] = []
    all_iterative_rows: list[dict] = []
    subject_summaries = []
    loaded_subjects: list[str] = []
    fresh_subjects: list[str] = []
    for subject in cfg.subjects:
        result = None
        if cfg.resume_completed:
            result = _load_completed_subject_checkpoint(out_root, subject, methods_for_run)
            if result is not None:
                loaded_subjects.append(subject)
                print(f"[v2:{subject}] loaded completed checkpoint; skipping correction rerun", flush=True)
            else:
                print(f"[v2:{subject}] no complete checkpoint found; running subject", flush=True)
        if result is None:
            result = run_subject(cfg, subject, out_root)
            fresh_subjects.append(subject)
        subject_summaries.append(result["summary"])
        all_case_rows.extend(result["case_rows"])
        all_activation_rows.extend(result["activation_rows"])
        all_basis_rows.extend(result["basis_rows"])
        all_leakage_rows.extend(result["leakage_rows"])
        all_variance_rows.extend(result["variance_rows"])
        all_iterative_rows.extend(result.get("iterative_rows", []))

    _write_csv(all_case_rows, out_root / "metrics" / "case_metrics.csv")
    _write_csv(all_activation_rows, out_root / "metrics" / "activation_preservation_summary.csv")
    _write_csv(all_basis_rows, out_root / "metrics" / "basis_interpretability_summary.csv")
    _write_csv(all_leakage_rows, out_root / "metrics" / "fsl_regression_leakage_summary.csv")
    _write_csv(all_variance_rows, out_root / "metrics" / "variance_scatter_summary.csv")
    _write_csv(all_iterative_rows, out_root / "metrics" / "adaptive_iterative_diagnostics_summary.csv")
    global_summary = _aggregate(all_case_rows)
    activation_summary = _aggregate(all_activation_rows)
    _write_csv(global_summary, out_root / "metrics" / "global_summary.csv")

    summary = {
        "results_root": str(out_root),
        "n_subjects": len(cfg.subjects),
        "subjects": cfg.subjects,
        "methods": methods_for_run,
        "subject_summaries": subject_summaries,
        "global_summary": global_summary,
        "activation_summary": activation_summary,
        "leakage_rows": all_leakage_rows,
        "variance_rows": all_variance_rows,
        "iterative_rows": all_iterative_rows,
        "basis_rows": all_basis_rows,
        "completed_subject_note": (
            "Resume mode loaded completed checkpoints for "
            f"{len(loaded_subjects)} subject(s): {', '.join(loaded_subjects) if loaded_subjects else 'none'}; "
            f"freshly ran {len(fresh_subjects)} subject(s): {', '.join(fresh_subjects) if fresh_subjects else 'none'}."
            if cfg.resume_completed
            else "Fresh runner output; all listed subjects completed in this invocation."
        ),
        "param_l2_note": "Parameter L2 is computed from estimated transforms when each method returns estimated_params during the run.",
    }
    summary["implementation_audit"] = _implementation_audit(summary)
    _write_csv(summary["implementation_audit"], out_root / "metrics" / "implementation_audit.csv")
    (out_root / "mcica_multisubject_v2_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    _write_report(out_root, summary, compile_pdf=bool(cfg.compile_pdf))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MCICA Step 2 v2 activation-aware benchmark")
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--subject", default=None)
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--max-timepoints", type=int, default=None)
    ap.add_argument("--methods", default=None, help="Comma-separated method override")
    ap.add_argument("--enable-fsl", action="store_true")
    ap.add_argument("--no-fsl", action="store_true")
    ap.add_argument("--no-compile-pdf", action="store_true")
    ap.add_argument("--resume-completed", action="store_true", help="Load complete per-subject checkpoints and run only missing/incomplete subjects")
    args = ap.parse_args()

    cfg = _read_config(args.config)
    if args.dataset_root:
        cfg.dataset_root = str(args.dataset_root)
    if args.subject:
        cfg.subjects = [args.subject]
    if args.subjects:
        cfg.subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    if args.max_timepoints is not None:
        cfg.n_timepoints = int(args.max_timepoints)
        cfg.all_timepoints = False
    if args.methods:
        cfg.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.enable_fsl:
        cfg.enable_fsl = True
        if "fsl_mcflirt" not in cfg.methods:
            cfg.methods.append("fsl_mcflirt")
    if args.no_fsl:
        cfg.enable_fsl = False
        cfg.methods = [m for m in cfg.methods if m != "fsl_mcflirt"]
    if args.no_compile_pdf:
        cfg.compile_pdf = False
    if args.resume_completed:
        cfg.resume_completed = True

    if args.output_root is None:
        output_root = Path("/scratch/earasteh/MCICA/Step 2/Results") / "current"
    else:
        output_root = Path(args.output_root)
    summary = run_v2(cfg, output_root)
    print(json.dumps({"results_root": summary["results_root"], "n_subjects": summary["n_subjects"], "methods": summary["methods"]}, indent=2))


if __name__ == "__main__":
    main()
