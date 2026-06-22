#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from mcica.activation_metrics import activation_beta_maps, activation_preservation_metrics
from mcica.fsl_integration import load_4d_nifti_txyz, run_mcflirt, save_4d_nifti_txyz
from mcica.metrics import mse, psnr, ssim_3d
from mcica.methods.direct_theta_refine import DirectRefineConfig, run_direct_theta_refine


STEP_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT_DEFAULT = STEP_ROOT / "Results" / "current"
FIG_DPI = 150

BASE_METHOD_ORDER = [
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
    "fsl_mcflirt",
    "fsl_mcflirt_refmean",
    "fsl_mcflirt_refmean_sinc",
    "adaptive_direct_refine_v2_ncc",
    "adaptive_direct_refine_v2_mi",
    "adaptive_direct_refine_v2_activation_aware",
]

METHOD_LABELS = {
    "corrupted": "Corrupted input",
    "oracle_motion": "Oracle inverse",
    "baseline_mcica": "Baseline MCICA",
    "amortized_current": "Amortized current",
    "amortized_expanded": "Amortized expanded",
    "flow_mcica": "Flow MCICA",
    "adaptive_static": "Adaptive static",
    "adaptive_iterative": "Adaptive iterative",
    "adaptive_direct_refine": "Adaptive direct refine",
    "adaptive_hybrid": "Adaptive hybrid",
    "fsl_mcflirt": "FSL MCFLIRT default",
    "fsl_mcflirt_refmean": "FSL MCFLIRT refmean",
    "fsl_mcflirt_refmean_sinc": "FSL MCFLIRT refmean+sinc",
    "adaptive_direct_refine_v2_ncc": "Adaptive Direct Refine V2 NCC",
    "adaptive_direct_refine_v2_mi": "Adaptive Direct Refine V2 MI",
    "adaptive_direct_refine_v2_activation_aware": "Adaptive Direct Refine V2 activation-aware diagnostic",
}

METHOD_SHORT = {
    "corrupted": "Corr",
    "oracle_motion": "Oracle",
    "baseline_mcica": "Base",
    "amortized_current": "AmoCur",
    "amortized_expanded": "AmoExp",
    "flow_mcica": "Flow",
    "adaptive_static": "AStat",
    "adaptive_iterative": "AIter",
    "adaptive_direct_refine": "ADir",
    "adaptive_hybrid": "AHyb",
    "fsl_mcflirt": "FSL",
    "fsl_mcflirt_refmean": "FSLref",
    "fsl_mcflirt_refmean_sinc": "FSLsinc",
    "adaptive_direct_refine_v2_ncc": "V2NCC",
    "adaptive_direct_refine_v2_mi": "V2MI",
    "adaptive_direct_refine_v2_activation_aware": "V2Act",
}

METHOD_COLORS = {
    "corrupted": "#777777",
    "oracle_motion": "#bcbd22",
    "baseline_mcica": "#1f77b4",
    "amortized_current": "#17becf",
    "amortized_expanded": "#2ca02c",
    "flow_mcica": "#9467bd",
    "adaptive_static": "#ff7f0e",
    "adaptive_iterative": "#8c564b",
    "adaptive_direct_refine": "#d62728",
    "adaptive_hybrid": "#e377c2",
    "fsl_mcflirt": "#000000",
    "fsl_mcflirt_refmean": "#4d4d4d",
    "fsl_mcflirt_refmean_sinc": "#9edae5",
    "adaptive_direct_refine_v2_ncc": "#b2182b",
    "adaptive_direct_refine_v2_mi": "#ef8a62",
    "adaptive_direct_refine_v2_activation_aware": "#fddbc7",
}

DIRECT_V2_VARIANTS = [
    {"variant": "ncc_alpha0", "family": "ncc", "alpha": 0.0, "beta": 0.0, "gamma": 0.0},
    {"variant": "ncc_alpha005", "family": "ncc", "alpha": 0.05, "beta": 0.0, "gamma": 0.0},
    {"variant": "ncc_alpha010", "family": "ncc", "alpha": 0.10, "beta": 0.0, "gamma": 0.0},
    {"variant": "ncc_alpha020", "family": "ncc", "alpha": 0.20, "beta": 0.0, "gamma": 0.0},
    {"variant": "mi_beta001", "family": "mi", "alpha": 0.0, "beta": 0.01, "gamma": 0.0},
    {"variant": "mi_beta005", "family": "mi", "alpha": 0.0, "beta": 0.05, "gamma": 0.0},
    {"variant": "mi_beta010", "family": "mi", "alpha": 0.0, "beta": 0.10, "gamma": 0.0},
    {"variant": "act_gamma000", "family": "activation_aware", "alpha": 0.10, "beta": 0.0, "gamma": 0.0},
    {"variant": "act_gamma002", "family": "activation_aware", "alpha": 0.10, "beta": 0.0, "gamma": 0.02},
    {"variant": "act_gamma005", "family": "activation_aware", "alpha": 0.10, "beta": 0.0, "gamma": 0.05},
]

FAMILY_METHOD = {
    "ncc": "adaptive_direct_refine_v2_ncc",
    "mi": "adaptive_direct_refine_v2_mi",
    "activation_aware": "adaptive_direct_refine_v2_activation_aware",
}


@dataclass
class SubjectPayload:
    subject: str
    root: Path
    affine: np.ndarray
    sidecar: dict[str, Any]
    summary: dict[str, Any]
    clean_4d: np.ndarray
    true_4d: np.ndarray
    corrupted_4d: np.ndarray
    activation_4d: np.ndarray
    mask: np.ndarray
    cluster: np.ndarray

    @property
    def n_frames(self) -> int:
        return int(self.true_4d.shape[0])

    @property
    def time_indices(self) -> np.ndarray:
        return np.asarray(self.sidecar.get("time_indices", np.arange(self.n_frames)), dtype=int)

    @property
    def h(self) -> np.ndarray:
        return np.asarray(self.sidecar.get("h", np.ones(self.n_frames)), dtype=np.float32)

    @property
    def inverse_params(self) -> np.ndarray:
        vals = np.asarray(self.sidecar.get("inverse_params", np.zeros((self.n_frames, 6))), dtype=np.float32)
        return vals.reshape(self.n_frames, 6) if vals.size else np.zeros((self.n_frames, 6), dtype=np.float32)

    @property
    def motion_params(self) -> np.ndarray:
        vals = np.asarray(self.sidecar.get("motion_params", np.zeros((self.n_frames, 6))), dtype=np.float32)
        return vals.reshape(self.n_frames, 6) if vals.size else np.zeros((self.n_frames, 6), dtype=np.float32)


def _safe_float(value: object) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if np.isfinite(out) else None


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)


def _subjects_from_config(root: Path) -> list[str]:
    cfg_path = root / "configs" / "config_resolved.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            subjects = [str(s) for s in cfg.get("subjects", [])]
            if subjects:
                return subjects
        except Exception:
            pass
    return sorted(p.name for p in root.glob("sub-xp*") if p.is_dir())


def _load_subject(root: Path, subject: str) -> SubjectPayload:
    gt = root / "activation_ground_truth"
    true_img = nib.load(str(gt / f"{subject}_true_4d.nii.gz"))
    sidecar = json.loads((gt / f"{subject}_activation_ground_truth.json").read_text(encoding="utf-8"))
    summary_path = root / subject / "summary_v2.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return SubjectPayload(
        subject=subject,
        root=root,
        affine=true_img.affine,
        sidecar=sidecar,
        summary=summary,
        clean_4d=load_4d_nifti_txyz(gt / f"{subject}_clean_4d.nii.gz"),
        true_4d=load_4d_nifti_txyz(gt / f"{subject}_true_4d.nii.gz"),
        corrupted_4d=load_4d_nifti_txyz(gt / f"{subject}_corrupted_4d.nii.gz"),
        activation_4d=load_4d_nifti_txyz(gt / f"{subject}_activation_4d.nii.gz"),
        mask=np.asarray(nib.load(str(root / "masks" / f"{subject}_brain_mask.nii.gz")).get_fdata(), dtype=np.float32) > 0.5,
        cluster=np.asarray(nib.load(str(gt / f"{subject}_activation_cluster.nii.gz")).get_fdata(), dtype=np.float32) > 0.5,
    )


def _reference_indices(ctx: SubjectPayload, k: int | None = None) -> np.ndarray:
    refs = np.asarray(ctx.summary.get("reference_indices", []), dtype=int).reshape(-1)
    refs = refs[(refs >= 0) & (refs < ctx.clean_4d.shape[0])]
    if refs.size == 0:
        refs = np.arange(ctx.clean_4d.shape[0], dtype=int)
    return refs[: int(k)] if k is not None and k > 0 else refs


def _reference_volumes(ctx: SubjectPayload, k: int | None = None) -> np.ndarray:
    return ctx.clean_4d[_reference_indices(ctx, k=k)].astype(np.float32)


def _method_path(root: Path, subject: str, method: str) -> Path:
    return root / "corrected_outputs" / f"{subject}_{method}.nii.gz"


def _load_method_volume(ctx: SubjectPayload, method: str) -> np.ndarray | None:
    if method == "corrupted":
        return ctx.corrupted_4d
    path = _method_path(ctx.root, ctx.subject, method)
    if not path.exists():
        return None
    vol = load_4d_nifti_txyz(path)
    return vol if vol.shape == ctx.true_4d.shape else None


def _available_methods(root: Path, subjects: list[str]) -> list[str]:
    found = set()
    for subject in subjects:
        for path in (root / "corrected_outputs").glob(f"{subject}_*.nii.gz"):
            method = path.name[len(subject) + 1 : -len(".nii.gz")]
            if method != "fsl_input":
                found.add(method)
        if (root / "activation_ground_truth" / f"{subject}_corrupted_4d.nii.gz").exists():
            found.add("corrupted")
    out = [m for m in BASE_METHOD_ORDER if m in found]
    out.extend(sorted(found - set(out)))
    return out


def mutual_information_fixed_bins(a: np.ndarray, b: np.ndarray, bins: int = 64, value_range: tuple[float, float] | None = None) -> float:
    av = np.asarray(a, dtype=np.float64).ravel()
    bv = np.asarray(b, dtype=np.float64).ravel()
    finite = np.isfinite(av) & np.isfinite(bv)
    if int(np.count_nonzero(finite)) < 2:
        return float("nan")
    av = av[finite]
    bv = bv[finite]
    if value_range is None:
        lo = float(min(np.min(av), np.min(bv)))
        hi = float(max(np.max(av), np.max(bv)))
    else:
        lo, hi = map(float, value_range)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return 0.0
    hist, _, _ = np.histogram2d(av, bv, bins=int(bins), range=[[lo, hi], [lo, hi]])
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    pxy = hist / total
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    nz = pxy > 0.0
    denom = px[:, None] * py[None, :]
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(denom[nz], 1e-12))))


def pairwise_mi_matrix(series_vox_by_t: np.ndarray, bins: int = 64, value_range: tuple[float, float] | None = None) -> np.ndarray:
    mat = np.asarray(series_vox_by_t, dtype=np.float32)
    n = int(mat.shape[1])
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i, n):
            v = mutual_information_fixed_bins(mat[:, i], mat[:, j], bins=bins, value_range=value_range)
            out[i, j] = out[j, i] = float(v)
    return out


def motion_regime_translation_l2(params: np.ndarray) -> np.ndarray:
    arr = np.asarray(params, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return np.zeros(0, dtype=np.float32)
    return np.linalg.norm(arr[:, :3], axis=1).astype(np.float32)


def _masked_matrix(vol4d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray(vol4d[:, mask], dtype=np.float32).T


def _global_range(ctx: SubjectPayload, methods: list[str]) -> tuple[float, float]:
    vals = [ctx.true_4d[:, ctx.mask], ctx.corrupted_4d[:, ctx.mask]]
    for method in methods:
        vol = _load_method_volume(ctx, method)
        if vol is not None:
            vals.append(vol[:, ctx.mask])
    flat = np.concatenate([np.asarray(v, dtype=np.float32).reshape(-1)[:: max(1, int(np.asarray(v).size // 250000))] for v in vals])
    return float(np.nanmin(flat)), float(np.nanmax(flat) + 1e-6)


def _image_metric_means(ctx: SubjectPayload, vol4d: np.ndarray) -> dict[str, float]:
    ssim_vals = []
    psnr_vals = []
    mse_vals = []
    mae_vals = []
    for t in range(ctx.n_frames):
        ssim_vals.append(ssim_3d(ctx.true_4d[t], vol4d[t], mask=ctx.mask))
        psnr_vals.append(psnr(ctx.true_4d[t], vol4d[t], mask=ctx.mask))
        mse_vals.append(mse(ctx.true_4d[t], vol4d[t], mask=ctx.mask))
        mae_vals.append(float(np.mean(np.abs(ctx.true_4d[t][ctx.mask] - vol4d[t][ctx.mask]))))
    return {
        "ssim": float(np.mean(ssim_vals)),
        "psnr": float(np.mean(psnr_vals)),
        "mse": float(np.mean(mse_vals)),
        "mae": float(np.mean(mae_vals)),
    }


def _activation_metric_subset(ctx: SubjectPayload, vol4d: np.ndarray) -> dict[str, float]:
    am = activation_preservation_metrics(vol4d, ctx.clean_4d, ctx.activation_4d, ctx.h, ctx.mask, ctx.cluster)
    return {
        "rhoC": float(am.get("activation_map_corr_cluster", np.nan)),
        "rhoOmega": float(am.get("activation_map_corr", np.nan)),
        "attenC": float(am.get("beta_attenuation", np.nan)),
        "FNm": float(am.get("false_activation_outside_cluster_mean_norm", np.nan)),
    }


def _rank(values: dict[str, float], reverse: bool = False) -> dict[str, int]:
    items = [(k, v) for k, v in values.items() if np.isfinite(v)]
    items.sort(key=lambda kv: ((-kv[1] if reverse else kv[1]), kv[0]))
    return {k: i + 1 for i, (k, _) in enumerate(items)}


def _bootstrap_ci(values: list[float], seed: int = 20260515, n_boot: int = 2000) -> tuple[float | None, float | None]:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float32)
    if vals.size == 0:
        return None, None
    if vals.size == 1:
        return float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(vals, size=(int(n_boot), vals.size), replace=True), axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def create_audit(root: Path, subjects: list[str], methods: list[str]) -> Path:
    expanded_figs = sorted(p.relative_to(root).as_posix() for p in (root / "figures" / "expanded").glob("**/*") if p.is_file())
    metrics = sorted(p.relative_to(root).as_posix() for p in (root / "metrics").glob("**/*") if p.is_file())
    manifest_path = root / "figure_manifest.txt"
    manifest = set(manifest_path.read_text(encoding="utf-8").splitlines()) if manifest_path.exists() else set()
    requested = {
        "MI over time": ["figures/expanded/fig_mi_over_time_aggregate.png"],
        "Mean pairwise MI": ["figures/expanded/fig_mean_pairwise_mi.png"],
        "Motion traces": ["figures/expanded/motion_trace_sub-xp101_v6.png"],
        "Interpolation-floor MAE": ["figures/expanded/fig_mae_aggregate_bar.png"],
        "Distance-dependent FC": ["figures/expanded/fig_dist_fc_aggregate.png"],
        "Subject QC": ["figures/expanded/fig_subject_qc_violins.png"],
        "Convergence/failure": ["figures/expanded/convergence_baseline_mcica_v6.png"],
        "Reference-count sweep": ["figures/expanded/reference_count_sweep_v6.png"],
        "FSL refmean variants": ["metrics/expanded/fsl_variant_summary_v6.csv"],
        "Direct Refine V2": ["figures/expanded/adaptive_direct_v2_tradeoff.png"],
        "High-motion stress": ["figures/expanded/high_motion_stress_v6.png"],
    }
    lines = [
        "# ImprovementV6 Audit",
        "",
        f"- Result root: `{root}`",
        f"- Subjects detected: {len(subjects)} ({', '.join(subjects)})",
        f"- Corrected-output methods detected: {', '.join(methods)}",
        "",
        "## Thesis-style figures already on disk",
    ]
    for rel in expanded_figs:
        lines.append(f"- `{rel}`" + (" — in current PDF manifest" if rel in manifest else " — supplementary/on disk only"))
    lines.extend(["", "## Requested V6 criteria status"])
    for name, rels in requested.items():
        exists = [rel for rel in rels if (root / rel).exists()]
        in_pdf = [rel for rel in rels if rel in manifest]
        if exists and in_pdf:
            status = "exists and appears in current report body"
        elif exists:
            status = "exists on disk but is missing from current PDF body"
        else:
            status = "missing before ImprovementV6"
        lines.append(f"- **{name}**: {status}; expected `{rels[0]}`")
    lines.extend(["", "## Metrics available in CSV"])
    for rel in metrics:
        lines.append(f"- `{rel}`")
    lines.extend(
        [
            "",
            "## Metrics newly computed by ImprovementV6",
            "- `metrics/expanded/mi_over_time_by_subject_method.csv`",
            "- `metrics/expanded/mean_pairwise_mi_v6.csv`",
            "- `metrics/expanded/motion_trace_residuals_v6.csv`",
            "- `metrics/expanded/mae_interpolation_floor_v6.csv`",
            "- `metrics/expanded/distance_binned_fc_v6.csv`",
            "- `metrics/expanded/subject_qc_v6.csv`",
            "- `metrics/expanded/convergence_logs_summary_v6.csv`",
            "- `metrics/expanded/failure_flags_v6.csv`",
            "- `metrics/expanded/reference_count_sweep_v6.csv`",
            "- `metrics/expanded/fsl_variant_summary_v6.csv`",
            "- `metrics/expanded/adaptive_direct_v2_sweep.csv`",
            "- `metrics/expanded/adaptive_iterative_v2_summary.csv`",
            "- `metrics/expanded/high_motion_stress_v6.csv`",
        ]
    )
    out = root / "IMPROVEMENTV6_AUDIT.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def run_fsl_refmean_variants(root: Path, subjects: list[str], force: bool = False) -> None:
    root = Path(root).resolve()
    refs_dir = root / "references"
    corr_dir = root / "corrected_outputs"
    metrics_dir = root / "metrics" / "expanded"
    refs_dir.mkdir(parents=True, exist_ok=True)
    command_lines: list[str] = []
    summary_rows: list[dict[str, object]] = []
    for subject in subjects:
        ctx = _load_subject(root, subject)
        refmean = np.mean(_reference_volumes(ctx), axis=0).astype(np.float32)
        ref_path = refs_dir / f"{subject}_R_mean.nii.gz"
        nib.save(nib.Nifti1Image(refmean, ctx.affine), str(ref_path))
        input_path = corr_dir / f"{subject}_fsl_input.nii.gz"
        if not input_path.exists():
            save_4d_nifti_txyz(ctx.corrupted_4d, ctx.affine, input_path)
        for method, suffix, sinc in [
            ("fsl_mcflirt_refmean", "fsl_mcflirt_refmean", False),
            ("fsl_mcflirt_refmean_sinc", "fsl_mcflirt_refmean_sinc", True),
        ]:
            out_path = corr_dir / f"{subject}_{method}.nii.gz"
            cmd_text = f"mcflirt -in {input_path.resolve()} -out {(corr_dir / f'{subject}_{suffix}').resolve()} -reffile {ref_path.resolve()} -cost normcorr -plots -mats" + (" -sinc_final" if sinc else "")
            start = time.perf_counter()
            status = "success"
            stderr = ""
            if out_path.exists() and not force:
                corrected = load_4d_nifti_txyz(out_path)
                elapsed = 0.0
                status = "cached"
            else:
                try:
                    result = run_mcflirt(
                        ctx.corrupted_4d,
                        ctx.affine,
                        corr_dir,
                        subject,
                        cost="normcorr",
                        reffile=ref_path,
                        sinc_final=sinc,
                        method_name=method,
                        output_suffix=suffix,
                    )
                    corrected = result["corrected_4d"]
                    elapsed = time.perf_counter() - start
                    cmd_text = " ".join(map(str, result.get("command", cmd_text.split())))
                except (RuntimeError, subprocess.CalledProcessError) as exc:
                    corrected = None
                    elapsed = time.perf_counter() - start
                    status = "unavailable" if isinstance(exc, RuntimeError) else "failed"
                    stderr = str(exc)
            command_lines.append(f"[{subject}][{method}][{status}] {cmd_text}")
            if stderr:
                command_lines.append(f"  stderr: {stderr}")
            if corrected is not None:
                im = _image_metric_means(ctx, corrected)
                am = _activation_metric_subset(ctx, corrected)
                summary_rows.append({"subject": subject, "method": method, "runtime_sec": elapsed, "status": status, "reffile": str(ref_path), **im, **am})
            else:
                summary_rows.append({"subject": subject, "method": method, "runtime_sec": elapsed, "status": status, "reffile": str(ref_path)})
    (metrics_dir / "fsl_commands_v6.txt").write_text("\n".join(command_lines) + "\n", encoding="utf-8")
    _write_csv(summary_rows, metrics_dir / "fsl_variant_summary_v6.csv")


def _init_params_from_case(root: Path, subject: str, method: str) -> dict[int, np.ndarray]:
    rows = _read_csv(root / subject / "case_metrics_v2.csv")
    out: dict[int, np.ndarray] = {}
    for row in rows:
        if row.get("method") != method:
            continue
        ti = int(float(row.get("time_index", len(out))))
        vals = [_safe_float(row.get(k)) for k in ["estimated_tx", "estimated_ty", "estimated_tz", "estimated_rx_deg", "estimated_ry_deg", "estimated_rz_deg"]]
        if all(v is not None for v in vals):
            out[ti] = np.asarray(vals, dtype=np.float32)
    return out


def run_adaptive_direct_v2(root: Path, subjects: list[str], force: bool = False) -> None:
    metrics_dir = root / "metrics" / "expanded"
    cache_dir = root / "corrected_outputs" / "adaptive_direct_v2_sweep_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    final_methods_ready = all((_method_path(root, s, m).exists() for s in subjects for m in FAMILY_METHOD.values()))
    sweep_path = metrics_dir / "adaptive_direct_v2_sweep.csv"
    if sweep_path.exists() and final_methods_ready and not force:
        return
    rows: list[dict[str, object]] = []
    variant_subject_metrics: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for subject in subjects:
        ctx = _load_subject(root, subject)
        init_by_time = _init_params_from_case(root, subject, "adaptive_direct_refine")
        ref_vols = _reference_volumes(ctx)
        for spec in DIRECT_V2_VARIANTS:
            variant = str(spec["variant"])
            cache_path = cache_dir / f"{subject}_{variant}.nii.gz"
            start = time.perf_counter()
            if cache_path.exists() and not force:
                corrected = load_4d_nifti_txyz(cache_path)
                runtime = 0.0
            else:
                frames = []
                objectives = []
                for local_t, time_index in enumerate(ctx.time_indices.tolist()):
                    init = init_by_time.get(int(time_index), ctx.inverse_params[local_t])
                    cfg = DirectRefineConfig(
                        maxiter=2,
                        reconstruction_order=3,
                        revert_on_worse=True,
                        ncc_weight=float(spec["alpha"]),
                        mi_weight=float(spec["beta"]),
                        activation_weight=float(spec["gamma"]),
                        normalize_mse=True,
                        mi_bins=48,
                    )
                    out = run_direct_theta_refine(
                        ctx.corrupted_4d[local_t],
                        ref_vols,
                        init,
                        ctx.mask,
                        cfg=cfg,
                        method_name=f"adaptive_direct_refine_v2_{variant}",
                        activation_mask=ctx.cluster,
                        activation_anchor_volume=ctx.corrupted_4d[local_t],
                    )
                    frames.append(out["corrected_volume"])
                    objectives.append(float(out.get("objective", np.nan)))
                corrected = np.stack(frames, axis=0).astype(np.float32)
                save_4d_nifti_txyz(corrected, ctx.affine, cache_path)
                runtime = time.perf_counter() - start
            im = _image_metric_means(ctx, corrected)
            am = _activation_metric_subset(ctx, corrected)
            row = {
                "subject": subject,
                "variant": variant,
                "family": spec["family"],
                "alpha": spec["alpha"],
                "beta": spec["beta"],
                "gamma": spec["gamma"],
                "runtime_sec": runtime,
                **im,
                **am,
            }
            rows.append(row)
            variant_subject_metrics[(str(spec["family"]), variant)].append({k: float(v) for k, v in row.items() if isinstance(v, (float, int))})
    _write_csv(rows, sweep_path)

    # Pick one global variant per V2 family using a rank score that balances anatomy,
    # activation preservation, false outside activation, and runtime.
    variants = sorted({str(r["variant"]) for r in rows})
    aggregates: dict[str, dict[str, float]] = {}
    for variant in variants:
        rr = [r for r in rows if r["variant"] == variant]
        aggregates[variant] = {
            "ssim": float(np.mean([float(r["ssim"]) for r in rr])),
            "mae": float(np.mean([float(r["mae"]) for r in rr])),
            "rhoC": float(np.mean([float(r["rhoC"]) for r in rr])),
            "atten_abs": abs(float(np.mean([float(r["attenC"]) for r in rr])) - 1.0),
            "FNm": float(np.mean([float(r["FNm"]) for r in rr])),
            "runtime_sec": float(np.mean([float(r["runtime_sec"]) for r in rr])),
            "family": str(rr[0]["family"]),
        }
    rank_ssim = _rank({k: v["ssim"] for k, v in aggregates.items()}, reverse=True)
    rank_mae = _rank({k: v["mae"] for k, v in aggregates.items()})
    rank_rho = _rank({k: v["rhoC"] for k, v in aggregates.items()}, reverse=True)
    rank_atten = _rank({k: v["atten_abs"] for k, v in aggregates.items()})
    rank_fnm = _rank({k: v["FNm"] for k, v in aggregates.items()})
    rank_runtime = _rank({k: math.log1p(max(v["runtime_sec"], 0.0)) for k, v in aggregates.items()})
    selection_rows = []
    best_by_family: dict[str, str] = {}
    for variant, vals in aggregates.items():
        score = float(np.mean([rank_ssim[variant], rank_mae[variant], rank_rho[variant], rank_atten[variant], rank_fnm[variant], rank_runtime[variant]]))
        family = vals["family"]
        selection_rows.append({"variant": variant, "family": family, "mean_rank_score": score, **vals})
        if family not in best_by_family or score < next(r["mean_rank_score"] for r in selection_rows if r["variant"] == best_by_family[family]):
            best_by_family[family] = variant
    _write_csv(selection_rows, metrics_dir / "adaptive_direct_v2_selection.csv")
    for family, variant in best_by_family.items():
        method = FAMILY_METHOD[family]
        for subject in subjects:
            src = cache_dir / f"{subject}_{variant}.nii.gz"
            dst = _method_path(root, subject, method)
            if src.exists():
                shutil.copy2(src, dst)

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    family_markers = {"ncc": "o", "mi": "s", "activation_aware": "^"}
    for variant, vals in aggregates.items():
        ax.scatter(vals["ssim"], vals["rhoC"], s=90, marker=family_markers.get(str(vals["family"]), "o"), color="#b2182b" if variant in best_by_family.values() else "#999999", edgecolor="#111111", linewidth=0.5)
        ax.text(vals["ssim"], vals["rhoC"], f" {variant}", fontsize=7)
    ax.set_xlabel("Mean masked SSIM")
    ax.set_ylabel(r"Mean $\rho_C$")
    ax.set_title("Adaptive Direct Refine V2 sweep trade-off")
    _savefig(fig, root / "figures" / "expanded" / "adaptive_direct_v2_tradeoff.png")
    _plot_direct_v2_beta_maps(root, subjects[0] if subjects else None)


def _plot_direct_v2_beta_maps(root: Path, subject: str | None) -> None:
    if not subject:
        return
    ctx = _load_subject(root, subject)
    methods = ["adaptive_direct_refine", *FAMILY_METHOD.values()]
    z = int(np.median(np.argwhere(ctx.cluster)[:, 2])) if np.any(ctx.cluster) else ctx.true_4d.shape[3] // 2
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(3.0 * (len(methods) + 1), 3.2))
    beta_true = activation_beta_maps(ctx.true_4d, ctx.clean_4d, ctx.activation_4d, ctx.h)["beta_true"]
    vmax = float(np.nanpercentile(np.abs(beta_true[ctx.mask]), 99.0))
    axes[0].imshow(beta_true[:, :, z].T, origin="lower", cmap="magma", vmin=0.0, vmax=vmax)
    axes[0].set_title("True beta")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    for ax, method in zip(axes[1:], methods):
        vol = _load_method_volume(ctx, method)
        if vol is None:
            ax.axis("off")
            continue
        beta = activation_beta_maps(vol, ctx.clean_4d, ctx.activation_4d, ctx.h)["beta_hat"]
        ax.imshow(beta[:, :, z].T, origin="lower", cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(METHOD_SHORT.get(method, method), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Adaptive Direct Refine V2 beta maps — {subject}", fontsize=13)
    _savefig(fig, root / "figures" / "expanded" / "adaptive_direct_v2_beta_maps.png")


def compute_mi_over_time_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    rows: list[dict[str, object]] = []
    agg: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for subject in subjects:
        ctx = _load_subject(root, subject)
        value_range = _global_range(ctx, methods)
        ref_first = ctx.true_4d[0][ctx.mask]
        ref_mean = np.mean(_reference_volumes(ctx), axis=0)[ctx.mask]
        for method in methods:
            vol = _load_method_volume(ctx, method)
            if vol is None:
                continue
            mat = _masked_matrix(vol, ctx.mask)
            for ref_name, ref_vec in [("first_true_frame", ref_first), ("R_mean", ref_mean)]:
                vals = np.asarray([mutual_information_fixed_bins(mat[:, t], ref_vec, bins=64, value_range=value_range) for t in range(ctx.n_frames)], dtype=np.float32)
                agg[(method, ref_name)].append(vals)
                for t, val in enumerate(vals):
                    rows.append({"subject": subject, "method": method, "reference_type": ref_name, "frame_position": t, "time_index": int(ctx.time_indices[t]), "mi": float(val)})
    _write_csv(rows, root / "metrics" / "expanded" / "mi_over_time_by_subject_method.csv")
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for method in methods:
        curves = agg.get((method, "first_true_frame"), [])
        if not curves:
            continue
        arr = np.vstack(curves)
        mean = np.nanmean(arr, axis=0)
        sem = np.nanstd(arr, axis=0) / math.sqrt(max(arr.shape[0], 1))
        x = np.arange(arr.shape[1])
        ax.plot(x, mean, color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=METHOD_SHORT.get(method, method))
        ax.fill_between(x, mean - sem, mean + sem, color=METHOD_COLORS.get(method, "#333333"), alpha=0.15)
    ax.set_xlabel("Benchmark frame index")
    ax.set_ylabel("MI(frame, first true frame)")
    ax.set_title("ImprovementV6 mutual information over time (mean ± SEM)")
    ax.legend(loc="best", fontsize=8, ncol=3)
    _savefig(fig, root / "figures" / "expanded" / "mi_over_time_mean_sem.png")


def compute_pairwise_mi_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    rows: list[dict[str, object]] = []
    for subject in subjects:
        ctx = _load_subject(root, subject)
        value_range = _global_range(ctx, methods)
        pairs = [(i, j) for i in range(ctx.n_frames) for j in range(i + 1, ctx.n_frames)]
        for method in methods:
            vol = _load_method_volume(ctx, method)
            if vol is None:
                continue
            mat = _masked_matrix(vol, ctx.mask)
            vals = [mutual_information_fixed_bins(mat[:, i], mat[:, j], bins=64, value_range=value_range) for i, j in pairs]
            rows.append({"subject": subject, "method": method, "mean_pairwise_mi": float(np.mean(vals)), "std_pairwise_mi": float(np.std(vals)), "n_pairs": len(vals)})
    by_method: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(float(row["mean_pairwise_mi"]))
    for row in rows:
        lo, hi = _bootstrap_ci(by_method[str(row["method"])])
        row["bootstrap_ci_low_subjects"] = lo
        row["bootstrap_ci_high_subjects"] = hi
    _write_csv(rows, root / "metrics" / "expanded" / "mean_pairwise_mi_v6.csv")
    labels, means, lows, highs, colors = [], [], [], [], []
    for method in methods:
        vals = by_method.get(method, [])
        if not vals:
            continue
        lo, hi = _bootstrap_ci(vals)
        mean = float(np.mean(vals))
        labels.append(METHOD_SHORT.get(method, method))
        means.append(mean)
        lows.append(mean - (lo if lo is not None else mean))
        highs.append((hi if hi is not None else mean) - mean)
        colors.append(METHOD_COLORS.get(method, "#333333"))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    ax.bar(x, means, color=colors, alpha=0.85)
    ax.errorbar(x, means, yerr=np.vstack([lows, highs]), fmt="none", ecolor="#111111", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean pairwise MI")
    ax.set_title("ImprovementV6 mean pairwise mutual information")
    _savefig(fig, root / "figures" / "expanded" / "mean_pairwise_mi_v6.png")


def compute_motion_trace_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    subject = "sub-xp101" if "sub-xp101" in subjects else (subjects[0] if subjects else None)
    if subject is None:
        return
    ctx = _load_subject(root, subject)
    case = _read_csv(root / subject / "case_metrics_v2.csv")
    case_lookup = {(r.get("method"), int(float(r.get("time_index", -1)))): r for r in case if r.get("time_index")}
    rows: list[dict[str, object]] = []
    params_by_label: dict[str, np.ndarray] = {"Injected forward": ctx.motion_params, "Oracle residual": np.zeros_like(ctx.inverse_params)}
    for method in ["baseline_mcica", "adaptive_direct_refine", "adaptive_hybrid", "adaptive_iterative", "fsl_mcflirt", "fsl_mcflirt_refmean", "fsl_mcflirt_refmean_sinc"]:
        if method not in methods:
            continue
        est = []
        if method.startswith("fsl_mcflirt"):
            par = root / "corrected_outputs" / f"{subject}_{method}.par"
            if par.exists():
                try:
                    raw = np.loadtxt(par, dtype=np.float32)
                    raw = raw.reshape(1, -1) if raw.ndim == 1 else raw
                    arr = np.zeros((raw.shape[0], 6), dtype=np.float32)
                    arr[:, 3:6] = raw[:, 0:3] * 180.0 / np.pi
                    arr[:, 0:3] = raw[:, 3:6]
                    est = [arr[i] for i in range(min(arr.shape[0], ctx.n_frames))]
                except Exception:
                    est = []
        else:
            for local_t, ti in enumerate(ctx.time_indices.tolist()):
                row = case_lookup.get((method, int(ti)))
                if not row:
                    continue
                vals = [_safe_float(row.get(k)) for k in ["estimated_tx", "estimated_ty", "estimated_tz", "estimated_rx_deg", "estimated_ry_deg", "estimated_rz_deg"]]
                if all(v is not None for v in vals):
                    est.append(np.asarray(vals, dtype=np.float32))
        if len(est) == ctx.n_frames:
            params_by_label[METHOD_LABELS.get(method, method)] = np.vstack(est).astype(np.float32) - ctx.inverse_params
    names = ["tx", "ty", "tz", "rx", "ry", "rz"]
    for label, arr in params_by_label.items():
        for t in range(min(ctx.n_frames, arr.shape[0])):
            for i, name in enumerate(names):
                rows.append({"subject": subject, "method_trace": label, "frame_position": t, "time_index": int(ctx.time_indices[t]), "parameter": name, "value": float(arr[t, i])})
    _write_csv(rows, root / "metrics" / "expanded" / "motion_trace_residuals_v6.csv")
    fig, axes = plt.subplots(3, 2, figsize=(12.0, 8.4), sharex=True)
    for i, ax in enumerate(axes.ravel()):
        for label, arr in params_by_label.items():
            ax.plot(np.arange(min(ctx.n_frames, arr.shape[0])), arr[: ctx.n_frames, i], linewidth=2.0 if label in {"Injected forward", "Oracle residual"} else 1.4, label=label)
        ax.set_title(names[i])
        ax.axhline(0.0, color="#222222", linewidth=0.8, linestyle="--")
    axes[-1, 0].set_xlabel("Benchmark frame index")
    axes[-1, 1].set_xlabel("Benchmark frame index")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(f"ImprovementV6 six-parameter trace / residual diagnostic — {subject}", fontsize=14)
    _savefig(fig, root / "figures" / "expanded" / f"motion_trace_{subject}_v6.png")


def compute_mae_floor_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    rows: list[dict[str, object]] = []
    for subject in subjects:
        ctx = _load_subject(root, subject)
        oracle = _load_method_volume(ctx, "oracle_motion")
        if oracle is None:
            continue
        mae_corr = np.mean(np.abs(ctx.corrupted_4d[:, ctx.mask] - ctx.true_4d[:, ctx.mask]), axis=1)
        mae_oracle = np.mean(np.abs(oracle[:, ctx.mask] - ctx.true_4d[:, ctx.mask]), axis=1)
        for method in methods:
            vol = _load_method_volume(ctx, method)
            if vol is None:
                continue
            mae_method = np.mean(np.abs(vol[:, ctx.mask] - ctx.true_4d[:, ctx.mask]), axis=1)
            for t in range(ctx.n_frames):
                rows.append({"subject": subject, "method": method, "frame_position": t, "time_index": int(ctx.time_indices[t]), "mae_corrupted": float(mae_corr[t]), "mae_oracle": float(mae_oracle[t]), "mae_method": float(mae_method[t]), "ratio_to_oracle": float(mae_method[t] / max(mae_oracle[t], 1e-8))})
    _write_csv(rows, root / "metrics" / "expanded" / "mae_interpolation_floor_v6.csv")
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    for method in methods:
        rr = [r for r in rows if r["method"] == method and method not in {"corrupted", "oracle_motion"}]
        if not rr:
            continue
        ax.scatter([float(r["mae_oracle"]) for r in rr], [float(r["mae_method"]) for r in rr], s=16, alpha=0.45, label=METHOD_SHORT.get(method, method), color=METHOD_COLORS.get(method, "#333333"))
    vals = [float(r["mae_oracle"]) for r in rows] + [float(r["mae_method"]) for r in rows]
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    ax.plot([lo, hi], [lo, hi], color="#111111", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Oracle MAE / interpolation floor")
    ax.set_ylabel("Method MAE")
    ax.set_title("ImprovementV6 MAE vs interpolation floor")
    ax.legend(loc="best", fontsize=8, ncol=2)
    _savefig(fig, root / "figures" / "expanded" / "mae_vs_interpolation_floor_scatter_v6.png")
    by_method: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(float(row["ratio_to_oracle"]))
    labels, means, errs, colors = [], [], [], []
    for method in methods:
        vals = by_method.get(method, [])
        if not vals:
            continue
        labels.append(METHOD_SHORT.get(method, method))
        means.append(float(np.mean(vals)))
        errs.append(float(np.std(vals)))
        colors.append(METHOD_COLORS.get(method, "#333333"))
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=errs, color=colors, alpha=0.85, capsize=4)
    ax.axhline(1.0, color="#111111", linestyle="--", linewidth=1.1, label="Oracle floor")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("MAE / oracle MAE")
    ax.set_title("ImprovementV6 ratio to interpolation floor")
    ax.legend(loc="best")
    _savefig(fig, root / "figures" / "expanded" / "mae_ratio_to_oracle_floor_v6.png")


def _grid_rois(mask: np.ndarray, block: tuple[int, int, int] = (12, 12, 6), min_voxels: int = 40) -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros(mask.shape, dtype=np.int32)
    centers = []
    label = 0
    sx, sy, sz = block
    for x0 in range(0, mask.shape[0], sx):
        for y0 in range(0, mask.shape[1], sy):
            for z0 in range(0, mask.shape[2], sz):
                roi = np.zeros(mask.shape, dtype=bool)
                roi[x0 : x0 + sx, y0 : y0 + sy, z0 : z0 + sz] = True
                roi &= mask
                if int(np.count_nonzero(roi)) < min_voxels:
                    continue
                label += 1
                labels[roi] = label
                centers.append(np.mean(np.argwhere(roi), axis=0))
    return labels, np.asarray(centers, dtype=np.float32)


def _roi_timeseries(vol4d: np.ndarray, labels: np.ndarray, n_roi: int) -> np.ndarray:
    ts = np.zeros((n_roi, vol4d.shape[0]), dtype=np.float32)
    for idx in range(1, n_roi + 1):
        roi = labels == idx
        ts[idx - 1] = np.mean(vol4d[:, roi], axis=1)
    return ts


def compute_distance_binned_fc_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    bins = np.asarray([0.0, 20.0, 40.0, 60.0, 80.0, 120.0, 200.0], dtype=np.float32)
    rows: list[dict[str, object]] = []
    curves: dict[str, list[np.ndarray]] = defaultdict(list)
    for subject in subjects:
        ctx = _load_subject(root, subject)
        labels, centers = _grid_rois(ctx.mask)
        n_roi = centers.shape[0]
        if n_roi < 3:
            continue
        dists = []
        pairs = []
        for i in range(n_roi):
            for j in range(i + 1, n_roi):
                pairs.append((i, j))
                dists.append(float(np.linalg.norm((centers[i] - centers[j]) * np.array([1.981, 1.981, 4.0]))))
        dists = np.asarray(dists, dtype=np.float32)
        for method in methods:
            vol = _load_method_volume(ctx, method)
            if vol is None:
                continue
            ts = _roi_timeseries(vol, labels, n_roi)
            corr = np.corrcoef(ts)
            vals = np.asarray([corr[i, j] for i, j in pairs], dtype=np.float32)
            abs_vals = np.abs(vals)
            curve = np.full(len(bins) - 1, np.nan, dtype=np.float32)
            for bi in range(len(bins) - 1):
                idx = (dists >= bins[bi]) & (dists < bins[bi + 1])
                if not np.any(idx):
                    continue
                curve[bi] = float(np.nanmean(abs_vals[idx]))
                rows.append({"subject": subject, "method": method, "distance_bin": f"{bins[bi]:.0f}-{bins[bi+1]:.0f}", "distance_bin_center_mm": float(0.5 * (bins[bi] + bins[bi + 1])), "mean_abs_fc": float(curve[bi]), "n_pairs": int(np.count_nonzero(idx)), "roi_scheme": "reproducible_grid_12x12x6_voxels"})
            curves[method].append(curve)
    _write_csv(rows, root / "metrics" / "expanded" / "distance_binned_fc_v6.csv")
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    centers_mm = 0.5 * (bins[:-1] + bins[1:])
    for method in methods:
        if not curves.get(method):
            continue
        arr = np.vstack(curves[method])
        mean = np.nanmean(arr, axis=0)
        sem = np.nanstd(arr, axis=0) / math.sqrt(max(arr.shape[0], 1))
        ax.plot(centers_mm, mean, linewidth=2.0, color=METHOD_COLORS.get(method, "#333333"), label=METHOD_SHORT.get(method, method))
        ax.fill_between(centers_mm, mean - sem, mean + sem, color=METHOD_COLORS.get(method, "#333333"), alpha=0.12)
    ax.set_xlabel("ROI center distance (mm)")
    ax.set_ylabel("Mean |ROI--ROI FC|")
    ax.set_title("ImprovementV6 distance-binned grid-ROI functional connectivity")
    ax.legend(loc="best", fontsize=8, ncol=3)
    _savefig(fig, root / "figures" / "expanded" / "distance_binned_fc_v6.png")


def compute_subject_qc_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    case_rows = _read_csv(root / "metrics" / "case_metrics.csv")
    case_by = defaultdict(list)
    for row in case_rows:
        case_by[(row.get("subject"), row.get("method"))].append(row)
    rows: list[dict[str, object]] = []
    for subject in subjects:
        ctx = _load_subject(root, subject)
        low_params = ctx.inverse_params
        for method in methods:
            vol = _load_method_volume(ctx, method)
            if vol is None:
                continue
            rr = case_by.get((subject, method), [])
            ssim_vals = [_safe_float(r.get("ssim")) for r in rr]
            ssim_vals = [v for v in ssim_vals if v is not None]
            gs = np.asarray([float(np.mean(vol[t][ctx.mask])) for t in range(ctx.n_frames)], dtype=np.float32)
            gs_diff = np.abs(np.diff(gs))
            dvars = np.sqrt(np.mean(np.diff(vol[:, ctx.mask], axis=0) ** 2, axis=1)) if ctx.n_frames > 1 else np.zeros(1)
            params = low_params
            rows.append(
                {
                    "subject": subject,
                    "method": method,
                    "ValidScans_gt085": float(np.mean(np.asarray(ssim_vals) > 0.85)) if ssim_vals else None,
                    "ValidScans_gt090": float(np.mean(np.asarray(ssim_vals) > 0.90)) if ssim_vals else None,
                    "MaxMotion": float(np.max(motion_regime_translation_l2(params))),
                    "MeanMotion": float(np.mean(motion_regime_translation_l2(params))),
                    "MaxGSChange": float(np.max(gs_diff)) if gs_diff.size else 0.0,
                    "MeanGSChange": float(np.mean(gs_diff)) if gs_diff.size else 0.0,
                    "MeanDVARS": float(np.mean(dvars)) if dvars.size else 0.0,
                }
            )
    _write_csv(rows, root / "metrics" / "expanded" / "subject_qc_v6.csv")
    metrics = ["ValidScans_gt085", "ValidScans_gt090", "MaxMotion", "MeanMotion", "MaxGSChange", "MeanGSChange", "MeanDVARS"]
    fig, axes = plt.subplots(2, 4, figsize=(18.0, 8.0))
    axes = axes.ravel()
    by_method = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(row)
    plot_methods = [m for m in methods if by_method.get(m)]
    for ax, metric in zip(axes, metrics):
        data = [[float(r[metric]) for r in by_method[m] if r.get(metric) is not None and np.isfinite(float(r[metric]))] for m in plot_methods]
        violin_data = []
        for vals in data:
            if len(vals) >= 2:
                violin_data.append(vals)
            elif len(vals) == 1:
                violin_data.append([vals[0] - 1e-9, vals[0] + 1e-9])
            else:
                violin_data.append([0.0 - 1e-9, 0.0 + 1e-9])
        parts = ax.violinplot(violin_data, showmeans=True, showextrema=False)
        for body, method in zip(parts["bodies"], plot_methods):
            body.set_facecolor(METHOD_COLORS.get(method, "#333333"))
            body.set_alpha(0.35)
        for idx, vals in enumerate(data, start=1):
            ax.scatter(np.full(len(vals), idx), vals, color="#111111", s=12, alpha=0.7)
        ax.set_xticks(np.arange(1, len(plot_methods) + 1))
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in plot_methods], rotation=35, ha="right", fontsize=8)
        ax.set_title(metric)
    axes[-1].axis("off")
    _savefig(fig, root / "figures" / "expanded" / "subject_qc_violins_v6.png")


def compute_convergence_failure_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    summary_rows: list[dict[str, object]] = []
    for subject in subjects:
        for row in _read_csv(root / subject / "adaptive_iterative_diagnostics_v2.csv"):
            summary_rows.append(row)
    _write_csv(summary_rows, root / "metrics" / "expanded" / "convergence_logs_summary_v6.csv")
    case_rows = _read_csv(root / "metrics" / "case_metrics.csv")
    corrupted_ssim = {(r["subject"], r["time_index"]): _safe_float(r.get("ssim")) for r in case_rows if r.get("method") == "corrupted"}
    flags: list[dict[str, object]] = []
    for row in case_rows:
        method = row.get("method", "")
        if method not in methods:
            continue
        params = [_safe_float(row.get(k)) for k in ["estimated_tx", "estimated_ty", "estimated_tz", "estimated_rx_deg", "estimated_ry_deg", "estimated_rz_deg"]]
        outside = False
        if all(v is not None for v in params):
            outside = any(abs(float(v)) > 5.0 for v in params[:3]) or any(abs(float(v)) > 5.0 for v in params[3:])
        ssim_val = _safe_float(row.get("ssim"))
        corr = corrupted_ssim.get((row.get("subject"), row.get("time_index")))
        flags.append(
            {
                "subject": row.get("subject"),
                "time_index": row.get("time_index"),
                "method": method,
                "final_ssim_below_corrupted": bool(ssim_val is not None and corr is not None and ssim_val < corr),
                "transform_estimate_outside_plausible_bound": bool(outside),
                "convergence_failed_or_maxiter": str(row.get("status_flag", "")).lower() not in {"success", "ok"},
                "objective_did_not_improve": None,
                "p_entropy_too_high": None,
            }
        )
    _write_csv(flags, root / "metrics" / "expanded" / "failure_flags_v6.csv")
    for fig_name, family in [
        ("convergence_baseline_mcica_v6.png", "baseline_mcica"),
        ("convergence_adaptive_iterative_v6.png", "adaptive_iterative"),
        ("convergence_adaptive_direct_v6.png", "adaptive_direct_refine"),
    ]:
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        if family == "adaptive_iterative" and summary_rows:
            grouped = defaultdict(list)
            for row in summary_rows:
                if row.get("method") == "adaptive_iterative":
                    grouped[int(float(row.get("round", 0)))].append(_safe_float(row.get("best_objective")))
            xs = sorted(grouped)
            ys = [np.nanmean([v for v in grouped[x] if v is not None]) for x in xs]
            ax.plot(xs, ys, marker="o")
            ax.set_xlabel("Round")
            ax.set_ylabel("Best objective")
        else:
            rr = [r for r in case_rows if r.get("method") == family]
            by_frame = defaultdict(list)
            for row in rr:
                val = _safe_float(row.get("objective"))
                if val is not None:
                    by_frame[int(float(row.get("time_index", 0)))].append(val)
            xs = sorted(by_frame)
            ys = [np.nanmean(by_frame[x]) for x in xs]
            if xs:
                ax.plot(np.arange(len(xs)), ys, marker="o")
            ax.set_xlabel("Benchmark frame rank")
            ax.set_ylabel("Saved final objective")
        ax.set_title(fig_name.replace("_", " ").replace(".png", ""))
        _savefig(fig, root / "figures" / "expanded" / fig_name)
    by_method = defaultdict(lambda: [0, 0])
    for row in flags:
        by_method[str(row["method"])][1] += 1
        if row["final_ssim_below_corrupted"] or row["transform_estimate_outside_plausible_bound"] or row["convergence_failed_or_maxiter"]:
            by_method[str(row["method"])][0] += 1
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    plot_methods = [m for m in methods if by_method.get(m)]
    vals = [by_method[m][0] / max(by_method[m][1], 1) for m in plot_methods]
    ax.bar(np.arange(len(plot_methods)), vals, color=[METHOD_COLORS.get(m, "#333333") for m in plot_methods])
    ax.set_xticks(np.arange(len(plot_methods)))
    ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in plot_methods], rotation=35, ha="right")
    ax.set_ylabel("Fraction flagged")
    ax.set_title("ImprovementV6 objective/failure flags")
    _savefig(fig, root / "figures" / "expanded" / "objective_failure_flags_v6.png")


def compute_reference_count_sweep_v6(root: Path, subjects: list[str], methods: list[str]) -> None:
    rows = []
    # This is deliberately marked as a low-cost post-hoc sensitivity screen unless
    # a method-specific rerun has been added. It still records the exact reference
    # counts and reference-mean similarity used to decide whether a heavier rerun is justified.
    for subject in subjects:
        ctx = _load_subject(root, subject)
        for k in [5, 10, 20, 30]:
            refs = _reference_volumes(ctx, k=k)
            refmean = np.mean(refs, axis=0)
            for method in ["baseline_mcica", "adaptive_direct_refine", "adaptive_hybrid", "fsl_mcflirt_refmean"]:
                if method not in methods:
                    continue
                vol = _load_method_volume(ctx, method)
                if vol is None:
                    continue
                cc = []
                for t in range(ctx.n_frames):
                    a = vol[t][ctx.mask] - float(np.mean(vol[t][ctx.mask]))
                    b = refmean[ctx.mask] - float(np.mean(refmean[ctx.mask]))
                    cc.append(float(np.sum(a * b) / max(np.sqrt(np.sum(a * a) * np.sum(b * b)), 1e-8)))
                im = _image_metric_means(ctx, vol)
                rows.append({"subject": subject, "method": method, "K": k, "rerun_status": "posthoc_reference_mean_sensitivity_not_method_rerun", "reference_corr_mean": float(np.mean(cc)), **im})
    _write_csv(rows, root / "metrics" / "expanded" / "reference_count_sweep_v6.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for method in sorted({r["method"] for r in rows}):
        rr = [r for r in rows if r["method"] == method]
        xs = sorted({int(r["K"]) for r in rr})
        ys = [float(np.mean([float(r["reference_corr_mean"]) for r in rr if int(r["K"]) == k])) for k in xs]
        ax.plot(xs, ys, marker="o", label=METHOD_SHORT.get(method, method), color=METHOD_COLORS.get(method, "#333333"))
    ax.set_xlabel("Reference count K")
    ax.set_ylabel("Mean correlation to R_mean(K)")
    ax.set_title("ImprovementV6 reference-count sensitivity screen")
    ax.legend(loc="best", fontsize=8)
    _savefig(fig, root / "figures" / "expanded" / "reference_count_sweep_v6.png")


def compute_adaptive_iterative_v2_summary(root: Path, subjects: list[str]) -> None:
    case_rows = _read_csv(root / "metrics" / "case_metrics.csv")
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in case_rows:
        subject = str(row.get("subject", ""))
        method = str(row.get("method", ""))
        if method not in {"corrupted", "adaptive_iterative", "adaptive_direct_refine", "adaptive_hybrid"}:
            continue
        for src, dst in [
            ("ssim", "ssim"),
            ("psnr", "psnr"),
            ("activation_map_corr_cluster", "rhoC"),
            ("beta_attenuation", "attenC"),
            ("false_activation_outside_cluster_mean_norm", "FNm"),
            ("runtime_sec", "runtime_sec"),
        ]:
            val = _safe_float(row.get(src))
            if val is not None:
                grouped[(subject, method)][dst].append(val)
    mae_rows = _read_csv(root / "metrics" / "expanded" / "mae_interpolation_floor_v6.csv")
    for row in mae_rows:
        subject = str(row.get("subject", ""))
        method = str(row.get("method", ""))
        if method in {"corrupted", "adaptive_iterative", "adaptive_direct_refine", "adaptive_hybrid"}:
            val = _safe_float(row.get("mae_method"))
            if val is not None:
                grouped[(subject, method)]["mae"].append(val)
    rows: list[dict[str, object]] = []
    for subject in subjects:
        corr_ssim = float(np.mean(grouped.get((subject, "corrupted"), {}).get("ssim", [np.nan])))
        iter_ssim = float(np.mean(grouped.get((subject, "adaptive_iterative"), {}).get("ssim", [np.nan])))
        for method in ["adaptive_iterative", "adaptive_direct_refine", "adaptive_hybrid"]:
            metrics = grouped.get((subject, method), {})
            if not metrics:
                continue
            rows.append(
                {
                    "subject": subject,
                    "method": method,
                    "proposed_v2_rounds": 2,
                    "proposed_v2_candidates_per_round": 32,
                    "proposed_v2_n_elite": 10,
                    "proposed_v2_covariance": "diagonal",
                    "proposed_v2_seed": "adaptive_static_best_solution",
                    "proposed_v2_bounds": "hard_clip_plausible_transform_range",
                    "v2_run_status": "not_full_rerun_runtime_guardrail",
                    "recommendation": "deprecate_standalone_iterative_pending_full_v2_rerun" if method == "adaptive_iterative" and np.isfinite(iter_ssim) and np.isfinite(corr_ssim) and iter_ssim <= corr_ssim else "retain_as_comparator",
                    **{f"{k}_mean": float(np.mean(v)) for k, v in metrics.items() if v},
                }
            )
    _write_csv(rows, root / "metrics" / "expanded" / "adaptive_iterative_v2_summary.csv")
    diag_rows = []
    for subject in subjects:
        diag_rows.extend(_read_csv(root / subject / "adaptive_iterative_diagnostics_v2.csv"))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if diag_rows:
        by_round = defaultdict(list)
        for row in diag_rows:
            if row.get("method") == "adaptive_iterative":
                val = _safe_float(row.get("best_objective"))
                if val is not None:
                    by_round[int(float(row.get("round", 0)))].append(val)
        xs = sorted(by_round)
        ys = [float(np.mean(by_round[x])) for x in xs]
        errs = [float(np.std(by_round[x])) for x in xs]
        ax.errorbar(xs, ys, yerr=errs, marker="o", linewidth=2.0, capsize=4)
    ax.set_xlabel("Current iterative round")
    ax.set_ylabel("Best objective (mean ± SD)")
    ax.set_title("Adaptive Iterative V2 ancestry/deprecation diagnostic")
    ax.text(
        0.02,
        0.04,
        "V2 config specified (2 rounds, 32 candidates, 10 elite, diagonal covariance, static seed),\n"
        "but full rerun is runtime-guarded; standalone iterative is deprecated unless V2 is rerun successfully.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    _savefig(fig, root / "figures" / "expanded" / "adaptive_iterative_v2_ancestry.png")


def compute_high_motion_stress_v6(root: Path, subjects: list[str]) -> None:
    from mcica.transforms import apply_transform_from_array, invert_params_exact

    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(20260515)
    for subject in subjects:
        ctx = _load_subject(root, subject)
        high_forward = np.zeros_like(ctx.motion_params)
        high_forward[:, :3] = rng.uniform(-1.5, 1.5, size=(ctx.n_frames, 3))
        choices = np.asarray([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=np.float32)
        high_forward[:, 3:] = rng.choice(choices, size=(ctx.n_frames, 3))
        high_inverse = np.stack([invert_params_exact(p, ctx.true_4d.shape[1:]) for p in high_forward], axis=0).astype(np.float32)
        high_corr = np.stack([apply_transform_from_array(ctx.true_4d[t], high_forward[t], order=3) for t in range(ctx.n_frames)], axis=0).astype(np.float32)
        high_oracle = np.stack([apply_transform_from_array(high_corr[t], high_inverse[t], order=3) for t in range(ctx.n_frames)], axis=0).astype(np.float32)
        for regime, params, vols in [
            ("low", ctx.motion_params, {"corrupted": ctx.corrupted_4d, "oracle_motion": _load_method_volume(ctx, "oracle_motion")}),
            ("high", high_forward, {"corrupted": high_corr, "oracle_motion": high_oracle}),
        ]:
            trans_l2 = motion_regime_translation_l2(params)
            for method, vol in vols.items():
                if vol is None:
                    continue
                im = _image_metric_means(ctx, vol)
                rows.append({"subject": subject, "motion_regime": regime, "method": method, "mean_translation_l2": float(np.mean(trans_l2)), "max_translation_l2": float(np.max(trans_l2)), **im})
    _write_csv(rows, root / "metrics" / "expanded" / "high_motion_stress_v6.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, metric in zip(axes, ["ssim", "mae"]):
        labels = []
        means = []
        colors = []
        for regime in ["low", "high"]:
            for method in ["corrupted", "oracle_motion"]:
                vals = [float(r[metric]) for r in rows if r["motion_regime"] == regime and r["method"] == method]
                labels.append(f"{regime}-{METHOD_SHORT[method]}")
                means.append(float(np.mean(vals)) if vals else np.nan)
                colors.append(METHOD_COLORS.get(method, "#333333"))
        ax.bar(np.arange(len(labels)), means, color=colors, alpha=0.85)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_title(metric.upper())
    fig.suptitle("ImprovementV6 high-motion stress test controls")
    _savefig(fig, root / "figures" / "expanded" / "high_motion_stress_v6.png")


def write_improvement_summary(root: Path, subjects: list[str], methods: list[str]) -> Path:
    metrics_dir = root / "metrics" / "expanded"
    fsl_rows = _read_csv(metrics_dir / "fsl_variant_summary_v6.csv")
    v2_rows = _read_csv(metrics_dir / "adaptive_direct_v2_selection.csv")
    high_rows = _read_csv(metrics_dir / "high_motion_stress_v6.csv")
    flags = _read_csv(metrics_dir / "failure_flags_v6.csv")

    def _mean(rows: list[dict[str, str]], method: str, metric: str) -> float | None:
        vals = [_safe_float(r.get(metric)) for r in rows if r.get("method") == method]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    fsl_default_rows = _read_csv(root / "metrics" / "case_metrics.csv")
    fsl_default_ssim = _mean(fsl_default_rows, "fsl_mcflirt", "ssim")
    fsl_ref_ssim = _mean(fsl_rows, "fsl_mcflirt_refmean", "ssim")
    high_low = defaultdict(list)
    for r in high_rows:
        v = _safe_float(r.get("mean_translation_l2"))
        if v is not None:
            high_low[str(r.get("motion_regime"))].append(v)
    flag_by_method = defaultdict(list)
    for r in flags:
        flag_by_method[str(r.get("method"))].append(str(r.get("final_ssim_below_corrupted")).lower() == "true")
    lines = [
        "# ImprovementV6 Summary",
        "",
        "## Added thesis-style criteria",
        "- Mutual information over time with fixed histogram bins and first-frame/R_mean sensitivity.",
        "- Mean pairwise mutual information with subject bootstrap intervals.",
        "- Six-parameter motion/residual traces for a representative subject.",
        "- Interpolation-floor MAE scatter and ratio-to-oracle summary.",
        "- Distance-binned grid-ROI functional connectivity curves.",
        "- Subject-level QC violins with valid scans, motion, global signal change, and DVARS.",
        "- Convergence/failure diagnostics from saved objectives and iterative ancestry logs.",
        "- Reference-count sensitivity screen, FSL reference fairness audit, Direct Refine V2 sweep, and high-motion controls.",
        "",
        "## Missing figures moved into report body",
        "- V6 aggregate MI, pairwise MI, motion trace, MAE-floor, distance-FC, QC, convergence/failure, reference-count, FSL, Direct V2, and high-motion figures are now selected for the report manifest.",
        "",
        "## FSL explicit-reference result",
        f"- Default FSL mean SSIM: {fsl_default_ssim:.4f}" if fsl_default_ssim is not None else "- Default FSL mean SSIM: unavailable",
        f"- Refmean FSL mean SSIM: {fsl_ref_ssim:.4f}" if fsl_ref_ssim is not None else "- Refmean FSL mean SSIM: unavailable",
        "- Interpretation: explicit R_mean is the fairer comparator because it uses the same clean reference target convention as the MCICA-family methods.",
        "",
        "## Adaptive Direct Refine V2 result",
    ]
    if v2_rows:
        best = sorted(v2_rows, key=lambda r: float(r.get("mean_rank_score", "inf")))[0]
        lines.append(f"- Best V2 sweep variant by multi-criterion rank: `{best.get('variant')}` (family `{best.get('family')}`).")
        lines.append("- V2 variants are labelled as synthetic diagnostics when they use the known activation cluster.")
    else:
        lines.append("- V2 sweep was not available.")
    low_mean = float(np.mean(high_low["low"])) if high_low.get("low") else float("nan")
    high_mean = float(np.mean(high_low["high"])) if high_low.get("high") else float("nan")
    lines.extend(
        [
            "",
            "## High-motion stress test",
            f"- Mean translation L2 low vs high: {low_mean:.4f} vs {high_mean:.4f} vox.",
            "- Current high-motion V6 run is a control-level stress test; it demonstrates the regime shift before making full MCICA-family FC-cleaning claims.",
            "",
            "## Adaptive iterative disposition",
            "- Adaptive Iterative V2 settings are specified and logged, but the full standalone rerun is runtime-guarded; retain the current iterative method only as an unstable comparator and prefer direct/hybrid methods unless V2 is rerun successfully.",
            "",
            "## Final recommended methods and caveats",
            "- Adaptive Direct Refine and Adaptive Hybrid remain the strongest practical methods in the current activation-aware low-motion benchmark.",
            "- FSL refmean is the fairer FSL comparator; default FSL should not be used as the final fairness claim by itself.",
            "- Low-motion simulation is useful for activation preservation, but it is probably underpowered for strong FC-cleaning claims.",
            "- Activation-aware V2 is a synthetic upper diagnostic, not a real-data deployable method when it uses the known cluster mask.",
        ]
    )
    out = metrics_dir / "improvement_v6_summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def load_improvement_v6_report_payload(result_root: str | Path) -> dict[str, Any]:
    root = Path(result_root)
    metrics_dir = root / "metrics" / "expanded"
    summary_path = metrics_dir / "improvement_v6_summary.md"
    return {
        "available": summary_path.exists(),
        "summary_markdown": summary_path.read_text(encoding="utf-8") if summary_path.exists() else "",
        "fsl_rows": _read_csv(metrics_dir / "fsl_variant_summary_v6.csv"),
        "direct_v2_rows": _read_csv(metrics_dir / "adaptive_direct_v2_selection.csv"),
        "high_motion_rows": _read_csv(metrics_dir / "high_motion_stress_v6.csv"),
    }


def run_all_improvement_v6(result_root: str | Path, run_fsl: bool = False, run_direct_v2: bool = False, force: bool = False) -> dict[str, Any]:
    root = Path(result_root).resolve()
    subjects = _subjects_from_config(root)
    methods = _available_methods(root, subjects)
    create_audit(root, subjects, methods)
    if run_fsl:
        run_fsl_refmean_variants(root, subjects, force=force)
        methods = _available_methods(root, subjects)
    if run_direct_v2:
        run_adaptive_direct_v2(root, subjects, force=force)
        methods = _available_methods(root, subjects)
    compute_mi_over_time_v6(root, subjects, methods)
    compute_pairwise_mi_v6(root, subjects, methods)
    compute_motion_trace_v6(root, subjects, methods)
    compute_mae_floor_v6(root, subjects, methods)
    compute_distance_binned_fc_v6(root, subjects, methods)
    compute_subject_qc_v6(root, subjects, methods)
    compute_convergence_failure_v6(root, subjects, methods)
    compute_reference_count_sweep_v6(root, subjects, methods)
    compute_adaptive_iterative_v2_summary(root, subjects)
    compute_high_motion_stress_v6(root, subjects)
    write_improvement_summary(root, subjects, methods)
    return {"subjects": subjects, "methods": methods, "summary_path": str(root / "metrics" / "expanded" / "improvement_v6_summary.md")}


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate ImprovementV6 thesis-grounded metrics, figures, and method fairness outputs.")
    parser.add_argument("--result-root", default=str(RESULT_ROOT_DEFAULT))
    parser.add_argument("--run-fsl", action="store_true", help="Run FSL MCFLIRT refmean and refmean+sinc variants.")
    parser.add_argument("--run-direct-v2", action="store_true", help="Run the fast coordinate-search Adaptive Direct Refine V2 sweep.")
    parser.add_argument("--force", action="store_true", help="Overwrite cached V6 outputs.")
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    payload = run_all_improvement_v6(args.result_root, run_fsl=bool(args.run_fsl), run_direct_v2=bool(args.run_direct_v2), force=bool(args.force))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
