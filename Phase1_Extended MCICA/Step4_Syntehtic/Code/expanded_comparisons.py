from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
import nibabel as nib
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import mutual_info_score

from mcica.activation_metrics import activation_beta_maps
from mcica.brain_mask import make_display_mask, masked_slice_for_display
from mcica.fsl_integration import load_4d_nifti_txyz


METHOD_KEYS = [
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

METHOD_DISPLAY = {
    "corrupted": "Corrupted input",
    "oracle_motion": "Oracle inverse",
    "baseline_mcica": "Baseline MCICA",
    "amortized_current": "Amortized (current)",
    "amortized_expanded": "Amortized (expanded)",
    "flow_mcica": "Flow MCICA",
    "adaptive_static": "Adaptive static",
    "adaptive_iterative": "Adaptive iterative",
    "adaptive_direct_refine": "Adaptive direct refine",
    "adaptive_hybrid": "Adaptive hybrid",
    "fsl_mcflirt": "FSL MCFLIRT",
    "fsl_mcflirt_refmean": "FSL MCFLIRT refmean",
    "fsl_mcflirt_refmean_sinc": "FSL MCFLIRT refmean+sinc",
    "adaptive_direct_refine_v2_ncc": "Adaptive direct V2 NCC",
    "adaptive_direct_refine_v2_mi": "Adaptive direct V2 MI",
    "adaptive_direct_refine_v2_activation_aware": "Adaptive direct V2 activation-aware",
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

SUBJECTS = [f"sub-xp{i:03d}" for i in range(101, 111)]
MOTION_BIN_EDGES = [0.0, 0.18, 0.30, 0.45]
MOTION_BIN_LABELS = ["low", "medium", "high"]
VOXEL_SIZE_MM = (1.981, 1.981, 4.000)
PAIR_COUNT_TARGET = 30000
PAIR_COUNT_FALLBACK = 10000
PAIR_VIS_SUBSAMPLE = 5000
ABS_DISP_RADIUS_MM = 50.0
FIG_DPI = 150

METHOD_COLORS = {
    "corrupted": "#7f7f7f",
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


def masked_mi(vol_a: np.ndarray, vol_b: np.ndarray, n_bins: int = 64) -> float:
    """Histogram-based MI estimator for two 1D masked arrays."""
    a = np.asarray(vol_a, dtype=np.float32).ravel()
    b = np.asarray(vol_b, dtype=np.float32).ravel()
    if a.size == 0 or b.size == 0:
        return float("nan")
    if not np.any(np.isfinite(a)) or not np.any(np.isfinite(b)):
        return float("nan")
    a_bins = np.linspace(float(np.nanmin(a)), float(np.nanmax(a)) + 1e-8, n_bins + 1)
    b_bins = np.linspace(float(np.nanmin(b)), float(np.nanmax(b)) + 1e-8, n_bins + 1)
    a_disc = np.clip(np.digitize(a, a_bins[:-1]) - 1, 0, n_bins - 1)
    b_disc = np.clip(np.digitize(b, b_bins[:-1]) - 1, 0, n_bins - 1)
    return float(mutual_info_score(a_disc, b_disc))


def euclidean_distance_mm(coord_i: np.ndarray, coord_j: np.ndarray, voxel_size_mm: tuple[float, float, float]) -> float:
    """Euclidean distance in mm between two voxel coordinates."""
    diff = np.asarray(coord_i, dtype=np.float32) - np.asarray(coord_j, dtype=np.float32)
    diff_mm = diff * np.asarray(voxel_size_mm, dtype=np.float32)
    return float(np.sqrt(np.sum(diff_mm ** 2)))


def confidence_ellipse(x: np.ndarray, y: np.ndarray, ax: plt.Axes, n_std: float = 2.0, **kwargs: Any) -> Ellipse | None:
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if x.size < 2 or y.size < 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return None
    cov = np.cov(x, y)
    if cov.shape != (2, 2) or np.any(~np.isfinite(cov)):
        return None
    denom = math.sqrt(max(float(cov[0, 0] * cov[1, 1]), 1e-12))
    pearson = float(np.clip(cov[0, 1] / denom, -1.0, 1.0))
    rx = math.sqrt(max(1.0 + pearson, 1e-12))
    ry = math.sqrt(max(1.0 - pearson, 1e-12))
    ellipse = Ellipse((0.0, 0.0), width=rx * 2.0, height=ry * 2.0, fill=False, **kwargs)
    scale_x = math.sqrt(max(float(cov[0, 0]), 1e-12)) * n_std
    scale_y = math.sqrt(max(float(cov[1, 1]), 1e-12)) * n_std
    transf = (
        transforms.Affine2D()
        .rotate_deg(45)
        .scale(scale_x, scale_y)
        .translate(float(np.mean(x)), float(np.mean(y)))
    )
    ellipse.set_transform(transf + ax.transData)
    ax.add_patch(ellipse)
    return ellipse


def _safe_float(value: object) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if np.isfinite(out) else None


def _safe_int(value: object) -> int | None:
    try:
        out = int(float(value))
    except Exception:
        return None
    return out


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _write_large_csv(path: Path, fieldnames: list[str], rows_iter: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows_iter:
            writer.writerow(row)


def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)


def _pearsonr_pairs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a0 = a - np.mean(a, axis=1, keepdims=True)
    b0 = b - np.mean(b, axis=1, keepdims=True)
    denom = np.sqrt(np.sum(a0 * a0, axis=1) * np.sum(b0 * b0, axis=1))
    denom = np.maximum(denom, 1e-8)
    return np.clip(np.sum(a0 * b0, axis=1) / denom, -1.0, 1.0).astype(np.float32)


def _pearsonr_1d(a: np.ndarray, b: np.ndarray) -> float:
    arr = _pearsonr_pairs(np.asarray(a, dtype=np.float32)[None, :], np.asarray(b, dtype=np.float32)[None, :])
    return float(arr[0]) if arr.size else float("nan")


def _series_to_masked_matrix(vol_txyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vol_txyz = np.asarray(vol_txyz, dtype=np.float32)
    return vol_txyz[:, mask].T.astype(np.float32)


def _kde_xy(values: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return np.zeros_like(x_grid, dtype=np.float32)
    if float(np.std(values)) < 1e-8:
        y = np.zeros_like(x_grid, dtype=np.float32)
        idx = int(np.argmin(np.abs(x_grid - float(np.mean(values)))))
        y[idx] = 1.0
        return y
    try:
        kde = gaussian_kde(values)
        return np.asarray(kde(x_grid), dtype=np.float32)
    except Exception:
        hist, edges = np.histogram(values, bins=60, range=(-1.0, 1.0), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return np.interp(x_grid, centers, hist, left=0.0, right=0.0).astype(np.float32)


def _bin_motion_label(trans_l2: float) -> str:
    for lo, hi, label in zip(MOTION_BIN_EDGES[:-1], MOTION_BIN_EDGES[1:], MOTION_BIN_LABELS):
        if lo <= float(trans_l2) < hi:
            return label
    return MOTION_BIN_LABELS[-1]


def _method_title(method: str) -> str:
    return METHOD_DISPLAY.get(method, method)


def _is_trueish(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _rank_desc(values: dict[str, float | None]) -> dict[str, int]:
    items = [(k, float(v)) for k, v in values.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return {k: i + 1 for i, (k, _) in enumerate(items)}


def _rank_asc(values: dict[str, float | None]) -> dict[str, int]:
    items = [(k, float(v)) for k, v in values.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: (kv[1], kv[0]))
    return {k: i + 1 for i, (k, _) in enumerate(items)}


def _pareto_optimal(points: dict[str, tuple[float | None, float | None]], maximize_y: bool = True) -> set[str]:
    out: set[str] = set()
    for method, (x0, y0) in points.items():
        if x0 is None or y0 is None or not np.isfinite(x0) or not np.isfinite(y0):
            continue
        dominated = False
        for other, (x1, y1) in points.items():
            if other == method or x1 is None or y1 is None or not np.isfinite(x1) or not np.isfinite(y1):
                continue
            better_x = x1 <= x0
            strictly_better_x = x1 < x0
            if maximize_y:
                better_y = y1 >= y0
                strictly_better_y = y1 > y0
            else:
                better_y = y1 <= y0
                strictly_better_y = y1 < y0
            if better_x and better_y and (strictly_better_x or strictly_better_y):
                dominated = True
                break
        if not dominated:
            out.add(method)
    return out


def _escaped_tex(text: object) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


@dataclass
class ExpandedLogger:
    metrics_dir: Path
    records: list[dict[str, object]] = field(default_factory=list)

    def write(self, section: str, status: str, elapsed_sec: float, message: str = "") -> None:
        self.records.append(
            {
                "section": section,
                "status": status,
                "elapsed_sec": round(float(elapsed_sec), 3),
                "message": message.strip(),
            }
        )

    def flush(self) -> Path:
        out_path = self.metrics_dir / "expanded_comparisons_log.txt"
        lines = []
        for row in self.records:
            lines.append(
                f"{row['section']}\t{row['status']}\t{float(row['elapsed_sec']):.3f}s\t{row['message']}".rstrip()
            )
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out_path


@dataclass
class SubjectContext:
    subject: str
    result_root: Path
    time_indices: np.ndarray
    h: np.ndarray
    trans_l2: np.ndarray
    inverse_params: np.ndarray
    clean_4d: np.ndarray
    true_4d: np.ndarray
    corrupted_4d: np.ndarray
    mask: np.ndarray
    display_mask: np.ndarray
    cluster: np.ndarray
    mask_coords_vox: np.ndarray
    mask_coords_mm: np.ndarray
    case_rows: list[dict[str, str]]
    summary: dict[str, Any]
    corrected: dict[str, np.ndarray]

    @property
    def n_frames(self) -> int:
        return int(self.true_4d.shape[0])

    def matrix_for_method(self, method: str) -> np.ndarray | None:
        vol = self.corrected.get(method)
        if vol is None:
            return None
        return _series_to_masked_matrix(vol, self.mask)


def _load_subject_context(result_root: Path, subject: str, cache: dict[str, SubjectContext]) -> SubjectContext:
    cached = cache.get(subject)
    if cached is not None:
        return cached
    gt_dir = result_root / "activation_ground_truth"
    mask_path = result_root / "masks" / f"{subject}_brain_mask.nii.gz"
    sidecar_path = gt_dir / f"{subject}_activation_ground_truth.json"
    summary_path = result_root / subject / "summary_v2.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    clean_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_clean_4d.nii.gz")
    true_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_true_4d.nii.gz")
    corrupted_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_corrupted_4d.nii.gz")
    cluster = np.asarray(nib.load(str(gt_dir / f"{subject}_activation_cluster.nii.gz")).get_fdata(), dtype=np.float32) > 0.5
    mask_img = nib.load(str(mask_path))
    mask = np.asarray(mask_img.get_fdata(), dtype=np.float32) > 0.5
    display_mask = make_display_mask(np.asarray(mask, dtype=bool), erosion_iters=1)
    coords_vox = np.argwhere(mask)
    coords_mm = nib.affines.apply_affine(mask_img.affine, coords_vox).astype(np.float32)
    corrected: dict[str, np.ndarray] = {}
    for method in METHOD_KEYS:
        path = result_root / "corrected_outputs" / f"{subject}_{method}.nii.gz"
        if path.exists():
            corrected[method] = load_4d_nifti_txyz(path)
    corrected.setdefault("corrupted", corrupted_4d)
    case_rows = _read_csv_dicts(result_root / subject / "case_metrics_v2.csv")
    inverse_params = np.asarray(sidecar.get("inverse_params", []), dtype=np.float32)
    if inverse_params.ndim != 2 or inverse_params.shape[1] < 6:
        inverse_params = np.zeros((true_4d.shape[0], 6), dtype=np.float32)
    trans_l2 = np.linalg.norm(inverse_params[:, :3], axis=1).astype(np.float32)
    ctx = SubjectContext(
        subject=subject,
        result_root=result_root,
        time_indices=np.asarray(sidecar.get("time_indices", np.arange(true_4d.shape[0])), dtype=int),
        h=np.asarray(sidecar.get("h", np.ones(true_4d.shape[0], dtype=np.float32)), dtype=np.float32),
        trans_l2=trans_l2,
        inverse_params=inverse_params.astype(np.float32),
        clean_4d=np.asarray(clean_4d, dtype=np.float32),
        true_4d=np.asarray(true_4d, dtype=np.float32),
        corrupted_4d=np.asarray(corrupted_4d, dtype=np.float32),
        mask=np.asarray(mask, dtype=bool),
        display_mask=np.asarray(display_mask, dtype=bool),
        cluster=np.asarray(cluster, dtype=bool),
        mask_coords_vox=np.asarray(coords_vox, dtype=np.int32),
        mask_coords_mm=np.asarray(coords_mm, dtype=np.float32),
        case_rows=case_rows,
        summary=summary,
        corrected=corrected,
    )
    cache[subject] = ctx
    return ctx


def _available_methods(ctx: SubjectContext, method_keys: list[str]) -> list[str]:
    return [m for m in method_keys if m in ctx.corrected]


def _case_rows_by_method(ctx: SubjectContext) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in ctx.case_rows:
        grouped[str(row.get("method", ""))].append(row)
    idx_lookup = {int(v): i for i, v in enumerate(ctx.time_indices.tolist())}
    for method, rows in grouped.items():
        rows.sort(key=lambda r: idx_lookup.get(_safe_int(r.get("time_index")) or -1, 10 ** 6))
        grouped[method] = rows
    return grouped


def _estimated_params_from_case_row(row: dict[str, str]) -> np.ndarray | None:
    keys = ["estimated_tx", "estimated_ty", "estimated_tz", "estimated_rx_deg", "estimated_ry_deg", "estimated_rz_deg"]
    vals = [_safe_float(row.get(k)) for k in keys]
    if any(v is None for v in vals):
        return None
    return np.asarray(vals, dtype=np.float32)


def _reference_mean_volume(ctx: SubjectContext) -> np.ndarray:
    ref_idx = np.asarray(ctx.summary.get("reference_indices", []), dtype=int).reshape(-1)
    if ref_idx.size > 0 and int(np.max(ref_idx)) < ctx.clean_4d.shape[0]:
        return np.mean(ctx.clean_4d[ref_idx], axis=0).astype(np.float32)
    return np.mean(ctx.clean_4d, axis=0).astype(np.float32)


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def _plot_subject_trace(
    x: np.ndarray,
    series_by_method: dict[str, np.ndarray],
    subject: str,
    ylabel: str,
    out_path: Path,
    trans_l2: np.ndarray | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    for method in METHOD_KEYS:
        if method not in series_by_method:
            continue
        ax.plot(x, series_by_method[method], color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=_method_title(method))
    if trans_l2 is not None:
        for idx in np.where(np.asarray(trans_l2) >= 0.30)[0]:
            ax.axvline(int(idx), color="#cc0000", linestyle="--", linewidth=0.8, alpha=0.35)
    ax.set_xlabel("Frame index")
    ax.set_ylabel(ylabel)
    ax.set_title(subject)
    ax.legend(loc="best", fontsize=8, ncol=2)
    _savefig(fig, out_path)


def _section_mi_over_time(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    metrics_dir = result_root / "metrics" / "expanded"
    fig_dir = result_root / "figures" / "expanded" / "mi_traces"
    aggregate: dict[str, list[np.ndarray]] = defaultdict(list)
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        local_rows: list[dict[str, object]] = []
        traces: dict[str, np.ndarray] = {}
        for method in _available_methods(ctx, method_keys):
            mat = ctx.matrix_for_method(method)
            if mat is None or mat.shape[1] == 0:
                continue
            ref = mat[:, 0]
            vals = np.asarray([masked_mi(ref, mat[:, t], n_bins=64) for t in range(mat.shape[1])], dtype=np.float32)
            traces[method] = vals
            aggregate[method].append(vals)
            for frame_pos, value in enumerate(vals.tolist()):
                local_rows.append(
                    {
                        "frame_index": int(frame_pos),
                        "time_index": int(ctx.time_indices[frame_pos]),
                        "method": method,
                        "mi_value": float(value),
                    }
                )
        _write_csv(local_rows, metrics_dir / f"mi_over_time_{subject}.csv")
        _plot_subject_trace(
            np.arange(ctx.n_frames, dtype=int),
            traces,
            subject,
            "MI(first volume, volume_t)",
            fig_dir / f"fig_mi_over_time_{subject}.png",
            trans_l2=ctx.trans_l2,
        )

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    for method in METHOD_KEYS:
        curves = aggregate.get(method, [])
        if not curves:
            continue
        arr = np.vstack(curves)
        x = np.arange(arr.shape[1], dtype=int)
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        ax.plot(x, mean, color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=_method_title(method))
        ax.fill_between(x, mean - std, mean + std, color=METHOD_COLORS.get(method, "#333333"), alpha=0.15)
    ax.set_xlabel("Frame index")
    ax.set_ylabel("MI(first volume, volume_t)")
    ax.set_title("Mutual information over time (mean across subjects)")
    ax.legend(loc="best", fontsize=8, ncol=2)
    _savefig(fig, result_root / "figures" / "expanded" / "fig_mi_over_time_aggregate.png")


def _section_mean_pairwise_mi(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    rows: list[dict[str, object]] = []
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        frame_pairs = [(i, j) for i in range(ctx.n_frames) for j in range(i + 1, ctx.n_frames)]
        for method in _available_methods(ctx, method_keys):
            mat = ctx.matrix_for_method(method)
            if mat is None:
                continue
            vals = [masked_mi(mat[:, i], mat[:, j], n_bins=64) for i, j in frame_pairs[:200]]
            rows.append(
                {
                    "subject": subject,
                    "method": method,
                    "mean_pairwise_mi": float(np.mean(vals)) if vals else None,
                    "std_pairwise_mi": float(np.std(vals)) if vals else None,
                    "n_pairs": len(vals),
                }
            )
    metrics_path = result_root / "metrics" / "expanded" / "mean_pairwise_mi.csv"
    _write_csv(rows, metrics_path)

    by_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(row)
    labels, means, outer, inner, colors = [], [], [], [], []
    for method in METHOD_KEYS:
        rr = by_method.get(method, [])
        if not rr:
            continue
        subj_means = [float(r["mean_pairwise_mi"]) for r in rr if r.get("mean_pairwise_mi") is not None]
        subj_pair_std = [float(r["std_pairwise_mi"]) for r in rr if r.get("std_pairwise_mi") is not None]
        labels.append(METHOD_SHORT.get(method, method))
        means.append(float(np.mean(subj_means)) if subj_means else np.nan)
        outer.append(float(np.std(subj_means)) if len(subj_means) > 1 else 0.0)
        inner.append(float(np.mean(subj_pair_std)) if subj_pair_std else 0.0)
        colors.append(METHOD_COLORS.get(method, "#333333"))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    ax.bar(x, means, color=colors, alpha=0.85)
    ax.errorbar(x, means, yerr=outer, fmt="none", ecolor="#111111", elinewidth=1.5, capsize=4)
    ax.errorbar(x, means, yerr=inner, fmt="none", ecolor="#ffffff", elinewidth=3.0, capsize=0, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean pairwise MI")
    ax.set_title("Mean pairwise mutual information")
    _savefig(fig, result_root / "figures" / "expanded" / "fig_mean_pairwise_mi.png")


def _abs_displacement_from_params(params: np.ndarray) -> np.ndarray:
    params = np.asarray(params, dtype=np.float32)
    if params.ndim != 2 or params.shape[1] < 6:
        return np.zeros(0, dtype=np.float32)
    tx = np.abs(params[:, 0] * VOXEL_SIZE_MM[0])
    ty = np.abs(params[:, 1] * VOXEL_SIZE_MM[1])
    tz = np.abs(params[:, 2] * VOXEL_SIZE_MM[2])
    rot = np.abs(np.deg2rad(params[:, 3:6])) * ABS_DISP_RADIUS_MM
    return (tx + ty + tz + np.sum(rot, axis=1)).astype(np.float32)


def _load_fsl_params(result_root: Path, subject: str, n_frames: int) -> np.ndarray | None:
    par_path = result_root / "corrected_outputs" / f"{subject}_fsl_mcflirt.par"
    if not par_path.exists():
        return None
    try:
        data = np.loadtxt(par_path, dtype=np.float32)
    except Exception:
        return None
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[0] != n_frames or data.shape[1] < 6:
        return None
    params = np.zeros((n_frames, 6), dtype=np.float32)
    params[:, 3:6] = data[:, 0:3] * (180.0 / np.pi)
    params[:, 0:3] = data[:, 3:6]
    return params


def _section_mean_absolute_displacement(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
    logger: ExpandedLogger,
) -> None:
    rows: list[dict[str, object]] = []
    case_rows_by_subject = {subject: _case_rows_by_method(_load_subject_context(result_root, subject, cache)) for subject in subjects}
    warnings: list[str] = []
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        for method in method_keys:
            params: np.ndarray | None
            if method == "oracle_motion":
                params = np.zeros_like(ctx.inverse_params)
            elif method == "corrupted":
                params = ctx.inverse_params
            elif method == "fsl_mcflirt":
                params = _load_fsl_params(result_root, subject, ctx.n_frames)
                if params is None:
                    warnings.append(f"{subject}: fsl_mcflirt.par missing or unaligned")
                    continue
            else:
                method_rows = case_rows_by_subject[subject].get(method, [])
                vals = []
                for row in method_rows:
                    est = _estimated_params_from_case_row(row)
                    if est is None:
                        vals = []
                        break
                    vals.append(est)
                if not vals or len(vals) != ctx.n_frames:
                    warnings.append(f"{subject}: estimated params missing for {method}")
                    continue
                params = np.vstack(vals).astype(np.float32)
            disp = _abs_displacement_from_params(params)
            rows.append(
                {
                    "subject": subject,
                    "method": method,
                    "mean_absolute_displacement_mm": float(np.mean(disp)) if disp.size else None,
                    "std_absolute_displacement_mm": float(np.std(disp)) if disp.size else None,
                }
            )
    _write_csv(rows, result_root / "metrics" / "expanded" / "mean_absolute_displacement.csv")

    by_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(row)
    labels, means, errs, colors = [], [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for method in METHOD_KEYS:
        rr = by_method.get(method, [])
        if not rr:
            continue
        vals = [float(r["mean_absolute_displacement_mm"]) for r in rr if r.get("mean_absolute_displacement_mm") is not None]
        labels.append(METHOD_SHORT.get(method, method))
        means.append(float(np.mean(vals)) if vals else np.nan)
        errs.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
        colors.append(METHOD_COLORS.get(method, "#333333"))
    x = np.arange(len(labels))
    axes[0].bar(x, means, yerr=errs, color=colors, alpha=0.85, capsize=4)
    axes[0].axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].set_ylabel("Mean absolute displacement (mm)")
    axes[0].set_title("Mean absolute displacement by method")

    subj_colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(len(subjects), 1)))
    subj_color_lookup = {subject: subj_colors[i % len(subj_colors)] for i, subject in enumerate(subjects)}
    for ix, method in enumerate(METHOD_KEYS):
        rr = by_method.get(method, [])
        for row in rr:
            val = _safe_float(row.get("mean_absolute_displacement_mm"))
            if val is None:
                continue
            axes[1].scatter(ix, val, color=subj_color_lookup.get(str(row["subject"]), "#333333"), s=32, alpha=0.8)
    axes[1].set_xticks(np.arange(len(METHOD_KEYS)))
    axes[1].set_xticklabels([METHOD_SHORT.get(m, m) for m in METHOD_KEYS], rotation=35, ha="right")
    axes[1].set_ylabel("Mean absolute displacement (mm)")
    axes[1].set_title("Per-subject displacement")
    _savefig(fig, result_root / "figures" / "expanded" / "fig_mean_displacement.png")
    if warnings:
        logger.write("3. Mean absolute displacement warnings", "DONE", 0.0, "; ".join(sorted(set(warnings))[:10]))


def _section_mae_vs_floor(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    rows: list[dict[str, object]] = []
    summary_accum: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    fig_dir = result_root / "figures" / "expanded" / "mae_traces"
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        mask = ctx.mask
        cluster = ctx.cluster
        outside = np.asarray(mask & (~cluster), dtype=bool)
        mae_corr = np.mean(np.abs(ctx.corrupted_4d[:, mask] - ctx.true_4d[:, mask]), axis=1)
        oracle_vol = ctx.corrected.get("oracle_motion")
        mae_oracle = np.mean(np.abs(oracle_vol[:, mask] - ctx.true_4d[:, mask]), axis=1) if oracle_vol is not None else np.full(ctx.n_frames, np.nan, dtype=np.float32)
        sort_idx = np.argsort(ctx.trans_l2)
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        ax.plot(np.arange(ctx.n_frames), mae_corr[sort_idx], linestyle="--", color="#777777", linewidth=2.0, label="Corrupted input")
        if np.any(np.isfinite(mae_oracle)):
            ax.plot(np.arange(ctx.n_frames), mae_oracle[sort_idx], color="#ff7f0e", linewidth=2.0, label="Oracle floor")
        for method in _available_methods(ctx, method_keys):
            if method == "corrupted":
                continue
            vol = ctx.corrected.get(method)
            if vol is None:
                continue
            mae_method = np.mean(np.abs(vol[:, mask] - ctx.true_4d[:, mask]), axis=1)
            below_floor = np.asarray(mae_method < mae_oracle, dtype=bool) if np.any(np.isfinite(mae_oracle)) else np.zeros_like(mae_method, dtype=bool)
            if np.any(cluster):
                inside_mae = np.mean(np.abs(vol[:, cluster] - ctx.true_4d[:, cluster]), axis=1)
            else:
                inside_mae = np.full(ctx.n_frames, np.nan, dtype=np.float32)
            outside_mae = np.mean(np.abs(vol[:, outside] - ctx.true_4d[:, outside]), axis=1) if np.any(outside) else np.full(ctx.n_frames, np.nan, dtype=np.float32)
            for local_t in range(ctx.n_frames):
                rows.append(
                    {
                        "subject": subject,
                        "method": method,
                        "frame_index": int(ctx.time_indices[local_t]),
                        "frame_position": int(local_t),
                        "trans_l2": float(ctx.trans_l2[local_t]),
                        "mae_corrupted": float(mae_corr[local_t]),
                        "mae_oracle": float(mae_oracle[local_t]) if np.isfinite(mae_oracle[local_t]) else None,
                        "mae_method": float(mae_method[local_t]),
                        "mae_inside_C": float(inside_mae[local_t]) if np.isfinite(inside_mae[local_t]) else None,
                        "mae_outside_C": float(outside_mae[local_t]) if np.isfinite(outside_mae[local_t]) else None,
                        "below_floor": bool(below_floor[local_t]),
                    }
                )
            summary_accum[method]["mae"].extend(mae_method.tolist())
            summary_accum[method]["inside"].extend([float(v) for v in inside_mae if np.isfinite(v)])
            summary_accum[method]["outside"].extend([float(v) for v in outside_mae if np.isfinite(v)])
            summary_accum[method]["below"].extend([float(v) for v in below_floor.astype(np.float32)])
            ax.plot(np.arange(ctx.n_frames), mae_method[sort_idx], color=METHOD_COLORS.get(method, "#333333"), linewidth=1.8, label=_method_title(method))
        ax.set_xlabel("Frames sorted by translation L2")
        ax.set_ylabel("MAE")
        ax.set_title(subject)
        ax.legend(loc="best", fontsize=8, ncol=2)
        _savefig(fig, fig_dir / f"fig_mae_{subject}.png")

    _write_csv(rows, result_root / "metrics" / "expanded" / "mae_vs_transformation.csv")
    summary_rows: list[dict[str, object]] = []
    corrupted_mean = float(np.mean([float(r["mae_corrupted"]) for r in rows])) if rows else float("nan")
    oracle_vals = [float(r["mae_oracle"]) for r in rows if r.get("mae_oracle") is not None]
    oracle_mean = float(np.mean(oracle_vals)) if oracle_vals else float("nan")
    for method in METHOD_KEYS:
        acc = summary_accum.get(method)
        if not acc:
            continue
        mae_vals = acc["mae"]
        inside_vals = acc["inside"]
        outside_vals = acc["outside"]
        below_vals = acc["below"]
        summary_rows.append(
            {
                "method": method,
                "mae_mean": float(np.mean(mae_vals)) if mae_vals else None,
                "mae_std": float(np.std(mae_vals)) if mae_vals else None,
                "mae_inside_C_mean": float(np.mean(inside_vals)) if inside_vals else None,
                "mae_inside_C_std": float(np.std(inside_vals)) if inside_vals else None,
                "mae_outside_C_mean": float(np.mean(outside_vals)) if outside_vals else None,
                "mae_outside_C_std": float(np.std(outside_vals)) if outside_vals else None,
                "fraction_below_floor": float(np.mean(below_vals)) if below_vals else None,
            }
        )
    _write_csv(summary_rows, result_root / "metrics" / "expanded" / "mae_summary.csv")

    labels, means, errs, colors = [], [], [], []
    for method in METHOD_KEYS:
        row = next((r for r in summary_rows if r["method"] == method), None)
        if row is None:
            continue
        labels.append(METHOD_SHORT.get(method, method))
        means.append(float(row["mae_mean"]) if row.get("mae_mean") is not None else np.nan)
        errs.append(float(row["mae_std"]) if row.get("mae_std") is not None else 0.0)
        colors.append(METHOD_COLORS.get(method, "#333333"))
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=errs, color=colors, alpha=0.88, capsize=4)
    if np.isfinite(corrupted_mean):
        ax.axhline(corrupted_mean, color="#777777", linestyle="--", linewidth=1.5, label="Corrupted mean")
    if np.isfinite(oracle_mean):
        ax.axhline(oracle_mean, color="#ff7f0e", linestyle="--", linewidth=1.5, label="Oracle floor")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean MAE")
    ax.set_title("MAE vs interpolation floor")
    ax.legend(loc="best")
    _savefig(fig, result_root / "figures" / "expanded" / "fig_mae_aggregate_bar.png")


def _sample_voxel_pairs(n_voxels: int, n_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    i = rng.integers(0, n_voxels, size=n_pairs, endpoint=False, dtype=np.int64)
    j = rng.integers(0, n_voxels, size=n_pairs, endpoint=False, dtype=np.int64)
    equal = i == j
    while np.any(equal):
        j[equal] = rng.integers(0, n_voxels, size=int(np.sum(equal)), endpoint=False, dtype=np.int64)
        equal = i == j
    return i, j


def _plot_fc_panel(
    fig: plt.Figure,
    top_ax: plt.Axes,
    bottom_ax: plt.Axes,
    method: str,
    corr_dist: np.ndarray,
    corr_r: np.ndarray,
    method_dist: np.ndarray,
    method_r: np.ndarray,
    t_df: int,
) -> None:
    sub_n = min(PAIR_VIS_SUBSAMPLE, corr_r.size, method_r.size)
    idx_corr = np.linspace(0, corr_r.size - 1, sub_n, dtype=int) if sub_n > 0 else np.zeros(0, dtype=int)
    idx_method = np.linspace(0, method_r.size - 1, sub_n, dtype=int) if sub_n > 0 else np.zeros(0, dtype=int)
    top_ax.scatter(corr_dist[idx_corr], corr_r[idx_corr], s=4, alpha=0.18, color="#888888", rasterized=True)
    color = METHOD_COLORS.get(method, "#d4aa00")
    top_ax.scatter(method_dist[idx_method], method_r[idx_method], s=4, alpha=0.18, color=color, rasterized=True)
    top_ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)
    top_ax.set_xlim(0.0, 160.0)
    top_ax.set_ylim(-1.0, 1.0)
    top_ax.set_title(f"{_method_title(method)}\nmean={np.mean(method_r):.2f}±{np.std(method_r):.2f}", fontsize=9)
    top_ax.set_xlabel("Distance (mm)", fontsize=8)
    top_ax.set_ylabel("r", fontsize=8)
    top_ax.tick_params(labelsize=7)
    x_grid = np.linspace(-1.0, 1.0, 300)
    corr_y = _kde_xy(corr_r, x_grid)
    method_y = _kde_xy(method_r, x_grid)
    bottom_ax.fill_between(x_grid, 0.0, corr_y, color="#888888", alpha=0.25)
    bottom_ax.fill_between(x_grid, 0.0, method_y, color=color, alpha=0.25)
    bottom_ax.plot(x_grid, corr_y, color="#666666", linewidth=1.2)
    bottom_ax.plot(x_grid, method_y, color=color, linewidth=1.2)
    bottom_ax.axvline(float(np.mean(corr_r)), color="#666666", linestyle="--", linewidth=0.9)
    bottom_ax.axvline(float(np.mean(method_r)), color=color, linestyle="--", linewidth=0.9)
    bottom_ax.set_xlim(-1.0, 1.0)
    bottom_ax.set_xlabel("FC (r)", fontsize=8)
    bottom_ax.set_ylabel("Density", fontsize=8)
    bottom_ax.tick_params(labelsize=7)
    bottom_ax.text(0.02, 0.96, f"after: {np.mean(method_r):.2f}±{np.std(method_r):.2f}; df={t_df}", transform=bottom_ax.transAxes, va="top", fontsize=6.8)
    bottom_ax.text(0.02, 0.82, f"original: {np.mean(corr_r):.2f}±{np.std(corr_r):.2f}; df={t_df}", transform=bottom_ax.transAxes, va="top", fontsize=6.8)


def _build_fc_compound_figure(
    out_path: Path,
    method_data: dict[str, tuple[np.ndarray, np.ndarray]],
    t_df: int,
    title: str,
) -> None:
    methods = [m for m in METHOD_KEYS if m in method_data]
    if not methods:
        return
    corr_dist, corr_r = method_data.get("corrupted", (np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)))
    n_cols = 4
    n_groups = math.ceil(len(methods) / n_cols)
    fig = plt.figure(figsize=(4.0 * n_cols, 3.9 * n_groups * 2.0))
    gs = fig.add_gridspec(n_groups * 2, n_cols, hspace=0.5, wspace=0.25)
    for idx, method in enumerate(methods):
        row_group = idx // n_cols
        col = idx % n_cols
        top_ax = fig.add_subplot(gs[row_group * 2, col])
        bottom_ax = fig.add_subplot(gs[row_group * 2 + 1, col])
        method_dist, method_r = method_data[method]
        _plot_fc_panel(fig, top_ax, bottom_ax, method, corr_dist, corr_r, method_dist, method_r, t_df)
    fig.suptitle(title, fontsize=14, y=0.995)
    _savefig(fig, out_path)


def _section_fc_distribution(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
    section_cache: dict[str, Any],
    logger: ExpandedLogger,
) -> None:
    metrics_dir = result_root / "metrics" / "expanded"
    fig_dir = result_root / "figures" / "expanded" / "fc_distribution"
    rng = np.random.default_rng(20260513)
    pair_count = PAIR_COUNT_TARGET
    if len(subjects) * len(method_keys) * PAIR_COUNT_TARGET > 2_500_000:
        pair_count = PAIR_COUNT_FALLBACK
        logger.write("5. FC distribution pair budget", "DONE", 0.0, f"Reduced voxel-pair sample from {PAIR_COUNT_TARGET} to {PAIR_COUNT_FALLBACK}")
    summary_rows: list[dict[str, object]] = []
    pooled: dict[str, list[np.ndarray]] = defaultdict(list)
    section_cache["fc_pairs"] = {}
    representative_subject = subjects[0] if subjects else None
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        n_vox = ctx.mask_coords_vox.shape[0]
        if n_vox < 2:
            continue
        idx_i, idx_j = _sample_voxel_pairs(n_vox, pair_count, rng)
        dist_mm = np.linalg.norm(ctx.mask_coords_mm[idx_i] - ctx.mask_coords_mm[idx_j], axis=1).astype(np.float32)
        method_payload: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        method_r_cache: dict[str, np.ndarray] = {}
        def _row_iter() -> Any:
            for method in _available_methods(ctx, method_keys):
                mat = ctx.matrix_for_method(method)
                if mat is None:
                    continue
                r_vals = _pearsonr_pairs(mat[idx_i, :], mat[idx_j, :])
                method_r_cache[method] = r_vals
                method_payload[method] = (dist_mm, r_vals)
                pooled[method].append(r_vals)
                summary_rows.append(
                    {
                        "subject": subject,
                        "method": method,
                        "fc_mean": float(np.mean(r_vals)),
                        "fc_std": float(np.std(r_vals)),
                        "fc_median": float(np.median(r_vals)),
                        "n_pairs": int(r_vals.size),
                    }
                )
                for dist, rval in zip(dist_mm.tolist(), r_vals.tolist()):
                    yield {"method": method, "r_value": float(rval), "dist_mm": float(dist)}
        _write_large_csv(metrics_dir / f"fc_distribution_{subject}.csv", ["method", "r_value", "dist_mm"], _row_iter())
        if method_payload:
            _build_fc_compound_figure(
                fig_dir / f"fig_fc_{subject}.png",
                method_payload,
                ctx.n_frames,
                f"Functional connectivity distribution — {subject}",
            )
        section_cache["fc_pairs"][subject] = {
            "pair_i": idx_i,
            "pair_j": idx_j,
            "dist_mm": dist_mm,
            "r_by_method": method_r_cache,
        }
        if representative_subject == subject:
            _build_fc_compound_figure(
                result_root / "figures" / "expanded" / "fig_fc_all_methods_overlay.png",
                method_payload,
                ctx.n_frames,
                f"All-method FC overlay — {subject}",
            )
    _write_csv(summary_rows, metrics_dir / "fc_summary.csv")

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x_grid = np.linspace(-1.0, 1.0, 300)
    for method in METHOD_KEYS:
        if method not in pooled:
            continue
        vals = np.concatenate(pooled[method]).astype(np.float32)
        ax.plot(x_grid, _kde_xy(vals, x_grid), color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=f"{_method_title(method)} ({np.mean(vals):.2f}±{np.std(vals):.2f})")
    ax.set_xlabel("FC (r)")
    ax.set_ylabel("Density")
    ax.set_title("Group-level FC distribution")
    ax.legend(loc="best", fontsize=8, ncol=2)
    _savefig(fig, result_root / "figures" / "expanded" / "fig_fc_group_level.png")

    by_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in summary_rows:
        by_method[str(row["method"])].append(row)
    labels, mean_means, mean_errs, std_means, std_errs, colors = [], [], [], [], [], []
    for method in METHOD_KEYS:
        rr = by_method.get(method, [])
        if not rr:
            continue
        means = [float(r["fc_mean"]) for r in rr]
        stds = [float(r["fc_std"]) for r in rr]
        labels.append(METHOD_SHORT.get(method, method))
        mean_means.append(float(np.mean(means)))
        mean_errs.append(float(np.std(means)))
        std_means.append(float(np.mean(stds)))
        std_errs.append(float(np.std(stds)))
        colors.append(METHOD_COLORS.get(method, "#333333"))
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    axes[0].bar(x, mean_means, yerr=mean_errs, color=colors, alpha=0.88, capsize=4)
    corr_ref = mean_means[labels.index(METHOD_SHORT["corrupted"])] if METHOD_SHORT["corrupted"] in labels else None
    if corr_ref is not None:
        axes[0].axhline(corr_ref, color="#777777", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].set_ylabel("FC mean")
    axes[0].set_title("FC mean by method")
    axes[1].bar(x, std_means, yerr=std_errs, color=colors, alpha=0.88, capsize=4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].set_ylabel("FC std")
    axes[1].set_title("FC spread by method")
    _savefig(fig, result_root / "figures" / "expanded" / "fig_fc_summary_bars.png")


def _section_distance_dependent_fc(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
    section_cache: dict[str, Any],
) -> None:
    metrics_path = result_root / "metrics" / "expanded" / "distance_dependent_fc_all_subjects.csv"
    fig_dir = result_root / "figures" / "expanded" / "distance_fc"
    bins = np.arange(0.0, 165.0, 5.0, dtype=np.float32)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    all_rows: list[dict[str, object]] = []
    subject_curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    fc_cache = section_cache.get("fc_pairs", {})
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        payload = fc_cache.get(subject)
        if not payload:
            continue
        dist = np.asarray(payload["dist_mm"], dtype=np.float32)
        subject_curves[subject] = {}
        for method in _available_methods(ctx, method_keys):
            r_vals = payload["r_by_method"].get(method)
            if r_vals is None:
                continue
            curve = np.full(bin_centers.shape, np.nan, dtype=np.float32)
            curve_std = np.full(bin_centers.shape, np.nan, dtype=np.float32)
            abs_r = np.abs(np.asarray(r_vals, dtype=np.float32))
            for bi in range(len(bin_centers)):
                mask_bin = (dist >= bins[bi]) & (dist < bins[bi + 1])
                vals = abs_r[mask_bin]
                if vals.size == 0:
                    continue
                curve[bi] = float(np.mean(vals))
                curve_std[bi] = float(np.std(vals))
                all_rows.append(
                    {
                        "subject": subject,
                        "method": method,
                        "dist_bin_center_mm": float(bin_centers[bi]),
                        "mean_abs_fc": float(curve[bi]),
                        "std_abs_fc": float(curve_std[bi]),
                        "n_pairs": int(vals.size),
                    }
                )
            subject_curves[subject][method] = (curve, curve_std)
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        for method in METHOD_KEYS:
            if method not in subject_curves[subject]:
                continue
            curve, curve_std = subject_curves[subject][method]
            ax.plot(bin_centers, curve, color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=_method_title(method))
            if np.any(np.isfinite(curve_std)):
                ax.fill_between(bin_centers, curve - curve_std, curve + curve_std, color=METHOD_COLORS.get(method, "#333333"), alpha=0.12)
        ax.axvline(10.0, color="#cc0000", linestyle="--", linewidth=0.9)
        ax.set_xlabel("Voxel-to-voxel distance (mm)")
        ax.set_ylabel("Mean |FC|")
        ax.set_title(subject)
        ax.legend(loc="best", fontsize=8, ncol=2)
        _savefig(fig, fig_dir / f"fig_dist_fc_{subject}.png")
        _write_csv([r for r in all_rows if r["subject"] == subject], result_root / "metrics" / "expanded" / f"distance_dependent_fc_{subject}.csv")
    _write_csv(all_rows, metrics_path)

    agg_by_method: dict[str, list[np.ndarray]] = defaultdict(list)
    for subject, method_curves in subject_curves.items():
        for method, (curve, _) in method_curves.items():
            agg_by_method[method].append(curve)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for method in METHOD_KEYS:
        curves = agg_by_method.get(method, [])
        if not curves:
            continue
        arr = np.vstack(curves)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        ax.plot(bin_centers, mean, color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=_method_title(method))
        ax.fill_between(bin_centers, mean - std, mean + std, color=METHOD_COLORS.get(method, "#333333"), alpha=0.12)
    ax.axvline(10.0, color="#cc0000", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Voxel-to-voxel distance (mm)")
    ax.set_ylabel("Mean |FC|")
    ax.set_title("Distance-dependent FC (aggregate)")
    ax.legend(loc="best", fontsize=8, ncol=2)
    _savefig(fig, result_root / "figures" / "expanded" / "fig_dist_fc_aggregate.png")


def _section_convergence(
    result_root: Path,
    subjects: list[str],
    logger: ExpandedLogger,
) -> None:
    metrics_dir = result_root / "metrics" / "expanded"
    fig_dir = result_root / "figures" / "expanded" / "convergence"
    summary_rows: list[dict[str, object]] = []
    found_obj_logs = False
    for subject in subjects:
        diag_path = result_root / subject / "adaptive_iterative_diagnostics_v2.csv"
        if not diag_path.exists():
            continue
        rows = _read_csv_dicts(diag_path)
        by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            by_method[str(row.get("method", ""))].append(row)
        for method, rr in by_method.items():
            finals = [_safe_float(r.get("best_objective")) for r in rr]
            finals = [v for v in finals if v is not None]
            if not finals:
                continue
            summary_rows.append(
                {
                    "method": method,
                    "subject": subject,
                    "mean_final_obj": float(np.mean(finals)),
                    "std_final_obj": float(np.std(finals)),
                    "n_converged_frames": int(sum(abs((_safe_float(r.get("mean_objective_trace_last")) or 0.0) - (_safe_float(r.get("best_objective")) or 0.0)) < 1e-4 for r in rr)),
                    "n_frames": int(len({r.get("case_id") for r in rr})),
                }
            )
        for method in METHOD_KEYS:
            obj_path = result_root / "corrected_outputs" / f"{subject}_{method}_obj_log.npy"
            if not obj_path.exists():
                continue
            found_obj_logs = True
            try:
                arr = np.load(obj_path, allow_pickle=True)
            except Exception:
                continue
            fig, ax = plt.subplots(figsize=(9.5, 4.5))
            if arr.ndim == 2:
                for k in range(arr.shape[0]):
                    ax.plot(arr[k], linewidth=1.0, alpha=0.7)
            ax.set_xlabel("Optimization iteration")
            ax.set_ylabel("Cost function value")
            ax.set_title(f"Convergence: {_method_title(method)} — {subject}")
            _savefig(fig, fig_dir / f"fig_convergence_{method}_{subject}.png")
    _write_csv(summary_rows, metrics_dir / "convergence_summary.csv")
    if not found_obj_logs:
        logger.write("7. Convergence properties", "SKIPPED", 0.0, "Convergence logs not found — re-run with save_obj_log=True.")


def _global_signal_trace(vol_txyz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray([float(np.mean(frame[mask])) for frame in vol_txyz], dtype=np.float32)


def _translation_l2_from_params(params: np.ndarray) -> np.ndarray:
    params = np.asarray(params, dtype=np.float32)
    return np.linalg.norm(params[:, :3], axis=1).astype(np.float32)


def _section_subject_qc(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    rows: list[dict[str, object]] = []
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        case_by_method = _case_rows_by_method(ctx)
        for method in _available_methods(ctx, method_keys):
            vol = ctx.corrected.get(method)
            if vol is None:
                continue
            case_rows = case_by_method.get(method, [])
            ssim_vals = [float(v) for v in [_safe_float(r.get("ssim")) for r in case_rows] if v is not None]
            if method == "oracle_motion":
                params = np.zeros_like(ctx.inverse_params)
            elif method == "corrupted":
                params = ctx.inverse_params
            elif method == "fsl_mcflirt":
                params = _load_fsl_params(result_root, subject, ctx.n_frames)
                if params is None:
                    params = ctx.inverse_params
            else:
                estimates = [_estimated_params_from_case_row(r) for r in case_rows]
                estimates = [e for e in estimates if e is not None]
                params = np.vstack(estimates).astype(np.float32) if estimates else ctx.inverse_params
            trans_l2 = _translation_l2_from_params(params)
            gs = _global_signal_trace(vol, ctx.mask)
            gs_diff = np.abs(np.diff(gs))
            rows.append(
                {
                    "subject": subject,
                    "method": method,
                    "valid_scans_fraction": float(np.mean(np.asarray(ssim_vals) > 0.85)) if ssim_vals else None,
                    "max_motion": float(np.max(trans_l2)) if trans_l2.size else None,
                    "mean_motion": float(np.mean(trans_l2)) if trans_l2.size else None,
                    "max_gs_change": float(np.max(gs_diff)) if gs_diff.size else 0.0,
                    "mean_gs_change": float(np.mean(gs_diff)) if gs_diff.size else 0.0,
                }
            )
    _write_csv(rows, result_root / "metrics" / "expanded" / "subject_qc_measures.csv")
    metrics = [
        ("valid_scans_fraction", "Valid scans fraction"),
        ("max_motion", "Max motion"),
        ("mean_motion", "Mean motion"),
        ("max_gs_change", "Max GS change"),
        ("mean_gs_change", "Mean GS change"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.6), squeeze=False)
    by_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(row)
    for ax, (metric_key, title) in zip(axes[0], metrics):
        data = []
        for method in METHOD_KEYS:
            vals = [float(r[metric_key]) for r in by_method.get(method, []) if r.get(metric_key) is not None]
            data.append(vals if vals else [np.nan])
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for body, method in zip(parts["bodies"], METHOD_KEYS):
            body.set_facecolor(METHOD_COLORS.get(method, "#333333"))
            body.set_alpha(0.35)
        for idx, method in enumerate(METHOD_KEYS, start=1):
            vals = [float(r[metric_key]) for r in by_method.get(method, []) if r.get(metric_key) is not None]
            subjects_here = [str(r["subject"]) for r in by_method.get(method, []) if r.get(metric_key) is not None]
            for subj, val in zip(subjects_here, vals):
                ax.scatter(idx, val, color="#111111", s=12, alpha=0.75)
            if vals:
                q1, q3 = np.percentile(vals, [25, 75])
                iqr = q3 - q1
                for line_y in [q1, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr]:
                    ax.axhline(line_y, color="#cc0000", linestyle="--", linewidth=0.5, alpha=0.15)
                upper = q3 + 1.5 * iqr
                for subj, val in zip(subjects_here, vals):
                    if val > upper:
                        ax.text(idx + 0.06, val, subj, fontsize=6.5, rotation=25)
        ax.set_xticks(np.arange(1, len(METHOD_KEYS) + 1))
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in METHOD_KEYS], rotation=35, ha="right")
        ax.set_title(title)
    _savefig(fig, result_root / "figures" / "expanded" / "fig_subject_qc_violins.png")


def _section_cross_correlation(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    metrics_dir = result_root / "metrics" / "expanded"
    fig_dir = result_root / "figures" / "expanded" / "cc_traces"
    rows: list[dict[str, object]] = []
    agg: dict[str, list[float]] = defaultdict(list)
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        ref_mean = _reference_mean_volume(ctx)
        ref_vec = np.asarray(ref_mean[ctx.mask], dtype=np.float32)
        traces: dict[str, np.ndarray] = {}
        for method in _available_methods(ctx, method_keys):
            vol = ctx.corrected.get(method)
            if vol is None:
                continue
            vals = np.asarray([_pearsonr_1d(vol[t][ctx.mask], ref_vec) for t in range(ctx.n_frames)], dtype=np.float32)
            traces[method] = vals
            agg[method].extend(vals.tolist())
            for local_t, value in enumerate(vals.tolist()):
                rows.append(
                    {
                        "subject": subject,
                        "frame_index": int(local_t),
                        "time_index": int(ctx.time_indices[local_t]),
                        "method": method,
                        "cross_correlation": float(value),
                    }
                )
        _write_csv([r for r in rows if r["subject"] == subject], metrics_dir / f"cross_correlation_{subject}.csv")
        fig, ax = plt.subplots(figsize=(10.5, 4.5))
        for method in METHOD_KEYS:
            if method not in traces:
                continue
            ax.plot(np.arange(ctx.n_frames), traces[method], color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=_method_title(method))
        for idx in np.where(ctx.trans_l2 >= 0.30)[0]:
            ax.axvspan(idx - 0.3, idx + 0.3, color="#cc0000", alpha=0.12)
        ax.set_xlabel("Frame index")
        ax.set_ylabel("Correlation with mean reference")
        ax.set_title(subject)
        ax.legend(loc="best", fontsize=8, ncol=2)
        _savefig(fig, fig_dir / f"fig_cc_{subject}.png")
    labels, means, errs, colors = [], [], [], []
    for method in METHOD_KEYS:
        vals = agg.get(method, [])
        if not vals:
            continue
        labels.append(METHOD_SHORT.get(method, method))
        means.append(float(np.mean(vals)))
        errs.append(float(np.std(vals)))
        colors.append(METHOD_COLORS.get(method, "#333333"))
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=errs, color=colors, alpha=0.88, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean cross-correlation")
    ax.set_title("Cross-correlation with mean reference")
    _savefig(fig, result_root / "figures" / "expanded" / "fig_cc_aggregate.png")


def _section_motion_stratified(
    result_root: Path,
    subjects: list[str],
    method_keys: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    mae_rows = _read_csv_dicts(result_root / "metrics" / "expanded" / "mae_vs_transformation.csv")
    mae_lookup = {
        (str(r.get("subject", "")), int(float(r.get("frame_index", -1))), str(r.get("method", ""))): r
        for r in mae_rows
        if _safe_int(r.get("frame_index")) is not None
    }
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for subject in subjects:
        ctx = _load_subject_context(result_root, subject, cache)
        for row in ctx.case_rows:
            method = str(row.get("method", ""))
            if method not in method_keys:
                continue
            time_index = _safe_int(row.get("time_index"))
            if time_index is None:
                continue
            try:
                local_pos = int(np.where(ctx.time_indices == time_index)[0][0])
            except Exception:
                continue
            motion_bin = _bin_motion_label(float(ctx.trans_l2[local_pos]))
            key = (method, motion_bin)
            metrics = {
                "ssim": _safe_float(row.get("ssim")),
                "psnr": _safe_float(row.get("psnr")),
                "rho_C": _safe_float(row.get("activation_map_corr_cluster")),
                "atten_C": _safe_float(row.get("beta_attenuation")),
                "FNm": _safe_float(row.get("false_activation_outside_cluster_mean_norm")),
            }
            mae_row = mae_lookup.get((subject, time_index, method))
            metrics["mae_method"] = _safe_float(mae_row.get("mae_method")) if mae_row else None
            for metric_name, value in metrics.items():
                if value is not None:
                    grouped[key][metric_name].append(float(value))
    rows: list[dict[str, object]] = []
    for method in METHOD_KEYS:
        for motion_bin in MOTION_BIN_LABELS:
            key = (method, motion_bin)
            acc = grouped.get(key, {})
            row: dict[str, object] = {"method": method, "motion_bin": motion_bin}
            for metric_name in ["ssim", "psnr", "rho_C", "atten_C", "FNm", "mae_method"]:
                vals = acc.get(metric_name, [])
                row[f"{metric_name}_mean"] = float(np.mean(vals)) if vals else None
                row[f"{metric_name}_std"] = float(np.std(vals)) if vals else None
            rows.append(row)
    _write_csv(rows, result_root / "metrics" / "expanded" / "motion_stratified_metrics.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0))
    metric_specs = [
        ("ssim", "SSIM"),
        ("psnr", "PSNR"),
        ("rho_C", r"$\rho_C$"),
        ("atten_C", r"Atten$_C$"),
        ("FNm", "FNm"),
        ("mae_method", "MAE"),
    ]
    x = np.arange(len(MOTION_BIN_LABELS))
    for ax, (metric_key, title) in zip(axes.ravel(), metric_specs):
        for method in METHOD_KEYS:
            rr = [r for r in rows if r["method"] == method]
            if not rr:
                continue
            means = [next((float(r[f"{metric_key}_mean"]) for r in rr if r["motion_bin"] == motion_bin and r.get(f"{metric_key}_mean") is not None), np.nan) for motion_bin in MOTION_BIN_LABELS]
            stds = [next((float(r[f"{metric_key}_std"]) for r in rr if r["motion_bin"] == motion_bin and r.get(f"{metric_key}_std") is not None), 0.0) for motion_bin in MOTION_BIN_LABELS]
            ax.plot(x, means, color=METHOD_COLORS.get(method, "#333333"), linewidth=2.0, label=_method_title(method))
            ax.fill_between(x, np.asarray(means) - np.asarray(stds), np.asarray(means) + np.asarray(stds), color=METHOD_COLORS.get(method, "#333333"), alpha=0.10)
        ax.set_xticks(x)
        ax.set_xticklabels(MOTION_BIN_LABELS)
        ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    _savefig(fig, result_root / "figures" / "expanded" / "fig_motion_stratified.png")


def _select_signed_residual_subject(subjects: list[str], cache: dict[str, SubjectContext], result_root: Path) -> str | None:
    for subject in subjects:
        try:
            _load_subject_context(result_root, subject, cache)
            return subject
        except Exception:
            continue
    return None


def _select_frame_for_motion_bin(ctx: SubjectContext, label: str) -> int:
    candidates = [i for i, val in enumerate(ctx.trans_l2.tolist()) if _bin_motion_label(float(val)) == label]
    if candidates:
        return max(candidates, key=lambda i: float(ctx.h[i]) if i < ctx.h.size else 0.0)
    target = {"low": 0.12, "medium": 0.24, "high": 0.34}.get(label, 0.34)
    return int(np.argmin(np.abs(ctx.trans_l2 - target)))


def _section_signed_residuals(
    result_root: Path,
    subjects: list[str],
    cache: dict[str, SubjectContext],
) -> None:
    subject = _select_signed_residual_subject(subjects, cache, result_root)
    if subject is None:
        return
    ctx = _load_subject_context(result_root, subject, cache)
    methods = ["oracle_motion", "baseline_mcica", "adaptive_direct_refine", "adaptive_hybrid", "fsl_mcflirt"]
    methods = [m for m in methods if m in ctx.corrected]
    if not methods:
        return
    frame_for_bin = {label: _select_frame_for_motion_bin(ctx, label) for label in MOTION_BIN_LABELS}
    oracle = ctx.corrected.get("oracle_motion")
    if oracle is None:
        return
    oracle_resid = oracle - ctx.true_4d
    oracle_std = float(np.std(oracle_resid[:, ctx.mask]))
    vmax = max(3.0 * oracle_std, 1e-3)
    coords = np.argwhere(ctx.cluster)
    z_idx = int(np.median(coords[:, 2])) if coords.size else int(ctx.true_4d.shape[3] // 2)
    crop_bbox = None
    fig, axes = plt.subplots(len(MOTION_BIN_LABELS), len(methods), figsize=(3.3 * len(methods), 3.2 * len(MOTION_BIN_LABELS)))
    axes = np.atleast_2d(axes)
    for row_idx, label in enumerate(MOTION_BIN_LABELS):
        ti = frame_for_bin[label]
        for col_idx, method in enumerate(methods):
            ax = axes[row_idx, col_idx]
            resid = ctx.corrected[method][ti] - ctx.true_4d[ti]
            resid_sl = masked_slice_for_display(resid, ctx.display_mask, z_idx, transpose=True, crop_bbox=crop_bbox)
            mask_sl = masked_slice_for_display(ctx.display_mask.astype(np.float32), ctx.display_mask, z_idx, transpose=True, crop_bbox=crop_bbox) > 0.5
            cluster_sl = masked_slice_for_display(ctx.cluster.astype(np.float32), ctx.display_mask, z_idx, transpose=True, crop_bbox=crop_bbox) > 0.5
            show = np.where(mask_sl, resid_sl, np.nan)
            im = ax.imshow(show, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
            if np.any(cluster_sl):
                ax.contour(cluster_sl.astype(np.float32), levels=[0.5], colors=["yellow"], linewidths=0.8)
            mean_inside = float(np.mean(resid[ctx.cluster])) if np.any(ctx.cluster) else float("nan")
            ax.set_title(f"{METHOD_SHORT.get(method, method)}\nmeanC={mean_inside:.2f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(f"{label}\nframe {int(ctx.time_indices[ti])}", fontsize=9)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01)
    cbar.set_label(r"$\hat{v} - v^{true}$")
    fig.suptitle(f"Signed residual maps — {subject}", fontsize=14, y=0.995)
    _savefig(fig, result_root / "figures" / "expanded" / "fig_signed_residuals.png")


def _subject_method_means(case_rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in case_rows:
        key = (str(row.get("subject", "")), str(row.get("method", "")))
        mapping = {
            "ssim": row.get("ssim"),
            "psnr": row.get("psnr"),
            "rho_C": row.get("activation_map_corr_cluster"),
            "atten_C": row.get("beta_attenuation"),
            "FNm": row.get("false_activation_outside_cluster_mean_norm"),
            "runtime_sec": row.get("runtime_sec"),
        }
        for metric, value in mapping.items():
            fv = _safe_float(value)
            if fv is not None:
                grouped[key][metric].append(fv)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for key, metrics in grouped.items():
        out[key] = {metric: float(np.mean(vals)) for metric, vals in metrics.items() if vals}
    return out


def _plot_pareto(
    result_root: Path,
    method_values: dict[str, tuple[float | None, float | None]],
    out_path: Path,
    ylabel: str,
) -> None:
    pareto = _pareto_optimal(method_values, maximize_y=True)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for method in METHOD_KEYS:
        x, y = method_values.get(method, (None, None))
        if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
            continue
        marker = "*" if method in pareto else "o"
        ax.scatter(x, y, s=140 if marker == "*" else 80, marker=marker, color=METHOD_COLORS.get(method, "#333333"), edgecolor="#111111", linewidth=0.5)
        ax.text(x, y, f" {METHOD_SHORT.get(method, method)}", fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("Mean runtime (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Runtime-quality Pareto: {ylabel}")
    _savefig(fig, out_path)


def _section_pareto(
    result_root: Path,
    subjects: list[str],
) -> None:
    case_rows = _read_csv_dicts(result_root / "metrics" / "case_metrics.csv")
    subj_method = _subject_method_means(case_rows)
    by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (_subject, method), metrics in subj_method.items():
        for metric, value in metrics.items():
            by_method[method][metric].append(value)
    points_ssim: dict[str, tuple[float | None, float | None]] = {}
    points_rho: dict[str, tuple[float | None, float | None]] = {}
    for method in METHOD_KEYS:
        runtime = _mean_std(by_method.get(method, {}).get("runtime_sec", []))[0]
        ssim = _mean_std(by_method.get(method, {}).get("ssim", []))[0]
        rho = _mean_std(by_method.get(method, {}).get("rho_C", []))[0]
        points_ssim[method] = (runtime, ssim)
        points_rho[method] = (runtime, rho)
    _plot_pareto(result_root, points_ssim, result_root / "figures" / "expanded" / "fig_pareto_ssim_runtime.png", "Mean masked SSIM")
    _plot_pareto(result_root, points_rho, result_root / "figures" / "expanded" / "fig_pareto_rhoC_runtime.png", r"Mean $\rho_C$")


def _section_bootstrap_scatter(
    result_root: Path,
) -> None:
    case_rows = _read_csv_dicts(result_root / "metrics" / "case_metrics.csv")
    subj_method = _subject_method_means(case_rows)
    method_subjects: dict[str, list[tuple[str, dict[str, float]]]] = defaultdict(list)
    for (subject, method), metrics in subj_method.items():
        method_subjects[method].append((subject, metrics))
    rng = np.random.default_rng(20260513)

    def _plot(metric_x: str, metric_y: str, out_path: Path, title: str, frontier: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        points: dict[str, tuple[float | None, float | None]] = {}
        for method in METHOD_KEYS:
            items = method_subjects.get(method, [])
            if not items:
                continue
            x_vals = [metrics.get(metric_x) for _, metrics in items if metrics.get(metric_x) is not None]
            y_vals = [metrics.get(metric_y) for _, metrics in items if metrics.get(metric_y) is not None]
            if not x_vals or not y_vals:
                continue
            x0 = float(np.mean(x_vals))
            y0 = float(np.mean(y_vals))
            points[method] = (x0, y0)
            ax.scatter(x0, y0, color=METHOD_COLORS.get(method, "#333333"), s=90, edgecolor="#111111", linewidth=0.5)
            ax.text(x0, y0, f" {METHOD_SHORT.get(method, method)}", fontsize=9, va="bottom")
            if len(items) >= 2:
                boot_x = []
                boot_y = []
                idx = np.arange(len(items))
                for _ in range(2000):
                    sample_idx = rng.choice(idx, size=len(idx), replace=True)
                    boot_x.append(float(np.mean([items[ii][1].get(metric_x, np.nan) for ii in sample_idx])))
                    boot_y.append(float(np.mean([items[ii][1].get(metric_y, np.nan) for ii in sample_idx])))
                confidence_ellipse(np.asarray(boot_x), np.asarray(boot_y), ax, n_std=2.0, color=METHOD_COLORS.get(method, "#333333"), alpha=0.4, linewidth=1.2)
        if frontier:
            pareto = _pareto_optimal(points, maximize_y=True)
            for method in pareto:
                x0, y0 = points[method]
                ax.scatter(x0, y0, s=180, facecolors="none", edgecolors=METHOD_COLORS.get(method, "#333333"), linewidth=1.3)
        ax.set_xlabel(metric_x)
        ax.set_ylabel(metric_y)
        ax.set_title(title)
        _savefig(fig, out_path)

    _plot("ssim", "rho_C", result_root / "figures" / "expanded" / "fig13b_ssim_vs_rhoC_bootstrap.png", "SSIM vs rho_C with bootstrap ellipses", frontier=True)
    _plot("atten_C", "FNm", result_root / "figures" / "expanded" / "fig14b_washing_leakage_bootstrap.png", "Atten_C vs false-outside with bootstrap ellipses")


def _section_multicriteria_ranking(result_root: Path) -> None:
    case_rows = _read_csv_dicts(result_root / "metrics" / "case_metrics.csv")
    pairwise_rows = _read_csv_dicts(result_root / "metrics" / "expanded" / "mean_pairwise_mi.csv")
    mae_rows = _read_csv_dicts(result_root / "metrics" / "expanded" / "mae_summary.csv")
    fc_rows = _read_csv_dicts(result_root / "metrics" / "expanded" / "fc_summary.csv")
    qc_rows = _read_csv_dicts(result_root / "metrics" / "expanded" / "subject_qc_measures.csv")

    subj_method = _subject_method_means(case_rows)
    by_method: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (_subject, method), metrics in subj_method.items():
        for metric, value in metrics.items():
            by_method[method][metric].append(value)
    for row in pairwise_rows:
        v = _safe_float(row.get("mean_pairwise_mi"))
        if v is not None:
            by_method[str(row.get("method", ""))]["mean_pairwise_mi"].append(v)
    for row in fc_rows:
        v = _safe_float(row.get("fc_mean"))
        if v is not None:
            by_method[str(row.get("method", ""))]["fc_mean_abs"].append(abs(v))
    for row in qc_rows:
        v = _safe_float(row.get("valid_scans_fraction"))
        if v is not None:
            by_method[str(row.get("method", ""))]["valid_scans_fraction"].append(v)
    mae_lookup = {str(row.get("method", "")): _safe_float(row.get("mae_mean")) for row in mae_rows}

    values_ssim: dict[str, float | None] = {}
    values_rho: dict[str, float | None] = {}
    values_atten: dict[str, float | None] = {}
    values_fnm: dict[str, float | None] = {}
    values_fc: dict[str, float | None] = {}
    method_rows: list[dict[str, object]] = []
    for method in METHOD_KEYS:
        ssim_mean = _mean_std(by_method.get(method, {}).get("ssim", []))[0]
        psnr_mean = _mean_std(by_method.get(method, {}).get("psnr", []))[0]
        rho_mean = _mean_std(by_method.get(method, {}).get("rho_C", []))[0]
        atten_mean = _mean_std(by_method.get(method, {}).get("atten_C", []))[0]
        fnm_mean = _mean_std(by_method.get(method, {}).get("FNm", []))[0]
        pair_mean = _mean_std(by_method.get(method, {}).get("mean_pairwise_mi", []))[0]
        valid_mean = _mean_std(by_method.get(method, {}).get("valid_scans_fraction", []))[0]
        runtime_mean = _mean_std(by_method.get(method, {}).get("runtime_sec", []))[0]
        fc_mean_abs = _mean_std(by_method.get(method, {}).get("fc_mean_abs", []))[0]
        values_ssim[method] = ssim_mean
        values_rho[method] = rho_mean
        values_atten[method] = abs(atten_mean - 1.0) if atten_mean is not None else None
        values_fnm[method] = fnm_mean
        values_fc[method] = fc_mean_abs
        method_rows.append(
            {
                "method": method,
                "ssim_mean": ssim_mean,
                "psnr_mean": psnr_mean,
                "rho_C_mean": rho_mean,
                "atten_C_mean": atten_mean,
                "FNm_mean": fnm_mean,
                "mae_mean": mae_lookup.get(method),
                "fc_mean_abs": fc_mean_abs,
                "mean_pairwise_mi": pair_mean,
                "valid_scans_fraction": valid_mean,
                "runtime_mean": runtime_mean,
            }
        )
    rank_ssim = _rank_desc(values_ssim)
    rank_rho = _rank_desc(values_rho)
    rank_atten = _rank_asc(values_atten)
    rank_fnm = _rank_asc(values_fnm)
    rank_fc = _rank_asc(values_fc)
    for row in method_rows:
        method = str(row["method"])
        row["rank_ssim"] = rank_ssim.get(method)
        row["rank_rhoC"] = rank_rho.get(method)
        row["rank_atten"] = rank_atten.get(method)
        row["rank_FNm"] = rank_fnm.get(method)
        row["rank_fc"] = rank_fc.get(method)
        ranks = [row.get("rank_ssim"), row.get("rank_rhoC"), row.get("rank_atten"), row.get("rank_FNm"), row.get("rank_fc")]
        ranks = [float(r) for r in ranks if r is not None]
        row["mean_rank"] = float(np.mean(ranks)) if ranks else None
    _write_csv(method_rows, result_root / "metrics" / "expanded" / "multicriteria_ranking_table.csv")

    tex_lines = [
        "\\begin{tabular}{lrrrrrrrrrr}",
        "\\toprule",
        "Method & SSIM & PSNR & $\\rho_C$ & Atten$_C$ & FNm & MAE & |FC mean| & Pairwise MI & Valid scans & Mean rank \\\\",
        "\\midrule",
    ]
    for row in method_rows:
        tex_lines.append(
            f"{_escaped_tex(_method_title(str(row['method'])))} & "
            f"{row.get('ssim_mean') if row.get('ssim_mean') is not None else '--'} & "
            f"{row.get('psnr_mean') if row.get('psnr_mean') is not None else '--'} & "
            f"{row.get('rho_C_mean') if row.get('rho_C_mean') is not None else '--'} & "
            f"{row.get('atten_C_mean') if row.get('atten_C_mean') is not None else '--'} & "
            f"{row.get('FNm_mean') if row.get('FNm_mean') is not None else '--'} & "
            f"{row.get('mae_mean') if row.get('mae_mean') is not None else '--'} & "
            f"{row.get('fc_mean_abs') if row.get('fc_mean_abs') is not None else '--'} & "
            f"{row.get('mean_pairwise_mi') if row.get('mean_pairwise_mi') is not None else '--'} & "
            f"{row.get('valid_scans_fraction') if row.get('valid_scans_fraction') is not None else '--'} & "
            f"{row.get('mean_rank') if row.get('mean_rank') is not None else '--'} \\\\"
        )
    tex_lines.extend(["\\bottomrule", "\\end{tabular}"])
    (result_root / "metrics" / "expanded" / "multicriteria_ranking_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    rank_keys = ["rank_ssim", "rank_rhoC", "rank_atten", "rank_FNm", "rank_fc", "mean_rank"]
    arr = np.full((len(method_rows), len(rank_keys)), np.nan, dtype=np.float32)
    for i, row in enumerate(method_rows):
        for j, key in enumerate(rank_keys):
            v = row.get(key)
            arr[i, j] = float(v) if v is not None else np.nan
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    im = ax.imshow(arr, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(np.arange(len(rank_keys)))
    ax.set_xticklabels(rank_keys, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(method_rows)))
    ax.set_yticklabels([METHOD_SHORT.get(str(r["method"]), str(r["method"])) for r in method_rows])
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isfinite(arr[i, j]):
                ax.text(j, i, f"{arr[i, j]:.1f}" if rank_keys[j] == "mean_rank" else f"{int(arr[i, j])}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    ax.set_title("Multicriteria ranking heatmap")
    _savefig(fig, result_root / "figures" / "expanded" / "fig_multicriteria_ranking.png")


def load_expanded_report_payload(result_root: str | Path) -> dict[str, Any]:
    root = Path(result_root)
    metrics_dir = root / "metrics" / "expanded"
    payload: dict[str, Any] = {"available": metrics_dir.exists()}
    ranking_rows = _read_csv_dicts(metrics_dir / "multicriteria_ranking_table.csv")
    fc_rows = _read_csv_dicts(metrics_dir / "fc_summary.csv")
    mae_rows = _read_csv_dicts(metrics_dir / "mae_summary.csv")
    log_path = metrics_dir / "expanded_comparisons_log.txt"
    payload["ranking_rows"] = ranking_rows
    payload["fc_rows"] = fc_rows
    payload["mae_rows"] = mae_rows
    payload["log_lines"] = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
    fc_by_method: dict[str, list[float]] = defaultdict(list)
    for row in fc_rows:
        v = _safe_float(row.get("fc_mean"))
        if v is not None:
            fc_by_method[str(row.get("method", ""))].append(v)
    payload["fc_group_summary"] = {
        method: {"fc_mean_abs": float(np.mean(np.abs(vals))), "fc_std_mean": float(np.mean([abs(v) for v in vals]))}
        for method, vals in fc_by_method.items()
        if vals
    }
    return payload


def run_all_expanded_comparisons(result_root: str | Path, subjects: list[str] | None = None, method_keys: list[str] | None = None) -> dict[str, Any]:
    """
    Runs all analysis sections in order, catching per-section exceptions.
    Writes a completion log to metrics/expanded/expanded_comparisons_log.txt.
    Prints progress to stdout.
    """
    root = Path(result_root)
    subjects = [s for s in (subjects or SUBJECTS) if (root / s / "case_metrics_v2.csv").exists()]
    method_keys = list(method_keys or METHOD_KEYS)
    metrics_dir = root / "metrics" / "expanded"
    figures_dir = root / "figures" / "expanded"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    logger = ExpandedLogger(metrics_dir)
    cache: dict[str, SubjectContext] = {}
    section_cache: dict[str, Any] = {}
    sections: list[tuple[str, Any]] = [
        ("1. MI over time", lambda: _section_mi_over_time(root, subjects, method_keys, cache)),
        ("2. Mean pairwise MI", lambda: _section_mean_pairwise_mi(root, subjects, method_keys, cache)),
        ("3. Mean absolute displacement", lambda: _section_mean_absolute_displacement(root, subjects, method_keys, cache, logger)),
        ("4. MAE vs interpolation floor", lambda: _section_mae_vs_floor(root, subjects, method_keys, cache)),
        ("5. FC distribution", lambda: _section_fc_distribution(root, subjects, method_keys, cache, section_cache, logger)),
        ("6. Distance-dependent FC", lambda: _section_distance_dependent_fc(root, subjects, method_keys, cache, section_cache)),
        ("7. Convergence properties", lambda: _section_convergence(root, subjects, logger)),
        ("8. Subject-level QC", lambda: _section_subject_qc(root, subjects, method_keys, cache)),
        ("9. Cross-correlation with reference", lambda: _section_cross_correlation(root, subjects, method_keys, cache)),
        ("10. Motion-stratified metrics", lambda: _section_motion_stratified(root, subjects, method_keys, cache)),
        ("11. Signed residual maps", lambda: _section_signed_residuals(root, subjects, cache)),
        ("12. Pareto scatter", lambda: _section_pareto(root, subjects)),
        ("13. Bootstrap CI scatter", lambda: _section_bootstrap_scatter(root)),
        ("14. Multi-criteria ranking", lambda: _section_multicriteria_ranking(root)),
    ]
    for section_name, fn in sections:
        print(f"[expanded] {section_name}", flush=True)
        start = time.perf_counter()
        try:
            fn()
        except Exception as exc:
            logger.write(section_name, "ERROR", time.perf_counter() - start, f"{exc.__class__.__name__}: {exc}")
            tb_path = metrics_dir / "expanded_comparisons_errors.log"
            with open(tb_path, "a", encoding="utf-8") as f:
                f.write(f"[{section_name}] {exc}\n{traceback.format_exc()}\n")
        else:
            already = next((r for r in logger.records if r["section"] == section_name and r["status"] == "SKIPPED"), None)
            if already is None:
                logger.write(section_name, "DONE", time.perf_counter() - start)
    log_path = logger.flush()
    return {"subjects": subjects, "methods": method_keys, "log_path": str(log_path)}


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run thesis-grounded expanded comparisons from saved Step 2 outputs.")
    parser.add_argument("--result-root", required=True, help="Path to Step 2 result root, usually Results/current")
    parser.add_argument("--subjects", nargs="*", default=None, help="Optional subset of subjects")
    parser.add_argument("--methods", nargs="*", default=None, help="Optional subset of method keys")
    return parser


def main() -> None:
    args = _build_cli().parse_args()
    run_all_expanded_comparisons(args.result_root, subjects=args.subjects, method_keys=args.methods)


if __name__ == "__main__":
    main()
