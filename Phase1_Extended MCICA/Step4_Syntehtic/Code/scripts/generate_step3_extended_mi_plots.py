#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


DEFAULT_RESULTS_ROOT = Path("/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906")

METHOD_LABELS = {
    "corrupted_input": "Corrupted input",
    "oracle_inverse_motion": "Known-transform cubic inverse",
    "baseline_mcica_legacy": "Baseline MCICA (legacy Step2 raw basis)",
    "baseline_mcica_liao_pca": "Baseline MCICA (Liao PCA/eigenbasis)",
    "flow_mcica_legacy": "Flow MCICA (legacy raw basis)",
    "flow_mcica_liao_pca": "Flow MCICA (Liao PCA/eigenbasis)",
    "adaptive_static_legacy": "Adaptive Static (legacy raw basis)",
    "adaptive_static_liao_pca": "Adaptive Static (Liao PCA/eigenbasis)",
    "adaptive_direct_refine_legacy_seed": "Adaptive Direct Refine (legacy seed)",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct Refine (Liao seed)",
    "adaptive_hybrid_legacy": "Adaptive Hybrid (legacy seed)",
    "adaptive_hybrid_liao_seed": "Adaptive Hybrid (Liao seed)",
    "fsl_mcflirt_default": "FSL MCFLIRT default",
}

PLOT_ORDER = [
    "corrupted_input",
    "oracle_inverse_motion",
    "baseline_mcica_legacy",
    "baseline_mcica_liao_pca",
    "flow_mcica_legacy",
    "flow_mcica_liao_pca",
    "adaptive_static_legacy",
    "adaptive_static_liao_pca",
    "adaptive_direct_refine_legacy_seed",
    "adaptive_direct_refine_liao_seed",
    "adaptive_hybrid_legacy",
    "adaptive_hybrid_liao_seed",
    "fsl_mcflirt_default",
]


def _load_txyz(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D NIfTI: {path}")
    return data.transpose(3, 0, 1, 2).astype(np.float32)


def _load_mask(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    return np.asarray(img.get_fdata() > 0, dtype=bool)


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def histogram_mutual_information(a: np.ndarray, b: np.ndarray, mask: np.ndarray, n_bins: int) -> float:
    av = np.asarray(a, dtype=np.float64)[mask].reshape(-1)
    bv = np.asarray(b, dtype=np.float64)[mask].reshape(-1)
    finite = np.isfinite(av) & np.isfinite(bv)
    av = av[finite]
    bv = bv[finite]
    if av.size < 4:
        return 0.0
    lo_a, hi_a = np.percentile(av, [0.5, 99.5])
    lo_b, hi_b = np.percentile(bv, [0.5, 99.5])
    if hi_a <= lo_a or hi_b <= lo_b:
        return 0.0
    av = np.clip(av, lo_a, hi_a)
    bv = np.clip(bv, lo_b, hi_b)
    hist, _, _ = np.histogram2d(av, bv, bins=int(n_bins), range=[[lo_a, hi_a], [lo_b, hi_b]])
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    pxy = hist / total
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    nz = pxy > 0.0
    denom = px[:, None] * py[None, :]
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(denom[nz], 1e-12))))


def _method_path(results_root: Path, method: str, subject: str) -> Path | None:
    d = results_root / "corrected_outputs" / method
    if not d.exists():
        return None
    preferred = d / f"{subject}_{method}.nii.gz"
    if preferred.exists():
        return preferred
    matches = sorted(d.glob("*.nii.gz"))
    return matches[-1] if matches else None


def _plot(
    rows: list[dict[str, Any]],
    methods: list[str],
    path: Path,
    title: str,
    x_key: str = "series_index",
    xlabel: str = "Benchmark timepoint index",
    ylabel: str = "Mutual information with fixed clean reference frame",
) -> None:
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "8", "p"]
    colors = plt.get_cmap("tab20").colors
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    for i, method in enumerate(methods):
        rr = [r for r in rows if r["method"] == method]
        if not rr:
            continue
        ax.plot(
            [int(r[x_key]) for r in rr],
            [float(r["MI"]) for r in rr],
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            lw=1.8,
            alpha=0.78,
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.results_root)
    subject = str(args.subject)
    metrics = root / "metrics"
    figures = root / "figures"
    meta = json.loads((metrics / "one_subject_benchmark_meta.json").read_text(encoding="utf-8"))
    time_indices = [int(x) for x in meta.get("time_indices", [])]
    n_bins = int(args.n_bins)
    mask_path = root / "masks" / f"{subject}_brain_mask.nii.gz"
    mask = _load_mask(mask_path)
    clean = _load_txyz(root / "activation_ground_truth" / f"{subject}_clean_4d.nii.gz")
    true = _load_txyz(root / "activation_ground_truth" / f"{subject}_true_4d.nii.gz")
    reference = true[int(args.reference_index)].astype(np.float32)

    rows: list[dict[str, Any]] = []
    availability: list[dict[str, Any]] = []
    available_methods: list[str] = []
    method_volumes: dict[str, np.ndarray] = {}
    for method in PLOT_ORDER:
        p = _method_path(root, method, subject)
        if p is None:
            availability.append({"method": method, "method_label": METHOD_LABELS.get(method, method), "available": False, "reason": "missing corrected output"})
            continue
        try:
            vol = _load_txyz(p)
            if vol.shape[1:] != mask.shape:
                raise ValueError(f"shape mismatch: {vol.shape} vs mask {mask.shape}")
            n_t = min(vol.shape[0], len(time_indices) if time_indices else vol.shape[0])
            method_volumes[method] = vol[:n_t].astype(np.float32)
            available_methods.append(method)
            availability.append({"method": method, "method_label": METHOD_LABELS.get(method, method), "available": True, "reason": str(p)})
            for ti in range(n_t):
                rows.append(
                    {
                        "subject": subject,
                        "series_index": int(ti),
                        "source_time_index": int(time_indices[ti]) if ti < len(time_indices) else int(ti),
                        "reference_series_index": int(args.reference_index),
                        "reference_source": "activation_ground_truth true_4d fixed frame",
                        "method": method,
                        "method_label": METHOD_LABELS.get(method, method),
                        "MI": histogram_mutual_information(reference, vol[ti], mask, n_bins=n_bins),
                    }
                )
        except Exception as exc:
            availability.append({"method": method, "method_label": METHOD_LABELS.get(method, method), "available": False, "reason": f"{type(exc).__name__}: {exc}"})

    _write_csv(rows, metrics / "liao_fig15_extended_all_methods_mi.csv")
    _write_csv(availability, metrics / "liao_fig15_extended_method_availability.csv")
    corrupted = {int(r["series_index"]): float(r["MI"]) for r in rows if r["method"] == "corrupted_input"}
    summary = []
    for method in available_methods:
        rr = [r for r in rows if r["method"] == method]
        vals = np.asarray([float(r["MI"]) for r in rr], dtype=np.float64)
        deltas = np.asarray([float(r["MI"]) - corrupted.get(int(r["series_index"]), np.nan) for r in rr], dtype=np.float64)
        summary.append(
            {
                "subject": subject,
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "mean_MI": float(np.nanmean(vals)),
                "median_MI": float(np.nanmedian(vals)),
                "delta_mean_MI_vs_corrupted": float(np.nanmean(deltas)),
                "percent_timepoints_MI_increased_vs_corrupted": float(100.0 * np.nanmean(deltas > 0.0)),
            }
        )
    _write_csv(summary, metrics / "liao_fig15_extended_mi_summary.csv")
    metadata = {
        "n_bins": n_bins,
        "mask": str(mask_path),
        "reference_series_index": int(args.reference_index),
        "reference_source": str(root / "activation_ground_truth" / f"{subject}_true_4d.nii.gz"),
        "time_indices": time_indices,
        "methods": available_methods,
        "comparison_note": "All curves use saved corrected_outputs from the same Step3 benchmark, the same fixed clean/true reference frame, the same mask, and the same histogram MI estimator. Corrupted input is included as the comparator.",
    }
    (metrics / "liao_fig15_extended_mi_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    core = [m for m in ["corrupted_input", "oracle_inverse_motion", "baseline_mcica_liao_pca", "baseline_mcica_legacy"] if m in available_methods]
    extended_liao = [m for m in ["corrupted_input", "oracle_inverse_motion", "baseline_mcica_liao_pca", "flow_mcica_liao_pca", "adaptive_static_liao_pca", "adaptive_direct_refine_liao_seed", "adaptive_hybrid_liao_seed"] if m in available_methods]
    all_methods = [m for m in PLOT_ORDER if m in available_methods]
    _plot(rows, core, figures / "liao_fig15_extended_core_methods_mi.png", "Extended Fig. 15 MI: corrupted, cubic, baseline legacy, baseline Liao PCA")
    _plot(rows, extended_liao, figures / "liao_fig15_extended_liao_methods_mi.png", "Extended Fig. 15 MI: Liao-seeded/Liao-PCA MCICA family")
    _plot(rows, all_methods, figures / "liao_fig15_extended_all_methods_mi_spaghetti.png", "Extended Fig. 15 MI: all saved Step3 methods with corrupted comparator")

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    xs = np.arange(len(summary))
    ax.bar(xs, [float(r["delta_mean_MI_vs_corrupted"]) for r in summary], color="#2563eb")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["method_label"] for r in summary], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Delta mean MI vs corrupted input")
    ax.set_title("Extended Fig. 15 MI summary: all saved Step3 methods")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "liao_fig15_extended_mi_summary_bar.png", dpi=240)
    plt.close(fig)

    first_rows: list[dict[str, Any]] = []
    for method in all_methods:
        vol = method_volumes[method]
        first = vol[0].astype(np.float32)
        for ti in range(vol.shape[0]):
            first_rows.append(
                {
                    "subject": subject,
                    "series_index": int(ti),
                    "source_time_index": int(time_indices[ti]) if ti < len(time_indices) else int(ti),
                    "reference_series_index": 0,
                    "reference_source": "same method first saved/corrected time point",
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "MI": histogram_mutual_information(first, vol[ti], mask, n_bins=n_bins),
                }
            )
    _write_csv(first_rows, metrics / "liao_fig15_first_timepoint_all_methods_mi.csv")
    first_corrupted = {int(r["series_index"]): float(r["MI"]) for r in first_rows if r["method"] == "corrupted_input"}
    first_summary = []
    for method in all_methods:
        rr = [r for r in first_rows if r["method"] == method]
        vals = np.asarray([float(r["MI"]) for r in rr], dtype=np.float64)
        deltas = np.asarray([float(r["MI"]) - first_corrupted.get(int(r["series_index"]), np.nan) for r in rr], dtype=np.float64)
        first_summary.append(
            {
                "subject": subject,
                "method": method,
                "method_label": METHOD_LABELS.get(method, method),
                "mean_MI": float(np.nanmean(vals)),
                "median_MI": float(np.nanmedian(vals)),
                "delta_mean_MI_vs_corrupted": float(np.nanmean(deltas)),
                "percent_timepoints_MI_increased_vs_corrupted": float(100.0 * np.nanmean(deltas > 0.0)),
            }
        )
    _write_csv(first_summary, metrics / "liao_fig15_first_timepoint_mi_summary.csv")
    first_metadata = {
        "n_bins": n_bins,
        "mask": str(mask_path),
        "reference_series_index": 0,
        "reference_definition": "For each method, MI is computed between that method's first saved/corrected time point and its subsequent saved/corrected time points. This matches the Liao Fig. 15 wording more directly than the fixed clean-reference diagnostic.",
        "time_indices": time_indices,
        "methods": all_methods,
        "comparison_note": "Corrupted input is included as the comparator. Source time indices are the original fMRI frame indices saved by the integrated Step3 benchmark.",
    }
    (metrics / "liao_fig15_first_timepoint_mi_metadata.json").write_text(json.dumps(first_metadata, indent=2) + "\n", encoding="utf-8")
    first_ylabel = "Mutual information with first time point"
    _plot(
        first_rows,
        core,
        figures / "liao_fig15_first_timepoint_core_methods_mi.png",
        "Liao Fig. 15-style MI: first time point vs subsequent time points",
        x_key="source_time_index",
        xlabel="Original source time point / frame",
        ylabel=first_ylabel,
    )
    _plot(
        first_rows,
        extended_liao,
        figures / "liao_fig15_first_timepoint_liao_methods_mi.png",
        "Liao Fig. 15-style MI: first time point, Liao-seeded/Liao-PCA methods",
        x_key="source_time_index",
        xlabel="Original source time point / frame",
        ylabel=first_ylabel,
    )
    _plot(
        first_rows,
        all_methods,
        figures / "liao_fig15_first_timepoint_all_methods_mi_spaghetti.png",
        "Liao Fig. 15-style MI: first time point, all saved Step3 methods",
        x_key="source_time_index",
        xlabel="Original source time point / frame",
        ylabel=first_ylabel,
    )

    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    xs = np.arange(len(first_summary))
    ax.bar(xs, [float(r["delta_mean_MI_vs_corrupted"]) for r in first_summary], color="#7c3aed")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["method_label"] for r in first_summary], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Delta mean MI vs corrupted input")
    ax.set_title("Liao Fig. 15-style first-timepoint MI summary")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "liao_fig15_first_timepoint_mi_summary_bar.png", dpi=240)
    plt.close(fig)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate extended all-method MI plots from saved Step3 corrected outputs.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--subject", default="sub-xp101")
    parser.add_argument("--n-bins", type=int, default=64)
    parser.add_argument("--reference-index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
