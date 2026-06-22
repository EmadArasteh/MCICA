#!/usr/bin/env python3
"""Build extended Step5 figures from completed paired real/synthetic outputs."""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))
from config.load_config import load_config

METHOD_ORDER = [
    "corrupted_input",
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_direct_refine_liao_seed",
    "oracle_inverse_motion",
]

DEPLOYABLE_METHODS = [
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_direct_refine_liao_seed",
]

METHOD_SHORT = {
    "corrupted_input": "Corrupted",
    "baseline_mcica_liao_pca": "Baseline",
    "flow_mcica_liao_pca": "Flow",
    "adaptive_direct_refine_liao_seed": "Adaptive",
    "oracle_inverse_motion": "Oracle",
}

METHOD_COLORS = {
    "corrupted_input": "#6b7280",
    "baseline_mcica_liao_pca": "#2563eb",
    "flow_mcica_liao_pca": "#7c3aed",
    "adaptive_direct_refine_liao_seed": "#059669",
    "oracle_inverse_motion": "#dc2626",
}

DATASET_COLORS = {"real": "#2563eb", "synthetic": "#dc2626"}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _to_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _method_sort(method: str) -> int:
    try:
        return METHOD_ORDER.index(method)
    except ValueError:
        return len(METHOD_ORDER)


def _lookup(rows: list[dict[str, Any]], dataset: str, method: str) -> dict[str, Any]:
    return next((r for r in rows if r.get("dataset") == dataset and r.get("method") == method), {})


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return np.nan, np.nan
    if len(vals) == 1:
        return float(vals[0]), 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def _subject_metric(rows: list[dict[str, Any]], dataset: str, subject: str, method: str, metric: str) -> float | None:
    for row in rows:
        if row.get("dataset") == dataset and row.get("subject") == subject and row.get("method") == method:
            return _to_float(row.get(metric))
    return None


def _figure_entry(path: Path, caption: str, section: str) -> dict[str, str]:
    return {"path": str(path), "caption": caption, "section": section}


def _savefig(path: Path, fig: plt.Figure) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def _collect_case_metrics(results_dir: Path, complete_pairs: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pair in complete_pairs:
        pair_index = int(pair["pair_index"])
        for dataset, subject_key in (("real", "real_subject"), ("synthetic", "synthetic_subject")):
            subject = pair[subject_key]
            path = results_dir / dataset / subject / "metrics" / "case_metrics.csv"
            for row in _read_csv(path):
                out = dict(row)
                out["pair_index"] = pair_index
                out.setdefault("dataset", dataset)
                out.setdefault("subject", subject)
                rows.append(out)
    return rows


def _plot_completion(pair_status: list[dict[str, str]], path: Path) -> dict[str, str]:
    fig, ax = plt.subplots(figsize=(9.5, 2.6))
    xs = np.arange(len(pair_status))
    complete = np.array([1 if _to_bool(r.get("complete_pair")) else 0 for r in pair_status])
    colors = ["#059669" if c else "#dc2626" for c in complete]
    ax.bar(xs, np.ones_like(xs), color=colors, alpha=0.88)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(r["pair_index"]) for r in pair_status])
    ax.set_yticks([])
    ax.set_xlabel("Configured real/synthetic pair index")
    ax.set_title("Step5 completion audit")
    for i, row in enumerate(pair_status):
        label = "complete" if _to_bool(row.get("complete_pair")) else "incomplete"
        ax.text(i, 0.52, label, ha="center", va="center", color="white", fontsize=8, rotation=90)
    ax.text(-0.4, 1.08, "Green = both real and synthetic method metrics exist; red = excluded from paired analysis.", fontsize=9)
    _savefig(path, fig)
    return _figure_entry(path, "Configured pair completion audit. Only green pairs are used for paired real/synthetic claims.", "analysis_set")


def _plot_fidelity_bars(summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in summary)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, ylabel in zip(axes, ["ssim", "psnr", "mae"], ["SSIM", "PSNR", "MAE"]):
        x = np.arange(len(methods))
        width = 0.36
        for dataset, offset in (("real", -width / 2), ("synthetic", width / 2)):
            means, errs = [], []
            for method in methods:
                row = _lookup(summary, dataset, method)
                means.append(_to_float(row.get(f"{metric}_mean")) if row else np.nan)
                errs.append(_to_float(row.get(f"{metric}_sd")) if row else np.nan)
            ax.bar(x + offset, means, width=width, yerr=errs, capsize=3, color=DATASET_COLORS[dataset], alpha=0.86, label=dataset)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Completed-pair image fidelity by method")
    _savefig(path, fig)
    return _figure_entry(path, "Mean +/- subject-level SD for SSIM, PSNR, and MAE across completed pairs.", "main_results")


def _plot_baseline_adaptive_deltas(method_rows: list[dict[str, str]], fc_rows: list[dict[str, str]], path: Path) -> dict[str, str]:
    pairs = sorted({int(r["pair_index"]) for r in method_rows if r.get("pair_index")})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    specs = [
        ("mae_mean", "MAE improvement\nbaseline - adaptive", True, method_rows),
        ("ssim_mean", "SSIM improvement\nadaptive - baseline", False, method_rows),
        ("wasserstein_to_true", "FC W1 improvement\nbaseline - adaptive", True, fc_rows),
    ]
    for ax, (metric, ylabel, lower_is_better, rows) in zip(axes, specs):
        x = np.arange(len(pairs))
        width = 0.36
        for dataset, offset in (("real", -width / 2), ("synthetic", width / 2)):
            vals = []
            for pair in pairs:
                base = next((r for r in rows if r.get("dataset") == dataset and int(r.get("pair_index", -1)) == pair and r.get("method") == "baseline_mcica_liao_pca"), {})
                adapt = next((r for r in rows if r.get("dataset") == dataset and int(r.get("pair_index", -1)) == pair and r.get("method") == "adaptive_direct_refine_liao_seed"), {})
                b = _to_float(base.get(metric))
                a = _to_float(adapt.get(metric))
                vals.append((b - a) if lower_is_better and b is not None and a is not None else ((a - b) if b is not None and a is not None else np.nan))
            ax.bar(x + offset, vals, width=width, color=DATASET_COLORS[dataset], alpha=0.86, label=dataset)
        ax.axhline(0, color="black", lw=0.9)
        ax.set_title(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([str(p) for p in pairs])
        ax.set_xlabel("Pair index")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Baseline vs adaptive improvement by completed pair")
    _savefig(path, fig)
    return _figure_entry(path, "Pairwise baseline-to-adaptive differences. Positive values favor adaptive.", "main_results")


def _plot_heatmap(rows: list[dict[str, str]], metric: str, title: str, path: Path) -> dict[str, str]:
    subjects = []
    for row in rows:
        label = f"{row.get('dataset')}:{row.get('subject')}"
        if label not in subjects:
            subjects.append(label)
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in rows)]
    mat = np.full((len(subjects), len(methods)), np.nan)
    for i, label in enumerate(subjects):
        dataset, subject = label.split(":", 1)
        for j, method in enumerate(methods):
            mat[i, j] = _subject_metric(rows, dataset, subject, method, metric) or np.nan
    fig, ax = plt.subplots(figsize=(8.8, max(4.8, len(subjects) * 0.35)))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(subjects)))
    ax.set_yticklabels(subjects, fontsize=8)
    ax.set_title(title)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.82)
    _savefig(path, fig)
    return _figure_entry(path, f"Subject-by-method heatmap for {metric}.", "subject_variability")


def _plot_case_boxplots(case_rows: list[dict[str, str]], path: Path) -> dict[str, str]:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    groups = []
    labels = []
    colors = []
    for dataset in ("real", "synthetic"):
        for method in METHOD_ORDER:
            vals = [_to_float(r.get("mae")) for r in case_rows if r.get("dataset") == dataset and r.get("method") == method]
            vals = [v for v in vals if v is not None]
            groups.append(vals)
            labels.append(f"{dataset[:1].upper()}-{METHOD_SHORT.get(method, method)}")
            colors.append(METHOD_COLORS.get(method, "#111827"))
    bp = axes[0].boxplot(groups, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.58)
    axes[0].set_ylabel("MAE")
    axes[0].set_title("Case-level MAE distributions across all completed time points")
    axes[0].grid(axis="y", alpha=0.25)

    groups = []
    for dataset in ("real", "synthetic"):
        for method in METHOD_ORDER:
            vals = [_to_float(r.get("ssim")) for r in case_rows if r.get("dataset") == dataset and r.get("method") == method]
            groups.append([v for v in vals if v is not None])
    bp = axes[1].boxplot(groups, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.58)
    axes[1].set_ylabel("SSIM")
    axes[1].set_xticks(np.arange(1, len(labels) + 1))
    axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    _savefig(path, fig)
    return _figure_entry(path, "Case-level MAE and SSIM distributions over all analyzed time points.", "case_level")


def _plot_fc_bars(summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in summary)]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(methods))
    width = 0.36
    for dataset, offset in (("real", -width / 2), ("synthetic", width / 2)):
        means, errs = [], []
        for method in methods:
            row = _lookup(summary, dataset, method)
            means.append(_to_float(row.get("wasserstein_to_true_mean")) if row else np.nan)
            errs.append(_to_float(row.get("wasserstein_to_true_sd")) if row else np.nan)
        ax.bar(x + offset, means, width=width, yerr=errs, capsize=3, color=DATASET_COLORS[dataset], alpha=0.86, label=dataset)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right")
    ax.set_ylabel("Wasserstein distance to truth")
    ax.set_title("Functional-connectivity distribution preservation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _savefig(path, fig)
    return _figure_entry(path, "FC Wasserstein distance to clean/truth distribution; lower is closer to truth.", "fc")


def _plot_fc_pair_lines(fc_rows: list[dict[str, str]], path: Path) -> dict[str, str]:
    pairs = sorted({int(r["pair_index"]) for r in fc_rows if r.get("pair_index")})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, dataset in zip(axes, ("real", "synthetic")):
        for method in METHOD_ORDER:
            vals = []
            for pair in pairs:
                row = next((r for r in fc_rows if r.get("dataset") == dataset and r.get("method") == method and int(r.get("pair_index", -1)) == pair), {})
                vals.append(_to_float(row.get("wasserstein_to_true")) or np.nan)
            ax.plot(pairs, vals, marker="o", lw=1.8, color=METHOD_COLORS.get(method, "#111827"), label=METHOD_SHORT.get(method, method))
        ax.set_title(dataset)
        ax.set_xlabel("Pair index")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("FC W1")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("FC distribution distance by completed pair")
    _savefig(path, fig)
    return _figure_entry(path, "Per-pair FC Wasserstein trajectories by method.", "fc")


def _plot_activation_summary(summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in summary)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = [
        ("activation_map_corr_mean", "Whole-map corr."),
        ("activation_map_corr_cluster_mean", "Cluster corr."),
        ("beta_attenuation_mean", "Beta attenuation"),
    ]
    for ax, (metric, ylabel) in zip(axes, metrics):
        x = np.arange(len(methods))
        width = 0.36
        for dataset, offset in (("real", -width / 2), ("synthetic", width / 2)):
            vals, errs = [], []
            for method in methods:
                row = _lookup(summary, dataset, method)
                vals.append(_to_float(row.get(metric)) if row else np.nan)
                errs.append(_to_float(row.get(metric.replace("_mean", "_sd"))) if row else np.nan)
            ax.bar(x + offset, vals, width=width, yerr=errs, capsize=3, color=DATASET_COLORS[dataset], alpha=0.86, label=dataset)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Activation preservation across completed pairs")
    _savefig(path, fig)
    return _figure_entry(path, "Activation whole-map, cluster-level, and beta-retention summaries.", "activation")


def _plot_activation_tradeoff(method_summary: list[dict[str, str]], activation_summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    fig, ax = plt.subplots(figsize=(8, 6))
    for dataset in ("real", "synthetic"):
        for method in METHOD_ORDER:
            mrow = _lookup(method_summary, dataset, method)
            arow = _lookup(activation_summary, dataset, method)
            if not mrow or not arow:
                continue
            x = _to_float(mrow.get("mae_mean"))
            y = _to_float(arow.get("activation_map_corr_cluster_mean"))
            beta = _to_float(arow.get("beta_attenuation_mean")) or 1.0
            if x is None or y is None:
                continue
            marker = "o" if dataset == "real" else "s"
            ax.scatter(x, y, s=260 * max(beta, 0.2), marker=marker, color=METHOD_COLORS.get(method), alpha=0.78, edgecolor="white", linewidth=0.8)
            ax.text(x, y, f" {dataset[0].upper()}-{METHOD_SHORT.get(method, method)}", fontsize=8, va="center")
    ax.set_xlabel("MAE vs clean/truth (lower is better)")
    ax.set_ylabel("Cluster activation correlation (higher is better)")
    ax.set_title("Motion fidelity vs activation preservation")
    ax.grid(alpha=0.25)
    _savefig(path, fig)
    return _figure_entry(path, "Tradeoff plot linking motion fidelity to cluster-level activation preservation.", "activation")


def _plot_false_activation_beta(summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    fig, ax = plt.subplots(figsize=(8, 6))
    for dataset in ("real", "synthetic"):
        for method in METHOD_ORDER:
            row = _lookup(summary, dataset, method)
            x = _to_float(row.get("false_activation_outside_cluster_mean_norm_mean")) if row else None
            y = _to_float(row.get("beta_attenuation_mean")) if row else None
            if x is None or y is None:
                continue
            marker = "o" if dataset == "real" else "s"
            ax.scatter(x, y, s=120, marker=marker, color=METHOD_COLORS.get(method), alpha=0.82, edgecolor="white", linewidth=0.8)
            ax.text(x, y, f" {dataset[0].upper()}-{METHOD_SHORT.get(method, method)}", fontsize=8, va="center")
    ax.axhline(1.0, color="black", lw=0.9, ls="--")
    ax.set_xlabel("False activation outside cluster, normalized")
    ax.set_ylabel("Beta attenuation / retention")
    ax.set_title("Activation attenuation versus off-target activation")
    ax.grid(alpha=0.25)
    _savefig(path, fig)
    return _figure_entry(path, "Activation beta retention plotted against normalized false outside-cluster activation.", "activation")


def _plot_runtime(summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    methods = [m for m in METHOD_ORDER if m != "corrupted_input" and any(r.get("method") == m for r in summary)]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    x = np.arange(len(methods))
    width = 0.36
    for dataset, offset in (("real", -width / 2), ("synthetic", width / 2)):
        vals, errs = [], []
        for method in methods:
            row = _lookup(summary, dataset, method)
            vals.append(_to_float(row.get("runtime_sec_mean")) if row else np.nan)
            errs.append(_to_float(row.get("runtime_sec_sd")) if row else np.nan)
        ax.bar(x + offset, vals, width=width, yerr=errs, capsize=3, color=DATASET_COLORS[dataset], alpha=0.86, label=dataset)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right")
    ax.set_ylabel("Runtime seconds (symlog)")
    ax.set_title("Recorded per-method runtime fields")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _savefig(path, fig)
    return _figure_entry(path, "Recorded runtime summaries. These are reported but not treated as end-to-end deployment budgets.", "runtime")


def _plot_timecourse(case_rows: list[dict[str, str]], metric: str, path: Path) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    for ax, dataset in zip(axes, ("real", "synthetic")):
        for method in METHOD_ORDER:
            by_t: dict[int, list[float]] = defaultdict(list)
            for row in case_rows:
                if row.get("dataset") != dataset or row.get("method") != method:
                    continue
                t = int(float(row.get("time_index", 0)))
                v = _to_float(row.get(metric))
                if v is not None:
                    by_t[t].append(v)
            if not by_t:
                continue
            ts = sorted(by_t)
            vals = [np.mean(by_t[t]) for t in ts]
            ax.plot(ts, vals, lw=1.6, color=METHOD_COLORS.get(method), label=METHOD_SHORT.get(method, method), alpha=0.9)
        ax.set_title(dataset)
        ax.set_xlabel("Time index")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(metric.upper())
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Mean case-level {metric.upper()} over time across completed subjects")
    _savefig(path, fig)
    return _figure_entry(path, f"Mean case-level {metric.upper()} by time index across completed subjects.", "case_level")


def _plot_oracle_gap(method_summary: list[dict[str, str]], fc_summary: list[dict[str, str]], path: Path) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, summary, metric, title in [
        (axes[0], method_summary, "mae", "MAE gap to oracle"),
        (axes[1], fc_summary, "wasserstein_to_true", "FC W1 gap to oracle"),
    ]:
        labels, vals, colors = [], [], []
        for dataset in ("real", "synthetic"):
            oracle = _lookup(summary, dataset, "oracle_inverse_motion")
            o = _to_float(oracle.get(f"{metric}_mean"))
            for method in DEPLOYABLE_METHODS:
                row = _lookup(summary, dataset, method)
                v = _to_float(row.get(f"{metric}_mean"))
                labels.append(f"{dataset[0].upper()}-{METHOD_SHORT[method]}")
                vals.append(v - o if v is not None and o is not None else np.nan)
                colors.append(METHOD_COLORS[method])
        ax.bar(np.arange(len(labels)), vals, color=colors, alpha=0.82)
        ax.axhline(0, color="black", lw=0.9)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Remaining deployable-method gap to non-deployable oracle inverse motion")
    _savefig(path, fig)
    return _figure_entry(path, "Deployable-method gap to the non-deployable oracle inverse-motion comparator.", "main_results")


def _slice_from_4d(path: Path, z: int, t: int) -> np.ndarray:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj[:, :, z, t], dtype=np.float32)
    return np.rot90(data)


def _slice_from_3d(path: Path, z: int) -> np.ndarray:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj[:, :, z], dtype=np.float32)
    return np.rot90(data)


def _best_slice_and_time(results_dir: Path, dataset: str, subject: str) -> tuple[int, int]:
    activation_path = results_dir / dataset / subject / "activation_ground_truth" / f"{subject}_activation_spatial.nii.gz"
    z = 16
    if activation_path.exists():
        arr = np.asanyarray(nib.load(str(activation_path)).dataobj, dtype=np.float32)
        if np.any(np.isfinite(arr)):
            z = int(np.unravel_index(np.nanargmax(np.abs(arr)), arr.shape)[2])
    rows = _read_csv(results_dir / dataset / subject / "metrics" / "case_metrics.csv")
    corrupted = [r for r in rows if r.get("method") == "corrupted_input"]
    if corrupted:
        best = max(corrupted, key=lambda r: _to_float(r.get("mae")) or -np.inf)
        t = int(float(best.get("time_index", 0)))
    else:
        t = 0
    return z, t


def _plot_residual_montage(results_dir: Path, dataset: str, subject: str, pair_index: int, path: Path) -> dict[str, str]:
    z, t = _best_slice_and_time(results_dir, dataset, subject)
    gt_dir = results_dir / dataset / subject / "activation_ground_truth"
    clean_path = gt_dir / f"{subject}_clean_4d.nii.gz"
    paths = [
        ("Clean", clean_path),
        ("Corrupted", results_dir / dataset / subject / "corrected_outputs" / "corrupted_input" / f"{subject}_corrupted_input.nii.gz"),
        ("Baseline", results_dir / dataset / subject / "corrected_outputs" / "baseline_mcica_liao_pca" / f"{subject}_baseline_mcica_liao_pca.nii.gz"),
        ("Flow", results_dir / dataset / subject / "corrected_outputs" / "flow_mcica_liao_pca" / f"{subject}_flow_mcica_liao_pca.nii.gz"),
        ("Adaptive", results_dir / dataset / subject / "corrected_outputs" / "adaptive_direct_refine_liao_seed" / f"{subject}_adaptive_direct_refine_liao_seed.nii.gz"),
        ("Oracle", results_dir / dataset / subject / "corrected_outputs" / "oracle_inverse_motion" / f"{subject}_oracle_inverse_motion.nii.gz"),
    ]
    if not all(p.exists() for _, p in paths):
        return _figure_entry(path, f"Residual montage skipped for {dataset}/{subject}; at least one NIfTI was missing.", "appendix")
    clean = _slice_from_4d(clean_path, z, t)
    images = [(label, _slice_from_4d(p, z, t)) for label, p in paths]
    finite = clean[np.isfinite(clean)]
    vmin, vmax = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
    residuals = [(label, np.abs(img - clean)) for label, img in images]
    rmax = np.percentile(np.concatenate([r[np.isfinite(r)].reshape(-1) for _, r in residuals[1:]]), 99)
    fig, axes = plt.subplots(2, len(images), figsize=(15, 6.2))
    for j, (label, img) in enumerate(images):
        axes[0, j].imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        axes[0, j].set_title(label, fontsize=10)
        axes[0, j].axis("off")
        axes[1, j].imshow(residuals[j][1], cmap="magma", vmin=0, vmax=rmax)
        axes[1, j].set_title("|method-clean|" if j else "zero residual", fontsize=9)
        axes[1, j].axis("off")
    fig.suptitle(f"Pair {pair_index}: {dataset}/{subject} residual montage, z={z}, t={t}")
    _savefig(path, fig)
    return _figure_entry(path, f"Residual montage for pair {pair_index} {dataset}/{subject}: clean, corrupted, deployable methods, and oracle at a high-motion time point.", "per_subject")


def _plot_activation_targets(results_dir: Path, pair: dict[str, str], path: Path) -> dict[str, str]:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for row_i, (dataset, subject_key) in enumerate((("real", "real_subject"), ("synthetic", "synthetic_subject"))):
        subject = pair[subject_key]
        gt_dir = results_dir / dataset / subject / "activation_ground_truth"
        spatial = gt_dir / f"{subject}_activation_spatial.nii.gz"
        cluster = gt_dir / f"{subject}_activation_cluster.nii.gz"
        z, _ = _best_slice_and_time(results_dir, dataset, subject)
        if spatial.exists():
            s = _slice_from_3d(spatial, z)
            axes[row_i, 0].imshow(s, cmap="coolwarm")
            axes[row_i, 0].set_title(f"{dataset} activation spatial")
        if cluster.exists():
            c = _slice_from_3d(cluster, z)
            axes[row_i, 1].imshow(c, cmap="gray")
            axes[row_i, 1].set_title("cluster mask")
        clean = gt_dir / f"{subject}_clean_4d.nii.gz"
        if clean.exists():
            img = _slice_from_4d(clean, z, 0)
            axes[row_i, 2].imshow(img, cmap="gray")
            axes[row_i, 2].set_title("clean frame 0")
        for ax in axes[row_i, :]:
            ax.axis("off")
    fig.suptitle(f"Pair {pair['pair_index']} activation target and anatomy slices")
    _savefig(path, fig)
    return _figure_entry(path, f"Activation target, activation cluster, and clean anatomy slices for completed pair {pair['pair_index']}.", "per_subject")


def _copy_fc_figures(results_dir: Path, pair: dict[str, str], out_dir: Path) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for dataset, subject_key in (("real", "real_subject"), ("synthetic", "synthetic_subject")):
        subject = pair[subject_key]
        src = results_dir / dataset / subject / "figures" / "fc_distribution_exploratory.png"
        if not src.exists():
            continue
        dst = out_dir / f"pair{int(pair['pair_index']):02d}_{dataset}_{subject}_fc_distribution.png"
        shutil.copy2(src, dst)
        entries.append(_figure_entry(dst, f"Per-subject FC distribution diagnostic for pair {pair['pair_index']} {dataset}/{subject}.", "per_subject"))
    return entries


def build_extended_figures(cfg: dict[str, Any]) -> list[dict[str, str]]:
    results_root = Path(cfg["paths"]["results"])
    results_dir = results_root / str(cfg.get("profile", "full"))
    agg = results_root / "aggregated"
    figures_root = Path(cfg["paths"]["figures"])
    extended_dir = figures_root / "extended"
    per_subject_dir = figures_root / "per_subject"
    extended_dir.mkdir(parents=True, exist_ok=True)
    per_subject_dir.mkdir(parents=True, exist_ok=True)

    pair_status = _read_csv(agg / "completed_pair_status.csv")
    complete_pairs = [r for r in pair_status if _to_bool(r.get("complete_pair"))]
    method_summary = _read_csv(agg / "paired_method_summary.csv")
    fc_summary = _read_csv(agg / "paired_fc_summary.csv")
    activation_summary = _read_csv(agg / "paired_activation_summary.csv")
    method_rows = _read_csv(agg / "all_method_summary.csv")
    fc_rows = _read_csv(agg / "all_fc_distribution_summary.csv")
    case_rows = _collect_case_metrics(results_dir, complete_pairs)
    _write_csv(case_rows, agg / "all_case_metrics.csv")

    manifest: list[dict[str, str]] = []
    manifest.append(_plot_completion(pair_status, extended_dir / "F01_completed_pair_status.png"))
    manifest.append(_plot_fidelity_bars(method_summary, extended_dir / "F02_image_fidelity_mean_sd.png"))
    manifest.append(_plot_baseline_adaptive_deltas(method_rows, fc_rows, extended_dir / "F03_baseline_adaptive_pair_deltas.png"))
    manifest.append(_plot_heatmap(method_rows, "mae_mean", "Subject-level MAE by method", extended_dir / "F04_subject_method_mae_heatmap.png"))
    manifest.append(_plot_heatmap(method_rows, "ssim_mean", "Subject-level SSIM by method", extended_dir / "F05_subject_method_ssim_heatmap.png"))
    manifest.append(_plot_case_boxplots(case_rows, extended_dir / "F06_case_metric_distributions.png"))
    manifest.append(_plot_fc_bars(fc_summary, extended_dir / "F07_fc_wasserstein_mean_sd.png"))
    manifest.append(_plot_fc_pair_lines(fc_rows, extended_dir / "F08_fc_wasserstein_by_pair.png"))
    manifest.append(_plot_activation_summary(activation_summary, extended_dir / "F09_activation_preservation_summary.png"))
    manifest.append(_plot_activation_tradeoff(method_summary, activation_summary, extended_dir / "F10_motion_fidelity_vs_activation_preservation.png"))
    manifest.append(_plot_false_activation_beta(activation_summary, extended_dir / "F11_beta_vs_false_activation.png"))
    manifest.append(_plot_runtime(method_summary, extended_dir / "F12_runtime_summary.png"))
    manifest.append(_plot_timecourse(case_rows, "mae", extended_dir / "F13_timecourse_mae_mean.png"))
    manifest.append(_plot_timecourse(case_rows, "ssim", extended_dir / "F14_timecourse_ssim_mean.png"))
    manifest.append(_plot_oracle_gap(method_summary, fc_summary, extended_dir / "F15_oracle_gap.png"))

    for pair in complete_pairs:
        manifest.extend(_copy_fc_figures(results_dir, pair, per_subject_dir))
        manifest.append(_plot_activation_targets(results_dir, pair, per_subject_dir / f"pair{int(pair['pair_index']):02d}_activation_targets.png"))
        for dataset, subject_key in (("real", "real_subject"), ("synthetic", "synthetic_subject")):
            subject = pair[subject_key]
            manifest.append(
                _plot_residual_montage(
                    results_dir,
                    dataset,
                    subject,
                    int(pair["pair_index"]),
                    per_subject_dir / f"pair{int(pair['pair_index']):02d}_{dataset}_{subject}_residual_montage.png",
                )
            )

    manifest_path = figures_root / "extended_figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_csv(manifest, figures_root / "extended_figure_manifest.csv")
    return manifest


def main() -> None:
    cfg = load_config(ROOT / "Codes/config/step5_config.yaml", profile="full")
    manifest = build_extended_figures(cfg)
    print(f"Extended Step5 figures written: {len(manifest)}")


if __name__ == "__main__":
    main()
