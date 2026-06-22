#!/usr/bin/env python3
"""Aggregate Step5 per-subject results into paired, report-ready outputs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

METHOD_SHORT = {
    "corrupted_input": "Corrupted",
    "baseline_mcica_liao_pca": "Baseline",
    "flow_mcica_liao_pca": "Flow",
    "adaptive_direct_refine_liao_seed": "Adaptive",
    "oracle_inverse_motion": "Oracle",
}

METHOD_DISPLAY = {
    "corrupted_input": "Corrupted input",
    "baseline_mcica_liao_pca": "Baseline MCICA (Liao PCA/eigenbasis)",
    "flow_mcica_liao_pca": "Flow MCICA (Liao PCA/eigenbasis)",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct Refine (Liao seed)",
    "oracle_inverse_motion": "Oracle inverse motion (non-deployable)",
}

METHOD_SUMMARY_METRICS = {
    "ssim": "ssim_mean",
    "psnr": "psnr_mean",
    "mae": "mae_mean",
    "mse": "mse_mean",
    "activation_map_corr": "activation_map_corr_mean",
    "beta_attenuation": "beta_attenuation_mean",
    "runtime_sec": "runtime_sec_mean",
}

FC_METRICS = {
    "wasserstein_to_true": "wasserstein_to_true",
    "fc_mean": "fc_mean",
    "fc_median": "fc_median",
    "fc_std": "fc_std",
    "mean_abs_fc": "mean_abs_fc",
}

ACTIVATION_METRICS = {
    "activation_map_corr": "activation_map_corr",
    "activation_map_corr_cluster": "activation_map_corr_cluster",
    "activation_map_corr_dilated": "activation_map_corr_dilated",
    "beta_attenuation": "beta_attenuation",
    "activation_centroid_error": "activation_centroid_error",
    "false_activation_outside_cluster_mean_norm": "false_activation_outside_cluster_mean_norm",
    "temporal_corr_centroid": "temporal_corr_centroid",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(rows: list[dict[str, Any]], path: Path, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        if rows:
            w.writerows(rows)


def _to_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _method_sort(method: str) -> int:
    try:
        return METHOD_ORDER.index(method)
    except ValueError:
        return len(METHOD_ORDER)


def _profile_results_dir(cfg: dict[str, Any], results_root: Path) -> Path:
    profile = str(cfg.get("profile", "full"))
    if profile in ("smoke", "full"):
        return results_root / profile
    return results_root


def _subject_metric_path(results_dir: Path, dataset: str, subject: str, name: str) -> Path:
    return results_dir / dataset / subject / "metrics" / name


def _paired_subjects(cfg: dict[str, Any], results_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    real_subjects = list(cfg.get("active_real_subjects") or cfg["datasets"]["real"]["subjects"])
    synthetic_subjects = list(cfg.get("active_synthetic_subjects") or cfg["datasets"]["synthetic"]["subjects"])
    rows: list[dict[str, Any]] = []
    complete: list[dict[str, Any]] = []
    n_pairs = min(len(real_subjects), len(synthetic_subjects))
    for i in range(n_pairs):
        pair_index = i + 1
        real_subject = real_subjects[i]
        synthetic_subject = synthetic_subjects[i]
        real_method = _subject_metric_path(results_dir, "real", real_subject, "method_summary.csv")
        synthetic_method = _subject_metric_path(results_dir, "synthetic", synthetic_subject, "method_summary.csv")
        real_complete = real_method.exists() and bool(_read_csv(real_method))
        synthetic_complete = synthetic_method.exists() and bool(_read_csv(synthetic_method))
        is_complete = bool(real_complete and synthetic_complete)
        row = {
            "pair_index": pair_index,
            "real_subject": real_subject,
            "synthetic_subject": synthetic_subject,
            "real_method_summary_exists": real_complete,
            "synthetic_method_summary_exists": synthetic_complete,
            "complete_pair": is_complete,
            "status": "complete" if is_complete else "excluded_incomplete_pair",
        }
        rows.append(row)
        if is_complete:
            complete.append(row)
    return complete, rows


def _all_available_rows(results_dir: Path, metric_name: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for dataset in ("real", "synthetic"):
        ds_dir = results_dir / dataset
        if not ds_dir.exists():
            continue
        for sub_dir in sorted(ds_dir.iterdir()):
            if not sub_dir.is_dir():
                continue
            for row in _read_csv(sub_dir / "metrics" / metric_name):
                r = dict(row)
                r.setdefault("dataset", dataset)
                r.setdefault("subject", sub_dir.name)
                out.append(r)
    return out


def _paired_metric_rows(
    results_dir: Path,
    complete_pairs: list[dict[str, Any]],
    metric_name: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pair in complete_pairs:
        pair_index = int(pair["pair_index"])
        for dataset, subject_key in (("real", "real_subject"), ("synthetic", "synthetic_subject")):
            subject = str(pair[subject_key])
            for row in _read_csv(_subject_metric_path(results_dir, dataset, subject, metric_name)):
                r = dict(row)
                r["pair_index"] = pair_index
                r["paired_real_subject"] = pair["real_subject"]
                r["paired_synthetic_subject"] = pair["synthetic_subject"]
                r.setdefault("dataset", dataset)
                r.setdefault("subject", subject)
                out.append(r)
    return out


def _paired_sweep_rows(results_dir: Path, complete_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for pair in complete_pairs:
        pair_index = int(pair["pair_index"])
        for dataset, subject_key in (("real", "real_subject"), ("synthetic", "synthetic_subject")):
            subject = str(pair[subject_key])
            sub_dir = results_dir / dataset / subject
            for sweep_file in sorted(sub_dir.rglob("sweep_metrics.csv")):
                for row in _read_csv(sweep_file):
                    r = dict(row)
                    r["pair_index"] = pair_index
                    r.setdefault("dataset", dataset)
                    r.setdefault("subject", subject)
                    r["sweep_path"] = str(sweep_file.relative_to(results_dir))
                    out.append(r)
    return out


def _summarize(
    rows: list[dict[str, Any]],
    metrics: dict[str, str],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        method = str(row.get("method", ""))
        dataset = str(row.get("dataset", ""))
        if method and dataset:
            groups[(dataset, method)].append(row)

    out: list[dict[str, Any]] = []
    for (dataset, method), group in sorted(groups.items(), key=lambda kv: (kv[0][0], _method_sort(kv[0][1]))):
        subjects = sorted({str(r.get("subject", "")) for r in group if r.get("subject")})
        pair_indices = sorted({_to_int(r.get("pair_index")) for r in group if _to_int(r.get("pair_index")) is not None})
        display_name = next((str(r.get("display_name")) for r in group if r.get("display_name")), METHOD_DISPLAY.get(method, method))
        summary: dict[str, Any] = {
            "dataset": dataset,
            "method": method,
            "display_name": display_name,
            "method_short": METHOD_SHORT.get(method, method),
            "n_subjects": len(subjects),
            "n_rows": len(group),
            "pair_indices": ",".join(str(i) for i in pair_indices),
            "subjects": ",".join(subjects),
        }
        n_cases = [_to_int(r.get("n_cases")) for r in group]
        n_cases = [v for v in n_cases if v is not None]
        if n_cases:
            summary["n_cases_total"] = int(np.sum(n_cases))
            summary["n_cases_per_subject_mean"] = float(np.mean(n_cases))
        n_pairs = [_to_int(r.get("n_pairs")) for r in group]
        n_pairs = [v for v in n_pairs if v is not None]
        if n_pairs:
            summary["n_pairs_per_subject_mean"] = float(np.mean(n_pairs))
        for label, key in metrics.items():
            vals = [_to_float(r.get(key)) for r in group]
            vals = [v for v in vals if v is not None]
            if vals:
                summary[f"{label}_mean"] = float(np.mean(vals))
                summary[f"{label}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(summary)
    return out


def _lookup(summary: list[dict[str, Any]], dataset: str, method: str) -> dict[str, Any]:
    return next((r for r in summary if r.get("dataset") == dataset and r.get("method") == method), {})


def _plot_method_comparison(method_summary: list[dict[str, Any]], figures_root: Path) -> None:
    if not method_summary:
        return
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in method_summary)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric, ylabel in zip(axes, ("ssim_mean", "psnr_mean", "mae_mean"), ("SSIM", "PSNR", "MAE")):
        x = np.arange(len(methods))
        for dataset, color, offset in (("real", "#2563eb", -0.2), ("synthetic", "#dc2626", 0.2)):
            vals = []
            for method in methods:
                row = _lookup(method_summary, dataset, method)
                vals.append(_to_float(row.get(metric)) if row else np.nan)
            ax.bar(x + offset, vals, width=0.36, color=color, label=dataset, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Step5 balanced completed-pair method comparison")
    fig.tight_layout()
    figures_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_root / "paired_method_comparison.png", dpi=220)
    plt.close(fig)


def _plot_fc_summary(fc_summary: list[dict[str, Any]], figures_root: Path) -> None:
    if not fc_summary:
        return
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in fc_summary)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(methods))
    for dataset, color, offset in (("real", "#2563eb", -0.2), ("synthetic", "#dc2626", 0.2)):
        vals = []
        errs = []
        for method in methods:
            row = _lookup(fc_summary, dataset, method)
            vals.append(_to_float(row.get("wasserstein_to_true_mean")) if row else np.nan)
            errs.append(_to_float(row.get("wasserstein_to_true_sd")) if row else np.nan)
        ax.bar(x + offset, vals, width=0.36, yerr=errs, color=color, alpha=0.88, capsize=3, label=dataset)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("FC Wasserstein distance to clean truth")
    ax.set_title("Functional-connectivity preservation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    figures_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_root / "fc_wasserstein_balanced.png", dpi=220)
    plt.close(fig)


def _plot_activation_summary(activation_summary: list[dict[str, Any]], figures_root: Path) -> None:
    if not activation_summary:
        return
    methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in activation_summary)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metric, ylabel in zip(
        axes,
        ("activation_map_corr_cluster_mean", "beta_attenuation_mean"),
        ("Cluster activation corr.", "Beta attenuation"),
    ):
        x = np.arange(len(methods))
        for dataset, color, offset in (("real", "#2563eb", -0.2), ("synthetic", "#dc2626", 0.2)):
            vals = []
            errs = []
            for method in methods:
                row = _lookup(activation_summary, dataset, method)
                vals.append(_to_float(row.get(metric)) if row else np.nan)
                errs.append(_to_float(row.get(metric.replace("_mean", "_sd"))) if row else np.nan)
            ax.bar(x + offset, vals, width=0.36, yerr=errs, color=color, alpha=0.88, capsize=3, label=dataset)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_SHORT.get(m, m) for m in methods], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Activation preservation")
    fig.tight_layout()
    figures_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_root / "activation_preservation_balanced.png", dpi=220)
    plt.close(fig)


def aggregate(cfg: dict[str, Any], results_root: Path, figures_root: Path) -> None:
    results_dir = _profile_results_dir(cfg, results_root)
    agg_dir = results_root / "aggregated"
    complete_pairs, pair_status = _paired_subjects(cfg, results_dir)

    paired_summary = _paired_metric_rows(results_dir, complete_pairs, "method_summary.csv")
    paired_fc = _paired_metric_rows(results_dir, complete_pairs, "fc_distribution_summary.csv")
    paired_activation = _paired_metric_rows(results_dir, complete_pairs, "activation_preservation_summary.csv")
    paired_sweep = _paired_sweep_rows(results_dir, complete_pairs)

    method_summary = _summarize(paired_summary, METHOD_SUMMARY_METRICS)
    fc_summary = _summarize(paired_fc, FC_METRICS)
    activation_summary = _summarize(paired_activation, ACTIVATION_METRICS)

    _write_csv(pair_status, agg_dir / "completed_pair_status.csv", [
        "pair_index",
        "real_subject",
        "synthetic_subject",
        "real_method_summary_exists",
        "synthetic_method_summary_exists",
        "complete_pair",
        "status",
    ])
    _write_csv([r for r in pair_status if r["complete_pair"]], agg_dir / "completed_pairs.csv", [
        "pair_index",
        "real_subject",
        "synthetic_subject",
        "real_method_summary_exists",
        "synthetic_method_summary_exists",
        "complete_pair",
        "status",
    ])
    _write_csv([r for r in pair_status if not r["complete_pair"]], agg_dir / "excluded_pairs.csv", [
        "pair_index",
        "real_subject",
        "synthetic_subject",
        "real_method_summary_exists",
        "synthetic_method_summary_exists",
        "complete_pair",
        "status",
    ])

    _write_csv(_all_available_rows(results_dir, "method_summary.csv"), agg_dir / "all_available_method_summary.csv")
    _write_csv(_all_available_rows(results_dir, "fc_distribution_summary.csv"), agg_dir / "all_available_fc_distribution_summary.csv")
    _write_csv(paired_summary, agg_dir / "all_method_summary.csv")
    _write_csv(paired_fc, agg_dir / "all_fc_distribution_summary.csv")
    _write_csv(paired_activation, agg_dir / "all_activation_preservation_summary.csv")
    _write_csv(paired_sweep, agg_dir / "all_sweep_metrics.csv", [
        "dataset",
        "subject",
        "pair_index",
        "pool_size",
        "pca_k_used",
        "deployable_mcica_mae",
        "lms_oracle_mae",
        "deployable_mcica_status",
        "sweep_path",
    ])
    _write_csv(method_summary, agg_dir / "paired_method_summary.csv")
    _write_csv(fc_summary, agg_dir / "paired_fc_summary.csv")
    _write_csv(activation_summary, agg_dir / "paired_activation_summary.csv")

    _plot_method_comparison(method_summary, figures_root)
    _plot_fc_summary(fc_summary, figures_root)
    _plot_activation_summary(activation_summary, figures_root)

    (agg_dir / "aggregate_meta.json").write_text(
        json.dumps({
            "profile": cfg.get("profile"),
            "results_dir": str(results_dir),
            "pairing_rule": "configured subject order; pair retained only when both method_summary.csv files exist and are non-empty",
            "n_configured_pairs": len(pair_status),
            "n_completed_pairs": len(complete_pairs),
            "completed_pairs": complete_pairs,
            "excluded_pairs": [r for r in pair_status if not r["complete_pair"]],
            "n_method_rows": len(paired_summary),
            "n_fc_rows": len(paired_fc),
            "n_activation_rows": len(paired_activation),
            "n_sweep_rows": len(paired_sweep),
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "Codes/config/step5_config.yaml"))
    p.add_argument("--profile", default="full")
    args = p.parse_args()
    cfg = load_config(args.config, profile=args.profile)
    aggregate(cfg, Path(cfg["paths"]["results"]), Path(cfg["paths"]["figures"]))


if __name__ == "__main__":
    main()
