from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wasserstein_distance

from dynamic_motion_utils import PARAM_COLUMNS

METHOD_DISPLAY = {
    "truth": "Truth",
    "corrupted_input": "Corrupted",
    "oracle_inverse_motion": "Oracle / cubic floor",
    "baseline_mcica_liao_pca": "Baseline MCICA",
    "flow_mcica_liao_pca": "Flow MCICA",
    "adaptive_direct_refine_liao_seed": "Adaptive Direct Refine",
    "lambda0_control_direct_seed": "lambda=0 control",
    "adaptive_dynamic_mcica_A_fixed_weight": "A fixed weights",
    "adaptive_dynamic_mcica_B_confidence_adaptive": "B adaptive weights",
    "adaptive_dynamic_mcica_C_candidate_pool": "C MCICA candidate",
}


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def compute_image_metrics(
    corrected: dict[str, np.ndarray],
    truth_4d: np.ndarray,
    mask: np.ndarray,
    subject: str,
    time_indices: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from mcica.metrics import mse, psnr, ssim_3d

    truth = np.asarray(truth_4d, dtype=np.float32)
    mm = np.asarray(mask, dtype=bool)
    case_rows: list[dict[str, Any]] = []
    for method, vol4d in corrected.items():
        arr = np.asarray(vol4d, dtype=np.float32)
        for i in range(arr.shape[0]):
            row = {
                "subject": subject,
                "time_index": int(time_indices[i]),
                "case_index": int(i),
                "method": method,
                "display_name": METHOD_DISPLAY.get(method, method),
                "mae": float(np.mean(np.abs(arr[i][mm] - truth[i][mm]))),
                "mse": mse(truth[i], arr[i], mask=mm, strict=True),
                "psnr": psnr(truth[i], arr[i], mask=mm, strict=True),
                "ssim": ssim_3d(truth[i], arr[i], mask=mm, strict=True),
            }
            case_rows.append(row)

    summary_rows: list[dict[str, Any]] = []
    for method in corrected:
        rows = [r for r in case_rows if r["method"] == method]
        row: dict[str, Any] = {
            "subject": subject,
            "method": method,
            "display_name": METHOD_DISPLAY.get(method, method),
            "n_cases": len(rows),
        }
        for key in ("mae", "mse", "psnr", "ssim"):
            vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
            row[f"{key}_mean"] = float(np.mean(vals)) if vals.size else None
            row[f"{key}_std"] = float(np.std(vals)) if vals.size else None
        summary_rows.append(row)
    return case_rows, summary_rows


def add_activation_metrics(
    case_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    corrected: dict[str, np.ndarray],
    clean_4d: np.ndarray,
    activation_4d: np.ndarray,
    h: np.ndarray,
    mask: np.ndarray,
    activation_cluster: np.ndarray,
    subject: str,
) -> list[dict[str, Any]]:
    from mcica.activation_metrics import activation_preservation_metrics

    activation_rows: list[dict[str, Any]] = []
    by_method = {r["method"]: r for r in summary_rows}
    for method, vol in corrected.items():
        metrics = activation_preservation_metrics(
            np.asarray(vol, dtype=np.float32),
            np.asarray(clean_4d, dtype=np.float32),
            np.asarray(activation_4d, dtype=np.float32),
            np.asarray(h, dtype=np.float32),
            np.asarray(mask, dtype=bool),
            np.asarray(activation_cluster, dtype=bool),
        )
        row = {"subject": subject, "method": method, "display_name": METHOD_DISPLAY.get(method, method), **metrics}
        activation_rows.append(row)
        if method in by_method:
            by_method[method].update(metrics)
        for case in case_rows:
            if case["method"] == method:
                case.update(metrics)
    return activation_rows


def compute_fc_summary_and_plot(
    corrected: dict[str, np.ndarray],
    truth_4d: np.ndarray,
    mask: np.ndarray,
    subject: str,
    fig_path: Path,
    *,
    rng: np.random.Generator,
    voxel_sample: int = 1500,
    pair_sample: int = 50000,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    mm = np.asarray(mask, dtype=bool)
    idx = np.flatnonzero(mm.reshape(-1))
    keep = rng.choice(idx, size=min(int(voxel_sample), idx.size), replace=False)
    max_pairs = keep.size * (keep.size - 1) // 2
    n_pairs = min(int(pair_sample), int(max_pairs))
    pair_i = rng.integers(0, keep.size, size=n_pairs)
    pair_j = rng.integers(0, keep.size, size=n_pairs)
    ok = pair_i != pair_j
    pair_i, pair_j = pair_i[ok], pair_j[ok]

    def fc(vol4d: np.ndarray) -> np.ndarray:
        arr = np.asarray(vol4d, dtype=np.float32)
        flat = arr.reshape(arr.shape[0], -1)[:, keep].astype(np.float64)
        flat -= np.mean(flat, axis=0, keepdims=True)
        den = np.sqrt(np.sum(flat * flat, axis=0)) + 1e-12
        z = flat / den[None, :]
        return np.sum(z[:, pair_i] * z[:, pair_j], axis=0).astype(np.float32)

    values: dict[str, np.ndarray] = {"truth": fc(truth_4d)}
    for method, vol in corrected.items():
        values[method] = fc(vol)

    rows: list[dict[str, Any]] = []
    truth_vals = values["truth"]
    for method, vals in values.items():
        q = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99])
        rows.append(
            {
                "subject": subject,
                "method": method,
                "display_name": METHOD_DISPLAY.get(method, method),
                "n_timepoints": int(np.asarray(truth_4d).shape[0]),
                "n_voxels_sampled": int(keep.size),
                "n_pairs": int(vals.size),
                "fc_mean": float(np.mean(vals)),
                "fc_std": float(np.std(vals)),
                "fc_median": float(q[3]),
                "mean_abs_fc": float(np.mean(np.abs(vals))),
                "wasserstein_to_true": float(wasserstein_distance(truth_vals, vals)),
            }
        )

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharex=True)
    x = np.linspace(-1.0, 1.0, 400)
    truth_vals = values["truth"]
    try:
        from scipy.stats import gaussian_kde

        truth_kde = gaussian_kde(truth_vals)
        axes[0].plot(x, truth_kde(x), lw=2.2, color="#111827")
        axes[0].fill_between(x, truth_kde(x), color="#111827", alpha=0.12)
    except Exception:
        axes[0].hist(truth_vals, bins=120, range=(-1, 1), density=True, color="#111827", alpha=0.22)
    axes[0].set_title("Truth FC distribution")
    axes[0].set_xlabel("Voxel-pair FC r")
    axes[0].set_ylabel("Density")
    axes[0].grid(alpha=0.25)

    for method in ["truth", "corrupted_input", "baseline_mcica_liao_pca", "flow_mcica_liao_pca", "adaptive_direct_refine_liao_seed",
                   "lambda0_control_direct_seed", "adaptive_dynamic_mcica_A_fixed_weight",
                   "adaptive_dynamic_mcica_B_confidence_adaptive", "adaptive_dynamic_mcica_C_candidate_pool",
                   "oracle_inverse_motion"]:
        if method == "truth" or method not in values:
            continue
        vals = values[method]
        try:
            from scipy.stats import gaussian_kde

            kde = gaussian_kde(vals)
            axes[1].plot(x, kde(x), lw=1.8, label=METHOD_DISPLAY.get(method, method))
        except Exception:
            axes[1].hist(vals, bins=120, range=(-1, 1), density=True, histtype="step", lw=1.5, label=METHOD_DISPLAY.get(method, method))
    axes[1].set_title("Method FC distributions")
    axes[1].set_xlabel("Voxel-pair FC r")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle("Step7 one-subject FC distribution comparison")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    return rows, values


def plot_metrics_bar(summary_rows: list[dict[str, Any]], fc_rows: list[dict[str, Any]], fig_path: Path) -> None:
    methods = [
        "corrupted_input",
        "baseline_mcica_liao_pca",
        "flow_mcica_liao_pca",
        "adaptive_direct_refine_liao_seed",
        "lambda0_control_direct_seed",
        "adaptive_dynamic_mcica_A_fixed_weight",
        "adaptive_dynamic_mcica_B_confidence_adaptive",
        "adaptive_dynamic_mcica_C_candidate_pool",
        "oracle_inverse_motion",
    ]
    summary = {r["method"]: r for r in summary_rows}
    fc = {r["method"]: r for r in fc_rows}
    methods = [m for m in methods if m in summary]
    labels = [METHOD_DISPLAY.get(m, m) for m in methods]
    colors = ["#6b7280", "#8b5cf6", "#7c3aed", "#0f766e", "#2563eb", "#d97706", "#dc2626", "#7c3aed", "#111827"][: len(methods)]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.5))
    panels = [
        ("mae_mean", "MAE", "lower"),
        ("ssim_mean", "SSIM", "higher"),
        ("psnr_mean", "PSNR", "higher"),
        ("wasserstein_to_true", "FC W1 to truth", "lower"),
    ]
    cubic = summary.get("oracle_inverse_motion", {})
    direct = summary.get("adaptive_direct_refine_liao_seed", {})
    direct_fc = fc.get("adaptive_direct_refine_liao_seed", {})
    cubic_fc = fc.get("oracle_inverse_motion", {})
    for ax, (key, title, _) in zip(axes.ravel(), panels):
        vals = []
        for m in methods:
            source = fc if key == "wasserstein_to_true" else summary
            vals.append(float(source.get(m, {}).get(key, np.nan)))
        ax.bar(np.arange(len(methods)), vals, color=colors)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        if key == "wasserstein_to_true":
            if cubic_fc:
                ax.axhline(float(cubic_fc.get(key, np.nan)), color="#111827", lw=1.2, ls="--", label="cubic/oracle")
            if direct_fc:
                ax.axhline(float(direct_fc.get(key, np.nan)), color="#0f766e", lw=1.2, ls=":", label="direct")
        else:
            if cubic:
                ax.axhline(float(cubic.get(key, np.nan)), color="#111827", lw=1.2, ls="--", label="cubic/oracle")
            if direct:
                ax.axhline(float(direct.get(key, np.nan)), color="#0f766e", lw=1.2, ls=":", label="direct")
        ax.legend(fontsize=7)
    fig.suptitle("Step7 dynamic MCICA feasibility metrics (one synthetic subject)", y=0.995)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def plot_residual_montage(
    corrected: dict[str, np.ndarray],
    truth_4d: np.ndarray,
    high_motion_index: int,
    fig_path: Path,
) -> None:
    order = [
        "corrupted_input",
        "baseline_mcica_liao_pca",
        "flow_mcica_liao_pca",
        "adaptive_direct_refine_liao_seed",
        "lambda0_control_direct_seed",
        "adaptive_dynamic_mcica_A_fixed_weight",
        "adaptive_dynamic_mcica_B_confidence_adaptive",
        "adaptive_dynamic_mcica_C_candidate_pool",
        "oracle_inverse_motion",
    ]
    methods = [m for m in order if m in corrected]
    truth = np.asarray(truth_4d, dtype=np.float32)[int(high_motion_index)]
    z = int(truth.shape[2] // 2)
    imgs = [truth[:, :, z]] + [np.asarray(corrected[m], dtype=np.float32)[int(high_motion_index), :, :, z] for m in methods]
    finite = np.concatenate([x[np.isfinite(x)].reshape(-1) for x in imgs])
    vmin, vmax = np.percentile(finite, [1, 99])
    residual_max = np.percentile(np.abs(np.concatenate([(img - imgs[0]).reshape(-1) for img in imgs[1:]])), 99)
    residual_max = max(float(residual_max), 1e-6)

    fig, axes = plt.subplots(2, len(imgs), figsize=(2.25 * len(imgs), 5.0))
    labels = ["Truth"] + [METHOD_DISPLAY.get(m, m) for m in methods]
    for j, img in enumerate(imgs):
        axes[0, j].imshow(np.rot90(img), cmap="gray", vmin=vmin, vmax=vmax)
        axes[0, j].set_title(labels[j], fontsize=8)
        axes[0, j].axis("off")
        if j == 0:
            axes[1, j].imshow(np.zeros_like(img), cmap="magma", vmin=0.0, vmax=residual_max)
            axes[1, j].set_title("|residual|", fontsize=8)
        else:
            axes[1, j].imshow(np.rot90(np.abs(img - imgs[0])), cmap="magma", vmin=0.0, vmax=residual_max)
            axes[1, j].set_title("|method-truth|", fontsize=8)
        axes[1, j].axis("off")
    fig.suptitle(f"High-motion frame residual montage (subset index {int(high_motion_index)})")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def plot_trajectories(trajectory_rows: list[dict[str, Any]], fig_path: Path) -> None:
    methods = [
        "true_inverse_motion",
        "direct_seed",
        "mcica_candidate_seed",
        "adaptive_dynamic_mcica_A_fixed_weight",
        "adaptive_dynamic_mcica_B_confidence_adaptive",
        "adaptive_dynamic_mcica_C_candidate_pool",
    ]
    labels = {
        "true_inverse_motion": "true inverse",
        "direct_seed": "direct seed",
        "mcica_candidate_seed": "C seed",
    }
    rows_by_method = {m: [r for r in trajectory_rows if r["method"] == m] for m in methods}
    fig, axes = plt.subplots(3, 2, figsize=(13.0, 9.0), sharex=True)
    for ax, col in zip(axes.ravel(), PARAM_COLUMNS):
        for method in methods:
            rows = rows_by_method.get(method, [])
            if not rows:
                continue
            rows = sorted(rows, key=lambda r: int(r["case_index"]))
            x = [int(r["time_index"]) for r in rows]
            y = [float(r[col]) for r in rows]
            style = "--" if method in {"true_inverse_motion", "direct_seed", "mcica_candidate_seed"} else "-"
            lw = 1.2 if style == "--" else 1.8
            ax.plot(x, y, style, lw=lw, label=labels.get(method, METHOD_DISPLAY.get(method, method)))
        ax.set_title(col)
        ax.grid(alpha=0.25)
    axes[-1, 0].set_xlabel("Original time index")
    axes[-1, 1].set_xlabel("Original time index")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Step7 seed vs dynamic motion trajectories")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def plot_b_lambdas(trajectory_rows: list[dict[str, Any]], fig_path: Path) -> None:
    rows = [r for r in trajectory_rows if r["method"] == "adaptive_dynamic_mcica_B_confidence_adaptive"]
    rows = sorted(rows, key=lambda r: int(r["case_index"]))
    if not rows:
        return
    x = [int(r["time_index"]) for r in rows]
    lv = [float(r.get("lambda_velocity", np.nan)) for r in rows]
    la = [float(r.get("lambda_acceleration", np.nan)) for r in rows]
    qn = [float(r.get("q_normalized", np.nan)) for r in rows]
    fig, ax1 = plt.subplots(figsize=(11.0, 5.4))
    ax1.plot(x, lv, lw=2.0, label="lambda velocity", color="#dc2626")
    ax1.plot(x, la, lw=2.0, label="lambda acceleration", color="#2563eb")
    ax1.set_xlabel("Original time index")
    ax1.set_ylabel("lambda")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(x, qn, lw=1.5, ls="--", label="q normalized", color="#6b7280")
    ax2.set_ylabel("normalized seed badness")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, fontsize=8)
    fig.suptitle("Method B deterministic confidence-adaptive weights")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def plot_reference_loss(trajectory_rows: list[dict[str, Any]], fig_path: Path) -> None:
    methods = [
        "direct_seed",
        "mcica_candidate_seed",
        "adaptive_dynamic_mcica_A_fixed_weight",
        "adaptive_dynamic_mcica_B_confidence_adaptive",
        "adaptive_dynamic_mcica_C_candidate_pool",
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    for method in methods:
        rows = [r for r in trajectory_rows if r["method"] == method]
        rows = sorted(rows, key=lambda r: int(r["case_index"]))
        if not rows:
            continue
        ax.plot(
            [int(r["time_index"]) for r in rows],
            [float(r["ref_loss"]) for r in rows],
            lw=1.8,
            label=METHOD_DISPLAY.get(method, method),
        )
    ax.set_xlabel("Original time index")
    ax.set_ylabel("Normalized masked L_ref")
    ax.set_title("Reference loss over time")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
