from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _top_rel_indices(values: np.ndarray, candidates: np.ndarray, n: int) -> np.ndarray:
    if candidates.size == 0:
        return np.asarray([], dtype=int)
    vals = values[candidates]
    order = np.argsort(vals)[-min(int(n), candidates.size) :]
    return candidates[order]


def _marginal_percentile_trim_mask(
    x: np.ndarray,
    y: np.ndarray,
    pct_low: float = 5.0,
    pct_high: float = 95.0,
) -> np.ndarray:
    """Keep scatter points whose *x* and *y* each lie inside [pct_low, pct_high] percentiles."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n < 3:
        return np.ones(n, dtype=bool)
    x_lo, x_hi = np.percentile(x, [pct_low, pct_high])
    y_lo, y_hi = np.percentile(y, [pct_low, pct_high])
    m = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)
    if not np.any(m):
        return np.ones(n, dtype=bool)
    return m


# Upper bound on clean-variance x-axis for outside-cluster corrected-vs-clean PNG/PDF.
_OUTSIDE_CORRECTED_VS_CLEAN_XMAX = 5000.0


def _trim_outside_corrected_vs_clean_xy(
    x: np.ndarray,
    y: np.ndarray,
    clean_x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse marginal trim, retain clean variance <= cap, then tighter marginal trim (fewer outliers)."""

    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size == 0:
        return xa, ya
    kb = _marginal_percentile_trim_mask(xa, ya, 5.0, 95.0)
    xc, ym = xa[kb], ya[kb]
    if xc.size == 0:
        return xc, ym
    in_rng = xc <= float(clean_x_max)
    xc, ym = xc[in_rng], ym[in_rng]
    if xc.size >= 12:
        k2 = _marginal_percentile_trim_mask(xc, ym, 10.0, 90.0)
        xc, ym = xc[k2], ym[k2]
    elif xc.size >= 6:
        k2 = _marginal_percentile_trim_mask(xc, ym, 5.0, 95.0)
        xc, ym = xc[k2], ym[k2]
    return xc, ym


def _outside_cluster_variance_sample(
    corrupted_4d: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Masked brain voxels outside the activation cluster: indices and corrupted temporal variance.

    Returns ``(flat_brain, plot_rel, var_corrupted_all)`` where ``plot_rel`` indexes into the
    masked-voxel array (length ``flat_brain.size``), or ``None`` if there are no outside-cluster voxels.
    """
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    cl = (np.asarray(cluster_mask, dtype=bool).reshape(-1)) & mm
    corr = np.asarray(corrupted_4d, dtype=np.float32).reshape(corrupted_4d.shape[0], -1)
    flat_brain = np.flatnonzero(mm)
    var_corrupted_all = np.var(corr[:, flat_brain], axis=0)
    inside_all = cl[flat_brain]
    outside_rel = np.flatnonzero(~inside_all)
    if outside_rel.size == 0:
        return None
    plot_rel = np.unique(
        np.concatenate(
            [
                _top_rel_indices(var_corrupted_all, outside_rel, top_n),
                _top_rel_indices(var_corrupted_all, outside_rel, max(40, top_n)),
            ]
        )
    )
    return flat_brain, plot_rel, var_corrupted_all


def variance_scatter_summary(
    corrupted_4d: np.ndarray,
    corrected_by_method: Dict[str, np.ndarray],
    mask: np.ndarray,
    cluster_mask: np.ndarray,
    out_csv: str | Path,
    out_fig: str | Path,
    out_case_study_fig: str | Path | None = None,
    top_n: int = 100,
) -> list[dict]:
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    cl = (np.asarray(cluster_mask, dtype=bool).reshape(-1)) & mm
    corr = np.asarray(corrupted_4d, dtype=np.float32).reshape(corrupted_4d.shape[0], -1)
    flat_brain = np.flatnonzero(mm)
    var_ref_all = np.var(corr[:, flat_brain], axis=0)
    inside_all = cl[flat_brain]

    def _top_rel(values: np.ndarray, candidates: np.ndarray, n: int) -> np.ndarray:
        if candidates.size == 0:
            return np.asarray([], dtype=int)
        vals = values[candidates]
        order = np.argsort(vals)[-min(int(n), candidates.size) :]
        return candidates[order]

    all_rel = np.arange(flat_brain.size, dtype=int)
    inside_rel = np.flatnonzero(inside_all)
    outside_rel = np.flatnonzero(~inside_all)
    plot_rel = np.unique(
        np.concatenate(
            [
                _top_rel(var_ref_all, all_rel, top_n),
                _top_rel(var_ref_all, inside_rel, max(20, top_n // 2)),
                _top_rel(var_ref_all, outside_rel, max(20, top_n // 2)),
            ]
        )
    )
    flat_idx = flat_brain[plot_rel]
    plot_inside = cl[flat_idx]
    rows = []

    method_items = list(corrected_by_method.items())
    n_methods = max(1, len(method_items))
    n_cols = min(4, n_methods)
    n_rows = int(math.ceil(n_methods / n_cols))
    method_var_cache: dict[str, np.ndarray] = {}
    for method, vol in method_items:
        mat = np.asarray(vol, dtype=np.float32).reshape(vol.shape[0], -1)
        var_corr_all = np.var(mat[:, flat_brain], axis=0)
        method_var_cache[method] = var_corr_all

    global_lim_plot = 1e-6
    for method, _vol in method_items:
        var_corr_all = method_var_cache[method]
        var_ref = var_ref_all[plot_rel].astype(np.float64)
        var_corr = var_corr_all[plot_rel].astype(np.float64)
        keep = _marginal_percentile_trim_mask(var_ref, var_corr)
        if np.any(keep):
            global_lim_plot = max(global_lim_plot, float(np.max(var_ref[keep])), float(np.max(var_corr[keep])))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.9 * n_cols, 4.15 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    axes_flat = axes.reshape(-1)
    for ax, (method, vol) in zip(axes_flat, method_items):
        var_corr_all = method_var_cache[method]
        reduction_all = (var_ref_all - var_corr_all) / (var_ref_all + 1e-8)
        med_reduction = float(np.median(reduction_all))
        med_inside = float(np.median(reduction_all[inside_all])) if np.any(inside_all) else float("nan")
        med_outside = float(np.median(reduction_all[~inside_all])) if np.any(~inside_all) else float("nan")
        rows.append(
            {
                "method": method,
                "median_variance_reduction": med_reduction,
                "inside_cluster_median_variance_reduction": med_inside,
                "outside_cluster_median_variance_reduction": med_outside,
                "pct_voxels_below_identity": float(np.mean(var_corr_all < var_ref_all)),
            }
        )
        var_ref = var_ref_all[plot_rel].astype(np.float64)
        var_corr = var_corr_all[plot_rel].astype(np.float64)
        keep = _marginal_percentile_trim_mask(var_ref, var_corr)
        pr = plot_inside & keep
        po = (~plot_inside) & keep
        ax.scatter(var_ref[po], var_corr[po], s=18, alpha=0.52, label="outside", color="#718096")
        if np.any(pr):
            ax.scatter(var_ref[pr], var_corr[pr], s=30, alpha=0.85, label="inside", color="#e67e22")
        lim = float(max(global_lim_plot, 1e-6))
        ax.plot([0, lim], [0, lim], color="black", lw=1.15, ls="--", alpha=0.85)
        ax.set_title(method.replace("_", " "), fontsize=10.5)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8.2, loc="upper left")
    for idx, ax in enumerate(axes_flat):
        if idx >= n_methods:
            ax.axis("off")
            continue
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel("Corrupted variance", fontsize=9.5)
        if idx % n_cols == 0:
            ax.set_ylabel("Corrected variance", fontsize=9.5)
        ax.tick_params(labelsize=8.4)
        ax.set_xlim(0.0, global_lim_plot * 1.02)
        ax.set_ylim(0.0, global_lim_plot * 1.02)
    fig.suptitle(
        "Per-subject temporal variance scatter inside vs outside the activation cluster",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    Path(out_fig).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=220)
    Path(out_fig).with_suffix(".pdf").parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_fig).with_suffix(".pdf"))
    plt.close(fig)

    if out_case_study_fig:
        priority = [
            "adaptive_direct_refine",
            "adaptive_hybrid",
            "oracle_motion",
            "baseline_mcica",
            "adaptive_static",
            "adaptive_iterative",
            "fsl_mcflirt",
            "corrupted",
        ]
        rep_method = next((m for m in priority if m in method_var_cache), next(iter(method_var_cache), None))
        if rep_method is not None:
            var_rep = method_var_cache[rep_method]
            reduction_rep = (var_ref_all - var_rep) / (var_ref_all + 1e-8)
            plot_ref64 = var_ref_all[plot_rel].astype(np.float64)
            plot_rep64 = var_rep[plot_rel].astype(np.float64)
            keep_cs = _marginal_percentile_trim_mask(plot_ref64, plot_rep64)
            pr_k = plot_ref64[keep_cs]
            pp_k = plot_rep64[keep_cs]
            pi_k = plot_inside[keep_cs]
            cs_lim = max(float(pr_k.max()), float(pp_k.max()), 1e-6) if pr_k.size else max(global_lim_plot, 1e-6)

            inner_ref = plot_ref64[plot_inside].astype(np.float64)
            inner_rep = plot_rep64[plot_inside].astype(np.float64)
            ir_k = np.asarray([], dtype=np.float64)
            ip_k = np.asarray([], dtype=np.float64)
            if inner_ref.size:
                keep_in = _marginal_percentile_trim_mask(inner_ref, inner_rep)
                ir_k = inner_ref[keep_in]
                ip_k = inner_rep[keep_in]
                lim_zoom = float(max(ir_k.max(), ip_k.max(), 1e-6))
            elif np.any(plot_inside):
                lim_zoom = float(np.percentile(var_ref_all[inside_all], 90))
            else:
                lim_zoom = float(max(global_lim_plot * 0.4, 1e-6))
            lim_zoom = max(lim_zoom, 1e-6)

            fig2, axes2 = plt.subplots(2, 2, figsize=(12.6, 9.8))
            ax = axes2[0, 0]
            if pi_k.size and np.any(~pi_k):
                ax.scatter(pr_k[~pi_k], pp_k[~pi_k], s=14, alpha=0.42, color="#718096", label="outside")
            if np.any(pi_k):
                ax.scatter(pr_k[pi_k], pp_k[pi_k], s=24, alpha=0.82, color="#e67e22", label="inside")
            ax.plot([0, cs_lim], [0, cs_lim], color="black", lw=1.0, ls="--", alpha=0.85)
            ax.set_xlim(0.0, cs_lim * 1.02)
            ax.set_ylim(0.0, cs_lim * 1.02)
            ax.set_title(f"Full scatter: {rep_method.replace('_', ' ')}")
            ax.set_xlabel("Corrupted variance")
            ax.set_ylabel("Corrected variance")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8.2, loc="upper left")

            ax = axes2[0, 1]
            if ip_k.size:
                ax.scatter(ir_k, ip_k, s=26, alpha=0.85, color="#e67e22")
            elif np.any(plot_inside):
                ax.scatter(inner_ref, inner_rep, s=26, alpha=0.85, color="#e67e22")
            ax.plot([0, lim_zoom], [0, lim_zoom], color="black", lw=1.0, ls="--", alpha=0.85)
            ax.set_xlim(0.0, lim_zoom * 1.02)
            ax.set_ylim(0.0, lim_zoom * 1.02)
            ax.set_title("Inside-cluster zoom")
            ax.set_xlabel("Corrupted variance")
            ax.set_ylabel("Corrected variance")
            ax.grid(alpha=0.2)

            ax = axes2[1, 0]
            outside_reduction = reduction_rep[~inside_all]
            inside_reduction = reduction_rep[inside_all]
            bins = np.linspace(-1.5, 1.5, 80)
            if outside_reduction.size:
                ax.hist(outside_reduction, bins=bins, alpha=0.65, color="#718096", density=True, label="outside")
            if inside_reduction.size:
                ax.hist(inside_reduction, bins=bins, alpha=0.65, color="#e67e22", density=True, label="inside")
            ax.axvline(0.0, color="black", lw=1.0, ls="--", alpha=0.85)
            ax.set_title(f"Variance-reduction distribution: {rep_method.replace('_', ' ')}")
            ax.set_xlabel(r"$(\sigma^2_{corr}-\sigma^2_{corrm})/(\sigma^2_{corr}+\epsilon)$")
            ax.set_ylabel("Density")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8.2)

            ax = axes2[1, 1]
            plot_methods = []
            inside_meds = []
            outside_meds = []
            total_meds = []
            for method, _ in method_items:
                vr = method_var_cache[method]
                red = (var_ref_all - vr) / (var_ref_all + 1e-8)
                plot_methods.append(method.replace("_", " "))
                total_meds.append(float(np.median(red)))
                inside_meds.append(float(np.median(red[inside_all])) if np.any(inside_all) else np.nan)
                outside_meds.append(float(np.median(red[~inside_all])) if np.any(~inside_all) else np.nan)
            x = np.arange(len(plot_methods))
            ax.bar(x - 0.22, total_meds, width=0.22, color="#4c78a8", label="all")
            ax.bar(x, inside_meds, width=0.22, color="#e67e22", label="inside")
            ax.bar(x + 0.22, outside_meds, width=0.22, color="#718096", label="outside")
            ax.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(plot_methods, rotation=30, ha="right", fontsize=8)
            ax.set_title("Median variance reduction by method")
            ax.set_ylabel("Median reduction")
            ax.grid(axis="y", alpha=0.2)
            ax.legend(fontsize=8.2)

            fig2.suptitle("Readable variance case study", fontsize=13)
            fig2.tight_layout(rect=[0, 0, 1, 0.97])
            out_case = Path(out_case_study_fig)
            out_case.parent.mkdir(parents=True, exist_ok=True)
            fig2.savefig(out_case, dpi=220)
            fig2.savefig(out_case.with_suffix(".pdf"))
            plt.close(fig2)

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def variance_scatter_outside_cluster_only(
    corrupted_4d: np.ndarray,
    corrected_by_method: Dict[str, np.ndarray],
    mask: np.ndarray,
    cluster_mask: np.ndarray,
    out_fig: str | Path,
    top_n: int = 100,
) -> None:
    """Temporal variance corrupted vs corrected, sampled only from masked voxels outside cluster C."""

    sampled = _outside_cluster_variance_sample(corrupted_4d, mask, cluster_mask, top_n)
    if sampled is None:
        return
    flat_brain, plot_rel, var_ref_all = sampled
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    cl = (np.asarray(cluster_mask, dtype=bool).reshape(-1)) & mm
    inside_all = cl[flat_brain]
    outside_rel = np.flatnonzero(~inside_all)
    n_out = int(outside_rel.size)

    method_items = list(corrected_by_method.items())
    n_methods = max(1, len(method_items))
    n_cols = min(4, n_methods)
    n_rows = int(math.ceil(n_methods / n_cols))
    method_var_cache: dict[str, np.ndarray] = {}

    for _method, vol in method_items:
        mat = np.asarray(vol, dtype=np.float32).reshape(vol.shape[0], -1)
        var_corr_all = np.var(mat[:, flat_brain], axis=0)
        method_var_cache[_method] = var_corr_all

    global_lim_plot = 1e-6
    for method, _vol in method_items:
        var_ref = var_ref_all[plot_rel].astype(np.float64)
        var_corr = method_var_cache[method][plot_rel].astype(np.float64)
        keep = _marginal_percentile_trim_mask(var_ref, var_corr)
        if np.any(keep):
            global_lim_plot = max(global_lim_plot, float(np.max(var_ref[keep])), float(np.max(var_corr[keep])))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.9 * n_cols, 4.15 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    axes_flat = axes.reshape(-1)
    leg_note = f"outside cluster ({n_out:,} masked voxels)"
    for ax, (method, _vol) in zip(axes_flat, method_items):
        var_corr_all = method_var_cache[method]
        var_ref = var_ref_all[plot_rel].astype(np.float64)
        var_corr = var_corr_all[plot_rel].astype(np.float64)
        keep = _marginal_percentile_trim_mask(var_ref, var_corr)
        ax.scatter(var_ref[keep], var_corr[keep], s=20, alpha=0.55, label=leg_note, color="#718096")
        lim = float(max(global_lim_plot, 1e-6))
        ax.plot([0, lim], [0, lim], color="black", lw=1.15, ls="--", alpha=0.85)
        ax.set_title(method.replace("_", " "), fontsize=10.5)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7.2, loc="upper left")
    for idx, ax in enumerate(axes_flat):
        if idx >= n_methods:
            ax.axis("off")
            continue
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel("Corrupted variance", fontsize=9.5)
        if idx % n_cols == 0:
            ax.set_ylabel("Corrected variance", fontsize=9.5)
        ax.tick_params(labelsize=8.4)
        ax.set_xlim(0.0, global_lim_plot * 1.02)
        ax.set_ylim(0.0, global_lim_plot * 1.02)
    fig.suptitle(
        "Per-voxel temporal variance: outside activation cluster only (masked brain)",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    out_p = Path(out_fig)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220)
    fig.savefig(out_p.with_suffix(".pdf"))
    plt.close(fig)


def variance_scatter_outside_corrected_vs_clean(
    clean_4d: np.ndarray,
    corrected_by_method: Dict[str, np.ndarray],
    corrupted_4d: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
    out_fig: str | Path,
    top_n: int = 100,
) -> None:
    """Corrected temporal variance vs clean reference, outside cluster only (same voxel subset as other outside-cluster scatters)."""

    sampled = _outside_cluster_variance_sample(corrupted_4d, mask, cluster_mask, top_n)
    if sampled is None:
        return
    flat_brain, plot_rel, _ = sampled
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    cl = (np.asarray(cluster_mask, dtype=bool).reshape(-1)) & mm
    inside_all = cl[flat_brain]
    outside_rel = np.flatnonzero(~inside_all)
    n_out = int(outside_rel.size)

    clean = np.asarray(clean_4d, dtype=np.float32).reshape(clean_4d.shape[0], -1)
    var_clean_all = np.var(clean[:, flat_brain], axis=0)

    method_items = list(corrected_by_method.items())
    n_methods = max(1, len(method_items))
    n_cols = min(4, n_methods)
    n_rows = int(math.ceil(n_methods / n_cols))
    method_var_cache: dict[str, np.ndarray] = {}

    for _method, vol in method_items:
        mat = np.asarray(vol, dtype=np.float32).reshape(vol.shape[0], -1)
        var_m_all = np.var(mat[:, flat_brain], axis=0)
        method_var_cache[_method] = var_m_all

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.9 * n_cols, 4.15 * n_rows),
        squeeze=False,
    )
    axes_flat = axes.reshape(-1)
    leg_note = f"outside cluster ({n_out:,} masked voxels)"
    var_clean64 = var_clean_all[plot_rel].astype(np.float64)
    xmax = _OUTSIDE_CORRECTED_VS_CLEAN_XMAX
    for idx, ax in enumerate(axes_flat):
        if idx >= n_methods:
            ax.axis("off")
            continue
        method = method_items[idx][0]
        var_m = method_var_cache[method][plot_rel].astype(np.float64)
        xc, ym = _trim_outside_corrected_vs_clean_xy(var_clean64, var_m, xmax)
        if ym.size >= 14:
            cap_y = float(np.percentile(ym, 98.5))
            ky = ym <= cap_y * 1.005
            if np.any(ky):
                xc, ym = xc[ky], ym[ky]
        ax.scatter(xc, ym, s=20, alpha=0.55, label=leg_note, color="#718096")
        ax.plot([0.0, xmax], [0.0, xmax], color="black", lw=1.15, ls="--", alpha=0.85)
        ax.set_title(method.replace("_", " "), fontsize=10.5)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7.2, loc="upper left")
        if idx // n_cols == n_rows - 1:
            ax.set_xlabel(f"Clean variance (0–{int(xmax):,})", fontsize=9.5)
        if idx % n_cols == 0:
            ax.set_ylabel("Corrected variance", fontsize=9.5)
        ax.tick_params(labelsize=8.4)
        ax.set_xlim(0.0, xmax)
        if ym.size > 0:
            y_hi = float(np.max(ym)) * 1.05
            y_hi = max(y_hi, 1e-6)
        else:
            y_hi = 1e-6
        ax.set_ylim(0.0, y_hi)
    fig.suptitle(
        f"Per-voxel temporal variance: corrected vs clean (outside cluster; clean variance 0–{int(xmax):,}; robust trimming)",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    out_p = Path(out_fig)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220)
    fig.savefig(out_p.with_suffix(".pdf"))
    plt.close(fig)


def variance_scatter_outside_corrupted_vs_clean(
    clean_4d: np.ndarray,
    corrupted_4d: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
    out_fig: str | Path,
    top_n: int = 100,
) -> None:
    """Corrupted temporal variance vs clean reference, outside cluster only."""

    sampled = _outside_cluster_variance_sample(corrupted_4d, mask, cluster_mask, top_n)
    if sampled is None:
        return
    flat_brain, plot_rel, var_corrupted_all = sampled
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    cl = (np.asarray(cluster_mask, dtype=bool).reshape(-1)) & mm
    inside_all = cl[flat_brain]
    outside_rel = np.flatnonzero(~inside_all)
    n_out = int(outside_rel.size)

    clean = np.asarray(clean_4d, dtype=np.float32).reshape(clean_4d.shape[0], -1)
    var_clean_all = np.var(clean[:, flat_brain], axis=0)

    vc = var_clean_all[plot_rel].astype(np.float64)
    vk = var_corrupted_all[plot_rel].astype(np.float64)
    keep = _marginal_percentile_trim_mask(vc, vk)
    vc_plot = vc[keep]
    vk_plot = vk[keep]
    lim = float(max(np.max(vc_plot), np.max(vk_plot), 1e-6)) if vc_plot.size else 1e-6

    fig, ax = plt.subplots(1, 1, figsize=(5.8, 5.2))
    leg_note = f"outside cluster ({n_out:,} masked voxels)"
    ax.scatter(vc_plot, vk_plot, s=22, alpha=0.55, label=leg_note, color="#718096")
    ax.plot([0, lim], [0, lim], color="black", lw=1.15, ls="--", alpha=0.85)
    ax.set_xlabel("Clean variance", fontsize=10)
    ax.set_ylabel("Corrupted variance", fontsize=10)
    ax.set_title("Corrupted vs clean temporal variance (outside activation cluster)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(0.0, lim * 1.02)
    ax.set_ylim(0.0, lim * 1.02)
    fig.tight_layout()
    out_p = Path(out_fig)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220)
    fig.savefig(out_p.with_suffix(".pdf"))
    plt.close(fig)
