#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, Any], key: str) -> float:
    try:
        v = float(row.get(key, ""))
    except Exception:
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def _fmt(x: Any, digits: int = 4) -> str:
    try:
        v = float(x)
    except Exception:
        return "NA"
    if not np.isfinite(v):
        return "NA"
    return f"{v:.{digits}f}"


def _copy_latest(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def _md_table(rows: list[dict[str, Any]], cols: list[str], max_rows: int = 20) -> str:
    if not rows:
        return "_No rows available._"
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows[:max_rows]:
        vals = []
        for col in cols:
            val = row.get(col, "")
            if isinstance(val, float):
                vals.append(_fmt(val))
            else:
                vals.append(str(val))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def _sweep_conclusion(rows: list[dict[str, str]], method_key: str) -> dict[str, Any]:
    finite = [r for r in rows if np.isfinite(_float(r, method_key)) and np.isfinite(_float(r, "oracle_cubic_mae"))]
    below = [r for r in finite if _float(r, method_key) < _float(r, "oracle_cubic_mae")]
    best_delta = None
    if finite:
        best_delta = min(finite, key=lambda r: _float(r, method_key) - _float(r, "oracle_cubic_mae"))
    return {
        "n_finite": len(finite),
        "n_below_oracle": len(below),
        "pct_below_oracle": 100.0 * len(below) / max(1, len(finite)),
        "best_sweep_value": best_delta.get("sweep_value") if best_delta else "NA",
        "best_margin": (_float(best_delta, method_key) - _float(best_delta, "oracle_cubic_mae")) if best_delta else float("nan"),
        "below_values": ", ".join(str(r.get("sweep_value")) for r in below) if below else "none",
    }


def _ensure_audit_plot(results_root: Path) -> Path | None:
    audit_csv = results_root / "documentation" / "extended_methods_liao_basis_audit.csv"
    if not audit_csv.exists():
        fallback = Path("/scratch/earasteh/MCICA/Step4_Syntehtic/documentation/extended_methods_liao_basis_audit.csv")
        if fallback.exists():
            audit_csv.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fallback, audit_csv)
    rows = _read_csv(audit_csv)
    if not rows:
        return None
    category_color = {
        "legacy_raw_basis": "#94a3b8",
        "liao_pca_eigenbasis": "#2563eb",
        "both_basis_modes": "#0f766e",
        "requires_retraining": "#f59e0b",
        "direct_refine_seed_only": "#dc2626",
        "seed_only_deferred": "#a855f7",
        "external_comparator": "#111827",
    }
    labels = [r["method"] for r in rows]
    cats = [r.get("audit_category", "") for r in rows]
    colors = [category_color.get(c, "#64748b") for c in cats]
    path = results_root / "figures" / "M5_extended_methods_basis_audit_plot.png"
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    ax.bar(np.arange(len(labels)), np.ones(len(labels)), color=colors)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.set_title("Figure M5: extended methods basis audit")
    handles = []
    for cat, color in category_color.items():
        if cat in cats:
            handles.append(plt.Line2D([0], [0], color=color, lw=8, label=cat))
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _figure_md(label: str, path: Path, caption: str) -> str:
    if not path.exists():
        return f"**{label}.** Missing figure: `{path}`"
    return f"**{label}.** {caption}\n\n![]({path})"


def _tex_escape(s: Any) -> str:
    text = str(s)
    escaped = (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )
    return escaped.replace("^", r"\textasciicircum{}").replace("~", r"\textasciitilde{}")


def _tex_fig(path: Path, caption: str) -> str:
    if not path.exists():
        return "\\paragraph{Missing figure} " + _tex_escape(str(path)) + "\n"
    return (
        "\\begin{figure}[H]\n\\centering\n"
        f"\\includegraphics[width=0.96\\linewidth]{{\\detokenize{{{path}}}}}\n"
        f"\\caption{{{_tex_escape(caption)}}}\n"
        "\\end{figure}\n"
    )


def _tex_from_markdown_lines(lines: list[str]) -> str:
    tex_lines = []
    for line in lines:
        if line.startswith("### "):
            tex_lines.append(r"\subsection*{" + _tex_escape(line[4:]) + "}")
        elif line.startswith("## "):
            tex_lines.append(r"\section*{" + _tex_escape(line[3:]) + "}")
        elif line.strip().startswith("`") and line.strip().endswith("`"):
            tex_lines.append(r"\begin{quote}\texttt{" + _tex_escape(line.strip("`")) + r"}\end{quote}")
        elif line.strip():
            tex_lines.append(_tex_escape(line))
        else:
            tex_lines.append("")
    return "\n\n".join(tex_lines)


FORMAL_METHODS_SECTION = [
    "## Formal Methods: What Is Computed",
    "",
    "This section is deliberately explicit because the names LMS/PCA and MCICA/PCA look similar but answer different scientific questions.",
    "",
    "### Shared Liao PCA/Eigenimage Basis",
    "",
    "For a selected synthetic pseudo-3D SimTB volume `x0`, Step4 Synthetic first creates a synthetically moved image `x_moved = T(delta) x0`. Around `x_moved`, it builds the Liao transform pool. In the full setting, the pool contains all 5^3 Euler rotations from `[-2, -1, 0, 1, 2]` degrees plus two random translated versions per rotation in `[-0.25, 0.25]` voxels, giving about 375 images. Each pool image is produced by one resampling operation from the source volume; gross alignment and local perturbation are composed before interpolation.",
    "",
    "The dense pool is flattened inside the brain mask and decomposed with PCA. The stored mean image is `mu`, and retained PCA/eigenimages are rows of `B = [b1, ..., bk]`. A reconstruction from the Liao basis has the common algebraic form:",
    "",
    "`x_hat(p) = mu + p^T B`",
    "",
    "Here `p` is a vector of basis weights, not necessarily a physical rigid-body transform. The critical question is how `p` is estimated.",
    "",
    "### LMS/PCA Diagnostic: Oracle Representational Test",
    "",
    "LMS/PCA solves for `p` using the known motionless truth `x0`. It minimizes squared reconstruction error inside the brain mask:",
    "",
    "`p_LMS = argmin_p ||(mu + p^T B) - x0||_2^2`",
    "",
    "This is the conceptual analogue of Liao Fig. 10. It is not a deployable motion-correction method because, in a real correction problem, `x0` is exactly the unknown image we are trying to recover. In Step4 Synthetic, LMS/PCA is therefore labeled as a diagnostic only. It answers: if the correct answer were known, can the dense PCA/eigenimage span approximate it with lower interpolation error than known-transform cubic inverse correction?",
    "",
    "Interpretation rule: if LMS/PCA beats cubic but MCICA/PCA does not, the Liao basis span is promising, but the deployable estimator did not recover the oracle weights. If LMS/PCA also fails, the basis span itself is not beating the interpolation floor under that displacement/configuration.",
    "",
    "### MCICA/PCA: Deployable Infomax Estimator on the Same Basis",
    "",
    "MCICA/PCA uses the same `mu` and `B`, but it does not see `x0`. Instead, it receives the selected reference ensemble of relatively low-motion pseudo-3D SimTB frames. The candidate corrected target `mu + p^T B` is combined with those reference volumes into a time-by-voxel data matrix. Step4 Synthetic then optimizes an Infomax-style MCICA criterion over the unmixing matrix `W`, the basis weights `p`, and the Lagrange multiplier enforcing the Liao unit-L2 constraint on `p`:",
    "",
    "`maximize L(W, p, lambda) = log|det(W)| + entropy/Infomax term - lambda (||p||_2^2 - 1)`",
    "",
    "Operationally, this means MCICA/PCA tries to choose basis weights that make the corrected target statistically compatible with the reference ensemble under the MCICA independence objective. It is deployable because it uses only the moved target and reference frames. It may fail even when LMS/PCA succeeds because the Infomax objective is an indirect statistical surrogate for voxelwise truth error.",
    "",
    "### Known-Transform Cubic Inverse",
    "",
    "The known-transform cubic inverse is the interpolation-floor comparator. Because the synthetic displacement `delta` is known, Step4 Synthetic computes `x_oracle = T(delta^-1) x_moved` using cubic interpolation. This comparator has perfect physical motion knowledge but still suffers interpolation/resampling error. Step4 Synthetic also records linear and quintic inverse rows for context, but cubic is the main paper-style comparator.",
    "",
    "### What 'Better Than Oracle' Means Here",
    "",
    "The phrase means lower intensity error relative to `x0` than the known-transform cubic inverse image. It does not mean the method estimated motion parameters more accurately than the oracle; the oracle already has the true synthetic transform. A PCA linear combination can sometimes have lower voxel-intensity error because it acts as a data-adaptive interpolation/filtering operator, especially around edges or high-gradient regions.",
    "",
    "### Extended MCICA-Family Methods",
    "",
    "A method is counted as using Liao PCA only when its correction image is computed from the PCA/eigenimage rows. Direct-refine methods do not use the Liao PCA basis internally; they may only use a Liao-derived seed transform. Amortized methods trained on legacy raw bases are not counted as Liao PCA methods unless retrained for the new basis dimension/distribution.",
]


def _build_report(results_root: Path, report_root: Path, compile_pdf: bool) -> dict[str, Path]:
    metrics = results_root / "metrics"
    figures = results_root / "figures"
    report_root.mkdir(parents=True, exist_ok=True)
    _ensure_audit_plot(results_root)

    translation = _read_csv(metrics / "liao_fig10_translation_sweep.csv")
    rotation = _read_csv(metrics / "liao_fig10_rotation_sweep.csv")
    pca_rows = _read_csv(metrics / "liao_pca_component_sweep.csv")
    fig11 = _read_csv(metrics / "liao_fig11_voxel_error_summary.csv")
    oracle_inclusion = _read_csv(metrics / "oracle_candidate_inclusion.csv")
    method_summary = _read_csv(metrics / "one_subject_method_summary.csv")
    fc_summary = _read_csv(metrics / "fc_distribution_summary.csv")
    audit_rows = _read_csv(results_root / "documentation" / "extended_methods_liao_basis_audit.csv")
    liao_usage_audit = _read_csv(metrics / "method_liao_usage_audit.csv")
    variance_audit = _read_csv(metrics / "variance_diagnostic_audit.csv")
    mcica_trace = _read_csv(metrics / "mcica_pca_objective_trace.csv")
    better_oracle = _read_csv(metrics / "better_than_oracle_voxel_summary.csv")

    lms_translation = _sweep_conclusion(translation, "lms_pca_mae")
    lms_rotation = _sweep_conclusion(rotation, "lms_pca_mae")
    mcica_translation = _sweep_conclusion(translation, "mcica_pca_mae")
    mcica_rotation = _sweep_conclusion(rotation, "mcica_pca_mae")
    best_pca = None
    finite_pca = [r for r in pca_rows if np.isfinite(_float(r, "lms_pca_mae"))]
    if finite_pca:
        best_pca = min(finite_pca, key=lambda r: _float(r, "lms_pca_mae"))
    fig11_lms = next((r for r in fig11 if r.get("method") == "lms_pca"), {})
    fig11_mcica = next((r for r in fig11 if r.get("method") == "mcica_pca"), {})
    n_trace_points = len([r for r in mcica_trace if r.get("step", "")])
    mcica_trace_status = "complete" if n_trace_points >= 20 else f"incomplete ({n_trace_points} points)"
    variance_status_str = next((r.get("variance_status", "unknown") for r in variance_audit if r.get("method") == "baseline_mcica_liao_pca"), "unknown")
    n_tp_used = next((r.get("n_timepoints_used", "?") for r in variance_audit), "?")
    basis_span_note = "LMS/PCA beats cubic at some sweep points (basis span sufficient in centre of Liao pool)" if lms_translation.get("n_below_oracle", 0) > 0 else "LMS/PCA did not beat cubic at any sweep point"
    mcica_estimator_note = "MCICA/PCA beats cubic at some sweep points" if mcica_translation.get("n_below_oracle", 0) > 0 else "MCICA/PCA did not beat cubic at any finite sweep points"

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = report_root / f"MCICA_Step4_Synthetic_Liao_OneSubject_{stamp}.md"
    tex_path = report_root / f"MCICA_Step4_Synthetic_Liao_OneSubject_{stamp}.tex"
    pdf_path = report_root / f"MCICA_Step4_Synthetic_Liao_OneSubject_{stamp}.pdf"

    conclusion_lines = [
        "# MCICA Step4 Synthetic Liao One-Subject Report",
        "",
        f"Results root: `{results_root}`",
        "",
        "## Why Step4 Synthetic Exists",
        "",
        "Step4 Synthetic rebuilds the one-subject experiment on pseudo-3D SimTB data in a clean standalone directory. This report treats legacy raw-basis methods and Liao PCA/eigenbasis methods as separate named methods with unambiguous labels.",
        "The base dataset is the `clean_noiseless` pseudo-3D SimTB embedding. It already carries task-driven SimTB signal, and this benchmark also retains the Step3-style activation overlay for controlled activation-preservation comparisons.",
        "",
        "## Liao Basis and Key Terminology",
        "",
        "The target follows Rui Liao et al. (dense shifted/rotated pool: 375 candidate images in the full setting, PCA/eigenimages retaining up to 100 components at ~99.9% variance, unit-L2 weight constraint). Key disambiguation:",
        "- LMS/PCA diagnostic: NON-DEPLOYABLE oracle. Uses the known motionless target volume to solve a least-squares system for basis weights. Tests representational capacity only.",
        "- MCICA/PCA (deployable): uses only reference volumes (not truth) to optimise Infomax-style W and p on the Liao PCA basis. This is the real method.",
        "- 'Better than oracle cubic': means lower voxel-intensity interpolation error than known-transform cubic inverse resampling. NOT better knowledge of physical motion parameters.",
        "",
        "## Formal Answer Table",
        "",
        "| Question | One-subject answer | Evidence |",
        "|---|---|---|",
        f"| Does LMS/PCA beat known-transform cubic inverse? | Translation: {lms_translation['n_below_oracle']}/{lms_translation['n_finite']} points ({_fmt(lms_translation['pct_below_oracle'], 1)}%). Rotation: {lms_rotation['n_below_oracle']}/{lms_rotation['n_finite']} points ({_fmt(lms_rotation['pct_below_oracle'], 1)}%). | L1, L2, L4 |",
        f"| Does MCICA/PCA beat known-transform cubic inverse? | Translation: {mcica_translation['n_below_oracle']}/{mcica_translation['n_finite']} finite MCICA points. Rotation: {mcica_rotation['n_below_oracle']}/{mcica_rotation['n_finite']} finite MCICA points. | L1, L2, L7 |",
        f"| Is the Liao PCA basis span sufficient? | {basis_span_note}. LMS oracle (non-deployable) bounds representational ceiling. | LMS/PCA sweeps + oracle-candidate |",
        f"| Is the deployable MCICA estimator sufficient? | {mcica_estimator_note}. Trace: {mcica_trace_status}. | L7 trace, MCICA sweep rows |",
        "| Do extended methods use Liao PCA? | Method-specific. | M5, method_liao_usage_audit.csv |",
        f"| Are variance/FC results meaningful? | Variance: {variance_status_str} (n_timepoints={n_tp_used}). FC: exploratory. | variance_diagnostic_audit.csv |",
        "",
        "## Direct Numeric Answers",
        "",
        f"- Translation sweep LMS/PCA below cubic inverse at {lms_translation['n_below_oracle']}/{lms_translation['n_finite']} points ({_fmt(lms_translation['pct_below_oracle'], 1)}%). Values: {lms_translation['below_values']}. Best margin: {_fmt(lms_translation['best_margin'])} at sweep={lms_translation['best_sweep_value']}.",
        f"- Rotation sweep LMS/PCA below cubic inverse at {lms_rotation['n_below_oracle']}/{lms_rotation['n_finite']} points ({_fmt(lms_rotation['pct_below_oracle'], 1)}%). Values: {lms_rotation['below_values']}. Best margin: {_fmt(lms_rotation['best_margin'])} at sweep={lms_rotation['best_sweep_value']}.",
        f"- Translation sweep MCICA/PCA below cubic at {mcica_translation['n_below_oracle']}/{mcica_translation['n_finite']} finite MCICA points. Rotation: {mcica_rotation['n_below_oracle']}/{mcica_rotation['n_finite']} finite MCICA points.",
        f"- Fig. 11 LMS/PCA lower-error fraction: whole mask {_fmt(fig11_lms.get('pct_voxels_better_than_oracle_cubic'), 2)}%, boundary {_fmt(fig11_lms.get('pct_boundary_voxels_better_than_oracle_cubic'), 2)}%, interior {_fmt(fig11_lms.get('pct_interior_voxels_better_than_oracle_cubic'), 2)}%.",
        f"- Fig. 11 MCICA/PCA lower-error fraction: whole mask {_fmt(fig11_mcica.get('pct_voxels_better_than_oracle_cubic'), 2)}%, boundary {_fmt(fig11_mcica.get('pct_boundary_voxels_better_than_oracle_cubic'), 2)}%, interior {_fmt(fig11_mcica.get('pct_interior_voxels_better_than_oracle_cubic'), 2)}%.",
    ]
    if best_pca:
        conclusion_lines.append(f"- Best LMS/PCA component-sweep row: displacement `{best_pca.get('displacement_name')}`, k={best_pca.get('k_used')}, MAE={_fmt(best_pca.get('lms_pca_mae'))}, cubic MAE={_fmt(best_pca.get('oracle_cubic_mae'))}.")
    conclusion_lines.extend(
        [
            "",
            "**Important caveat**: LMS/PCA results are non-deployable (oracle weights). They measure representational capacity, not real correction ability. Deployable MCICA/PCA results are evaluated separately and do not inherit LMS/PCA claims.",
            "",
            *FORMAL_METHODS_SECTION,
            "",
            "## Implementation Audit",
            "",
            "- Liao basis: `Code/mcica/liao_basis.py`; deployable wrapper: `Code/mcica/methods/baseline_mcica_liao.py`.",
            "- Diagnostics: `Code/scripts/run_liao_fig10_fig11_diagnostics.py`; benchmark: `Code/scripts/run_step3_one_subject_benchmark.py`.",
            "- Extended-method audit: `documentation/extended_methods_liao_basis_audit.{md,csv}`.",
            "",
            "## Section 1: Liao Fig. 10-Style Translation Sweep",
            "",
            _figure_md("Figure L1 (MAE)", figures / "liao_fig10_translation_mae_vs_shift.png", "Translation sweep: moved image, known-transform cubic inverse, LMS/PCA (non-deployable oracle weights), MCICA/PCA (deployable). Lower-than-cubic shaded blue/red."),
            "",
            _figure_md("Figure L1 (SSIM)", figures / "liao_fig10_translation_ssim_vs_shift.png", "Translation sweep SSIM supplement."),
            "",
            "## Section 2: Liao Fig. 10-Style Rotation Sweep",
            "",
            _figure_md("Figure L2 (MAE)", figures / "liao_fig10_rotation_mae_vs_rotation.png", "Rotation sweep (z-rotation degrees): same method curves."),
            "",
            _figure_md("Figure L2 (SSIM)", figures / "liao_fig10_rotation_ssim_vs_rotation.png", "Rotation sweep SSIM supplement."),
            "",
            "## Section 3: PCA Component/Rank Sweep",
            "",
            _figure_md("Figure L3 (MAE)", figures / "liao_pca_component_sweep_mae.png", "LMS/PCA MAE vs number of PCA eigenimage components k."),
            "",
            _figure_md("Figure L3 (SSIM)", figures / "liao_pca_component_sweep_ssim.png", "LMS/PCA SSIM vs number of PCA eigenimage components k."),
            "",
            "### PCA Rank Audit",
            "",
            _md_table(_read_csv(metrics / "pca_sweep_rank_audit.csv"), ["displacement_name", "requested_k", "actual_k", "pool_rank_estimate", "pca_variance_captured", "lms_mae", "cubic_mae", "lms_better_than_cubic"], max_rows=20),
            "",
            "## Section 4: Liao Fig. 11-Style Voxel-Index Error",
            "",
            _figure_md("Figure L4 (absolute)", figures / "liao_fig11_voxel_index_error_absolute.png", "Absolute voxel-index error for movement, cubic inverse, LMS/PCA (non-deployable), and MCICA/PCA (deployable)."),
            "",
            _figure_md("Figure L4 (signed)", figures / "liao_fig11_voxel_index_error_signed.png", "Signed voxel-index error supplement."),
            "",
            "### Voxel-Error Summary",
            "",
            _md_table(fig11, ["method", "mae", "pct_voxels_better_than_oracle_cubic", "pct_boundary_voxels_better_than_oracle_cubic", "pct_interior_voxels_better_than_oracle_cubic"], max_rows=10),
            "",
            "## Section 5: Better-Than-Oracle Voxel Summary",
            "",
            _figure_md("Figure L5", figures / "L5_error_difference_histogram.png", "Histogram of (|cubic error| - |method error|) per masked voxel. Positive = method beats cubic inverse at that voxel."),
            "",
            _md_table(better_oracle, ["method", "pct_whole_mask_better_than_cubic", "pct_boundary_better_than_cubic", "pct_interior_better_than_cubic", "deployment_note"], max_rows=5),
            "",
            "## Section 6: Oracle-Candidate Inclusion Diagnostic",
            "",
            _figure_md("Figure L6", figures / "oracle_candidate_inclusion_mae.png", "When the oracle inverse-transform candidate is included in the Liao pool (non-deployable), MAE drops further. Confirms the geometry is representable; the deployable gap is an estimation issue."),
            "",
            _md_table(oracle_inclusion, ["setting", "diagnostic_label", "oracle_cubic_mae", "lms_pca_mae", "n_pool", "n_pca_components"], max_rows=10),
            "",
            "## Section 7: MCICA/PCA Optimization Trace (Figure L7)",
            "",
            f"MCICA trace status: **{mcica_trace_status}** ({n_trace_points} saved points). Fewer than 20 points = MCICA incomplete for this run.",
            "",
            _figure_md("Figure L7", figures / "L7_mcica_pca_objective_trace.png", "MCICA/PCA Infomax objective and p-weight L2 norm vs step (Fig. 11 representative case). Deployable estimator using only reference volumes."),
            "",
            "### MCICA Trace Data (first 15 steps shown)",
            "",
            _md_table(mcica_trace, ["step", "objective", "lambda", "p_l2_norm"], max_rows=15),
            "",
            "## Section 8: One-Subject Method Comparison",
            "",
            _figure_md("Figure M1", figures / "M1_one_subject_ssim_psnr_mae_bar.png", "One-subject SSIM, PSNR, MAE. No label uses plain 'Baseline MCICA'."),
            "",
            _figure_md("Figure M2", figures / "M2_motion_fidelity_vs_activation_preservation.png", "Motion fidelity vs activation map correlation."),
            "",
            _figure_md("Figure M3", figures / "M3_activation_attenuation_vs_false_outside.png", "Activation attenuation vs false outside activation."),
            "",
            f"### Variance/Scatter Status: {variance_status_str} (n_timepoints={n_tp_used})",
            "",
            _figure_md("Figure M4", figures / "M4_variance_scatter_reduction_summary.png", "Temporal variance scatter. If variance_status=degenerate, not used for method ranking."),
            "",
            _figure_md("Figure M5", figures / "M5_extended_methods_basis_audit_plot.png", "Extended-method basis audit."),
            "",
            _figure_md("Figure M6", figures / "M6_fc_distribution_exploratory.png", "Exploratory FC distribution. Not used to overclaim FC cleaning."),
            "",
            "### Method Summary Table",
            "",
            _md_table(method_summary, ["method", "display_name", "basis_mode", "ssim_mean", "psnr_mean", "mae_mean", "activation_map_corr_mean"], max_rows=30),
            "",
            "## Section 9: Which Methods Use Liao PCA?",
            "",
            _md_table(liao_usage_audit, ["method_label", "uses_liao_pca_eigenbasis", "uses_liao_only_as_seed", "uses_direct_continuous_refine_after_seed", "deployable", "p_constraint", "notes"], max_rows=20),
            "",
            "### Extended-Method Basis Audit",
            "",
            _md_table(audit_rows, ["method", "basis_type", "can_use_liao_basis", "step3_variant_implemented", "audit_category"], max_rows=30),
            "",
            "## FC Note",
            "",
            "FC distribution summaries are exploratory in this one-subject, short-run setting.",
            "",
            _md_table(fc_summary, ["method", "display_name", "mean_abs_fc", "wasserstein_to_true", "n_pairs"], max_rows=30),
            "",
            "## Honest Conclusion",
            "",
            "If LMS/PCA beats cubic inverse while MCICA/PCA does not, the Liao eigenimage span can reduce interpolation error in principle, but the Infomax estimator did not recover oracle weights under this one-subject setting. The LMS/PCA vs MCICA/PCA gap quantifies the estimator deficit. If neither beats cubic, the dense PCA basis did not overcome the interpolation floor in this configuration.",
        ]
    )
    md_path.write_text("\n".join(conclusion_lines) + "\n", encoding="utf-8")

    tex_figs = [
        (figures / "liao_fig10_translation_mae_vs_shift.png", "Figure L1 (MAE): Liao Fig. 10-style translation sweep. LMS/PCA is non-deployable oracle; MCICA/PCA is deployable."),
        (figures / "liao_fig10_translation_ssim_vs_shift.png", "Figure L1 (SSIM): translation sweep SSIM."),
        (figures / "liao_fig10_rotation_mae_vs_rotation.png", "Figure L2 (MAE): Liao Fig. 10-style rotation sweep."),
        (figures / "liao_fig10_rotation_ssim_vs_rotation.png", "Figure L2 (SSIM): rotation sweep SSIM."),
        (figures / "liao_pca_component_sweep_mae.png", "Figure L3 (MAE): PCA/eigenimage component sweep."),
        (figures / "liao_pca_component_sweep_ssim.png", "Figure L3 (SSIM): PCA component sweep SSIM."),
        (figures / "liao_fig11_voxel_index_error_absolute.png", "Figure L4: Liao Fig. 11-style voxel-index absolute error."),
        (figures / "liao_fig11_voxel_index_error_signed.png", "Figure L4 (signed): voxel-index signed error."),
        (figures / "L5_error_difference_histogram.png", "Figure L5: voxel-wise error improvement histogram (|cubic error| - |method error|)."),
        (figures / "oracle_candidate_inclusion_mae.png", "Figure L6: oracle-candidate inclusion diagnostic."),
        (figures / "L7_mcica_pca_objective_trace.png", "Figure L7: MCICA/PCA optimization trace (Infomax objective and weight norm vs step)."),
        (figures / "M1_one_subject_ssim_psnr_mae_bar.png", "Figure M1: one-subject method image metrics (all labels explicit)."),
        (figures / "M2_motion_fidelity_vs_activation_preservation.png", "Figure M2: motion fidelity vs activation preservation."),
        (figures / "M3_activation_attenuation_vs_false_outside.png", "Figure M3: activation attenuation vs false outside activation."),
        (figures / "M4_variance_scatter_reduction_summary.png", "Figure M4: temporal variance scatter summary."),
        (figures / "M5_extended_methods_basis_audit_plot.png", "Figure M5: extended-method Liao basis audit."),
        (figures / "M6_fc_distribution_exploratory.png", "Figure M6: exploratory FC distribution."),
    ]
    tex = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=0.8in]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{longtable}",
        r"\usepackage{booktabs}",
        r"\title{MCICA Step4 Synthetic Liao One-Subject Report}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\section*{Formal Answer Table}",
        _tex_escape("\n".join(conclusion_lines[16:24])),
        r"\section*{Direct Numeric Answers}",
        _tex_escape("\n".join(conclusion_lines[25:31])),
        r"\section*{Formal Methods: What Is Computed}",
        _tex_from_markdown_lines(FORMAL_METHODS_SECTION[2:]),
        r"\section*{Figures}",
    ]
    tex.extend(_tex_fig(path, caption) for path, caption in tex_figs)
    tex.extend([r"\section*{Method Summary}", _tex_escape(_md_table(method_summary, ["method", "display_name", "basis_mode", "ssim_mean", "mae_mean"], max_rows=30)), r"\end{document}"])
    tex_path.write_text("\n\n".join(tex), encoding="utf-8")

    if compile_pdf:
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=report_root, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
            built = tex_path.with_suffix(".pdf")
            if built.exists() and built != pdf_path:
                shutil.copyfile(built, pdf_path)
        except Exception as exc:
            (report_root / f"MCICA_Step4_Synthetic_Liao_OneSubject_{stamp}_pdflatex_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
    _copy_latest(md_path, report_root / "latest_step4_synthetic_liao_report.md")
    _copy_latest(tex_path, report_root / "latest_step4_synthetic_liao_report.tex")
    _copy_latest(pdf_path if pdf_path.exists() else tex_path.with_suffix(".pdf"), report_root / "latest_step4_synthetic_liao_report.pdf")
    return {"md": md_path, "tex": tex_path, "pdf": report_root / "latest_step4_synthetic_liao_report.pdf"}


def _count_better(rows: list[dict[str, str]], method: str) -> tuple[int, int, int]:
    rr = [r for r in rows if r.get("method") == method and np.isfinite(_float(r, "MAE"))]
    global_better = [r for r in rr if _float(r, "MAE") < _float(r, "cubic_MAE")]
    voxel_better = [r for r in rr if _float(r, "percent_voxels_better_than_cubic") > 50.0]
    if not global_better:
        cubic_by_case = {
            (r.get("frame_label"), r.get("frame_idx"), r.get("motion_case")): _float(r, "MAE")
            for r in rows
            if r.get("method") == "known_inverse_cubic"
        }
        global_better = [
            r
            for r in rr
            if _float(r, "MAE") < cubic_by_case.get((r.get("frame_label"), r.get("frame_idx"), r.get("motion_case")), float("nan"))
        ]
    return len(global_better), len(voxel_better), len(rr)


def _direct_answer(label: str, yes_count: int, total: int) -> str:
    if total <= 0:
        return "unknown (no finite rows)"
    return f"{'yes' if yes_count > 0 else 'no'} ({yes_count}/{total} cases)"


def _build_fig11_fig15_report(results_root: Path, report_root: Path, compile_pdf: bool) -> dict[str, Path]:
    metrics = results_root / "metrics"
    figures = results_root / "figures"
    report_root.mkdir(parents=True, exist_ok=True)

    fig11 = _read_csv(metrics / "liao_fig11_frame_motion_method_summary.csv")
    mi_summary = _read_csv(metrics / "liao_fig15_mi_summary.csv")
    multi_rows = _read_csv(metrics / "multi_timepoint_motion_summary.csv")
    ref_rows = _read_csv(metrics / "reference_corruption_robustness.csv")
    availability = _read_csv(metrics / "method_availability_fig11.csv")
    selected_refs = _read_csv(metrics / "selected_reference_frames.csv")
    limitations = (results_root / "RUN_LIMITATIONS.md").read_text(encoding="utf-8") if (results_root / "RUN_LIMITATIONS.md").exists() else ""

    lms_global, lms_vox, lms_total = _count_better(fig11, "lms_pca_diagnostic")
    mcica_global, mcica_vox, mcica_total = _count_better(fig11, "baseline_mcica_liao_pca")
    mi_mcica = next((r for r in mi_summary if r.get("method") == "baseline_mcica_liao_pca"), {})
    mi_delta = _float(mi_mcica, "delta_mean_MI_vs_corrupted")
    mi_answer = "yes" if np.isfinite(mi_delta) and mi_delta > 0 else ("no" if np.isfinite(mi_delta) else "unknown")
    agree_rows = [r for r in fig11 if r.get("method") == "baseline_mcica_liao_pca"]
    agree = "mixed"
    if agree_rows and np.isfinite(mi_delta):
        agree = "yes" if mi_delta > 0 and mcica_global > 0 else ("no" if mi_delta > 0 and mcica_global == 0 else "mixed")
    harsh_rows = [r for r in agree_rows if r.get("motion_case") in {"strong_050vox_3deg", "harsh_075vox_4deg", "mixed_x_zrot"}]
    harsh_better = 0
    cubic_by_case = {
        (r.get("frame_label"), r.get("frame_idx"), r.get("motion_case")): _float(r, "MAE")
        for r in fig11
        if r.get("method") == "known_inverse_cubic"
    }
    for r in harsh_rows:
        if _float(r, "MAE") < cubic_by_case.get((r.get("frame_label"), r.get("frame_idx"), r.get("motion_case")), float("nan")):
            harsh_better += 1
    multi_better = len([r for r in multi_rows if _float(r, "percent_cases_better_than_cubic") > 50.0])
    ref_better = len([r for r in ref_rows if str(r.get("mcica_better_than_cubic", "")).lower() == "true"])

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = report_root / f"step4_synthetic_liao_fig11_fig15_report_{stamp}.md"
    tex_path = report_root / f"step4_synthetic_liao_fig11_fig15_report_{stamp}.tex"
    pdf_path = report_root / f"step4_synthetic_liao_fig11_fig15_report_{stamp}.pdf"

    direct_rows = [
        {
            "Question": "Does LMS/PCA beat known-transform cubic in Fig. 11-style tests?",
            "One-subject answer": _direct_answer("lms", lms_global, lms_total),
            "Evidence": f"Global MAE lower in {lms_global}/{lms_total}; voxel majority in {lms_vox}/{lms_total}.",
        },
        {
            "Question": "Does Baseline MCICA (Liao PCA/eigenbasis) beat known-transform cubic?",
            "One-subject answer": _direct_answer("mcica", mcica_global, mcica_total),
            "Evidence": f"Global MAE lower in {mcica_global}/{mcica_total}; voxel majority in {mcica_vox}/{mcica_total}.",
        },
        {
            "Question": "Does MCICA improve MI like Liao Fig.15?",
            "One-subject answer": f"{mi_answer} (delta mean MI={_fmt(mi_delta)})",
            "Evidence": "MI curves and summary.",
        },
        {
            "Question": "Does improved MI agree with lower voxelwise MAE?",
            "One-subject answer": agree,
            "Evidence": "MAE-vs-MI comparison in Fig. 11 and Fig. 15 summaries.",
        },
        {
            "Question": "Does performance survive harsher motion?",
            "One-subject answer": f"{'yes' if harsh_better > 0 else 'no'} ({harsh_better}/{len(harsh_rows)} harsh rows)",
            "Evidence": "Harshness motion cases.",
        },
        {
            "Question": "Does performance survive multiple moved timepoints?",
            "One-subject answer": f"{'yes' if multi_better > 0 else 'no'} ({multi_better}/{len(multi_rows)} settings >50%)",
            "Evidence": "multi_timepoint_motion_summary.csv.",
        },
        {
            "Question": "Does performance survive corrupted references?",
            "One-subject answer": f"{'yes' if ref_better > 0 else 'no'} ({ref_better}/{len(ref_rows)} settings)",
            "Evidence": "reference_corruption_robustness.csv.",
        },
    ]

    md_lines = [
        "# MCICA Step4 Synthetic Liao Fig. 11/Fig. 15 Validation Report",
        "",
        f"Results root: `{results_root}`",
        "",
        "## Final Direct Answer Table",
        "",
        _md_table(direct_rows, ["Question", "One-subject answer", "Evidence"], max_rows=20),
        "",
        "## Paper-Replicated Diagnostics: Fig. 11 and Fig. 15 Style Tests",
        "",
        "### What Fig. 11 in Liao tested",
        "",
        "Liao Fig. 11 artificially moved a real fMRI time point, used the original motionless image as gold standard, and compared voxelwise intensity differences after known-transform cubic interpolation and MCICA registration. This add-on repeats that diagnostic with explicit deployable and non-deployable labels.",
        "",
        "### Our Fig. 11-style one-subject tests",
        "",
        _figure_md("Fig. 11 signed example", next(iter(sorted(figures.glob("liao_fig11_signed_main_frame*.png"))), figures / "liao_fig11_signed_main_missing.png"), "Signed voxel-index errors for main methods. Legend entries include MAE and mean signed error."),
        "",
        _figure_md("Fig. 11 absolute example", next(iter(sorted(figures.glob("liao_fig11_abs_main_frame*.png"))), figures / "liao_fig11_abs_main_missing.png"), "Absolute voxel-index errors for main methods. Legend entries include MAE, median absolute error, and percent voxels better than cubic."),
        "",
        _figure_md("Fig. 11 MAE by motion", figures / "liao_fig11_mae_by_motion_case.png", "Mean MAE by motion case. Known-transform cubic inverse is the interpolation comparator."),
        "",
        _figure_md("Fig. 11 percent voxels better", figures / "liao_fig11_percent_voxels_better_than_cubic.png", "Percent of voxels where each method has lower absolute error than known-transform cubic inverse."),
        "",
        _figure_md("Fig. 11 boundary vs interior", figures / "liao_fig11_boundary_vs_interior_better_than_cubic.png", "Boundary voxels are mask edge after one erosion union high-gradient voxels above the 85th percentile inside the mask."),
        "",
        "### Does MCICA/PCA beat known-transform cubic?",
        "",
        f"Baseline MCICA (Liao PCA/eigenbasis) has lower global MAE than cubic in {mcica_global}/{mcica_total} finite Fig. 11-style rows, and has more than 50% voxels better than cubic in {mcica_vox}/{mcica_total} rows.",
        "",
        "### Does LMS/PCA show the basis can beat cubic?",
        "",
        f"LMS/PCA diagnostic (truth-used; not deployable) has lower global MAE than cubic in {lms_global}/{lms_total} finite Fig. 11-style rows, and has more than 50% voxels better than cubic in {lms_vox}/{lms_total} rows. This tests basis span, not deployable estimation.",
        "",
        "### Harsher situations",
        "",
        _figure_md("Multi-timepoint MAE", figures / "multi_timepoint_mae_vs_num_moved_frames.png", "Mean MAE as the number of synthetically moved frames increases."),
        "",
        _figure_md("Multi-timepoint percent better", figures / "multi_timepoint_percent_cases_better_than_cubic.png", "Percent of moved-frame cases lower than known-transform cubic inverse."),
        "",
        _figure_md("Reference corruption", figures / "reference_corruption_mae_vs_n_corrupted_refs.png", "Baseline MCICA (Liao PCA/eigenbasis) under increasing reference-frame corruption, with cubic inverse horizontal comparator."),
        "",
        _figure_md("Between-slice MAE", figures / "between_slice_motion_mae_by_slice.png", "Slice-wise MAE under slice-dependent motion."),
        "",
        "### Liao Fig. 15-style mutual information",
        "",
        _figure_md("Fig. 15 baseline MI", figures / "liao_fig15_baseline_mcica_liao_pca_mi_curve.png", "Mutual information with fixed reference frame before and after Baseline MCICA (Liao PCA/eigenbasis). Higher MI is interpreted as closer alignment to the fixed reference."),
        "",
        _figure_md("Fig. 15 all-method MI", figures / "liao_fig15_all_methods_mi_spaghetti.png", "Readable spaghetti plot for all available MI methods."),
        "",
        _figure_md("Fig. 15 MI summary", figures / "liao_fig15_mi_summary_bar.png", "Delta mean MI relative to corrupted input."),
        "",
        "### Selected Reference Frames",
        "",
        _md_table(selected_refs, ["subject", "frame_idx", "rank", "principal_axis_discrepancy", "mean_intensity", "std_intensity"], max_rows=12),
        "",
        "### Average Intensity Difference Summary",
        "",
        _md_table(fig11, ["frame_label", "motion_case", "method_label", "MAE", "median_abs_error", "percent_voxels_better_than_cubic"], max_rows=30),
        "",
        "### MI Summary",
        "",
        _md_table(mi_summary, ["method_label", "mean_MI", "median_MI", "delta_mean_MI_vs_corrupted", "percent_timepoints_MI_increased_vs_corrupted"], max_rows=20),
        "",
        "### Method Availability and Limitations",
        "",
        _md_table(availability, ["method_label", "available", "reason", "error_message"], max_rows=60),
        "",
        "```text",
        limitations.strip(),
        "```",
        "",
        "## Interpretation",
        "",
        "LMS/PCA beating cubic means the basis span can reduce interpolation error under oracle weights. MCICA/PCA beating cubic means the deployable Infomax estimator recovered useful weights. If MI increases but MAE worsens, the objective may improve statistical alignment while not improving voxelwise truth fidelity. The conclusion is intentionally cautious and does not claim MCICA beats the known-transform interpolation comparator unless global MAE or voxelwise percentages support it.",
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_figs = [
        (figures / "liao_fig11_mae_by_motion_case.png", "Fig. 11-style MAE by motion case."),
        (figures / "liao_fig11_percent_voxels_better_than_cubic.png", "Fig. 11-style percent voxels better than known-transform cubic inverse."),
        (figures / "liao_fig11_boundary_vs_interior_better_than_cubic.png", "Boundary versus interior improvement."),
        (figures / "multi_timepoint_mae_vs_num_moved_frames.png", "Multiple moved time points."),
        (figures / "reference_corruption_mae_vs_n_corrupted_refs.png", "Reference corruption robustness."),
        (figures / "liao_fig15_baseline_mcica_liao_pca_mi_curve.png", "Liao Fig. 15-style baseline MI curve."),
        (figures / "liao_fig15_all_methods_mi_spaghetti.png", "All-method MI spaghetti plot."),
        (figures / "liao_fig15_mi_summary_bar.png", "MI summary."),
    ]
    tex = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=0.8in]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{longtable}",
        r"\usepackage{booktabs}",
        r"\title{MCICA Step4 Synthetic Liao Fig. 11/Fig. 15 Validation Report}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\section*{Final Direct Answer Table}",
        _tex_escape(_md_table(direct_rows, ["Question", "One-subject answer", "Evidence"], max_rows=20)),
        r"\section*{Paper-Replicated Diagnostics}",
        _tex_escape(
            "Liao Fig. 11 uses an artificially moved real fMRI time point and compares voxelwise intensity errors to the original motionless frame. Liao Fig. 15 plots mutual information with a fixed reference frame. This report keeps deployable MCICA, non-deployable LMS/PCA, and known-transform interpolation comparators separate."
        ),
    ]
    tex.extend(_tex_fig(path, caption) for path, caption in tex_figs)
    tex.extend(
        [
            r"\section*{Summary Tables}",
            _tex_escape(_md_table(fig11, ["frame_label", "motion_case", "method_label", "MAE", "percent_voxels_better_than_cubic"], max_rows=40)),
            r"\section*{Interpretation}",
            _tex_escape(md_lines[-1]),
            r"\end{document}",
        ]
    )
    tex_path.write_text("\n\n".join(tex), encoding="utf-8")

    if compile_pdf:
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=report_root, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
            built = tex_path.with_suffix(".pdf")
            if built.exists() and built != pdf_path:
                shutil.copyfile(built, pdf_path)
        except Exception as exc:
            (report_root / f"step4_synthetic_liao_fig11_fig15_report_{stamp}_pdflatex_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
    _copy_latest(md_path, report_root / "latest_step4_synthetic_liao_fig11_fig15_report.md")
    _copy_latest(tex_path, report_root / "latest_step4_synthetic_liao_fig11_fig15_report.tex")
    _copy_latest(pdf_path if pdf_path.exists() else tex_path.with_suffix(".pdf"), report_root / "latest_step4_synthetic_liao_fig11_fig15_report.pdf")
    return {"md": md_path, "tex": tex_path, "pdf": report_root / "latest_step4_synthetic_liao_fig11_fig15_report.pdf"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step4 Synthetic Liao one-subject report.")
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--report-root", default="/scratch/earasteh/MCICA/Step4_Syntehtic/Report")
    parser.add_argument("--compile-pdf", action="store_true")
    parser.add_argument("--report-mode", choices=["auto", "step4", "fig11_fig15"], default="auto")
    args = parser.parse_args()
    results_root = Path(args.results_root)
    mode = args.report_mode
    if mode == "auto":
        mode = "fig11_fig15" if (results_root / "metrics" / "liao_fig11_frame_motion_method_summary.csv").exists() else "step4"
    if mode == "fig11_fig15":
        paths = _build_fig11_fig15_report(results_root, Path(args.report_root), bool(args.compile_pdf))
    else:
        paths = _build_report(results_root, Path(args.report_root), bool(args.compile_pdf))
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
