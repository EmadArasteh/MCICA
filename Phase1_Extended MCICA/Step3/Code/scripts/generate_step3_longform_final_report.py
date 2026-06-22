#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_RESULTS_ROOT = Path("/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906")
DEFAULT_REPORT_ROOT = Path("/scratch/earasteh/MCICA/Step3/Report")
DEFAULT_STEP2_TEX = Path("/scratch/earasteh/MCICA/Step 2/Report/MCICA_Step2_liao_partial_xp101_xp109_20260525_043032.tex")
DEFAULT_ARCHIVE_ROOT = Path("/scratch/earasteh/MCICA/Step3/Results/archive")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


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


def _tex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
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
    return "".join(replacements.get(ch, ch) for ch in text)


def _tex_path(path: Path) -> str:
    return r"\detokenize{" + str(path) + "}"


def _shorten(text: Any, max_len: int = 90) -> str:
    s = str(text)
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _table(rows: list[dict[str, Any]], cols: list[tuple[str, str]], max_rows: int = 25, font: str = r"\scriptsize") -> str:
    if not rows:
        return r"\begin{quote}\emph{No rows available.}\end{quote}"
    widths = "|".join(["p{0.20\\linewidth}" for _ in cols])
    out = [font, r"\begin{longtable}{" + widths + "}", r"\toprule"]
    out.append(" & ".join(_tex_escape(label) for _, label in cols) + r"\\")
    out.append(r"\midrule")
    out.append(r"\endhead")
    for row in rows[:max_rows]:
        vals = []
        for key, _ in cols:
            val = row.get(key, "")
            if isinstance(val, float):
                vals.append(_fmt(val))
            else:
                try:
                    fv = float(val)
                    vals.append(_fmt(fv) if np.isfinite(fv) else _tex_escape(_shorten(val)))
                except Exception:
                    vals.append(_tex_escape(_shorten(val)))
        out.append(" & ".join(vals) + r"\\")
    out.append(r"\bottomrule")
    out.append(r"\end{longtable}")
    out.append(r"\normalsize")
    return "\n".join(out)


def _figure(path: Path, caption: str, width: str = r"0.96\linewidth", height: str = r"0.74\textheight") -> str:
    if not path.exists():
        return r"\begin{quote}\textbf{Missing figure:} " + _tex_escape(path) + r"\end{quote}"
    return "\n".join(
        [
            r"\begin{figure}[p]",
            r"\centering",
            rf"\includegraphics[width={width},height={height},keepaspectratio]{{{_tex_path(path)}}}",
            rf"\caption{{{_tex_escape(caption)}}}",
            r"\end{figure}",
            r"\clearpage",
        ]
    )


def _section(title: str) -> str:
    return r"\section{" + _tex_escape(title) + "}"


def _subsection(title: str) -> str:
    return r"\subsection{" + _tex_escape(title) + "}"


def _archive_report(report_root: Path, archive_root: Path) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = archive_root / f"reports_previous_{stamp}"
    archive.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    for path in sorted(report_root.iterdir()):
        if path.is_file():
            shutil.move(str(path), str(archive / path.name))
    return archive


def _count_fig11(fig11_rows: list[dict[str, str]], method: str) -> dict[str, Any]:
    cubic = {
        (r.get("frame_label"), r.get("frame_idx"), r.get("motion_case")): _float(r, "MAE")
        for r in fig11_rows
        if r.get("method") == "known_inverse_cubic"
    }
    rows = [r for r in fig11_rows if r.get("method") == method and np.isfinite(_float(r, "MAE"))]
    global_better = [
        r
        for r in rows
        if _float(r, "MAE") < cubic.get((r.get("frame_label"), r.get("frame_idx"), r.get("motion_case")), float("nan"))
    ]
    voxel_better = [r for r in rows if _float(r, "percent_voxels_better_than_cubic") > 50.0]
    return {
        "total": len(rows),
        "global_better": len(global_better),
        "voxel_majority": len(voxel_better),
        "mean_mae": float(np.nanmean([_float(r, "MAE") for r in rows])) if rows else float("nan"),
        "mean_pct_better": float(np.nanmean([_float(r, "percent_voxels_better_than_cubic") for r in rows])) if rows else float("nan"),
    }


def _best_rows(rows: list[dict[str, str]], metric: str, n: int = 8, reverse: bool = False) -> list[dict[str, str]]:
    finite = [r for r in rows if np.isfinite(_float(r, metric))]
    return sorted(finite, key=lambda r: _float(r, metric), reverse=reverse)[:n]


def _figure_inventory(fig_dir: Path) -> dict[str, list[Path]]:
    figs = sorted([p for p in fig_dir.iterdir() if p.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg"}]) if fig_dir.exists() else []
    return {
        "all": figs,
        "fig10": [p for p in figs if p.name.startswith("liao_fig10") or p.name.startswith("liao_pca_component")],
        "fig11_main": [p for p in figs if p.name.startswith("liao_fig11_") and "_main_" in p.name],
        "fig11_all": [p for p in figs if p.name.startswith("liao_fig11_") and ("_frame" in p.name or "better_than_cubic" in p.name or "boundary" in p.name or "mae_by" in p.name or "percent" in p.name)],
        "summary": [
            p
            for p in figs
            if p.name
            in {
                "M1_one_subject_ssim_psnr_mae_bar.png",
                "M2_motion_fidelity_vs_activation_preservation.png",
                "M3_activation_attenuation_vs_false_outside.png",
                "M4_variance_scatter_reduction_summary.png",
                "M5_extended_methods_basis_audit_plot.png",
                "M6_fc_distribution_exploratory.png",
                "L5_error_difference_histogram.png",
                "L7_mcica_pca_objective_trace.png",
                "voxelwise_better_than_oracle_histogram.png",
                "oracle_candidate_inclusion_mae.png",
                "liao_fig15_baseline_mcica_liao_pca_mi_curve.png",
                "liao_fig15_all_methods_mi_spaghetti.png",
                "liao_fig15_all_methods_mi_spaghetti_split.png",
                "liao_fig15_mi_summary_bar.png",
                "liao_fig15_extended_core_methods_mi.png",
                "liao_fig15_extended_liao_methods_mi.png",
                "liao_fig15_extended_all_methods_mi_spaghetti.png",
                "liao_fig15_extended_mi_summary_bar.png",
                "liao_fig15_first_timepoint_core_methods_mi.png",
                "liao_fig15_first_timepoint_liao_methods_mi.png",
                "liao_fig15_first_timepoint_all_methods_mi_spaghetti.png",
                "liao_fig15_first_timepoint_mi_summary_bar.png",
                "multi_timepoint_mae_vs_num_moved_frames.png",
                "multi_timepoint_percent_cases_better_than_cubic.png",
                "reference_corruption_mae_vs_n_corrupted_refs.png",
                "between_slice_motion_mae_by_slice.png",
                "between_slice_motion_voxel_error.png",
                "variance_case_study.png",
                "variance_scatter_detail.png",
            }
        ],
    }


def _direct_answer_table(fig11: list[dict[str, str]], mi_summary: list[dict[str, str]], multi: list[dict[str, str]], refcorr: list[dict[str, str]]) -> str:
    lms = _count_fig11(fig11, "lms_pca_diagnostic")
    mcica = _count_fig11(fig11, "baseline_mcica_liao_pca")
    mi = next((r for r in mi_summary if r.get("method") == "baseline_mcica_liao_pca"), {})
    mi_delta = _float(mi, "delta_mean_MI_vs_corrupted")
    multi_good = len([r for r in multi if _float(r, "percent_cases_better_than_cubic") > 50.0])
    ref_good = len([r for r in refcorr if str(r.get("mcica_better_than_cubic", "")).lower() == "true"])
    rows = [
        {
            "question": "Does LMS/PCA beat known-transform cubic in Fig. 11-style tests?",
            "answer": f"{'yes' if lms['global_better'] > 0 else 'no'}: global MAE {lms['global_better']}/{lms['total']}, voxel majority {lms['voxel_majority']}/{lms['total']}",
            "evidence": "liao_fig11_frame_motion_method_summary.csv",
        },
        {
            "question": "Does Baseline MCICA (Liao PCA/eigenbasis) beat known-transform cubic?",
            "answer": f"{'yes' if mcica['global_better'] > 0 else 'no'}: global MAE {mcica['global_better']}/{mcica['total']}, voxel majority {mcica['voxel_majority']}/{mcica['total']}",
            "evidence": "Fig. 11 global MAE and voxel percentages",
        },
        {
            "question": "Does MCICA improve mutual information like Liao Fig. 15?",
            "answer": f"{'yes' if np.isfinite(mi_delta) and mi_delta > 0 else 'no'}: delta mean MI={_fmt(mi_delta)}",
            "evidence": "liao_fig15_mi_summary.csv",
        },
        {
            "question": "Does performance survive multiple moved timepoints?",
            "answer": f"{'yes' if multi_good > 0 else 'mixed/no'}: {multi_good}/{len(multi)} settings above 50 percent better-than-cubic",
            "evidence": "multi_timepoint_motion_summary.csv",
        },
        {
            "question": "Does performance survive corrupted references?",
            "answer": f"{'yes' if ref_good > 0 else 'mixed/no'}: {ref_good}/{len(refcorr)} settings lower than cubic",
            "evidence": "reference_corruption_robustness.csv",
        },
    ]
    return _table(rows, [("question", "Question"), ("answer", "One-subject answer"), ("evidence", "Evidence")], max_rows=10, font=r"\small")


def _methodology_text(meta: dict[str, Any], mi_meta: dict[str, Any]) -> str:
    bold_shape = meta.get("bold_shape", ["?", "?", "?", "?"])
    subject = meta.get("subject", "sub-xp101")
    dataset_root = meta.get("dataset_root", "/scratch/earasteh/MCICA/Data")
    paper_config = meta.get("paper_config", "liao_full_375_pca100")
    refs = meta.get("reference_metadata", {}).get("reference_indices", [])
    mask = meta.get("reference_metadata", {}).get("mask", {})
    return "\n".join(
        [
            _section("Data, Reference Frames, Mask, and Motion Model"),
            rf"The Step3 final report uses subject \texttt{{{_tex_escape(subject)}}} from \texttt{{{_tex_escape(dataset_root)}}}. The BOLD shape recorded by the integrated run is \texttt{{{_tex_escape(bold_shape)}}}. The paper configuration is \texttt{{{_tex_escape(paper_config)}}}.",
            "",
            rf"The selected low-motion reference ensemble was \texttt{{{_tex_escape(refs)}}}. Selection follows the Step2/Liao principal-axis discrepancy logic: compute downsampled weighted principal-axis features for each time point, estimate pairwise rigid discrepancy under sign-consistent axes, choose the medoid, and keep the nearest neighbours. This is the one-subject analogue of the Step2 v2 report's medoid-neighbour reference logic.",
            "",
            rf"The analysis mask was built from the selected-reference mean and a clean frame using the Step3 \texttt{{auto\_union}} brain-mask rule. The saved mask metadata reports {int(mask.get('n_voxels', 0) or 0)} voxels out of {int(mask.get('total_voxels', 0) or 0)} total voxels, with volume fraction {_fmt(mask.get('mask_volume_fraction'))}. Metrics are computed inside this mask unless explicitly marked as display-only.",
            "",
            r"Synthetic motion uses six rigid parameters $[t_x,t_y,t_z,r_x,r_y,r_z]$ in voxel and degree units. Rotations are applied about the image center using the Step3 transform convention. The known-transform inverse is not a deployable method; it is a comparator with perfect physical motion knowledge but still pays interpolation cost.",
            "",
            r"Step3 explicitly separates three scientific objects: (i) known-transform cubic inverse interpolation, (ii) LMS/PCA diagnostic reconstructions that use the truth volume and are therefore non-deployable, and (iii) deployable MCICA/PCA estimators that use reference frames and an Infomax-style objective. This separation is the central interpretive safeguard in the final report.",
            "",
            _subsection("Mutual Information Estimator"),
            rf"Fig. 15-style mutual information uses a fixed reference time point and histogram MI inside the brain mask. The saved metadata records {mi_meta.get('n_bins', 'NA')} bins, mask definition \texttt{{{_tex_escape(mi_meta.get('mask_definition', 'NA'))}}}, intensity handling \texttt{{{_tex_escape(mi_meta.get('intensity_normalization', 'NA'))}}}, reference time point \texttt{{{_tex_escape(mi_meta.get('reference_timepoint', 'NA'))}}}, and raw-vs-normalized status \texttt{{{_tex_escape(mi_meta.get('whether_mi_is_raw_or_normalized', 'raw'))}}}. Higher MI is interpreted only as closer statistical alignment to the fixed reference, not as proof of better activation preservation.",
        ]
    )


def _hyperparameter_text() -> str:
    rows = [
        {"method": "Known-transform cubic inverse", "deployable": "No", "basis": "None", "key": "Exact inverse rigid transform, cubic interpolation order=3. Perfect synthetic transform knowledge."},
        {"method": "LMS/PCA diagnostic (truth-used; not deployable)", "deployable": "No", "basis": "Liao PCA/eigenbasis", "key": "Least-squares weights fitted directly to the clean target x0; tests representational capacity only."},
        {"method": "Baseline MCICA (Liao PCA/eigenbasis)", "deployable": "Yes", "basis": "Liao full 375 PCA up to 100 components", "key": "Infomax joint optimization over W, p, lambda; unit-L2 p constraint; core benchmark liao steps 300; Fig11 validation full profile liao steps 300."},
        {"method": "Baseline MCICA (legacy Step2 raw basis)", "deployable": "Yes", "basis": "Legacy transformed-copy basis", "key": "Principal-axis prealignment plus transformed-copy basis; no Liao PCA reduction."},
        {"method": "Flow MCICA (Liao PCA/eigenbasis)", "deployable": "Yes", "basis": "Weighted Liao PCA rows", "key": "Tiny normalizing-flow objective; GPU used when torch CUDA is available; full profile flow steps at least 10."},
        {"method": "Adaptive Static (Liao PCA/eigenbasis)", "deployable": "Yes", "basis": "Liao dense PCA weighted-sum", "key": "Coarse/local adaptive CEM on Liao PCA candidate rows."},
        {"method": "Adaptive Direct Refine (Liao seed)", "deployable": "Yes", "basis": "Continuous rigid after seed", "key": "Powell or coordinate-search masked-MSE refinement seeded from Liao-family estimate; full direct maxiter 12."},
        {"method": "Adaptive Hybrid (Liao seed)", "deployable": "Yes", "basis": "Iterative seed plus direct refine", "key": "Iterative adaptive MCICA seed followed by direct continuous refinement."},
        {"method": "FSL MCFLIRT default", "deployable": "External comparator", "basis": "Rigid registration", "key": "Enabled by Slurm wrapper when FSL module is available; failures are recorded in RUN_LIMITATIONS."},
    ]
    return "\n".join(
        [
            _section("Method Families and Hyperparameters"),
            "The following table gives the method-level interpretation and the hyperparameter settings that matter for reading the Step3 results. Exact per-run metadata are also saved in the metrics JSON and CSV files in the integrated results folder.",
            _table(rows, [("method", "Method"), ("deployable", "Deployable?"), ("basis", "Basis / model"), ("key", "Technical details and hyperparameters")], max_rows=20, font=r"\scriptsize"),
            r"The Liao PCA/eigenbasis pool follows the paper-inspired full setting: rotations on $[-2,-1,0,1,2]^\circ$ for each Euler axis plus two random translations per rotation in $[-0.25,0.25]$ voxels, with identity included and duplicate transforms removed. PCA retains up to 100 components at 99.9 percent variance, with a minimum of 20 components unless a method-specific cap is used.",
        ]
    )


def _visual_overlay_section(results_root: Path) -> str:
    return "\n\n".join(
        [
            _section("Visual Intuition and Residual Overlay Figures"),
            "These figures restore the more visual report style from Version1: first a clean-versus-corrupted mismatch intuition panel, then a residual-underlay comparison showing where each correction method still disagrees with the truth anatomy at representative time points.",
            _figure(
                results_root / "figures" / "figure2_motion_intuition.png",
                "Synthetic motion intuition: translation, rotation, and combined rigid-motion examples. Absolute and signed mismatch maps show how interpolation error appears after motion corruption.",
                width=r"0.98\linewidth",
                height=r"0.82\textheight",
            ),
            _figure(
                results_root / "figures" / "figure13_residual_examples.png",
                "Residual left after correction: truth anatomy as grayscale underlay, residual |Imethod-Itruth| as color overlay, with per-panel SSIM, PSNR, and MAE annotations.",
                width=r"0.99\linewidth",
                height=r"0.82\textheight",
            ),
        ]
    )


def _results_sections(results_root: Path, figs: dict[str, list[Path]]) -> str:
    metrics = results_root / "metrics"
    method_summary = _read_csv(metrics / "one_subject_method_summary.csv")
    case_rows = _read_csv(metrics / "one_subject_case_metrics.csv")
    fig11 = _read_csv(metrics / "liao_fig11_frame_motion_method_summary.csv")
    mi_summary = _read_csv(metrics / "liao_fig15_mi_summary.csv")
    ext_mi = _read_csv(metrics / "liao_fig15_extended_mi_summary.csv")
    ext_mi_avail = _read_csv(metrics / "liao_fig15_extended_method_availability.csv")
    first_tp_mi = _read_csv(metrics / "liao_fig15_first_timepoint_mi_summary.csv")
    fc = _read_csv(metrics / "fc_distribution_summary.csv")
    availability = _read_csv(metrics / "method_availability_fig11.csv")
    multi = _read_csv(metrics / "multi_timepoint_motion_summary.csv")
    refcorr = _read_csv(metrics / "reference_corruption_robustness.csv")
    selected_refs = _read_csv(metrics / "selected_reference_frames.csv")
    interpolation = _read_csv(metrics / "interpolation_floor_summary.csv")
    lms = _count_fig11(fig11, "lms_pca_diagnostic")
    mcica = _count_fig11(fig11, "baseline_mcica_liao_pca")
    limitations = (results_root / "RUN_LIMITATIONS.md").read_text(encoding="utf-8") if (results_root / "RUN_LIMITATIONS.md").exists() else "No RUN_LIMITATIONS.md found."

    parts: list[str] = [
        _section("Executive Summary and Direct Answers"),
        _direct_answer_table(fig11, mi_summary, multi, refcorr),
        rf"Across the Fig. 11-style validation grid, LMS/PCA diagnostic has lower global MAE than known-transform cubic inverse in {lms['global_better']}/{lms['total']} cases and a voxel-majority win in {lms['voxel_majority']}/{lms['total']} cases. This is an oracle representational result because LMS/PCA uses the clean target.",
        rf"Baseline MCICA (Liao PCA/eigenbasis) has lower global MAE than known-transform cubic inverse in {mcica['global_better']}/{mcica['total']} cases and a voxel-majority win in {mcica['voxel_majority']}/{mcica['total']} cases. This is the deployable estimator result and must not inherit the LMS/PCA diagnostic claim.",
        "",
        _section("Overall Step3 Method Comparison"),
        _table(
            method_summary,
            [
                ("display_name", "Method"),
                ("basis_mode", "Basis mode"),
                ("ssim_mean", "SSIM"),
                ("psnr_mean", "PSNR"),
                ("mae_mean", "MAE"),
                ("activation_map_corr_mean", "Activation corr."),
                ("runtime_sec_mean", "Runtime s"),
            ],
            max_rows=40,
        ),
        _figure(results_root / "figures" / "M1_one_subject_ssim_psnr_mae_bar.png", "One-subject SSIM, PSNR, and MAE summary for all Step3 methods."),
        _figure(results_root / "figures" / "M2_motion_fidelity_vs_activation_preservation.png", "Motion fidelity versus activation preservation."),
        _figure(results_root / "figures" / "M3_activation_attenuation_vs_false_outside.png", "Activation attenuation versus false outside activation."),
        _figure(results_root / "figures" / "M5_extended_methods_basis_audit_plot.png", "Extended-method audit showing which methods use the Liao PCA/eigenbasis versus legacy or seed-only logic."),
        _section("Known-Transform Cubic Inverse and Interpolation Floor"),
        "The known-transform cubic inverse is the central comparator. It knows the exact synthetic transform but still incurs interpolation/resampling error. A method only beats this comparator when its voxelwise error relative to the clean target is lower than cubic inverse, either globally by MAE or locally by the percent of voxels with lower absolute error.",
        _table(interpolation, [("case_id", "Case"), ("method", "Method"), ("mae", "MAE"), ("oracle_cubic_mae", "Cubic MAE"), ("mae_minus_oracle", "MAE minus cubic"), ("below_oracle_cubic", "Below cubic?")], max_rows=30),
        _section("Liao Fig. 10-Style PCA and Motion Sweeps"),
        "These figures reproduce the spirit of Liao Fig. 10: the target volume is synthetically displaced over translation and rotation sweeps, then the Liao PCA/eigenimage basis is tested against the known-transform cubic inverse. The report separates LMS/PCA diagnostic curves from deployable MCICA/PCA curves.",
    ]
    for fig in figs["fig10"]:
        parts.append(_figure(fig, f"Liao Fig. 10-style diagnostic: {fig.stem}."))

    parts.extend(
        [
            _section("Liao Fig. 11-Style Voxel-Index Error Tests"),
            "These plots follow the logic of Liao Fig. 11: a real fMRI frame is artificially moved, corrected, and compared voxel-by-voxel to the original motionless frame. Legends include average intensity differences. Main-method panels emphasize moved image, known-transform cubic inverse, LMS/PCA diagnostic, and Baseline MCICA (Liao PCA/eigenbasis). Expanded panels include additional available methods.",
            _table(
                _best_rows(fig11, "MAE", n=18),
                [("frame_label", "Frame"), ("motion_case", "Motion case"), ("method_label", "Method"), ("MAE", "MAE"), ("median_abs_error", "Median abs."), ("percent_voxels_better_than_cubic", "% voxels better than cubic")],
                max_rows=18,
            ),
            _figure(results_root / "figures" / "liao_fig11_mae_by_motion_case.png", "Fig. 11-style mean MAE by motion case."),
            _figure(results_root / "figures" / "liao_fig11_percent_voxels_better_than_cubic.png", "Percent voxels where each method beats known-transform cubic inverse."),
            _figure(results_root / "figures" / "liao_fig11_boundary_vs_interior_better_than_cubic.png", "Boundary versus interior voxel behavior relative to cubic inverse."),
            _figure(results_root / "figures" / "L5_error_difference_histogram.png", "Histogram of voxelwise error difference: positive values mean the method has lower absolute error than cubic inverse."),
            _figure(results_root / "figures" / "voxelwise_better_than_oracle_histogram.png", "Voxelwise better-than-cubic histogram from the core Step3 diagnostic."),
            _section("Mutual Information: Liao Fig. 15-Style Diagnostic"),
            "Liao Fig. 15 plots mutual information between a fixed reference time point and subsequent time points. Step3 computes this for corrupted input, known inverse cubic, and Baseline MCICA (Liao PCA/eigenbasis). Higher MI is a registration-style diagnostic, not a full biological-validity proof.",
            _table(mi_summary, [("method_label", "Method"), ("mean_MI", "Mean MI"), ("median_MI", "Median MI"), ("delta_mean_MI_vs_corrupted", "Delta vs corrupted"), ("percent_timepoints_MI_increased_vs_corrupted", "% timepoints increased")], max_rows=20),
            _figure(results_root / "figures" / "liao_fig15_baseline_mcica_liao_pca_mi_curve.png", "Liao Fig. 15-style MI curve for Baseline MCICA (Liao PCA/eigenbasis)."),
            _figure(results_root / "figures" / "liao_fig15_all_methods_mi_spaghetti.png", "All-method MI spaghetti plot with distinct markers and colors."),
            _figure(results_root / "figures" / "liao_fig15_all_methods_mi_spaghetti_split.png", "Split/compact MI spaghetti plot."),
            _figure(results_root / "figures" / "liao_fig15_mi_summary_bar.png", "MI summary: delta mean MI relative to corrupted input."),
            _subsection("Extended MCICA-Family Mutual Information on Saved Corrected Outputs"),
            "The preceding Fig. 15-style plot is the paper-style synthetic sequence. To make all extended MCICA methods directly comparable without recomputing correction, Step3 also computes MI from the saved benchmark corrected-output 4D files. Every curve below uses the same saved benchmark timepoints, the same fixed clean/true reference frame, the same brain mask, the same histogram MI estimator, and includes corrupted input as the comparator.",
            _table(ext_mi, [("method_label", "Method"), ("mean_MI", "Mean MI"), ("median_MI", "Median MI"), ("delta_mean_MI_vs_corrupted", "Delta vs corrupted"), ("percent_timepoints_MI_increased_vs_corrupted", "% timepoints increased")], max_rows=40),
            _figure(results_root / "figures" / "liao_fig15_extended_core_methods_mi.png", "Extended MI for corrupted input, known-transform cubic inverse, Baseline MCICA legacy, and Baseline MCICA (Liao PCA/eigenbasis)."),
            _figure(results_root / "figures" / "liao_fig15_extended_liao_methods_mi.png", "Extended MI for Liao PCA/eigenbasis and Liao-seeded MCICA-family methods, with corrupted input and cubic inverse shown for comparison."),
            _figure(results_root / "figures" / "liao_fig15_extended_all_methods_mi_spaghetti.png", "Extended all-method MI spaghetti plot from saved corrected outputs. Corrupted input is the baseline comparator."),
            _figure(results_root / "figures" / "liao_fig15_extended_mi_summary_bar.png", "Extended MI summary: delta mean MI relative to corrupted input for all saved Step3 methods."),
            _subsection("Paper-Faithful First-Time-Point Mutual Information"),
            "The paper's Fig. 15 wording is MI between the first time point and subsequent time points, before and after correction. To match that convention directly, Step3 also computes MI within each saved method output: the first saved/corrected time point is the reference for that same method's subsequent saved/corrected time points. The corrupted input curve is included as the before-correction comparator. Because the integrated benchmark saved six representative volumes, the x-axis uses their original fMRI source frame indices rather than every acquired frame.",
            _table(first_tp_mi, [("method_label", "Method"), ("mean_MI", "Mean MI"), ("median_MI", "Median MI"), ("delta_mean_MI_vs_corrupted", "Delta vs corrupted"), ("percent_timepoints_MI_increased_vs_corrupted", "% timepoints increased")], max_rows=40),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_core_methods_mi.png", "Paper-faithful Fig. 15-style MI: each curve compares its first saved time point with subsequent saved time points; core methods shown with corrupted input."),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_liao_methods_mi.png", "Paper-faithful Fig. 15-style MI for Liao PCA/eigenbasis and Liao-seeded MCICA-family methods."),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_all_methods_mi_spaghetti.png", "Paper-faithful Fig. 15-style all-method spaghetti plot: first time point versus subsequent time points, with corrupted input as comparator."),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_mi_summary_bar.png", "Paper-faithful first-timepoint MI summary: delta mean MI relative to corrupted input."),
            _section("Functional Connectivity and Variance Diagnostics"),
            "FC distribution summaries are exploratory in this one-subject Step3 run. They are included to match the Step2 reporting style, but they should not be over-interpreted as a full FC-cleaning validation.",
            _table(fc, [("display_name", "Method"), ("fc_mean", "FC mean"), ("fc_std", "FC std"), ("mean_abs_fc", "Mean abs FC"), ("wasserstein_to_true", "Wasserstein to truth"), ("n_pairs", "Pairs")], max_rows=30),
            _figure(results_root / "figures" / "M6_fc_distribution_exploratory.png", "Exploratory FC distribution across method outputs."),
            _figure(results_root / "figures" / "M4_variance_scatter_reduction_summary.png", "Temporal variance/scatter reduction summary."),
            _figure(results_root / "figures" / "variance_case_study.png", "Variance case-study visualization."),
            _figure(results_root / "figures" / "variance_scatter_detail.png", "Detailed variance scatter plot."),
            _section("Robustness and Harshness Panels"),
            _table(multi, [("mode", "Mode"), ("n_moved_timepoints", "Moved frames"), ("method", "Method"), ("mean_MAE", "Mean MAE"), ("mean_cubic_MAE", "Cubic MAE"), ("percent_cases_better_than_cubic", "% cases better")], max_rows=20),
            _table(refcorr, [("n_corrupted_reference_frames", "Corrupted refs"), ("baseline_mcica_liao_pca_MAE", "MCICA/PCA MAE"), ("known_inverse_cubic_MAE", "Cubic MAE"), ("mcica_better_than_cubic", "MCICA below cubic?")], max_rows=20),
            _figure(results_root / "figures" / "multi_timepoint_mae_vs_num_moved_frames.png", "Mean MAE as the number of moved timepoints increases."),
            _figure(results_root / "figures" / "multi_timepoint_percent_cases_better_than_cubic.png", "Percent of multi-timepoint cases lower than cubic inverse."),
            _figure(results_root / "figures" / "reference_corruption_mae_vs_n_corrupted_refs.png", "Reference corruption robustness for Baseline MCICA (Liao PCA/eigenbasis)."),
            _figure(results_root / "figures" / "between_slice_motion_mae_by_slice.png", "Slice-wise MAE under between-slice motion."),
            _figure(results_root / "figures" / "between_slice_motion_voxel_error.png", "Voxel-index error under between-slice motion."),
            _section("Selected Reference Frames and Availability Audit"),
            _table(selected_refs, [("subject", "Subject"), ("frame_idx", "Frame"), ("rank", "Rank"), ("principal_axis_discrepancy", "PA discrepancy"), ("mean_intensity", "Mean intensity"), ("std_intensity", "Std intensity")], max_rows=12),
            _table(availability, [("method_label", "Method"), ("available", "Available?"), ("reason", "Reason"), ("error_message", "Error")], max_rows=80),
            _subsection("Extended MI Availability"),
            _table(ext_mi_avail, [("method_label", "Method"), ("available", "Available?"), ("reason", "Corrected-output source or error")], max_rows=40),
            _section("Limitations and Conservative Interpretation"),
            r"\begin{verbatim}" + limitations[:9000] + r"\end{verbatim}",
            "The final interpretation is cautious: LMS/PCA beating cubic shows that the Liao PCA basis span can reduce interpolation error when oracle truth is used. Baseline MCICA (Liao PCA/eigenbasis) beating cubic requires the deployable Infomax estimator to recover useful weights. When MI improves while voxelwise MAE worsens, the objective may be improving statistical alignment without improving truth fidelity.",
        ]
    )
    return "\n\n".join(parts)


def _appendix(results_root: Path, figs: dict[str, list[Path]], max_figures: int | None = None) -> str:
    ordered: list[Path] = []
    for group in ["summary", "fig11_main", "fig11_all", "all"]:
        for path in figs[group]:
            if path not in ordered:
                ordered.append(path)
    if max_figures is not None:
        ordered = ordered[: int(max_figures)]
    parts = [
        r"\appendix",
        _section("Figure Appendix: Full Step3 Output Inventory"),
        f"This appendix includes {len(ordered)} saved figures from the integrated Step3 run. The repeated Fig. 11 signed and absolute panels are intentionally included to make the report auditable across frames, motion cases, and method subsets.",
    ]
    for i, path in enumerate(ordered, start=1):
        parts.append(_figure(path, f"Appendix Figure {i}: {path.name}", height=r"0.78\textheight"))
    return "\n\n".join(parts)


def _build_tex(results_root: Path, step2_tex: Path, max_appendix_figures: int | None = None) -> str:
    metrics = results_root / "metrics"
    figs = _figure_inventory(results_root / "figures")
    meta = _read_json(metrics / "liao_fig11_fig15_validation_meta.json")
    mi_meta = _read_json(metrics / "mi_estimator_metadata.json")
    step2_note = f"The Step2 long-form report used as a style anchor is {step2_tex}." if step2_tex.exists() else "The Step2 style anchor file was not found; Step3 still uses the same report organization."
    preamble = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=0.75in]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{longtable}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{hyperref}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{caption}",
        r"\usepackage{placeins}",
        r"\setlength{\LTleft}{0pt}",
        r"\setlength{\LTright}{0pt}",
        r"\title{MCICA Step3 Liao Final One-Subject Long-Form Report\\Cubic Interpolation, Liao PCA/MCICA, Mutual Information, and FC Diagnostics}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\tableofcontents",
        r"\clearpage",
        _section("Scope and Step2-Style Anchor"),
        rf"This final Step3 report is generated from \texttt{{{_tex_escape(results_root)}}}. {_tex_escape(step2_note)} Step3 keeps the Step2 habit of explicit methodology, metrics, figures, and limitations, but updates the scientific focus to Liao PCA/eigenimage diagnostics, known-transform cubic interpolation, Fig. 10/Fig. 11-style validation, mutual information, and one-subject robustness panels.",
        r"\textbf{Central caution.} The report never treats LMS/PCA diagnostic wins as deployable MCICA wins. LMS/PCA uses the truth image. Deployable MCICA/PCA uses reference frames and an Infomax objective.",
        _methodology_text(meta, mi_meta),
        _hyperparameter_text(),
        _visual_overlay_section(results_root),
        _results_sections(results_root, figs),
        _appendix(results_root, figs, max_appendix_figures),
        r"\end{document}",
    ]
    return "\n\n".join(preamble)


def _compile(tex_path: Path, timeout: int = 900) -> None:
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=tex_path.parent,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )


def _page_count(pdf_path: Path) -> int:
    out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"^Pages:\s+(\d+)", out, flags=re.MULTILINE)
    if not m:
        raise RuntimeError(f"Could not read page count from pdfinfo output for {pdf_path}")
    return int(m.group(1))


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    results_root = Path(args.results_root)
    report_root = Path(args.report_root)
    archive = _archive_report(report_root, Path(args.archive_root))
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"MCICA_Step3_Liao_Final_OneSubject_{stamp}"
    tex_path = report_root / f"{base}.tex"
    pdf_path = report_root / f"{base}.pdf"
    report_root.mkdir(parents=True, exist_ok=True)

    tex_path.write_text(_build_tex(results_root, Path(args.step2_tex), max_appendix_figures=None), encoding="utf-8")
    _compile(tex_path, timeout=int(args.compile_timeout))
    pages = _page_count(pdf_path)
    if pages < int(args.min_pages):
        tex_path.write_text(_build_tex(results_root, Path(args.step2_tex), max_appendix_figures=None), encoding="utf-8")
        _compile(tex_path, timeout=int(args.compile_timeout))
        pages = _page_count(pdf_path)
    if pages < int(args.min_pages):
        raise RuntimeError(f"Final report has {pages} pages, below required minimum {args.min_pages}.")

    latest_tex = report_root / "latest_step3_liao_final_report.tex"
    latest_pdf = report_root / "latest_step3_liao_final_report.pdf"
    shutil.copyfile(tex_path, latest_tex)
    shutil.copyfile(pdf_path, latest_pdf)

    keep = {tex_path.name, pdf_path.name, latest_tex.name, latest_pdf.name, "FINAL_REPORT_MANIFEST.txt"}
    for path in sorted(report_root.iterdir()):
        if path.is_file() and path.name not in keep:
            shutil.move(str(path), str(archive / path.name))

    manifest = {
        "source_results_root": str(results_root),
        "build_time": dt.datetime.now().isoformat(timespec="seconds"),
        "page_count": pages,
        "archived_previous_report_files": str(archive),
        "final_tex": str(tex_path),
        "final_pdf": str(pdf_path),
        "latest_tex": str(latest_tex),
        "latest_pdf": str(latest_pdf),
    }
    (report_root / "FINAL_REPORT_MANIFEST.txt").write_text("\n".join(f"{k}: {v}" for k, v in manifest.items()) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Step3 final long-form LaTeX/PDF report.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--report-root", default=str(DEFAULT_REPORT_ROOT))
    parser.add_argument("--step2-tex", default=str(DEFAULT_STEP2_TEX))
    parser.add_argument("--archive-root", default=str(DEFAULT_ARCHIVE_ROOT))
    parser.add_argument("--min-pages", type=int, default=101)
    parser.add_argument("--compile-timeout", type=int, default=1200)
    args = parser.parse_args()
    manifest = build_report(args)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
