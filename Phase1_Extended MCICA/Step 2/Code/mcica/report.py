from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def _fmt(mean, std, digits: int = 4) -> str:
    if mean is None:
        return "-"
    if std is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


def _escape_tex(s: str) -> str:
    return s.replace("_", "\\_")


def _read_text_if_exists(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def build_report_tex(summary_json_path: str | Path, output_tex_path: str | Path) -> None:
    summary_json_path = Path(summary_json_path)
    out_tex = Path(output_tex_path)
    out_dir = out_tex.parent

    with open(summary_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    summary: Dict = payload["summary"]
    cfg: Dict = payload["config"]
    checks: Dict = payload["dataset_checks"]
    device = payload.get("device", "unknown")
    vis: Dict = payload.get("visualization", {})

    data_structure_text = ""
    if vis.get("data_structure_text"):
        ds_path = summary_json_path.parent / vis["data_structure_text"]
        data_structure_text = _read_text_if_exists(ds_path)
    if not data_structure_text:
        data_structure_text = "\n".join(
            [
                "MCICA Data Structure Used",
                "=========================",
                f"dataset_root: {cfg['dataset_root']}",
                "",
                "Layout:",
                f"  task-{cfg['task']}_events.tsv",
                f"  task-{cfg['task']}_bold.json",
                f"  {cfg['subject']}/func/{cfg['subject']}_task-{cfg['task']}_bold.nii.gz",
                f"  {cfg['subject']}/func/{cfg['subject']}_task-{cfg['task']}_bold.json",
            ]
        )

    slice_fig_tex = ""
    if vis.get("slice_comparison_figure"):
        rel = vis["slice_comparison_figure"]
        case_label = _escape_tex(str(vis.get("slice_case_id", "a representative case")))
        slice_fig_tex += (
            "\n\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=0.98\\linewidth]{{{rel}}}\n"
            f"\\caption{{Representative slice comparison for {case_label}: clean, corrupted, and each correction method.}}\n"
            "\\end{figure}\n"
        )
    if vis.get("slice_error_figure"):
        rel = vis["slice_error_figure"]
        slice_fig_tex += (
            "\n\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=0.98\\linewidth]{{{rel}}}\n"
            "\\caption{Absolute error maps against clean target for the same representative case.}\n"
            "\\end{figure}\n"
        )

    training_fig_tex = ""
    if vis.get("training_history_figure"):
        rel = vis["training_history_figure"]
        training_fig_tex = (
            "\n\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=0.95\\linewidth]{{{rel}}}\n"
            "\\caption{Neural-network training and optimization histories (amortized training loss and objective traces for iterative extensions).}\n"
            "\\end{figure}\n"
        )

    methods_order = ["corrupted", "baseline_mcica", "amortized_mcica", "flow_mcica", "adaptive_basis_mcica"]
    rows = []
    for m in methods_order:
        if m not in summary:
            continue
        s = summary[m]
        rows.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                _escape_tex(m),
                _fmt(s.get("ssim_mean"), s.get("ssim_std"), digits=4),
                _fmt(s.get("psnr_mean"), s.get("psnr_std"), digits=3),
                _fmt(s.get("mse_mean"), s.get("mse_std"), digits=4),
                _fmt(s.get("param_l2_error_mean"), s.get("param_l2_error_std"), digits=3),
                _fmt(s.get("runtime_sec_mean"), s.get("runtime_sec_std"), digits=3),
                _fmt(s.get("objective_mean"), s.get("objective_std"), digits=3),
            )
        )

    tex = r"""
\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{float}
\usepackage{hyperref}
\usepackage{longtable}
\title{MCICA Synthetic Motion-Correction Benchmark Report}
\date{}
\begin{document}
\maketitle

\section*{Objective}
This report benchmarks classical MCICA-style motion correction against modern extensions under controlled synthetic rigid motion corruption of a clean motor-task fMRI run.

\section*{Dataset and Consistency Checks}
\begin{itemize}
\item Dataset root: \texttt{""" + _escape_tex(cfg["dataset_root"]) + r"""}
\item Subject/task: \texttt{""" + _escape_tex(cfg["subject"] + " / " + cfg["task"]) + r"""}
\item Timepoints: """ + str(checks["n_timepoints"]) + r"""
\item TR (s): """ + str(checks["tr_seconds"]) + r"""
\item Run duration (s): """ + str(checks["run_duration_seconds"]) + r"""
\item Events within run: """ + str(checks["events_within_run"]) + r"""
\item Compute device: \texttt{""" + _escape_tex(device) + r"""}
\end{itemize}

\section*{Data Structure Used}
\begin{verbatim}
""" + data_structure_text + r"""
\end{verbatim}

\section*{Methods}
\begin{itemize}
\item \textbf{baseline\_mcica}: MCICA baseline with strict joint optimizer over $(W,p,\lambda)$ (Eq.11--13 style): basis-combination weights and unmixing matrix are updated together under a Lagrange norm constraint on $p$, maximizing an Infomax-style approximation to $H(Y)-H(X)$.
\item \textbf{amortized\_mcica}: Learned predictor for basis weights $P$ with differentiable entropy objective and a trainable linear unmixing head.
\item \textbf{flow\_mcica}: Nonlinear flow-based unmixing objective (affine coupling flow) jointly optimized with basis weights.
\item \textbf{adaptive\_basis\_mcica}: Adaptive two-stage basis generation (coarse proposal + local refinement) with MCICA objective optimization.
\end{itemize}

\section*{Benchmark Configuration}
\begin{itemize}
\item Train synthetic cases: """ + str(cfg["n_train_cases"]) + r"""
\item Eval synthetic cases: """ + str(cfg["n_eval_cases"]) + r"""
\item Reference volumes per case: """ + str(cfg["k_ref"]) + r"""
\item Basis size (fixed methods): """ + str(cfg["n_basis"]) + r"""
\item Motion ranges: translation """ + str(cfg["t_range"]) + r""" voxels, rotation """ + str(cfg["r_range_deg"]) + r""" degrees
\end{itemize}

\section*{Results Table}
\begin{table}[H]
\centering
\small
\begin{tabular}{lcccccc}
\toprule
Method & SSIM $\uparrow$ & PSNR $\uparrow$ & MSE $\downarrow$ & Param L2 Err $\downarrow$ & Runtime (s) $\downarrow$ & Objective $\uparrow$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Mean $\pm$ std across evaluation synthetic cases.}
\end{table}

\section*{Feasibility Visualization}
\begin{figure}[H]
\centering
\includegraphics[width=0.62\linewidth]{figures/objective_curve.png}
\caption{MCICA objective curve as a function of correction displacement (first evaluation case).}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.7\linewidth]{figures/ssim_bar.png}
\caption{SSIM comparison across methods.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.7\linewidth]{figures/psnr_bar.png}
\caption{PSNR comparison across methods.}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.7\linewidth]{figures/param_err_bar.png}
\caption{Transform parameter error comparison across methods.}
\end{figure}

\section*{Slice-Level Qualitative Comparison}
""" + slice_fig_tex + r"""

\section*{Training / Optimization Histories}
""" + training_fig_tex + r"""

\section*{Notes}
The benchmark is intentionally synthetic-first to provide known ground truth and measurable correction quality (PSNR/SSIM/parameter error), while preserving MCICA-style objective validation.

\end{document}
"""

    out_tex.write_text(tex, encoding="utf-8")
