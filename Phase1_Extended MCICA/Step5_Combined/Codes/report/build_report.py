#!/usr/bin/env python3
"""Build the extended Step5 combined report from completed paired results."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))
from config.load_config import load_config
from figures.build_extended_figures import build_extended_figures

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


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _fmt(value: Any, digits: int = 3) -> str:
    v = _to_float(value)
    return "NA" if v is None else f"{v:.{digits}f}"


def _fmt_pm(row: dict[str, Any], key: str, digits: int = 3) -> str:
    mean = _to_float(row.get(f"{key}_mean"))
    sd = _to_float(row.get(f"{key}_sd"))
    if mean is None:
        return "NA"
    if sd is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} +/- {sd:.{digits}f}"


def _tex_pm(row: dict[str, Any], key: str, digits: int = 3) -> str:
    return _fmt_pm(row, key, digits).replace("+/-", r"$\pm$")


def _tex_escape(text: Any) -> str:
    s = str(text)
    return (
        s.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def _tex_cell(value: Any) -> str:
    text = str(value)
    if r"$\pm$" in text or text.startswith("$") or text.endswith("$"):
        return text
    return _tex_escape(text)


def _latex_longtable(headers: list[str], rows: list[list[Any]], spec: str) -> str:
    out = [
        r"\scriptsize",
        rf"\begin{{longtable}}{{{spec}}}",
        r"\toprule",
        " & ".join(_tex_escape(h) for h in headers) + r" \\",
        r"\midrule",
        r"\endhead",
    ]
    for row in rows:
        out.append(" & ".join(_tex_cell(x) for x in row) + r" \\")
    out += [r"\bottomrule", r"\end{longtable}", r"\normalsize"]
    return "\n".join(out)


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_No data available._\n"
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out) + "\n"


def _fig(path: str | Path, caption: str, width: str = "0.96", height: str = "0.76") -> str:
    return rf"""\begin{{figure}}[p]
\centering
\includegraphics[width={width}\linewidth,height={height}\textheight,keepaspectratio]{{\detokenize{{{path}}}}}
\caption{{{_tex_escape(caption)}}}
\end{{figure}}
\clearpage
"""


def _lookup(rows: list[dict[str, Any]], dataset: str, method: str) -> dict[str, Any]:
    return next((r for r in rows if r.get("dataset") == dataset and r.get("method") == method), {})


def _rows_for_method_table(
    method_summary: list[dict[str, str]],
    fc_summary: list[dict[str, str]],
    activation_summary: list[dict[str, str]],
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for dataset in ("real", "synthetic"):
        for method in METHOD_ORDER:
            mrow = _lookup(method_summary, dataset, method)
            if not mrow:
                continue
            frow = _lookup(fc_summary, dataset, method)
            arow = _lookup(activation_summary, dataset, method)
            rows.append([
                dataset,
                METHOD_SHORT.get(method, method),
                mrow.get("n_subjects", ""),
                mrow.get("n_cases_total", ""),
                _tex_pm(mrow, "ssim"),
                _tex_pm(mrow, "psnr"),
                _tex_pm(mrow, "mae"),
                _tex_pm(frow, "wasserstein_to_true") if frow else "NA",
                _tex_pm(arow, "activation_map_corr_cluster") if arow else "NA",
                _tex_pm(arow, "beta_attenuation") if arow else "NA",
            ])
    return rows


def _support_count(rows: list[dict[str, str]], dataset: str, metric: str, lower_is_better: bool) -> str:
    by_pair: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in rows:
        if row.get("dataset") != dataset:
            continue
        by_pair[str(row.get("pair_index", ""))][str(row.get("method"))] = row
    total = 0
    wins = 0
    for methods in by_pair.values():
        base = _to_float(methods.get("baseline_mcica_liao_pca", {}).get(metric))
        adapt = _to_float(methods.get("adaptive_direct_refine_liao_seed", {}).get(metric))
        if base is None or adapt is None:
            continue
        total += 1
        if (adapt < base) if lower_is_better else (adapt > base):
            wins += 1
    return f"{wins}/{total}" if total else "NA"


def _comparison_table(method_rows: list[dict[str, str]], fc_rows: list[dict[str, str]], activation_rows: list[dict[str, str]]) -> list[list[Any]]:
    specs = [
        ("SSIM", method_rows, "ssim_mean", False),
        ("PSNR", method_rows, "psnr_mean", False),
        ("MAE", method_rows, "mae_mean", True),
        ("FC W1", fc_rows, "wasserstein_to_true", True),
        ("Whole activation corr.", activation_rows, "activation_map_corr", False),
        ("Cluster activation corr.", activation_rows, "activation_map_corr_cluster", False),
        ("Beta attenuation", activation_rows, "beta_attenuation", False),
    ]
    out = []
    for dataset in ("real", "synthetic"):
        for label, rows, metric, lower in specs:
            out.append([dataset, label, "lower" if lower else "higher", _support_count(rows, dataset, metric, lower)])
    return out


def _subject_rows(method_rows: list[dict[str, str]], fc_rows: list[dict[str, str]], activation_rows: list[dict[str, str]]) -> list[list[Any]]:
    keys = sorted({(int(r["pair_index"]), r["dataset"], r["subject"]) for r in method_rows if r.get("pair_index")})
    out = []
    for pair_index, dataset, subject in keys:
        base = next((r for r in method_rows if r.get("dataset") == dataset and r.get("subject") == subject and r.get("method") == "baseline_mcica_liao_pca"), {})
        adapt = next((r for r in method_rows if r.get("dataset") == dataset and r.get("subject") == subject and r.get("method") == "adaptive_direct_refine_liao_seed"), {})
        base_fc = next((r for r in fc_rows if r.get("dataset") == dataset and r.get("subject") == subject and r.get("method") == "baseline_mcica_liao_pca"), {})
        adapt_fc = next((r for r in fc_rows if r.get("dataset") == dataset and r.get("subject") == subject and r.get("method") == "adaptive_direct_refine_liao_seed"), {})
        base_act = next((r for r in activation_rows if r.get("dataset") == dataset and r.get("subject") == subject and r.get("method") == "baseline_mcica_liao_pca"), {})
        adapt_act = next((r for r in activation_rows if r.get("dataset") == dataset and r.get("subject") == subject and r.get("method") == "adaptive_direct_refine_liao_seed"), {})
        out.append([
            pair_index,
            dataset,
            subject,
            _fmt(base.get("mae_mean")),
            _fmt(adapt.get("mae_mean")),
            _fmt(base_fc.get("wasserstein_to_true")),
            _fmt(adapt_fc.get("wasserstein_to_true")),
            _fmt(base_act.get("activation_map_corr_cluster")),
            _fmt(adapt_act.get("activation_map_corr_cluster")),
        ])
    return out


def _dataset_snapshot_rows(cfg: dict[str, Any], completed_pairs: list[dict[str, str]], all_available: list[dict[str, str]], case_rows: list[dict[str, str]]) -> list[list[Any]]:
    rows = []
    for dataset in ("real", "synthetic"):
        subjects = [p[f"{dataset}_subject"] for p in completed_pairs]
        available = sorted({r.get("subject") for r in all_available if r.get("dataset") == dataset})
        masks = [_to_float(r.get("n_brain_voxels_masked")) for r in case_rows if r.get("dataset") == dataset]
        masks = [v for v in masks if v is not None]
        n_time = sorted({int(float(r.get("time_index", 0))) for r in case_rows if r.get("dataset") == dataset})
        rows.append([
            dataset,
            len(cfg.get(f"active_{dataset}_subjects", [])),
            len(available),
            len(subjects),
            ", ".join(subjects),
            len(n_time),
            _fmt(sum(masks) / len(masks) if masks else None, 1),
            Path(str(cfg["datasets"][dataset]["root"])).name,
        ])
    return rows


def _manifest_by_section(manifest: list[dict[str, str]], section: str) -> list[dict[str, str]]:
    return [r for r in manifest if r.get("section") == section]


def _figures_for_section(manifest: list[dict[str, str]], section: str) -> str:
    return "\n".join(_fig(r["path"], r["caption"]) for r in _manifest_by_section(manifest, section))


def _per_pair_figures(manifest: list[dict[str, str]], completed_pairs: list[dict[str, str]]) -> str:
    out: list[str] = []
    per_subject = _manifest_by_section(manifest, "per_subject")
    for pair in completed_pairs:
        idx = int(pair["pair_index"])
        out.append(rf"\subsection{{Pair {idx}: {_tex_escape(pair['real_subject'])} and {_tex_escape(pair['synthetic_subject'])}}}")
        wanted = [r for r in per_subject if f"pair{idx:02d}_" in Path(r["path"]).name]
        order = ["activation_targets", "real", "synthetic", "fc_distribution"]
        def sort_key(row: dict[str, str]) -> tuple[int, str]:
            name = Path(row["path"]).name
            for i, token in enumerate(order):
                if token in name:
                    return i, name
            return 99, name
        for row in sorted(wanted, key=sort_key):
            out.append(_fig(row["path"], row["caption"]))
        out.append(r"\FloatBarrier")
    return "\n".join(out)


def _build_tex(cfg: dict[str, Any], manifest: list[dict[str, str]]) -> str:
    profile = str(cfg.get("profile", "full"))
    agg = Path(cfg["paths"]["results"]) / "aggregated"
    pair_status = _read_csv(agg / "completed_pair_status.csv")
    completed_pairs = [r for r in pair_status if _to_bool(r.get("complete_pair"))]
    excluded_pairs = [r for r in pair_status if not _to_bool(r.get("complete_pair"))]
    method_summary = _read_csv(agg / "paired_method_summary.csv")
    fc_summary = _read_csv(agg / "paired_fc_summary.csv")
    activation_summary = _read_csv(agg / "paired_activation_summary.csv")
    method_rows = _read_csv(agg / "all_method_summary.csv")
    fc_rows = _read_csv(agg / "all_fc_distribution_summary.csv")
    activation_rows = _read_csv(agg / "all_activation_preservation_summary.csv")
    case_rows = _read_csv(agg / "all_case_metrics.csv")
    all_available = _read_csv(agg / "all_available_method_summary.csv")
    meta = _read_json(agg / "aggregate_meta.json") or {}

    real_base = _lookup(method_summary, "real", "baseline_mcica_liao_pca")
    real_adapt = _lookup(method_summary, "real", "adaptive_direct_refine_liao_seed")
    syn_base = _lookup(method_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_adapt = _lookup(method_summary, "synthetic", "adaptive_direct_refine_liao_seed")
    real_fc_base = _lookup(fc_summary, "real", "baseline_mcica_liao_pca")
    real_fc_adapt = _lookup(fc_summary, "real", "adaptive_direct_refine_liao_seed")
    syn_fc_base = _lookup(fc_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_fc_adapt = _lookup(fc_summary, "synthetic", "adaptive_direct_refine_liao_seed")

    completed_table = [[r["pair_index"], r["real_subject"], r["synthetic_subject"]] for r in completed_pairs]
    excluded_table = [
        [
            r["pair_index"],
            r["real_subject"],
            r["synthetic_subject"],
            "yes" if _to_bool(r.get("real_method_summary_exists")) else "no",
            "yes" if _to_bool(r.get("synthetic_method_summary_exists")) else "no",
        ]
        for r in excluded_pairs
    ]

    method_family_rows = [
        ["Corrupted input", "No correction comparator", "No", "Saved corrupted 4D volume"],
        ["Baseline MCICA (Liao PCA/eigenbasis)", "Deployable MCICA", "Yes", "Liao full 375 pool, PCA up to 100, Infomax-style optimization"],
        ["Flow MCICA (Liao PCA/eigenbasis)", "Deployable flow variant", "Yes", "Small flow objective on the same Liao PCA/eigenbasis family"],
        ["Adaptive Direct Refine (Liao seed)", "Deployable continuous refinement", "Yes", "Direct rigid-parameter refinement initialized from the Liao seed"],
        ["Oracle inverse motion", "Non-deployable reference", "No", "Uses known inverse transform; pays interpolation cost but knows the synthetic transform"],
        ["Amortized MCICA", "Excluded", "No", "Not in the Liao pipeline for this run; retraining would be required"],
    ]

    direct_rows = [
        ["Real MAE", _tex_pm(real_base, "mae"), _tex_pm(real_adapt, "mae"), _support_count(method_rows, "real", "mae_mean", True)],
        ["Synthetic MAE", _tex_pm(syn_base, "mae"), _tex_pm(syn_adapt, "mae"), _support_count(method_rows, "synthetic", "mae_mean", True)],
        ["Real FC W1", _tex_pm(real_fc_base, "wasserstein_to_true"), _tex_pm(real_fc_adapt, "wasserstein_to_true"), _support_count(fc_rows, "real", "wasserstein_to_true", True)],
        ["Synthetic FC W1", _tex_pm(syn_fc_base, "wasserstein_to_true"), _tex_pm(syn_fc_adapt, "wasserstein_to_true"), _support_count(fc_rows, "synthetic", "wasserstein_to_true", True)],
        ["Synthetic whole activation corr.", _tex_pm(_lookup(activation_summary, "synthetic", "baseline_mcica_liao_pca"), "activation_map_corr"), _tex_pm(_lookup(activation_summary, "synthetic", "adaptive_direct_refine_liao_seed"), "activation_map_corr"), _support_count(activation_rows, "synthetic", "activation_map_corr", False)],
        ["Synthetic cluster activation corr.", _tex_pm(_lookup(activation_summary, "synthetic", "baseline_mcica_liao_pca"), "activation_map_corr_cluster"), _tex_pm(_lookup(activation_summary, "synthetic", "adaptive_direct_refine_liao_seed"), "activation_map_corr_cluster"), _support_count(activation_rows, "synthetic", "activation_map_corr_cluster", False)],
        ["Synthetic beta attenuation", _tex_pm(_lookup(activation_summary, "synthetic", "baseline_mcica_liao_pca"), "beta_attenuation"), _tex_pm(_lookup(activation_summary, "synthetic", "adaptive_direct_refine_liao_seed"), "beta_attenuation"), _support_count(activation_rows, "synthetic", "beta_attenuation", False)],
    ]

    completed_pair_ids = ", ".join(str(r["pair_index"]) for r in completed_pairs)
    completed_pairs_tex = _latex_longtable(
        ["Pair index", "Real subject", "Synthetic subject"],
        completed_table,
        r"p{0.15\linewidth}p{0.30\linewidth}p{0.30\linewidth}",
    )
    excluded_pairs_tex = _latex_longtable(
        ["Pair", "Real subject", "Synthetic subject", "Real metrics", "Synthetic metrics"],
        excluded_table,
        r"p{0.10\linewidth}p{0.25\linewidth}p{0.25\linewidth}p{0.15\linewidth}p{0.18\linewidth}",
    )
    dataset_snapshot_tex = _latex_longtable(
        ["Dataset", "Configured", "Available", "Analyzed", "Analyzed subjects", "Time indices", "Mean mask voxels", "Root basename"],
        _dataset_snapshot_rows(cfg, completed_pairs, all_available, case_rows),
        r"p{0.09\linewidth}p{0.09\linewidth}p{0.09\linewidth}p{0.09\linewidth}p{0.26\linewidth}p{0.08\linewidth}p{0.12\linewidth}p{0.18\linewidth}",
    )
    method_family_tex = _latex_longtable(
        ["Method", "Role", "Deployable?", "Step5 implementation note"],
        method_family_rows,
        r"p{0.25\linewidth}p{0.20\linewidth}p{0.12\linewidth}p{0.36\linewidth}",
    )
    direct_answers_tex = _latex_longtable(
        ["Question/metric", "Baseline", "Adaptive", "Support"],
        direct_rows,
        r"p{0.32\linewidth}p{0.18\linewidth}p{0.18\linewidth}p{0.14\linewidth}",
    )
    support_counts_tex = _latex_longtable(
        ["Dataset", "Metric", "Better direction", "Adaptive better than baseline"],
        _comparison_table(method_rows, fc_rows, activation_rows),
        r"p{0.13\linewidth}p{0.35\linewidth}p{0.15\linewidth}p{0.20\linewidth}",
    )
    method_table_tex = _latex_longtable(
        ["Dataset", "Method", "n subj.", "n cases", "SSIM", "PSNR", "MAE", "FC W1", "Cluster act.", "Beta"],
        _rows_for_method_table(method_summary, fc_summary, activation_summary),
        r"p{0.08\linewidth}p{0.12\linewidth}p{0.06\linewidth}p{0.07\linewidth}p{0.10\linewidth}p{0.10\linewidth}p{0.10\linewidth}p{0.10\linewidth}p{0.11\linewidth}p{0.10\linewidth}",
    )
    subject_table_tex = _latex_longtable(
        ["Pair", "Dataset", "Subject", "Baseline MAE", "Adaptive MAE", "Baseline FC W1", "Adaptive FC W1", "Baseline cluster act.", "Adaptive cluster act."],
        _subject_rows(method_rows, fc_rows, activation_rows),
        r"p{0.06\linewidth}p{0.09\linewidth}p{0.16\linewidth}p{0.10\linewidth}p{0.10\linewidth}p{0.10\linewidth}p{0.10\linewidth}p{0.12\linewidth}p{0.12\linewidth}",
    )
    analysis_figures_tex = _figures_for_section(manifest, "analysis_set")
    main_figures_tex = _figures_for_section(manifest, "main_results")
    subject_figures_tex = _figures_for_section(manifest, "subject_variability")
    case_figures_tex = _figures_for_section(manifest, "case_level")
    fc_figures_tex = _figures_for_section(manifest, "fc")
    activation_figures_tex = _figures_for_section(manifest, "activation")
    runtime_figures_tex = _figures_for_section(manifest, "runtime")
    per_pair_figures_tex = _per_pair_figures(manifest, completed_pairs)
    real_fc_support = _support_count(fc_rows, "real", "wasserstein_to_true", True)
    synthetic_fc_support = _support_count(fc_rows, "synthetic", "wasserstein_to_true", True)
    math_supplement_tex = r"""
\section{Supplementary Mathematical Details for Step5 / Version 5}
This supplement makes explicit the mathematical objects behind the Step5 combined analysis. The notation is intentionally close to the Step3 and Step4 reports, but the interpretation is paired: every reported claim is evaluated on the retained real/synthetic subject pairs.

\subsection{Version 5 Reading Guide and Scope}
Step5 / Version 5 is not a rerun of the Step3 real one-subject report and it is not a copy of the Step4 synthetic one-subject report. It is a paired benchmark that places the real ds002336 motor-localizer branch and the BrainWeb anatomical synthetic motor-localizer branch under the same Step5 correction and evaluation code path. The supplement therefore has three jobs:
\begin{enumerate}
\item document which fMRI-like objects enter the Step5 pipeline;
\item separate the original dataset signal from the Step5 validation activation target and the Step5 synthetic motion corruption;
\item define exactly how the deployable and non-deployable method outputs are evaluated.
\end{enumerate}
The word \emph{real} below refers to the local ds002336 motor-localizer BOLD copy. The word \emph{synthetic} refers to the BrainWeb anatomical synthetic BOLD dataset. Both branches then receive a Step5 controlled activation overlay and synthetic rigid motion corruption for benchmarking.

\subsection{Real ds002336 Motor-Localizer Dataset Used by Step5}
The real branch reads the local BIDS-like copy rooted at
\[
\texttt{\detokenize{/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs}}.
\]
The local metadata identify this as OpenNeuro ds002336 version 2.0.2, the XP1 simultaneous EEG/fMRI motor imagery neurofeedback and motor-localizer dataset. Step5 uses the functional BOLD NIfTI and BIDS sidecars only. It does not load subject T1 images, surfaces, or anatomical atlases.

\scriptsize
\begin{longtable}{p{0.25\linewidth}p{0.68\linewidth}}
\toprule
Real-data item & Step5 value or interpretation\\
\midrule
\endhead
Dataset name & A multi-modal human neuroimaging dataset for data integration: simultaneous EEG and fMRI acquisition during a motor imagery neurofeedback task: XP1\\
Dataset DOI & \texttt{10.18112/openneuro.ds002336.v2.0.2}\\
Local root & \texttt{\detokenize{/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs}}\\
Configured subjects & \texttt{sub-xp101}--\texttt{sub-xp110}\\
Completed paired subjects in this report & \texttt{sub-xp101}, \texttt{sub-xp102}, \texttt{sub-xp104}, \texttt{sub-xp105}, \texttt{sub-xp106}\\
Task & \texttt{task-motorloc}; event labels containing \texttt{Task} are used by the Step5 HRF regressor\\
Timing & TR $=2.0$ s; events alternate 20 s rest/task blocks in the local task sidecar\\
Scanner metadata & 3T Siemens Verio; echo time $0.023$ s; flip angle $90^\circ$ in the local BIDS JSON\\
Typical array & $106\times106\times32\times T$, with $T=163$ for \texttt{sub-xp101} and $T=166$ for the other completed real subjects\\
Clean-frame meaning & Observed BOLD frame from the local copy before Step5 adds its validation activation and synthetic benchmark motion. It is not a perfect biological ground truth and can still include natural physiological, task, and preprocessing variation.\\
\bottomrule
\end{longtable}
\normalsize

For real subject $s$, Step5 begins with the observed BOLD sequence
\[
B^{(\mathrm{real},s)}_t(x), \qquad x\in\Omega_s,\quad t=0,\ldots,T_s-1.
\]
This is the anatomical and temporal background. The benchmark truth used for metrics is created later by adding the Step5 validation activation target:
\[
X^{(\mathrm{real},s)}_t(x)
= B^{(\mathrm{real},s)}_t(x) + A^{(\mathrm{step5},s)}_t(x).
\]
Thus real-branch image metrics are valid benchmark metrics against a controlled synthetic validation target over real BOLD, while activation metrics should not be described as independently measured biological motor activation.

\subsection{BrainWeb Synthetic Motor-Localizer Dataset Used by Step5}
The synthetic branch reads the BrainWeb anatomical synthetic motorloc BOLD dataset rooted at
\[
\texttt{\detokenize{/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs}}.
\]
This is a native 3D anatomical synthetic BOLD dataset: BrainWeb ICBM Normal T1 anatomy was resampled to the motorloc fMRI grid, scaled to BOLD-like intensities, and modulated by HRF-convolved task activation fields. It is anatomically 3D, but it is still not measured fMRI physiology.

\scriptsize
\begin{longtable}{p{0.25\linewidth}p{0.68\linewidth}}
\toprule
Synthetic-data item & Step5 value or interpretation\\
\midrule
\endhead
Dataset name & BrainWeb Synthetic motorloc BOLD\\
Local root & \texttt{\detokenize{/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs}}\\
Source anatomy & BrainWeb ICBM Normal 1 mm T1 noiseless anatomy, \texttt{t1\_icbm\_normal\_1mm\_pn0\_rf0.mnc.gz}\\
Real timing/grid reference & Local ds002336 motorloc copy; synthetic BOLD uses the same motorloc task timing convention and fMRI grid\\
Configured subjects & \texttt{sub-bw01}--\texttt{sub-bw10}\\
Completed paired subjects in this report & \texttt{sub-bw01}, \texttt{sub-bw02}, \texttt{sub-bw04}, \texttt{sub-bw05}, \texttt{sub-bw06}\\
Typical array & $106\times106\times32\times T$, with $T=163$ for \texttt{sub-bw01} and $T=166$ for the other completed synthetic subjects\\
TR & $2.0$ s\\
Known nature & The base synthetic signal and the Step5 validation activation are known by construction. The dataset has no measured EPI distortion, spin-history effects, susceptibility-motion interaction, or real physiological noise.\\
\bottomrule
\end{longtable}
\normalsize

\subsection{BrainWeb Base Synthetic BOLD Model}
Before Step5 adds its own validation activation overlay, the BrainWeb dataset itself contains a synthetic motorloc BOLD-like time series. Let $G(x)$ be the resampled/scaled BrainWeb anatomy and let $M_k(x)$ be a smooth 3D component map. The saved BrainWeb generator model is
\[
B^{(\mathrm{bw},s)}_t(x)
=
G(x)\left[
1+\sum_{k=1}^{6}\beta_{k,s}M_{k,s}(x)h_{\mathrm{bw}}(t)
\right],
\]
where $h_{\mathrm{bw}}(t)$ is an SPM-style double-gamma HRF convolved with the motorloc task events. Subject-level variation is introduced by deterministic seeded amplitude perturbation and small voxel-center jitter. The six nominal components are:

\scriptsize
\begin{longtable}{p{0.18\linewidth}p{0.20\linewidth}p{0.20\linewidth}p{0.16\linewidth}p{0.20\linewidth}}
\toprule
Component & Normalized center & Sigma (voxels) & Base beta & Intended interpretation\\
\midrule
\endhead
\texttt{left\_motor} & $[0.38,0.55,0.76]$ & $[4.5,4.5,3.0]$ & $0.025$ & Left motor-like cortical blob\\
\texttt{right\_motor} & $[0.62,0.55,0.76]$ & $[4.5,4.5,3.0]$ & $0.025$ & Right motor-like cortical blob\\
\texttt{sma\_midline} & $[0.50,0.44,0.80]$ & $[3.5,3.5,2.5]$ & $0.020$ & Supplementary-motor-like midline blob\\
\texttt{left\_thalamus} & $[0.42,0.50,0.44]$ & $[3.0,3.0,2.5]$ & $0.010$ & Left thalamus-like blob\\
\texttt{right\_thalamus} & $[0.58,0.50,0.44]$ & $[3.0,3.0,2.5]$ & $0.010$ & Right thalamus-like blob\\
\texttt{cerebellum} & $[0.50,0.25,0.18]$ & $[5.0,5.0,3.5]$ & $0.015$ & Cerebellar-like blob\\
\bottomrule
\end{longtable}
\normalsize

This base BrainWeb activation is part of the input signal $B^{(\mathrm{bw},s)}_t$. It should not be confused with the Step5 validation activation $A^{(\mathrm{step5},s)}_t$ that is separately saved under each Step5 subject's \texttt{activation\_ground\_truth} folder and is used for activation-preservation metrics.

\subsection{Completed Real/Synthetic Pair Mapping}
The configured mapping is by subject order, \texttt{sub-xp101}$\leftrightarrow$\texttt{sub-bw01}, \texttt{sub-xp102}$\leftrightarrow$\texttt{sub-bw02}, and so on. The current report retains only pairs with completed method metrics on both sides:

\scriptsize
\begin{longtable}{p{0.12\linewidth}p{0.24\linewidth}p{0.24\linewidth}p{0.28\linewidth}}
\toprule
Pair & Real subject & Synthetic subject & Step5 status\\
\midrule
\endhead
1 & \texttt{sub-xp101} & \texttt{sub-bw01} & complete on both branches\\
2 & \texttt{sub-xp102} & \texttt{sub-bw02} & complete on both branches\\
4 & \texttt{sub-xp104} & \texttt{sub-bw04} & complete on both branches\\
5 & \texttt{sub-xp105} & \texttt{sub-bw05} & complete on both branches\\
6 & \texttt{sub-xp106} & \texttt{sub-bw06} & complete on both branches\\
\bottomrule
\end{longtable}
\normalsize

Pair 3 is excluded from paired results because the \texttt{sub-bw03} branch lacks completed method metrics. Pairs 7--10 are also synthetic-incomplete in the current Step5 results. This is why Version 5 reports five completed pairs rather than all ten configured pairs.

\subsection{Exact Step5 Benchmark Objects}
For either branch $d\in\{\mathrm{real},\mathrm{synthetic}\}$, Step5 builds the following saved objects from the base BOLD sequence $B^{(d,s)}_t$:
\[
\begin{aligned}
X^{\mathrm{clean}}_i(x) &= B^{(d,s)}_{t_i}(x),\\
A_i(x) &= h(t_i)S_s(x),\\
X^{\mathrm{true}}_i(x) &= X^{\mathrm{clean}}_i(x)+A_i(x),\\
Y_i(x) &= \mathcal{T}_{\theta_i}\!\left(X^{\mathrm{true}}_i\right)(x).
\end{aligned}
\]
Here $t_i$ is the selected global time index, $h(t)$ is the Step5 motorloc HRF/task regressor, $S_s(x)$ is the Step5 bilateral motor-like spatial activation field, $\theta_i$ is the injected six-degree rigid motion, and $Y_i$ is the corrupted input handed to correction methods.

\scriptsize
\begin{longtable}{p{0.22\linewidth}p{0.33\linewidth}p{0.37\linewidth}}
\toprule
Saved object & Meaning & Where it is used\\
\midrule
\endhead
\texttt{clean\_4d} & Base BOLD frames before Step5 activation and Step5 motion & Subtracted from corrected outputs to estimate recovered activation\\
\texttt{activation\_spatial} & Subject-specific bilateral Gaussian Step5 validation activation map $S_s(x)$ & Defines activation target and cluster\\
\texttt{activation\_cluster} & Half-maximum support of $S_s(x)$ inside the brain mask & Defines cluster-restricted activation metrics\\
\texttt{activation\_4d} & $A_i(x)=h(t_i)S_s(x)$ & True activation-only signal for GLM beta targets\\
\texttt{true\_4d} & $X^{\mathrm{true}}_i=X^{\mathrm{clean}}_i+A_i$ & Image-fidelity and FC reference\\
\texttt{corrupted\_4d} & $\mathcal{T}_{\theta_i}(X^{\mathrm{true}}_i)$ & Input to all deployable methods and corrupted-input comparator\\
\texttt{motion\_params} & Forward injected $\theta_i$ & Stored for provenance and inverse construction\\
\texttt{inverse\_params} & Exact inverse rigid parameters $\theta_i^{-1}$ under the transform convention & Used only by oracle inverse motion\\
\bottomrule
\end{longtable}
\normalsize

\subsection{Step5 Validation Activation Construction}
The Step5 activation generator is shared across real and synthetic branches. It uses \texttt{ActivationConfig(seed=42, mode=event\_hrf, location=motor\_like, n\_clusters=2, sigma\_vox=(4,4,3), amplitude\_fraction=0.05, coupling=low, task\_label\_contains=Task)}. The spatial field is a bilateral Gaussian mixture constrained to the subject mask:
\[
S_s(x)
=
\mathbf{1}_{x\in\Omega_s}\;
a_s\sum_{c\in\mathcal{C}_s}
\exp\left[
-\frac{1}{2}\sum_{q=1}^{3}
\left(\frac{x_q-c_q}{\sigma_q}\right)^2
\right],
\qquad
\sigma=(4,4,3).
\]
The amplitude is tied to the subject's own masked reference intensity:
\[
a_s
=0.05\cdot
\operatorname{median}_{x\in\Omega_s}
\left|\bar B_s(x)\right|,
\qquad
\bar B_s(x)=\frac{1}{n_i}\sum_i X^{\mathrm{clean}}_i(x).
\]
The cluster used by the activation metrics is
\[
C_s=\{x\in\Omega_s:S_s(x)\ge 0.5\max_{u\in\Omega_s}S_s(u)\}.
\]
This is deliberately a validation target, not an anatomical atlas label. It is designed to test whether a motion-correction method preserves a known task-like signal while reducing motion effects.

\subsection{Step5 Task Regressor and HRF}
Let $e_k=(o_k,d_k,\ell_k)$ be an event with onset, duration, and trial label. Step5 first constructs a binary motor-task boxcar by retaining events whose label contains \texttt{Task}:
\[
b_t=\sum_k\mathbf{1}\{\ell_k\ni\texttt{Task}\}\,
\mathbf{1}\left[t\Delta \in [o_k,o_k+d_k)\right],
\qquad \Delta=\mathrm{TR}=2.0\;\mathrm{s}.
\]
For \texttt{event\_hrf} mode, this boxcar is convolved with the code-level canonical HRF,
\[
g(\tau)=\max\left\{0,\; \Gamma(\tau;6)-\frac{1}{6}\Gamma(\tau;16)\right\},
\]
and min-max normalized:
\[
h_t
=
\frac{(b*g)_t-\min_u(b*g)_u}
{\max_u(b*g)_u-\min_u(b*g)_u+\epsilon}.
\]
This normalized $h_t$ is used for activation injection. Later GLM diagnostics handle intercept/centering separately, so injection and estimation are intentionally distinct steps.

\subsection{Step5 Motion Corruption Model}
For each benchmark frame, Step5 samples a rigid-motion parameter vector
\[
\theta_i =
\left[\Delta x_i,\Delta y_i,\Delta z_i,r_{x,i},r_{y,i},r_{z,i}\right]^\top .
\]
The base draw uses independent translations in $[-0.25,0.25]$ voxels and rotations from
\[
\{-2^\circ,-1^\circ,0^\circ,1^\circ,2^\circ\}^3.
\]
The configured \texttt{low} task-coupling mode adds a small direction proportional to $h_i$ and clips translations to $[-0.25,0.25]$ voxels and rotations to $[-2.5^\circ,2.5^\circ]$. Forward corruption is cubic:
\[
Y_i=\mathcal{T}_{\theta_i}^{(3)}(X_i^{\mathrm{true}}),
\]
where the superscript indicates interpolation order. The oracle comparator uses the stored inverse parameters:
\[
\hat X_i^{\mathrm{oracle}}
=
\mathcal{T}_{\theta_i^{-1}}^{(3)}(Y_i).
\]
Because $\mathcal{T}_{\theta_i^{-1}}^{(3)}\circ\mathcal{T}_{\theta_i}^{(3)}$ is not the identity on a finite sampled grid, oracle inverse motion contains interpolation and boundary error. It is a bookkeeping and upper-bound control, not a deployable method.

\subsection{Exact Full-Profile Step5 Run Settings}
\scriptsize
\begin{longtable}{p{0.25\linewidth}p{0.20\linewidth}p{0.47\linewidth}}
\toprule
Configuration item & Value & Interpretation\\
\midrule
\endhead
Profile & \texttt{full} & Uses all timepoints for each completed subject\\
Seed & $42$ & Shared deterministic seed for activation and stochastic components\\
Reference frames & $K=10$ & Selected by the Liao/Step2 principal-axis medoid-neighbour rule\\
Mask & \texttt{auto\_union} Otsu & Union of selected-reference mean and first selected clean frame; keep largest component and fill holes\\
Paper config & \texttt{liao\_full\_375\_pca100} & Dense Liao-style transform pool and PCA/eigenimage basis\\
Liao joint steps & $300$ & Baseline MCICA Liao optimization steps\\
Objective voxels & $0$ in config, with random masked objective sampling where applicable & Full/selected mask handling follows the method helper\\
Joint batch voxels & $12000$ & Voxel batch used by Liao joint objective\\
Flow steps & $15$ & Tiny flow optimization steps in the Step5 run\\
Flow hidden dimension & $64$ & Hidden width in the tiny flow model\\
Flow reconstruction & \texttt{weighted\_sum}, top-$4$ sparsification & Uses Liao PCA basis rows rather than a final parametric warp\\
Direct refine maxiter & $12$ & Powell optimization iterations for continuous rigid refinement\\
Direct refine objective & normalized masked MSE to reference mean & NCC, MI, and activation-anchor weights are zero in the Step5 config\\
FC voxel sample & $2500$ & Sampled mask voxels for FC distribution diagnostics\\
FC pair sample & $100000$ & Sampled voxel pairs for FC distribution diagnostics\\
FC histogram bins & $120$ & Used for saved FC distribution panels\\
\bottomrule
\end{longtable}
\normalsize

\subsection{Step5 Method Set}
The methods in Version 5 are deliberately narrower than the broader Step2 report. Amortized current/expanded models exist in the library but require training and are explicitly excluded from the Step5 Liao pipeline. The Step5 method set is:

\scriptsize
\begin{longtable}{p{0.26\linewidth}p{0.14\linewidth}p{0.18\linewidth}p{0.34\linewidth}}
\toprule
Method & Deployable & Basis/motion source & What it means in Version 5\\
\midrule
\endhead
\texttt{corrupted\_input} & Yes, comparator & None & The motion-corrupted activation-bearing input $Y_i$ before correction\\
\texttt{oracle\_inverse\_motion} & No & Stored $\theta_i^{-1}$ & Applies the known inverse transform; validates the simulator and interpolation floor\\
\texttt{baseline\_mcica\_liao\_pca} & Yes & Liao PCA/eigenimage basis & Dense transform pool, PCA rows, and Infomax-style MCICA objective over target plus references\\
\texttt{flow\_mcica\_liao\_pca} & Yes & Same Liao PCA rows & Replaces the linear Infomax score with a small invertible-flow score and reconstructs by weighted sum\\
\texttt{adaptive\_direct\_refine\_liao\_seed} & Yes & Baseline Liao seed plus continuous rigid refinement & Starts from the deployable Liao estimate and minimizes normalized masked MSE to the reference mean\\
\bottomrule
\end{longtable}
\normalsize

\subsection{Why the Synthetic Branch Needs Special Interpretation}
The synthetic branch contains two controlled signal layers. The first layer is the BrainWeb base signal $B_t^{(\mathrm{bw},s)}$, which already includes six HRF-convolved anatomical activation components. The second layer is the Step5 validation target $A_t^{(\mathrm{step5},s)}$, which is added to both real and BrainWeb branches immediately before Step5 synthetic motion. Therefore:
\begin{itemize}
\item image metrics compare each corrected output to the Step5 activation-bearing truth $X^{\mathrm{true}}$;
\item activation metrics recover the Step5 validation target from $\hat X-X^{\mathrm{clean}}$, not the full BrainWeb six-component base model;
\item FC metrics compare the time-series correlation distribution of corrected outputs to the same Step5 truth time series;
\item the BrainWeb branch is more controlled than the real branch, but it is not a real physiological fMRI acquisition.
\end{itemize}
This is the central synthetic-data detail for Version 5: BrainWeb provides an anatomical synthetic BOLD background with known generated signal, and Step5 adds a separate controlled activation/motion benchmark layer on top of that background.

\subsection{End-to-End Version 5 Algorithm}
The Step5 subject-level computation can be read as the following deterministic benchmark algorithm. This is the closest compact description of what the Version 5 code actually does.
\begin{enumerate}
\item Load one subject's BOLD array $B_t(x)$ and timing metadata from the selected branch.
\item Select the benchmark time indices. In the full profile, all timepoints are used.
\item Select $K=10$ low-motion reference indices from the original BOLD sequence.
\item Build the subject analysis mask $\Omega_s$ from the selected-reference mean and the first selected clean benchmark frame.
\item Build the Step5 motor-like validation activation $A_i(x)=h(t_i)S_s(x)$.
\item Build the activation-bearing truth $X_i^{\mathrm{true}}=X_i^{\mathrm{clean}}+A_i$.
\item Draw framewise synthetic rigid motion $\theta_i$ and save both $\theta_i$ and $\theta_i^{-1}$.
\item Build the corrupted input $Y_i=\mathcal{T}_{\theta_i}^{(3)}(X_i^{\mathrm{true}})$.
\item Run each correction method on $Y_i$ using the activation-contaminated same-run reference stack, not the clean target.
\item Save corrected 4D NIfTI outputs, case metrics, method summaries, FC summaries, and activation summaries.
\item Aggregate only those real/synthetic pair indices for which both branches have completed method metrics.
\end{enumerate}
In pseudomathematical form, each deployable method $m$ is a mapping
\[
\hat X^{(m)}_i
=
f_m\left(Y_i,\mathcal{R}_s,\Omega_s;\eta_m\right),
\]
where $\mathcal{R}_s$ is the selected reference stack and $\eta_m$ is the method configuration. The clean truth $X_i^{\mathrm{true}}$, forward motion $\theta_i$, inverse motion $\theta_i^{-1}$, and activation target $A_i$ are withheld from deployable methods and are used only for evaluation or for the oracle comparator.

\subsection{Mask Construction in Version 5}
The analysis mask is built before correction and is reused by objectives and metrics. Let
\[
\bar B_R(x)=\frac{1}{K}\sum_{\ell=1}^{K}B_{r_\ell}(x)
\]
be the selected-reference mean, and let $B_{t_0}(x)$ be the first selected clean benchmark frame. The Step5 mask rule is the auto-union Otsu rule:
\[
\Omega_{0,s}
=
\{x:\bar B_R(x)>\tau_R\}
\cup
\{x:B_{t_0}(x)>\tau_0\},
\]
where $\tau_R$ and $\tau_0$ are Otsu thresholds estimated from the corresponding volumes. The saved mask is then
\[
\Omega_s
=
\operatorname{FillHoles}
\left(
\operatorname{LargestConnectedComponent}(\Omega_{0,s})
\right).
\]
All scalar image metrics are mask-restricted. Display figures may use additional visualization choices, but the reported MAE, MSE, PSNR, SSIM, activation summaries, and FC sampling are tied to the saved Step5 subject mask or to subsets derived from it.

\subsection{Reference Selection in Version 5}
The reference ensemble follows the same family of principal-axis medoid-neighbour logic described in the Step2 and Step3 reports. For each frame, the code computes a downsampled feature set from masked intensity-weighted coordinates. A volume $B_t$ is summarized by a weighted centroid and principal-axis matrix:
\[
c_t
=
\frac{\sum_{x\in\mathcal{S}}w_t(x)x}{\sum_{x\in\mathcal{S}}w_t(x)+\epsilon},
\qquad
U_t=\operatorname{eigvecs}
\left[
\sum_{x\in\mathcal{S}}w_t(x)(x-c_t)(x-c_t)^\top
\right].
\]
For two candidate frames $i$ and $j$, sign-consistent right-handed axis flips are searched because principal axes are direction ambiguous. The approximate rigid discrepancy is
\[
d(i,j)
=
\min_{Q\in\mathcal{Q}}
\frac{1}{|\mathcal{S}|}
\sum_{x\in\mathcal{S}}
\left\|
\left(U_j Q U_i^\top\right)(x-c_i)+c_j-x
\right\|_2 ,
\]
where $\mathcal{Q}$ is the set of allowed diagonal sign flips with determinant $+1$. The medoid is
\[
m=\arg\min_i \sum_j d(i,j),
\]
and the reference set is the $K=10$ nearest frames to that medoid:
\[
\mathcal{R}_s=\{B_{r_1},\ldots,B_{r_K}\},
\qquad
\{r_\ell\}_{\ell=1}^{K}
=
\operatorname{nearestK}\bigl(m;d(m,\cdot)\bigr).
\]
Step5 then adds the same validation activation model to those selected reference frames:
\[
R_\ell(x)=B_{r_\ell}(x)+h(r_\ell)S_s(x).
\]
This matches the activation-aware benchmark logic: methods see references drawn from the same task run and therefore may see task-like signal in the references. That is realistic for same-run fMRI correction but it is also a source of possible activation washing or leakage.

\subsection{Liao PCA/Eigenimage Basis: Code-Level Construction}
The Version 5 Liao basis starts with a gross principal-axis alignment from the corrupted target to the reference mean. If $\gamma_i$ denotes that coarse alignment, the dense transform pool is formed from small deltas around it:
\[
\phi_{i,m}
=
\operatorname{compose}(\gamma_i,\delta_m),
\qquad
\delta_m\in\Delta.
\]
The nominal delta set $\Delta$ contains rotations on the full grid
\[
r_x,r_y,r_z\in\{-2,-1,0,1,2\}^{\circ}
\]
and two random translations per rotation with each translation component in $[-0.25,0.25]$ voxels, plus identity. Duplicate rounded parameter rows are removed. In the full Liao profile this yields approximately 375 candidate transformed volumes. Each candidate row is
\[
b_m
=
\operatorname{vec}
\left(
\mathcal{T}^{(3)}_{\phi_{i,m}}(Y_i)
\right).
\]
Let $B_{\mathrm{pool}}\in\mathbb{R}^{M\times N}$ stack these candidate vectors. PCA is not fit on all voxels when the volume is large; the implementation samples up to 25,000 mask-compatible voxels for the SVD and then projects the component rows back to the full flattened volume:
\[
B_{\mathrm{sub}}=B_{\mathrm{pool}}[:,\mathcal{I}],
\qquad
B_{\mathrm{sub}}-\bar b_{\mathrm{sub}}
=U\Sigma V^\top.
\]
Components are retained until the cumulative explained variance reaches $0.999$, subject to a minimum of 20 and a maximum of 100 components in the full configuration:
\[
20\le K_{\mathrm{pca}}\le 100.
\]
The Step5 implementation uses singular-value-based component scaling:
\[
E_k
=
\frac{\sigma_k}{\sqrt{M-1}}\;e_k,
\]
so the reconstruction family is
\[
\hat x_i(p)
=
\bar b+\sum_{k=1}^{K_{\mathrm{pca}}}p_kE_k,
\qquad
\|p\|_2=1
\]
for the deployable baseline objective. This is why the basis should be described as a PCA/eigenimage span of transformed versions of the corrupted target, not as a supervised regression basis.

\subsection{Baseline MCICA Optimization: What Is and Is Not Supervised}
Baseline MCICA optimizes an ICA-style criterion on the target-plus-reference stack, with no access to the clean target. The target row depends on $p$, while the reference rows are fixed:
\[
Z(p)
=
\begin{bmatrix}
\hat x_i(p)\\
r_1\\
\vdots\\
r_K
\end{bmatrix}.
\]
The optimization searches $p$ and $W$ to make the rows of $WZ(p)$ statistically independent under a logistic Infomax surrogate. The implementation uses projected updates for $p$, an explicit unmixing matrix $W$, and a Lagrange/constraint mechanism so the solution remains in the Liao PCA family. The important Version 5 interpretation is:
\begin{itemize}
\item the baseline is deployable because it only needs $Y_i$, $\mathcal{R}_s$, and $\Omega_s$;
\item it is not trained to minimize MAE against $X_i^{\mathrm{true}}$;
\item its estimated rigid parameters are diagnostic summaries derived from the closest candidate, while the corrected image itself is the PCA reconstruction.
\end{itemize}

\subsection{Adaptive Direct Refinement: Version 5 Search Details}
Adaptive direct refinement begins from the deployable Liao baseline seed, not from the true inverse transform. With seed $\theta_{0,i}$, it solves a bounded continuous rigid search:
\[
\hat\theta_i
=
\arg\min_{\theta\in[-5,5]^3\times[-5^\circ,5^\circ]^3}
\frac{
\operatorname{MSE}_{\Omega_s}\left(
\mathcal{T}^{(3)}_\theta(Y_i),
\bar R_s
\right)}
{\operatorname{Var}_{\Omega_s}(\bar R_s)+\epsilon}.
\]
The full Step5 profile uses Powell optimization with \texttt{maxiter=12}; smoke/debug mode would use a small coordinate search, but that is not the current report profile. If the final objective is worse than the seed objective, the helper reverts to the seed. Therefore adaptive direct refinement should be read as a deployable seeded registration/refinement stage, not as an oracle inverse or a supervised fit to $X_i^{\mathrm{true}}$.

\subsection{Activation Metrics: Reading Guide}
The Step2 report already emphasized that activation preservation is not a single scalar. Version 5 keeps that separation. Let
\[
\hat A^{(m)}_i(x)
=
\hat X^{(m)}_i(x)-X_i^{\mathrm{clean}}(x)
\]
be the recovered activation component for method $m$. For each voxel, Step5 regresses the recovered activation time series onto the task regressor plus an intercept, producing $\hat\beta^{(m)}(x)$. It also computes the true Step5 validation beta map $\beta^\star(x)$ from $A_i(x)$.

\scriptsize
\begin{longtable}{p{0.22\linewidth}p{0.28\linewidth}p{0.38\linewidth}}
\toprule
Metric & Domain & Interpretation\\
\midrule
\endhead
Whole-mask activation map correlation & $\Omega_s$ & Global spatial agreement between $\hat\beta^{(m)}$ and $\beta^\star$; sensitive to both in-cluster recovery and false outside-cluster beta\\
Cluster activation correlation & $C_s$ & Local agreement inside the imposed Step5 activation cluster; better for asking whether the target region was preserved\\
Dilated-cluster correlation & Dilated target cluster & Slightly more tolerant of small spatial shifts than the strict cluster metric\\
Beta attenuation / retention & Mean beta in $C_s$ & Ratio of recovered to true average activation amplitude; values near 1 preserve amplitude, values above 1 can mean over-amplification\\
False outside-cluster activation & $\Omega_s\setminus C_s$ & Task-like beta outside the target cluster, normalized to the target scale; low is better\\
Centroid error & Beta mass centroid vs target centroid & Spatial displacement of the recovered activation mass\\
Temporal centroid correlation & Time series around target centroid & Whether the recovered local time course follows the task regressor\\
\bottomrule
\end{longtable}
\normalsize

These metrics can disagree. A method may reduce motion and preserve the target-cluster beta while lowering whole-mask beta-map correlation if residual task-like signal appears elsewhere. Conversely, a method may have a better whole-map correlation while attenuating the main cluster. This is why the Step5 conclusion reports image fidelity, FC preservation, whole-map activation correlation, cluster activation correlation, and beta retention as separate axes.

\subsection{Version 5 Scientific Claim Boundaries}
The benchmark supports statements about the saved Step5 outputs and the completed paired subjects. It does not by itself prove clinical or physiological superiority. The strongest allowed statements are of the form:
\[
\text{``method }m\text{ has lower/higher metric }q
\text{ than method }m'\text{ on the completed Step5 pairs.''}
\]
The following stronger statements are intentionally not made:
\begin{itemize}
\item that the real-branch activation target is independently observed biological truth;
\item that BrainWeb synthetic signal captures all fMRI acquisition artifacts;
\item that oracle inverse motion is achievable in deployment;
\item that a single activation metric fully ranks biological validity;
\item that incomplete synthetic pairs can be silently included in paired means.
\end{itemize}
This conservative boundary is what lets the combined report reuse the detailed style of Step2, Step3, and Step4 while keeping the content faithful to the actual Version 5 pipeline.

\subsection{Data Tensors, Subjects, and Pairing}
For each dataset $d\in\{\mathrm{real},\mathrm{synthetic}\}$ and subject $s$, the native clean BOLD-like series is represented as
\[
X^{(d,s)} \in \mathbb{R}^{N_x\times N_y\times N_z\times T},
\qquad
X_t^{(d,s)} \in \mathbb{R}^{N_x\times N_y\times N_z}.
\]
The Step5 full run uses all available time points in the saved per-subject outputs. A configured pair index $i$ is retained only when both the real and synthetic subjects have completed method metrics:
\[
\mathcal{P}
=\left\{
i:\; \mathrm{metrics}_{\mathrm{real},i}\neq\varnothing
\;\wedge\;
\mathrm{metrics}_{\mathrm{synthetic},i}\neq\varnothing
\right\}.
\]
In the current run,
\[
\mathcal{P}=\{1,2,4,5,6\}.
\]
All paired means, support counts, figures, and conclusions are computed on $\mathcal{P}$ only.

\subsection{Rigid Motion Corruption and Oracle Inverse}
For a target frame $X_t$, synthetic corruption is modeled by a six-parameter rigid transform
\[
\theta_t = [\Delta x_t,\Delta y_t,\Delta z_t,\alpha_t,\beta_t,\gamma_t]^\top,
\]
where translations are in voxel units and rotations are in degrees around the image center. Let $\mathcal{T}_{\theta}$ denote the interpolating rigid resampling operator. The corrupted observation is
\[
Y_t = \mathcal{T}_{\theta_t}(X_t).
\]
The oracle inverse-motion comparator is
\[
\hat X^{\mathrm{oracle}}_t=\mathcal{T}_{\theta_t^{-1}}(Y_t).
\]
This comparator is non-deployable because it uses $\theta_t$. It is still not identical to $X_t$, because the composition
\[
\mathcal{T}_{\theta_t^{-1}}\circ \mathcal{T}_{\theta_t}
\]
incurs interpolation and boundary effects. This is the interpolation floor against which deployable methods should be interpreted.

\subsection{Brain Mask and Metric Domain}
All image metrics are computed inside a subject-specific brain mask
\[
M^{(d,s)}\subset\{1,\ldots,N_x\}\times\{1,\ldots,N_y\}\times\{1,\ldots,N_z\}.
\]
For a volume $V$, let $v_M=\operatorname{vec}(V|_M)$ be the vector of masked voxels. Unless otherwise stated, MAE, MSE, PSNR, SSIM, activation summaries, and FC summaries are restricted to this mask or to activation subsets derived from it.

\subsection{Reference Frames}
Step5 keeps the Liao-style reference-frame idea from Step3/Step4. A low-motion reference ensemble is
\[
\mathcal{R}^{(d,s)}=\{R_1,\ldots,R_L\}.
\]
The exact selected reference indices are saved in per-subject provenance and are used by the correction methods as the anatomical/statistical anchor. Conceptually, reference selection chooses frames close to a medoid under a principal-axis discrepancy score, so the reference mean
\[
\bar R = \frac{1}{L}\sum_{\ell=1}^{L}R_\ell
\]
is a low-motion approximation of the subject's native anatomy.

\subsection{Step5 Activation Construction}
Step5 saves three related 4D objects per subject:
\[
X^{\mathrm{clean}}_t,\qquad
A_t,\qquad
X^{\mathrm{true}}_t=X^{\mathrm{clean}}_t + A_t.
\]
The activation component is generated from a spatial activation map $S$ and task regressor $h(t)$:
\[
A_t = h(t)S.
\]
For synthetic BrainWeb subjects, $S$ is a known injected activation target. For real subjects, $S$ is a Step5 generated validation target over real data, not an independently observed biological ground truth. This distinction is why the report separates real and synthetic activation interpretation.

\subsection{Liao Transform Pool}
For a corrupted target $Y_t$, Step5 constructs a transform pool
\[
\Phi=\{\phi_1,\ldots,\phi_M\}
\]
containing identity, grid rotations, and small translations from the Liao full configuration. Each candidate image is
\[
B_m=\operatorname{vec}\left(\mathcal{T}_{\phi_m}(Y_t)\big|_M\right),
\qquad m=1,\ldots,M.
\]
Stacking candidates gives the matrix
\[
B =
\begin{bmatrix}
B_1^\top\\
\vdots\\
B_M^\top
\end{bmatrix}
\in\mathbb{R}^{M\times |M|}.
\]
The pool mean and centered matrix are
\[
\mu=\frac{1}{M}\sum_{m=1}^{M}B_m,
\qquad
\tilde B_m=B_m-\mu.
\]

\subsection{PCA / Eigenimage Basis}
The centered pool is decomposed by SVD/PCA:
\[
\tilde B = U\Sigma V^\top.
\]
Keeping $K$ eigenimage rows $e_k=V_{k,:}$ yields the Liao PCA reconstruction family
\[
\hat x_t(p)=\mu+\sum_{k=1}^{K}p_ke_k,
\qquad
p\in\mathbb{R}^K.
\]
In image form,
\[
\hat X_t(p)=\operatorname{unvec}_M\bigl(\hat x_t(p)\bigr).
\]
Step5 uses the paper-like configuration \texttt{liao\_full\_375\_pca100}: a transform pool of approximately 375 candidates and PCA up to 100 retained components.

\subsection{Deployable Baseline MCICA Objective}
Baseline MCICA chooses weights $p$ without access to the clean target. It stacks the candidate reconstruction with reference frames:
\[
Z(p)=
\begin{bmatrix}
\hat x_t(p)\\
r_1\\
\vdots\\
r_L
\end{bmatrix}
\in\mathbb{R}^{(L+1)\times |M|},
\]
where $r_\ell=\operatorname{vec}(R_\ell|_M)$. With an unmixing matrix $W$, the source estimates are
\[
U = WZ(p).
\]
The code-level Infomax-style surrogate has the form
\[
\mathcal{J}_{\mathrm{ICA}}(W,p)
=
\log|\det W|
+
\frac{1}{|M|}
\sum_{j=1}^{|M|}
\sum_{i=1}^{L+1}
\log\left[
\sigma(U_{ij})\left(1-\sigma(U_{ij})\right)+\epsilon
\right],
\]
where
\[
\sigma(u)=\frac{1}{1+\exp(-u)}.
\]
The deployable baseline estimates
\[
(\hat W,\hat p)
=
\arg\max_{W,p}\mathcal{J}_{\mathrm{ICA}}(W,p)
\]
under the local normalization/projection constraints used by the implementation. The corrected output is
\[
\hat X^{\mathrm{baseline}}_t=\hat X_t(\hat p).
\]

\subsection{Flow MCICA Objective}
Flow MCICA replaces the linear ICA scoring family with a learned invertible nonlinear mapping $f_\psi$. For each voxel $j$, define a stacked data vector
\[
d_j(p)=
\begin{bmatrix}
\hat x_t(p)_j\\
r_{1j}\\
\vdots\\
r_{Lj}
\end{bmatrix}.
\]
The flow transform is
\[
z_j=f_\psi(d_j).
\]
The implemented objective follows a flow-style entropy and Jacobian form:
\[
\mathcal{J}_{\mathrm{flow}}(p,\psi)
=
H_G(z)
+
\frac{1}{|M|}\sum_{j=1}^{|M|}
\log\left|\det J_{f_\psi}(d_j)\right|
-
H_G(d),
\]
with optional regularization on the basis weights. The important interpretive rule is that $\mathcal{J}_{\mathrm{flow}}$ is not numerically comparable to $\mathcal{J}_{\mathrm{ICA}}$; only downstream metrics such as MAE, SSIM, activation preservation, and FC W1 are compared.

\subsection{Adaptive Direct Refinement}
Adaptive direct refinement starts from the Liao-family seed and searches continuous rigid parameters. If $\theta_0$ is the seed, the refinement solves approximately
\[
\hat\theta
=
\arg\min_{\theta}
\mathcal{L}_{\mathrm{direct}}(\theta;Y_t,\bar R,M),
\]
where the dominant benchmark term is masked normalized MSE:
\[
\mathcal{L}_{\mathrm{direct}}(\theta)
=
\frac{
\left\|
\operatorname{vec}\left(\mathcal{T}_{\theta}(Y_t)|_M\right)
-
\operatorname{vec}\left(\bar R|_M\right)
\right\|_2^2
}{
\operatorname{Var}\left(\operatorname{vec}(\bar R|_M)\right)+\epsilon
}.
\]
The corrected adaptive output is
\[
\hat X^{\mathrm{adaptive}}_t=\mathcal{T}_{\hat\theta}(Y_t).
\]
This is deployable because $\theta_t$ is not used; it is estimated from the corrupted image and references.

\subsection{Image Fidelity Metrics}
For a corrected image $\hat X_t$ and clean/truth image $X_t$, the masked error vector is
\[
e_t=\operatorname{vec}(\hat X_t|_M)-\operatorname{vec}(X_t|_M).
\]
The reported MAE and MSE are
\[
\operatorname{MAE}_t=\frac{1}{|M|}\sum_{j\in M}|e_{tj}|,
\qquad
\operatorname{MSE}_t=\frac{1}{|M|}\sum_{j\in M}e_{tj}^2.
\]
PSNR is
\[
\operatorname{PSNR}_t
=
20\log_{10}
\left(
\frac{I_{\max}}{\sqrt{\operatorname{MSE}_t+\epsilon}}
\right),
\]
with $I_{\max}$ derived from the image intensity range used by the metric function. SSIM is computed slice/volume-wise by the implementation and summarized over cases; higher SSIM indicates closer structural similarity.

\subsection{Activation GLM and Preservation Metrics}
For each corrected 4D output $\hat X_t$ and clean signal $X^{\mathrm{clean}}_t$, Step5 forms the recovered activation residual
\[
\hat A_t = \hat X_t - X^{\mathrm{clean}}_t.
\]
For each voxel $j$, the activation beta is estimated by a two-column GLM with task regressor $h$ and intercept:
\[
\hat\beta_j
=
\left(h^\top h\right)^{-1}h^\top \hat a_j
\quad
\text{after intercept handling in the implementation.}
\]
The true beta map $\beta^{\star}$ is computed analogously from the saved activation-only 4D signal. Whole-map activation correlation is
\[
\rho_{\mathrm{whole}}
=
\operatorname{corr}\left(
\hat\beta_M,\beta^{\star}_M
\right).
\]
Cluster activation correlation restricts the same calculation to the target cluster $C$:
\[
\rho_{\mathrm{cluster}}
=
\operatorname{corr}\left(
\hat\beta_C,\beta^{\star}_C
\right).
\]
Beta attenuation/retention is summarized as
\[
\mathrm{BetaRetention}
=
\frac{\sum_{j\in C}\hat\beta_j}{\sum_{j\in C}\beta^{\star}_j+\epsilon},
\]
with implementation safeguards for sign and numerical stability. False outside-cluster activation is computed over $M\setminus C$ and normalized to the target activation scale. This is why a method can have lower whole-map correlation but better local cluster preservation and beta retention.

\subsection{Functional-Connectivity Distribution Metric}
For each corrected 4D method output, Step5 samples voxels $j$ from the mask and forms demeaned, normalized time series
\[
\tilde x_j(t)=
\frac{x_j(t)-\bar x_j}
{\sqrt{\sum_t(x_j(t)-\bar x_j)^2}+\epsilon}.
\]
The sampled voxel-pair FC value for pair $(j,k)$ is
\[
r_{jk}=\sum_t \tilde x_j(t)\tilde x_k(t).
\]
Let $P_{\mathrm{true}}$ be the empirical FC distribution from the clean/truth series and $P_m$ the distribution from method $m$. Step5 reports the one-dimensional Wasserstein distance
\[
W_1(P_m,P_{\mathrm{true}})
=
\int_{-\infty}^{\infty}
\left|
F_m(u)-F_{\mathrm{true}}(u)
\right|\,du,
\]
where $F_m$ and $F_{\mathrm{true}}$ are empirical CDFs. Lower FC W1 means the method preserves the clean/truth FC distribution more closely.

\subsection{Subject-Level Aggregation and Support Counts}
For metric $q$ and method $m$, Step5 first has subject-level summaries $q_{d,s,m}$. The completed-pair dataset-level mean is
\[
\bar q_{d,m}
=
\frac{1}{|\mathcal{P}|}
\sum_{i\in\mathcal{P}}q_{d,s_i,m}.
\]
The report uses sample standard deviation across completed subjects:
\[
\operatorname{SD}_{d,m}
=
\sqrt{
\frac{1}{|\mathcal{P}|-1}
\sum_{i\in\mathcal{P}}
\left(q_{d,s_i,m}-\bar q_{d,m}\right)^2
}.
\]
Support counts compare adaptive to baseline within each completed pair:
\[
\mathrm{support}(q,d)
=
\sum_{i\in\mathcal{P}}
\mathbf{1}\left[
q_{d,s_i,\mathrm{adaptive}}
\succ
q_{d,s_i,\mathrm{baseline}}
\right],
\]
where $\succ$ means larger-is-better for SSIM, PSNR, activation correlations, and beta retention, but smaller-is-better for MAE and FC W1.

\subsection{Deployability and Leakage Guardrail}
The deployable methods use corrupted inputs and reference frames. They do not use the clean target, the true motion transform, or the oracle inverse. The oracle inverse-motion output and clean/truth volumes are used only for evaluation. This is the same interpretive guardrail emphasized in the Step3 and Step4 reports: non-deployable diagnostic or oracle performance must not be rephrased as deployable MCICA performance.
"""

    generated = datetime.now(timezone.utc).date()
    return rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.75in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{float}}
\usepackage{{longtable}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{hyperref}}
\usepackage{{amsmath,amssymb}}
\usepackage{{caption}}
\usepackage{{placeins}}
\setlength{{\LTleft}}{{0pt}}
\setlength{{\LTright}}{{0pt}}
\title{{MCICA Step5 Combined Long-Form Report\\Completed-Pair Real and BrainWeb Synthetic fMRI Results}}
\author{{Step5 Combined Analysis}}
\date{{{generated}}}
\begin{{document}}
\maketitle
\tableofcontents
\clearpage

\section{{Scope and Relation to Step3/Step4 Reports}}
This report extends the short Step5 completed-pair summary into the same long-form style used by the Step3 and Step4 Synthetic reports. The earlier reports were one-subject, single-dataset reports with extensive methodological explanation, summary figures, residual visualizations, FC diagnostics, and appendices. Step5 differs in scope: it combines real ds002336 motor-localizer fMRI and BrainWeb synthetic motor-localizer outputs and therefore reports only subjects completed on both sides of the configured real/synthetic pairing.

The numerical source is \texttt{{/scratch/earasteh/MCICA/Step5\_Combined/Results/full}}. The pairing rule is the configured subject order: \texttt{{sub-xp101}} with \texttt{{sub-bw01}}, \texttt{{sub-xp102}} with \texttt{{sub-bw02}}, and so on. A pair is retained only when both sides have non-empty method metrics. This produces {len(completed_pairs)} completed pairs: {completed_pair_ids}.

\textbf{{Central caution.}} This report does not copy Step3 or Step4 one-subject claims into Step5. It regenerates Step5 figures and tables from the new paired results. It also does not cite a basis/PCA sweep result for Step5 because no completed-pair \texttt{{sweep\_metrics.csv}} rows are present in the current aggregate.

{analysis_figures_tex}

\section{{Completed-Pair Audit and Dataset Snapshot}}
The full real branch contains method summaries for all ten configured real subjects. The synthetic branch currently has five complete method summaries. The synthetic directory for \texttt{{sub-bw03}} exists but contains only activation/mask files, so pair 3 is incomplete and excluded.

\subsection{{Completed Pairs}}
{completed_pairs_tex}

\subsection{{Excluded Configured Pairs}}
{excluded_pairs_tex}

\subsection{{Dataset-Level Snapshot}}
Full real-data root: \texttt{{\detokenize{{{cfg['datasets']['real']['root']}}}}}. Full synthetic-data root: \texttt{{\detokenize{{{cfg['datasets']['synthetic']['root']}}}}}.

{dataset_snapshot_tex}

\section{{Method Families, Deployability, and Mathematical Details}}
The Step5 run keeps the Step3/Step4 separation between deployable estimators and non-deployable comparators. Baseline, flow, and adaptive direct refinement are deployable in the sense that they do not use the known inverse transform. Oracle inverse motion remains a non-deployable reference.

{method_family_tex}

\subsection{{Liao PCA/eigenbasis MCICA}}
For each target volume $Y_t$, the Liao transform pool creates transformed copies over a rigid-motion grid, then PCA produces eigenimage rows. With pool mean $\mu$, component rows $e_k$, and weights $p_k$, the reconstructed target family is
\[
\hat X_t(p)=\mu+\sum_{{k=1}}^K p_k e_k .
\]
The baseline MCICA path optimizes an Infomax-style objective over the reconstructed target and reference frames. The Step5 configuration uses \texttt{{liao\_full\_375\_pca100}}, matching the Step3/Step4 full Liao setting: a rotation grid, random small translations, identity inclusion, and PCA retention up to 100 components.

\subsection{{Flow MCICA}}
Flow MCICA uses the same Liao PCA/eigenbasis family but replaces the linear ICA score with a small nonlinear flow objective. The report interprets flow values only through downstream image, activation, and FC metrics. Objective magnitudes are not compared against the baseline Infomax objective because they are different scoring families.

\subsection{{Adaptive Direct Refinement}}
Adaptive direct refinement starts from the Liao seed and then optimizes continuous rigid parameters. In this run it is the strongest deployable method for image fidelity and FC preservation. This does not make it equivalent to oracle inverse motion: oracle uses the known transform, whereas adaptive refinement searches from a deployable initialization and is still limited by the reference objective and interpolation.

\subsection{{Activation and FC Diagnostics}}
Activation metrics are computed from the Step5 generated task-activation target. For synthetic BrainWeb subjects this target is known injected activation. For real fMRI it is an estimated validation target introduced by Step5, not independent biological ground truth. FC diagnostics sample voxel-pair correlations from each corrected output and report Wasserstein distance to the clean/truth FC distribution; lower FC W1 means closer distributional preservation.

\section{{Executive Summary and Direct Answers}}
The following table gives the direct baseline-versus-adaptive answers. ``Support'' counts completed pairs in which adaptive improves over baseline under the stated metric direction.

{direct_answers_tex}

\subsection{{Metric-by-Metric Support Counts}}
{support_counts_tex}

\section{{Overall Step5 Method Comparison}}
Values below are mean $\pm$ subject-level standard deviation across the completed paired set. The case count is the sum of timepoint-level case rows across the analyzed subjects for that dataset and method.

{method_table_tex}

{main_figures_tex}

\section{{Subject-Level Variability}}
The previous Step3 and Step4 reports were one-subject reports. Step5 can now show whether the same method ordering is stable across the five completed real/synthetic pairs. The heatmaps below are subject-level summaries; the subject table gives the baseline/adaptive contrast for each analyzed subject.

{subject_table_tex}

{subject_figures_tex}

\section{{Case-Level Timepoint Diagnostics}}
The method summaries average over all retained timepoints. These case-level panels expose the spread over individual time indices and show whether the average result is driven by a few outlier frames. In the current completed set, adaptive direct refinement separates from baseline across the time series for MAE and SSIM on both data sources, while flow tracks closer to corrupted input.

{case_figures_tex}

\section{{Functional-Connectivity Diagnostics}}
The FC diagnostics are exploratory but important because motion correction can improve image fidelity while distorting time-series correlation structure. Step5 reports FC Wasserstein distance from each method's sampled FC distribution to the clean/truth distribution. Adaptive improves over baseline in {real_fc_support} real pairs and {synthetic_fc_support} synthetic pairs.

{fc_figures_tex}

\section{{Activation Preservation}}
Activation preservation is the most nuanced result. On synthetic data, baseline has higher whole-map activation correlation than adaptive, but adaptive has higher cluster-level activation correlation and stronger beta retention. This means the global voxelwise map correlation and the local target-cluster preservation answer different questions. The Step5 conclusion therefore separates motion/FC performance from whole-map activation correlation.

{activation_figures_tex}

\section{{Runtime Notes}}
Runtime values are included because the old reports recorded implementation details, but this report does not treat them as final deployment timing. Adaptive direct refinement is seeded by the baseline family, so per-method runtime columns do not automatically equal a full deployment wall-clock budget.

{runtime_figures_tex}

\section{{Per-Pair Visual Appendix}}
The following appendix restores the visual-report style from Step3 and Step4 using figures generated from the Step5 corrected volumes. Each completed pair includes activation target slices, residual montages for the real and synthetic subject, and per-subject FC distribution diagnostics. The residual montages use a high-motion timepoint selected from the corrupted-input MAE for that subject.

{per_pair_figures_tex}

{math_supplement_tex}

\section{{Limitations and Current Missing Work}}
\begin{{itemize}}
\item The paired analysis contains {len(completed_pairs)} completed pairs, not the full ten configured pairs.
\item Pair 3 is incomplete because \texttt{{sub-bw03}} lacks method, FC, and activation metric CSV outputs. Pairs 7--10 are also synthetic-incomplete.
\item No completed-pair sweep rows are available. The old Step3/Step4 Fig.10/Fig.11-style sweep discussion should not be reused as a Step5 result.
\item Real activation metrics use the Step5 generated activation target over real data; they are useful for method diagnostics but are not independent biological ground truth.
\item The FC distributions are sampled exploratory diagnostics and should be interpreted alongside, not instead of, image fidelity and activation metrics.
\end{{itemize}}

\section{{Conclusion}}
The extended completed-pair Step5 report supports adaptive direct refinement as the strongest deployable method for image fidelity and FC-distribution preservation on the currently completed real/synthetic pairs. The result is stable for MAE, SSIM, PSNR, and synthetic FC W1 across all completed pairs, with real FC W1 improving in four of five. Activation preservation requires a split interpretation: adaptive better preserves the target activation cluster and beta amplitude, while baseline has higher synthetic whole-map activation correlation. The report should be regenerated after the missing synthetic subjects finish so the paired set can expand beyond the current five pairs.

\end{{document}}
"""


def build_md(cfg: dict[str, Any], manifest: list[dict[str, str]]) -> str:
    agg = Path(cfg["paths"]["results"]) / "aggregated"
    pair_status = _read_csv(agg / "completed_pair_status.csv")
    completed_pairs = [r for r in pair_status if _to_bool(r.get("complete_pair"))]
    excluded_pairs = [r for r in pair_status if not _to_bool(r.get("complete_pair"))]
    method_summary = _read_csv(agg / "paired_method_summary.csv")
    fc_summary = _read_csv(agg / "paired_fc_summary.csv")

    real_base = _lookup(method_summary, "real", "baseline_mcica_liao_pca")
    real_adapt = _lookup(method_summary, "real", "adaptive_direct_refine_liao_seed")
    syn_base = _lookup(method_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_adapt = _lookup(method_summary, "synthetic", "adaptive_direct_refine_liao_seed")
    real_fc_base = _lookup(fc_summary, "real", "baseline_mcica_liao_pca")
    real_fc_adapt = _lookup(fc_summary, "real", "adaptive_direct_refine_liao_seed")
    syn_fc_base = _lookup(fc_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_fc_adapt = _lookup(fc_summary, "synthetic", "adaptive_direct_refine_liao_seed")

    fig_rows = [[Path(r["path"]).name, r["section"], r["caption"]] for r in manifest]
    return f"""# Step5 Combined MCICA Long-Form Report

Generated: {datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')}

Completed paired indices: {', '.join(str(r['pair_index']) for r in completed_pairs)}

Excluded pairs:

{_md_table(['Pair', 'Real subject', 'Synthetic subject', 'Real metrics', 'Synthetic metrics'], [[r['pair_index'], r['real_subject'], r['synthetic_subject'], r['real_method_summary_exists'], r['synthetic_method_summary_exists']] for r in excluded_pairs])}

## Main finding

Adaptive direct refinement improves image fidelity and FC-distribution preservation over baseline MCICA on the completed paired set:

- Real MAE: {_fmt_pm(real_base, 'mae')} to {_fmt_pm(real_adapt, 'mae')}
- Synthetic MAE: {_fmt_pm(syn_base, 'mae')} to {_fmt_pm(syn_adapt, 'mae')}
- Real FC W1: {_fmt_pm(real_fc_base, 'wasserstein_to_true')} to {_fmt_pm(real_fc_adapt, 'wasserstein_to_true')}
- Synthetic FC W1: {_fmt_pm(syn_fc_base, 'wasserstein_to_true')} to {_fmt_pm(syn_fc_adapt, 'wasserstein_to_true')}

Activation preservation is mixed by metric: adaptive improves cluster-level preservation and beta retention, while baseline has higher synthetic whole-map activation correlation.

## Figure Manifest

{_md_table(['File', 'Section', 'Caption'], fig_rows)}
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="full")
    p.add_argument("--config", default=str(ROOT / "Codes/config/step5_config.yaml"))
    args = p.parse_args()
    cfg = load_config(args.config, profile=args.profile)

    manifest = build_extended_figures(cfg)

    report_dir = Path(cfg["paths"]["report"])
    report_dir.mkdir(parents=True, exist_ok=True)

    tex = _build_tex(cfg, manifest)
    tex_path = report_dir / "step5_combined_report.tex"
    tex_path.write_text(tex, encoding="utf-8")
    (report_dir / "step5_combined_report_body.tex").write_text(tex, encoding="utf-8")

    md = build_md(cfg, manifest)
    md_path = report_dir / "step5_combined_report.md"
    md_path.write_text(md, encoding="utf-8")

    try:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(report_dir), tex_path.name],
                cwd=str(report_dir),
                check=True,
                capture_output=True,
                timeout=240,
            )
        note = "PDF compiled successfully.\n"
    except Exception as exc:
        note = f"PDF compile skipped/failed: {exc}\nTeX available at {tex_path}\nMD available at {md_path}\n"
    (report_dir / "report_compile_note.txt").write_text(note, encoding="utf-8")
    print(f"Report written: {md_path}")


if __name__ == "__main__":
    main()
