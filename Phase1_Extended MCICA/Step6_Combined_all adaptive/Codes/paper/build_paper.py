#!/usr/bin/env python3
"""Build the Step5 completed-pair LaTeX paper."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))
from config.load_config import load_config

METHOD_ORDER = [
    "baseline_mcica_liao_pca",
    "flow_mcica_liao_pca",
    "adaptive_direct_refine_liao_seed",
    "oracle_inverse_motion",
]

METHOD_SHORT = {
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


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _lookup(rows: list[dict[str, Any]], dataset: str, method: str) -> dict[str, Any]:
    return next((r for r in rows if r.get("dataset") == dataset and r.get("method") == method), {})


def _fmt(value: Any, digits: int = 3) -> str:
    number = _to_float(value)
    if number is None:
        return "NA"
    return f"{number:.{digits}f}"


def _pm(row: dict[str, Any], key: str, digits: int = 3) -> str:
    mean = _to_float(row.get(f"{key}_mean"))
    sd = _to_float(row.get(f"{key}_sd"))
    if mean is None:
        return "NA"
    if sd is None:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} $\\pm$ {sd:.{digits}f}"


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


def _latex_table(headers: list[str], rows: list[list[Any]], spec: str) -> str:
    lines = ["\\begin{center}", "\\small", f"\\begin{{tabular}}{{{spec}}}", "\\hline"]
    lines.append(" & ".join(_tex_escape(h) for h in headers) + r" \\")
    lines.append("\\hline")
    for row in rows:
        rendered = []
        for cell in row:
            text = str(cell)
            rendered.append(text if "$\\pm$" in text else _tex_escape(text))
        lines.append(" & ".join(rendered) + r" \\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{center}")
    return "\n".join(lines)


def _better_count(rows: list[dict[str, Any]], dataset: str, metric: str, lower_is_better: bool) -> str:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row.get("dataset") != dataset:
            continue
        grouped.setdefault(str(row.get("pair_index", "")), {})[str(row.get("method"))] = row
    total = 0
    better = 0
    for methods in grouped.values():
        base = _to_float(methods.get("baseline_mcica_liao_pca", {}).get(metric))
        adapt = _to_float(methods.get("adaptive_direct_refine_liao_seed", {}).get(metric))
        if base is None or adapt is None:
            continue
        total += 1
        if (adapt < base) if lower_is_better else (adapt > base):
            better += 1
    return f"{better}/{total}" if total else "NA"


def build_tex(cfg: dict[str, Any]) -> str:
    agg = Path(cfg["paths"]["results"]) / "aggregated"
    method_summary = _read_csv(agg / "paired_method_summary.csv")
    fc_summary = _read_csv(agg / "paired_fc_summary.csv")
    activation_summary = _read_csv(agg / "paired_activation_summary.csv")
    raw_method = _read_csv(agg / "all_method_summary.csv")
    raw_fc = _read_csv(agg / "all_fc_distribution_summary.csv")
    pairs = [r for r in _read_csv(agg / "completed_pair_status.csv") if _to_bool(r.get("complete_pair"))]
    pair_indices = ", ".join(str(r.get("pair_index")) for r in pairs)

    main_rows: list[list[Any]] = []
    for dataset in ("real", "synthetic"):
        for method in METHOD_ORDER:
            mrow = _lookup(method_summary, dataset, method)
            frow = _lookup(fc_summary, dataset, method)
            if not mrow:
                continue
            main_rows.append([
                dataset,
                METHOD_SHORT.get(method, method),
                _pm(mrow, "ssim"),
                _pm(mrow, "mae"),
                _pm(frow, "wasserstein_to_true"),
            ])

    activation_rows: list[list[Any]] = []
    for dataset in ("real", "synthetic"):
        for method in ("baseline_mcica_liao_pca", "adaptive_direct_refine_liao_seed", "oracle_inverse_motion"):
            row = _lookup(activation_summary, dataset, method)
            if not row:
                continue
            activation_rows.append([
                dataset,
                METHOD_SHORT.get(method, method),
                _pm(row, "activation_map_corr"),
                _pm(row, "activation_map_corr_cluster"),
                _pm(row, "beta_attenuation"),
            ])

    real_base = _lookup(method_summary, "real", "baseline_mcica_liao_pca")
    real_adapt = _lookup(method_summary, "real", "adaptive_direct_refine_liao_seed")
    syn_base = _lookup(method_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_adapt = _lookup(method_summary, "synthetic", "adaptive_direct_refine_liao_seed")
    real_fc_base = _lookup(fc_summary, "real", "baseline_mcica_liao_pca")
    real_fc_adapt = _lookup(fc_summary, "real", "adaptive_direct_refine_liao_seed")
    syn_fc_base = _lookup(fc_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_fc_adapt = _lookup(fc_summary, "synthetic", "adaptive_direct_refine_liao_seed")
    syn_act_base = _lookup(activation_summary, "synthetic", "baseline_mcica_liao_pca")
    syn_act_adapt = _lookup(activation_summary, "synthetic", "adaptive_direct_refine_liao_seed")

    return rf"""\documentclass[10pt]{{article}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{amsmath}}
\usepackage{{array}}
\usepackage{{float}}
\title{{Adaptive Refinement Beyond Baseline MCICA Capacity:\\Completed-Pair Real and Synthetic fMRI Results}}
\author{{Step5 Combined Analysis}}
\date{{{datetime.now(timezone.utc).date()}}}
\begin{{document}}
\maketitle

\begin{{abstract}}
We compare deployable MCICA variants on paired real motor-localizer fMRI and BrainWeb synthetic motor-localizer runs. The analysis is restricted to completed configured pairs, requiring method metrics for both the real and synthetic subjects. Five pairs are complete (indices {pair_indices}); pair 3 is incomplete because \texttt{{sub-bw03}} lacks method-summary outputs. Across the completed pairs, adaptive direct refinement improves SSIM, PSNR, MAE, and functional-connectivity Wasserstein distance relative to baseline Liao PCA MCICA on both datasets. Activation preservation is metric dependent: adaptive improves cluster-level preservation and beta retention, while baseline has higher synthetic whole-map activation correlation.
\end{{abstract}}

\section{{Introduction}}
Rigid motion correction in fMRI must preserve both image fidelity and downstream structure. Baseline MCICA approximates correction through a fixed Liao PCA/eigenbasis. Adaptive direct refinement instead starts from the Liao seed and optimizes continuous rigid parameters, potentially escaping basis-capacity limits while remaining deployable.

\section{{Methods}}
The full Step5 result directory was filtered to completed real/synthetic pairs using the configured subject order. A pair was retained only when both sides had non-empty \texttt{{metrics/method\_summary.csv}} files. The retained pairs were 1, 2, 4, 5, and 6; real-only completed subjects and incomplete synthetic subjects were excluded from paired claims.

Compared methods were baseline MCICA with the Liao PCA/eigenbasis, the flow MCICA variant, adaptive direct refinement initialized by the Liao seed, and the non-deployable oracle inverse-motion comparator. Metrics include SSIM, PSNR, MAE, FC Wasserstein distance to the clean/truth distribution, and activation preservation summaries.

\section{{Results}}
Table~\ref{{tab:main}} summarizes image fidelity and FC preservation. On real data, adaptive reduces MAE from {_pm(real_base, 'mae')} to {_pm(real_adapt, 'mae')} and FC W1 from {_pm(real_fc_base, 'wasserstein_to_true')} to {_pm(real_fc_adapt, 'wasserstein_to_true')}. On synthetic data, adaptive reduces MAE from {_pm(syn_base, 'mae')} to {_pm(syn_adapt, 'mae')} and FC W1 from {_pm(syn_fc_base, 'wasserstein_to_true')} to {_pm(syn_fc_adapt, 'wasserstein_to_true')}. Adaptive improves SSIM in {_better_count(raw_method, 'real', 'ssim_mean', False)} real and {_better_count(raw_method, 'synthetic', 'ssim_mean', False)} synthetic pairs, PSNR in {_better_count(raw_method, 'real', 'psnr_mean', False)} real and {_better_count(raw_method, 'synthetic', 'psnr_mean', False)} synthetic pairs, and MAE in {_better_count(raw_method, 'real', 'mae_mean', True)} real and {_better_count(raw_method, 'synthetic', 'mae_mean', True)} synthetic pairs; FC W1 improves in {_better_count(raw_fc, 'real', 'wasserstein_to_true', True)} real pairs and {_better_count(raw_fc, 'synthetic', 'wasserstein_to_true', True)} synthetic pairs.

\begin{{table}}[H]
\caption{{Completed-pair image fidelity and FC preservation. Lower is better for MAE and FC W1; higher is better for SSIM.}}
\label{{tab:main}}
{_latex_table(['Data', 'Method', 'SSIM', 'MAE', 'FC W1'], main_rows, 'llccc')}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\linewidth]{{../Figures/paired_method_comparison.png}}
\caption{{Balanced completed-pair comparison of SSIM, PSNR, and MAE.}}
\end{{figure}}

Activation metrics in Table~\ref{{tab:activation}} show the main nuance. On synthetic data, baseline has higher whole-map activation correlation ({_pm(syn_act_base, 'activation_map_corr')}) than adaptive ({_pm(syn_act_adapt, 'activation_map_corr')}), but adaptive improves cluster correlation ({_pm(syn_act_base, 'activation_map_corr_cluster')} to {_pm(syn_act_adapt, 'activation_map_corr_cluster')}) and beta attenuation ({_pm(syn_act_base, 'beta_attenuation')} to {_pm(syn_act_adapt, 'beta_attenuation')}).

\begin{{table}}[H]
\caption{{Activation preservation. Real activation metrics use the Step5 generated task target over real data; synthetic metrics use the known injected target.}}
\label{{tab:activation}}
{_latex_table(['Data', 'Method', 'Whole corr.', 'Cluster corr.', 'Beta'], activation_rows, 'llccc')}
\end{{table}}

\section{{Discussion}}
The completed-pair results support adaptive direct refinement as the strongest deployable correction strategy for image fidelity and FC-distribution preservation. The flow variant does not recover the baseline/adaptive gap in this run. The activation findings caution against a single-score conclusion: spatially global activation correlation and local cluster preservation can rank methods differently, especially on synthetic data.

No completed-pair \texttt{{sweep\_metrics.csv}} rows were found, so this paper does not make a basis/PCA sweep claim for the current run.

\section{{Limitations}}
The analysis is descriptive and based on five completed pairs. Pair 3 and later synthetic subjects should be rerun or repaired before claiming a full ten-pair result. Real activation metrics are generated Step5 validation targets rather than independently observed biological ground truth. Runtime values are not interpreted because adaptive refinement depends on the baseline seed and per-method timing fields may not equal end-to-end deployment time.

\section{{Conclusion}}
On the completed paired Step5 run, adaptive direct refinement improves over baseline Liao PCA MCICA for image fidelity and FC preservation on both real and synthetic fMRI. Activation preservation favors adaptive at the cluster and beta-retention level, but not for synthetic whole-map activation correlation.

\end{{document}}
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="full")
    p.add_argument("--config", default=str(ROOT / "Codes/config/step5_config.yaml"))
    args = p.parse_args()
    cfg = load_config(args.config, profile=args.profile)
    paper_dir = Path(cfg["paths"]["paper"])
    paper_dir.mkdir(parents=True, exist_ok=True)
    tex_path = paper_dir / "step5_paper.tex"
    tex_path.write_text(build_tex(cfg), encoding="utf-8")
    try:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(paper_dir), tex_path.name],
                cwd=str(paper_dir),
                check=True,
                capture_output=True,
                timeout=120,
            )
        note = "PDF compiled successfully.\n"
    except Exception as exc:
        note = f"compile note: {exc}\n"
    (paper_dir / "paper_compile_note.txt").write_text(note, encoding="utf-8")
    print(f"Paper written: {tex_path}")


if __name__ == "__main__":
    main()
