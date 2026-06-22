#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import textwrap
from pathlib import Path


STEP2_ROOT = Path("/scratch/earasteh/MCICA/Step 2")
REPORT_ROOT = STEP2_ROOT / "Report"
DOC_ROOT = STEP2_ROOT / "Results" / "integrated_final" / "documentation"


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(row: dict, key: str) -> float:
    try:
        val = float(row.get(key, "nan"))
    except Exception:
        return float("nan")
    return val


def _mean(rows: list[dict], key: str) -> float:
    vals = [_float(r, key) for r in rows]
    vals = [v for v in vals if math.isfinite(v)]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _fmt(x: float, nd: int = 4) -> str:
    return "NA" if not math.isfinite(float(x)) else f"{float(x):.{nd}f}"


def _tex(s: object) -> str:
    text = str(s)
    repl = {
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
    return "".join(repl.get(ch, ch) for ch in text)


def _table_md(rows: list[dict], cols: list[str], max_rows: int = 12) -> str:
    if not rows:
        return "_Not yet available._\n"
    out = ["|" + "|".join(cols) + "|", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows[:max_rows]:
        out.append("|" + "|".join(str(r.get(c, "")) for c in cols) + "|")
    return "\n".join(out) + "\n"


def _table_tex(rows: list[dict], cols: list[str], max_rows: int = 12) -> str:
    if not rows:
        return r"\emph{Not yet available.}" + "\n"
    spec = "l" * len(cols)
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(_tex(c) for c in cols) + r" \\", r"\midrule"]
    for r in rows[:max_rows]:
        lines.append(" & ".join(_tex(r.get(c, "")) for c in cols) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def _summarize_case_metrics(result_root: Path) -> list[dict]:
    paths = list((result_root / "smoke" / "metrics").glob("*case_metrics*.csv")) + list((result_root / "full" / "metrics").glob("*case_metrics*.csv"))
    rows: list[dict] = []
    for p in paths:
        rows.extend(_read_csv(p))
    if not rows:
        return []
    methods = sorted({r.get("method", "") for r in rows if r.get("method")})
    out = []
    for method in methods:
        rr = [r for r in rows if r.get("method") == method]
        out.append(
            {
                "method": method,
                "n": len(rr),
                "SSIM_mean": _fmt(_mean(rr, "ssim")),
                "PSNR_mean": _fmt(_mean(rr, "psnr")),
                "MAE_mean": _fmt(_mean(rr, "mae")) if "mae" in rr[0] else "NA",
                "MSE_mean": _fmt(_mean(rr, "mse")),
                "ParamL2_mean": _fmt(_mean(rr, "param_l2_error")),
                "rhoC_mean": _fmt(_mean(rr, "rho_C")),
                "AttenC_mean": _fmt(_mean(rr, "beta_attenuation")),
                "FNm_mean": _fmt(_mean(rr, "FNm")),
            }
        )
    return out


def build_report(result_root: Path, report_root: Path = REPORT_ROOT) -> dict:
    report_root.mkdir(parents=True, exist_ok=True)
    ts = result_root.name.replace("liao_faithful_baseline_repair_", "")
    md_path = report_root / f"MCICA_Step2_liao_faithful_baseline_repair_{ts}.md"
    tex_path = report_root / f"MCICA_Step2_liao_faithful_baseline_repair_{ts}.tex"
    pdf_path = report_root / f"MCICA_Step2_liao_faithful_baseline_repair_{ts}.pdf"
    audit_path = DOC_ROOT / "liao_baseline_code_audit.md"
    metrics_dir = result_root / "metrics"
    ext_dir = result_root / "extended_method_basis_ablation" / "metrics"
    diag = {
        "controls": _read_csv(metrics_dir / "synthetic_controls.csv"),
        "pca": _read_csv(metrics_dir / "pca_component_sweep.csv"),
        "voxel": _read_csv(metrics_dir / "voxel_budget_sweep.csv"),
        "steps": _read_csv(metrics_dir / "optimization_step_sweep.csv"),
        "constraints": _read_csv(metrics_dir / "constraint_ablation.csv"),
        "sources": _read_csv(metrics_dir / "basis_source_ablation.csv"),
        "directions": _read_csv(metrics_dir / "transform_direction_ablation.csv"),
        "refs": _read_csv(metrics_dir / "reference_contamination_ablation.csv"),
        "oracle_lms": _read_csv(metrics_dir / "oracle_lms_sanity.csv"),
        "extended": _read_csv(ext_dir / "extended_method_basis_ablation.csv"),
        "case_summary": _summarize_case_metrics(result_root),
    }
    md = f"""# MCICA Step 2 Liao-Faithful Baseline Repair ({ts})

## Abstract / overview

This timestamped branch adds `baseline_mcica_liao` beside the historical `baseline_mcica`. The purpose is not to make MCICA beat the oracle inverse-motion control; it is to test whether the old baseline was underpowered as a reproduction of the dense PCA/eigenimage MCICA recipe and whether Adaptive Direct Refine / Hybrid remain the strongest practical methods once a more paper-faithful baseline is present.

## What changed

- Historical `baseline_mcica` is preserved unchanged as a legacy comparator.
- New `baseline_mcica_liao` builds a dense transformed-copy pool from the gross-aligned corrupted target, PCA-reduces the pool to eigenimages, reconstructs `mean_pool + p^T basis`, uses `p_constraint=unit_l2` by default, and disables global intensity rescaling by default.
- Diagnostic ablations cover PCA component count, objective voxel budget, optimization steps, weight constraints, basis sources, transform direction, reference contamination, oracle-candidate inclusion, and oracle-LMS representability.
- Extended method basis diagnostics document whether Liao dense PCA basis helps adaptive static, flow, amortized, and DRB-style families in a synthetic smoke setting.

## Code audit conclusion

The audit at `{audit_path}` found that the current historical baseline discards the runner-provided basis matrix, builds a smaller raw transformed-copy basis internally, uses unit-L2/nonnegative projection rather than simplex, and applies optional global mean/std rescaling. It does not use PCA/eigenimage basis for final reconstruction. Therefore the new `baseline_mcica_liao` row is required for an honest paper-faithful diagnostic; the old row should be labelled legacy in interpretation.

## Diagnostic tables

### Synthetic controls
{_table_md(diag['controls'], ['setting', 'SSIM', 'MAE', 'MSE'])}

### Oracle-LMS sanity
{_table_md(diag['oracle_lms'], ['method', 'SSIM', 'MAE', 'MSE', 'n_pool', 'n_pca_components'])}

### PCA component sweep
{_table_md(diag['pca'], ['setting', 'SSIM', 'MAE', 'n_pool', 'n_pca_components', 'pca_variance_explained'])}

### Weight constraint ablation
{_table_md(diag['constraints'], ['setting', 'SSIM', 'MAE', 'p_constraint', 'p_l2_norm', 'p_sum'])}

### Basis source and transform-direction ablations
{_table_md(diag['sources'], ['setting', 'SSIM', 'MAE', 'basis_source'])}
{_table_md(diag['directions'], ['setting', 'SSIM', 'MAE', 'basis_transform_direction'])}

### Reference contamination ablation
{_table_md(diag['refs'], ['setting', 'SSIM', 'MAE', 'objective_best'])}

### Smoke/full benchmark summary if available
{_table_md(diag['case_summary'], ['method', 'n', 'SSIM_mean', 'PSNR_mean', 'MSE_mean', 'ParamL2_mean', 'rhoC_mean', 'AttenC_mean', 'FNm_mean'], max_rows=20)}

## Does the Liao-faithful basis help only Baseline MCICA, or also the extended methods?

{_table_md(diag['extended'], ['method', 'method_family', 'basis_mode', 'SSIM', 'MAE', 'runtime_sec', 'n_basis'], max_rows=20)}

This extended-method table is a smoke diagnostic rather than a final benchmark. It makes basis-mode behavior explicit: legacy transformed-copy methods remain the continuity baseline, while `liao_dense_pca` and `oracle_included_diagnostic` are ablation modes. PCA eigenimage rows are not always physical transform candidates, so transform-parameter errors from those rows should be interpreted cautiously.

## Interpretation to preserve

Oracle inverse motion remains a simulator-specific upper bound because it uses stored true inverse rigid parameters. If Liao-LMS can approach the oracle while MCICA weights do not, the basis can represent the answer and the remaining gap points toward objective/optimizer/reference issues. If Liao-LMS also fails, the gap points toward basis coverage/PCA/reconstruction scaling. A method that beats oracle in voxelwise error should not be described as physically superior motion recovery; it may reflect interpolation smoothing or basis averaging.

## Figures generated

- `figures/oracle_lms_sanity.png`
- `figures/pca_component_sweep.png`
- `figures/voxel_budget_sweep.png`
- `figures/optimization_step_sweep.png`
- `figures/constraint_ablation.png`
- `figures/basis_source_ablation.png`
- `figures/transform_direction_ablation.png`
- `figures/reference_contamination_ablation.png`
- `extended_method_basis_ablation/figures/extended_method_basis_ablation.png`

## Next step

After the local smoke benchmark validates `baseline_mcica_liao`, submit the full 10-subject low-motion run with current methods plus `baseline_mcica_liao`. Figure 75 high-motion stress should be rerun later only if the low-motion Liao baseline is stable and the report should keep low-motion and high-motion rankings separate.
"""
    md_path.write_text(md, encoding="utf-8")

    tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.85in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{hyperref}}
\usepackage{{float}}
\title{{MCICA Step 2 Liao-Faithful Baseline Repair}}
\author{{Automated Step 2 repair branch}}
\date{{{_tex(ts)}}}
\begin{{document}}
\maketitle
\section*{{Abstract / overview}}
This timestamped branch adds \texttt{{baseline\_mcica\_liao}} beside the historical \texttt{{baseline\_mcica}}. The goal is to test whether the old baseline was underpowered as a reproduction of the dense PCA/eigenimage MCICA recipe, while preserving the oracle as a simulator-specific upper bound.
\section{{Audit conclusion}}
The audit found that the historical baseline discards the runner-provided basis matrix, builds a smaller raw transformed-copy basis internally, uses unit-L2/nonnegative projection rather than simplex, and applies optional global mean/std rescaling. It does not use PCA/eigenimages for final reconstruction. The audit is saved at \texttt{{{_tex(audit_path)}}}.
\section{{Diagnostic tables}}
\subsection{{Synthetic controls}}
{_table_tex(diag['controls'], ['setting', 'SSIM', 'MAE', 'MSE'])}
\subsection{{Oracle-LMS sanity}}
{_table_tex(diag['oracle_lms'], ['method', 'SSIM', 'MAE', 'MSE', 'n_pool', 'n_pca_components'])}
\subsection{{PCA component sweep}}
{_table_tex(diag['pca'], ['setting', 'SSIM', 'MAE', 'n_pool', 'n_pca_components'])}
\subsection{{Constraint ablation}}
{_table_tex(diag['constraints'], ['setting', 'SSIM', 'MAE', 'p_constraint', 'p_l2_norm', 'p_sum'])}
\subsection{{Basis source / direction}}
{_table_tex(diag['sources'], ['setting', 'SSIM', 'MAE', 'basis_source'])}

{_table_tex(diag['directions'], ['setting', 'SSIM', 'MAE', 'basis_transform_direction'])}
\subsection{{Smoke/full benchmark summary if available}}
{_table_tex(diag['case_summary'], ['method', 'n', 'SSIM_mean', 'PSNR_mean', 'MSE_mean', 'ParamL2_mean', 'rhoC_mean', 'AttenC_mean', 'FNm_mean'], max_rows=20)}
\section{{Does the Liao-faithful basis help only Baseline MCICA, or also extended methods?}}
{_table_tex(diag['extended'], ['method', 'method_family', 'basis_mode', 'SSIM', 'MAE', 'runtime_sec', 'n_basis'], max_rows=20)}
\section{{Figures}}
\begin{{figure}}[H]\centering\includegraphics[width=0.9\linewidth]{{{_tex(result_root / 'figures' / 'oracle_lms_sanity.png')}}}\caption{{Oracle-LMS representability sanity check.}}\end{{figure}}
\begin{{figure}}[H]\centering\includegraphics[width=0.9\linewidth]{{{_tex(result_root / 'figures' / 'pca_component_sweep.png')}}}\caption{{PCA component sweep.}}\end{{figure}}
\begin{{figure}}[H]\centering\includegraphics[width=0.9\linewidth]{{{_tex(result_root / 'figures' / 'constraint_ablation.png')}}}\caption{{Weight-constraint ablation.}}\end{{figure}}
\begin{{figure}}[H]\centering\includegraphics[width=0.9\linewidth]{{{_tex(result_root / 'extended_method_basis_ablation' / 'figures' / 'extended_method_basis_ablation.png')}}}\caption{{Extended method Liao-basis smoke diagnostic.}}\end{{figure}}
\section{{Interpretation}}
Oracle inverse motion remains a simulator-specific upper bound because it uses stored true inverse rigid parameters. A Liao-faithful baseline can reduce the gap if the historical row was underpowered, but any remaining gap should be interpreted as basis coverage, reference-objective, convergence, or interpolation limits rather than as a contradiction of Liao-style MCICA. Adaptive Direct Refine and Hybrid should remain the practical reference family unless the full low-motion rerun shows paired subject-level improvement by the Liao baseline without activation preservation loss.
\end{{document}}
"""
    tex_path.write_text(tex, encoding="utf-8")
    pdf_ok = False
    if shutil.which("pdflatex"):
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=str(report_root), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
            pdf_ok = pdf_path.exists()
        except Exception as exc:
            (report_root / f"MCICA_Step2_liao_faithful_baseline_repair_{ts}_pdflatex_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
    if not pdf_ok:
        _build_matplotlib_pdf(md_path, pdf_path, result_root, ts)
        pdf_ok = pdf_path.exists()
    return {"md": str(md_path), "tex": str(tex_path), "pdf": str(pdf_path), "pdf_ok": bool(pdf_ok)}


def _build_matplotlib_pdf(md_path: Path, pdf_path: Path, result_root: Path, ts: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    text = md_path.read_text(encoding="utf-8") if md_path.exists() else "Liao-faithful baseline repair report"
    sections: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("## ") and current:
            sections.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current))
    figures = [
        result_root / "figures" / "oracle_lms_sanity.png",
        result_root / "figures" / "pca_component_sweep.png",
        result_root / "figures" / "constraint_ablation.png",
        result_root / "figures" / "basis_source_ablation.png",
        result_root / "figures" / "transform_direction_ablation.png",
        result_root / "extended_method_basis_ablation" / "figures" / "extended_method_basis_ablation.png",
    ]
    with PdfPages(pdf_path) as pp:
        for i, section in enumerate(sections[:8]):
            fig = plt.figure(figsize=(8.5, 11.0))
            title = f"MCICA Step 2 Liao-Faithful Baseline Repair ({ts})" if i == 0 else section.split("\n", 1)[0].replace("#", "").strip()
            body = section if i == 0 else (section.split("\n", 1)[1] if "\n" in section else section)
            body = "\n".join(line for line in body.splitlines() if not line.strip().startswith("|---"))
            wrapped = "\n".join(textwrap.wrap(body.replace("`", ""), width=95, replace_whitespace=False, drop_whitespace=False))
            fig.text(0.06, 0.96, title, fontsize=14, weight="bold", va="top")
            fig.text(0.06, 0.91, wrapped[:5200], fontsize=8.5, va="top", family="monospace")
            fig.text(0.5, 0.03, f"Page {i + 1}", ha="center", fontsize=8)
            pp.savefig(fig)
            plt.close(fig)
        for figure_path in figures:
            if not figure_path.exists():
                continue
            image = plt.imread(figure_path)
            fig, ax = plt.subplots(figsize=(11.0, 8.5))
            ax.imshow(image)
            ax.axis("off")
            ax.set_title(figure_path.name, fontsize=12)
            pp.savefig(fig)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Liao-faithful baseline repair report.")
    parser.add_argument("--result-root", required=True)
    parser.add_argument("--report-root", default=str(REPORT_ROOT))
    args = parser.parse_args()
    print(json.dumps(build_report(Path(args.result_root), Path(args.report_root)), indent=2))


if __name__ == "__main__":
    main()
