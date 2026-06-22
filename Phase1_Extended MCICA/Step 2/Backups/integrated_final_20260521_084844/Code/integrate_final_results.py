#!/usr/bin/env python3
"""Build an integrated final MCICA Step 2 results folder and report.

This script is intentionally non-destructive: it archives any previous
``Results/integrated_final`` folder and backs up same-named report outputs
before writing a new integrated summary/report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable


STEP_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = STEP_ROOT / "Results"
REPORT_ROOT = STEP_ROOT / "Report"
CURRENT_ROOT = RESULTS_ROOT / "current"
STRESS_ROOT = RESULTS_ROOT / "figure75_fc_stress" / "dynamic_basis_v1"
INTEGRATED_ROOT = RESULTS_ROOT / "integrated_final"


CORE_METRICS = ["SSIM", "PSNR", "MAE", "rhoC", "AttenC", "FNm", "short_minus_long_FC", "mean_abs_FC", "runtime"]


CURRENT_SELECTED_FIGURES = [
    "figures/report_summary/motion_ssim_summary.png",
    "figures/report_summary/activation_map_corr_summary.png",
    "figures/report_summary/activation_beta_attenuation_summary.png",
    "figures/report_summary/activation_washing_scatter.png",
    "figures/report_summary/motion_activation_tradeoff_scatter.png",
    "figures/report_summary/subject_method_ssim_heatmap_v2.png",
    "figures/report_summary/subject_method_activation_corr_heatmap_v2.png",
    "figures/report_summary/subject_method_beta_attenuation_heatmap_v2.png",
    "figures/expanded/fig_multicriteria_ranking.png",
    "figures/expanded/fig_pareto_ssim_runtime.png",
    "figures/expanded/fig_pareto_rhoC_runtime.png",
    "figures/expanded/mi_over_time_mean_sem.png",
    "figures/expanded/mean_pairwise_mi_v6.png",
    "figures/expanded/motion_trace_sub-xp101_v6.png",
    "figures/expanded/mae_vs_interpolation_floor_scatter_v6.png",
    "figures/expanded/mae_ratio_to_oracle_floor_v6.png",
    "figures/expanded/distance_binned_fc_v6.png",
    "figures/expanded/subject_qc_violins_v6.png",
    "figures/expanded/objective_failure_flags_v6.png",
    "figures/expanded/reference_count_sweep_v6.png",
    "figures/expanded/adaptive_direct_v2_tradeoff.png",
    "figures/expanded/adaptive_direct_v2_beta_maps.png",
    "figures/expanded/high_motion_stress_v6.png",
    "figures/expanded/fig_fc_group_level.png",
    "figures/expanded/fig_fc_summary_bars.png",
]


STRESS_FIGURES = [
    "figures/fig75F_dynamic_basis_fc_distribution.png",
    "figures/fig75F_by_regime_fc_distribution.png",
    "figures/fig75F_representative_subject_fc_distribution.png",
    "figures/fig75G_dynamic_basis_group_fc_kde.png",
    "figures/fig75H_dynamic_basis_distance_binned_fc.png",
    "figures/fig75I_activation_fc_tradeoff.png",
    "figures/fig75J_dynamic_basis_interpolation_floor_ratio.png",
    "figures/fig75K_reference_condition_ablation.png",
    "figures/fig75L_dynamic_basis_weight_diagnostics.png",
]


CODE_SNAPSHOT_FILES = [
    "Code/run_benchmark_v2.py",
    "Code/improvement_v6.py",
    "Code/figure75_dynamic_basis.py",
    "Code/expanded_comparisons.py",
    "Code/mcica/methods/baseline_mcica.py",
    "Code/mcica/methods/adaptive_basis_mcica.py",
    "Code/mcica/methods/adaptive_iterative_mcica.py",
    "Code/mcica/methods/direct_theta_refine.py",
    "Code/mcica/methods/dynamic_recomputed_basis.py",
    "Code/mcica/methods/amortized_mcica.py",
    "Code/mcica/methods/flow_mcica.py",
    "Code/mcica/fsl_integration.py",
    "Code/tests/test_improvement_v6_metrics.py",
    "Code/tests/test_figure75_dynamic_basis.py",
]


SOURCE_MARKDOWN_FILES = [
    "README_v2.md",
    "Modification and propmts_15 May.md",
    "Code/README.md",
    "Report/implementation_audit.md",
    "Report/current/implementation_audit.md",
    "Results/current/IMPROVEMENTV6_AUDIT.md",
    "Results/current/metrics/expanded/improvement_v6_summary.md",
    "Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md",
]


LEGACY_REPORT_PATTERNS = ("*.pdf", "*.tex", "*.md", "*.csv", "*.json", "*.txt")


METHOD_LABELS = {
    "corrupted": "Corrupted input",
    "oracle_motion": "Oracle inverse motion",
    "baseline_mcica": "Baseline MCICA",
    "flow_mcica": "Flow MCICA",
    "amortized_current": "Amortized MCICA current",
    "amortized_expanded": "Amortized MCICA expanded",
    "adaptive_static": "Adaptive Static",
    "adaptive_iterative": "Adaptive Iterative",
    "adaptive_hybrid": "Adaptive Hybrid",
    "adaptive_direct_refine": "Adaptive Direct Refine",
    "adaptive_direct_refine_v2_ncc": "Adaptive Direct Refine V2 NCC",
    "adaptive_direct_refine_v2_mi": "Adaptive Direct Refine V2 MI",
    "adaptive_direct_refine_v2_activation_aware": "Adaptive Direct Refine V2 activation-aware diagnostic",
    "direct_refine_v2_mi": "Direct Refine V2 MI",
    "fsl_mcflirt": "FSL MCFLIRT default",
    "fsl_mcflirt_refmean": "FSL MCFLIRT refmean",
    "fsl_mcflirt_refmean_sinc": "FSL MCFLIRT refmean+sinc",
    "fsl_refmean": "FSL MCFLIRT refmean",
    "DRB_B64": "DRB-MCICA B=64",
    "DRB_2pass_B64": "DRB-MCICA-2pass B=64",
    "DRB_activation_aware_diagnostic": "DRB activation-aware diagnostic, not deployable",
}


@dataclass
class CopyRecord:
    source: str
    destination: str
    kind: str
    note: str = ""


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(STEP_ROOT))
    except ValueError:
        return str(path)


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        text = str(value).strip()
        if text == "":
            return None
        val = float(text)
    except Exception:
        return None
    if not math.isfinite(val):
        return None
    return val


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def tex_escape(text: object) -> str:
    text = str(text)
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def numeric_summary(values: Iterable[object]) -> tuple[float | None, float | None, int]:
    nums = [safe_float(v) for v in values]
    nums = [v for v in nums if v is not None]
    if not nums:
        return None, None, 0
    if len(nums) == 1:
        return nums[0], 0.0, 1
    return mean(nums), stdev(nums), len(nums)


def summarize_rows(rows: list[dict[str, str]], group_cols: list[str], metrics: list[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(col, "")) for col in group_cols)
        grouped[key].append(row)
    out: list[dict[str, object]] = []
    for key, group in sorted(grouped.items()):
        summary: dict[str, object] = {col: key[i] for i, col in enumerate(group_cols)}
        summary["n_rows"] = len(group)
        for metric in metrics:
            if metric not in group[0]:
                continue
            m, s, n = numeric_summary(row.get(metric) for row in group)
            summary[f"{metric}_mean"] = m
            summary[f"{metric}_sd"] = s
            summary[f"{metric}_n"] = n
        out.append(summary)
    return out


def copy_file(src: Path, dst: Path, records: list[CopyRecord], note: str = "") -> None:
    if not src.exists():
        return
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)
    records.append(CopyRecord(rel(src), rel(dst), "copy", note))


def copy_tree_files(src_root: Path, dst_root: Path, records: list[CopyRecord], patterns: tuple[str, ...] = ("*",), note: str = "") -> None:
    if not src_root.exists():
        return
    for path in sorted(src_root.rglob("*")):
        if not path.is_file():
            continue
        if not any(path.match(pattern) or path.name.endswith(pattern.lstrip("*")) for pattern in patterns):
            continue
        dst = dst_root / path.relative_to(src_root)
        copy_file(path, dst, records, note)


def symlink_dir(src: Path, dst: Path, records: list[CopyRecord], note: str = "") -> None:
    if not src.exists():
        return
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    os.symlink(src, dst, target_is_directory=True)
    records.append(CopyRecord(rel(src), rel(dst), "symlink", note))


def archive_path(path: Path, archive_root: Path, records: list[CopyRecord]) -> None:
    if not path.exists() and not path.is_symlink():
        return
    ensure_dir(archive_root)
    dst = archive_root / path.name
    if dst.exists():
        dst = archive_root / f"{path.name}_{now_stamp()}"
    shutil.move(str(path), str(dst))
    records.append(CopyRecord(rel(path), rel(dst), "archive", "previous generated output preserved before rewrite"))


def backup_existing_outputs(stamp: str, records: list[CopyRecord]) -> Path:
    backup_root = STEP_ROOT / "Backups" / f"integrated_final_{stamp}"
    ensure_dir(backup_root)
    targets = [
        REPORT_ROOT / "MCICA_Step2_integrated_results_summary.md",
        REPORT_ROOT / "MCICA_Step2_integrated_final_report.tex",
        REPORT_ROOT / "MCICA_Step2_integrated_final_report.pdf",
        STEP_ROOT / "Code" / "integrate_final_results.py",
    ]
    for target in targets:
        if target.exists():
            dst = backup_root / rel(target)
            copy_file(target, dst, records, "pre-integration backup")
    return backup_root


def job_status(job_id: str | None) -> dict[str, str]:
    if not job_id:
        return {}
    status: dict[str, str] = {"job_id": job_id}
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%T|%M|%R"],
            check=False,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if out.stdout.strip():
            state, elapsed, reason = out.stdout.strip().split("|", 2)
            status.update({"squeue_state": state, "elapsed": elapsed, "reason": reason})
    except Exception as exc:
        status["squeue_error"] = str(exc)
    try:
        out = subprocess.run(
            ["sacct", "-j", job_id, "--format=JobID,State,Elapsed,Timelimit,ExitCode", "-P"],
            check=False,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if out.stdout.strip():
            status["sacct"] = out.stdout.strip()
    except Exception as exc:
        status["sacct_error"] = str(exc)
    return status


def stress_completion(rows: list[dict[str, str]]) -> dict[str, object]:
    subjects = sorted({row.get("subject", "") for row in rows if row.get("subject")})
    regimes = sorted({row.get("motion_regime", "") for row in rows if row.get("motion_regime")})
    methods = sorted({row.get("method", "") for row in rows if row.get("method")})
    pairs = sorted({(row.get("subject", ""), row.get("motion_regime", "")) for row in rows if row.get("subject") and row.get("motion_regime")})
    expected_pairs = len(subjects) * len(regimes) if subjects and regimes else 0
    expected_rows = expected_pairs * len(methods) if expected_pairs and methods else 0
    missing_pairs = sorted(set((s, r) for s in subjects for r in regimes) - set(pairs))
    return {
        "subjects": subjects,
        "motion_regimes": regimes,
        "methods": methods,
        "n_subjects": len(subjects),
        "n_regimes": len(regimes),
        "n_methods": len(methods),
        "n_subject_regime_pairs": len(pairs),
        "expected_subject_regime_pairs": expected_pairs,
        "n_metric_rows": len(rows),
        "expected_metric_rows_if_complete": expected_rows,
        "missing_subject_regime_pairs": [list(p) for p in missing_pairs],
        "complete": bool(expected_pairs and len(pairs) == expected_pairs and (not expected_rows or len(rows) >= expected_rows)),
    }


def make_method_source_rows(current_rows: list[dict[str, str]], stress_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    current_methods = sorted({row.get("method", "") for row in current_rows if row.get("method")})
    stress_methods = sorted({row.get("method", "") for row in stress_rows if row.get("method")})
    rows: list[dict[str, object]] = []
    for method in current_methods:
        rows.append(
            {
                "method": method,
                "label": METHOD_LABELS.get(method, method),
                "source_folder": "Results/current",
                "regime": "low-motion activation-aware benchmark",
                "comparable_scope": "Comparable within current low-motion benchmark only",
                "status": "retained",
            }
        )
    for method in stress_methods:
        rows.append(
            {
                "method": method,
                "label": METHOD_LABELS.get(method, method),
                "source_folder": "Results/figure75_fc_stress/dynamic_basis_v1",
                "regime": "moderate/high temporally smooth FC stress test",
                "comparable_scope": "Comparable within Figure 75 stress test only",
                "status": "new stress-test extension" if method.startswith("DRB") else "rerun stress-test comparator",
            }
        )
    return rows


def make_hyperparameter_rows(current_cfg: dict, stress_cfg: dict) -> list[dict[str, object]]:
    return [
        {
            "method_or_regime": "Current low-motion benchmark",
            "source": "Results/current/configs/config_resolved.json",
            "key_settings": f"subjects={len(current_cfg.get('subjects', []))}; n_timepoints={current_cfg.get('n_timepoints', 'NA')}; k_ref={current_cfg.get('k_ref', 'NA')}; n_basis={current_cfg.get('n_basis', 'NA')}; objective_voxel_mode={current_cfg.get('objective_voxel_mode', 'NA')}",
        },
        {
            "method_or_regime": "Baseline MCICA",
            "source": "Code/mcica/methods/baseline_mcica.py",
            "key_settings": f"fixed transformed-copy basis; nominal n_basis={current_cfg.get('n_basis', 'NA')}; baseline.no_basis={current_cfg.get('baseline', {}).get('no_basis', 'NA')}",
        },
        {
            "method_or_regime": "Adaptive Direct Refine",
            "source": "Code/mcica/methods/direct_theta_refine.py",
            "key_settings": "continuous 6-DoF local optimization against mean reference; used as practical seed for stress-test DRB",
        },
        {
            "method_or_regime": "Direct Refine V2",
            "source": "Code/improvement_v6.py",
            "key_settings": "NCC/MI/activation-aware diagnostic sweep; activation-aware variant is synthetic-only and not deployable",
        },
        {
            "method_or_regime": "FSL MCFLIRT refmean",
            "source": "Code/mcica/fsl_integration.py",
            "key_settings": "mcflirt -reffile <R_mean> -cost normcorr; refmean+sinc when available",
        },
        {
            "method_or_regime": "Figure 75 stress data",
            "source": "Code/figure75_dynamic_basis.py",
            "key_settings": f"motion_regimes={','.join(stress_cfg.get('motion_regimes', []))}; n_timepoints={stress_cfg.get('n_timepoints', 'NA')}; enable_fsl={stress_cfg.get('enable_fsl', 'NA')}; AR(1)-smooth motion",
        },
        {
            "method_or_regime": "DRB-MCICA",
            "source": "Code/mcica/methods/dynamic_recomputed_basis.py",
            "key_settings": "direct-refine seed -> local transform cloud -> nonnegative convex basis weights; selected full run includes B=64 and 2-pass B=64",
        },
        {
            "method_or_regime": "DRB activation-aware diagnostic",
            "source": "Code/mcica/methods/dynamic_recomputed_basis.py",
            "key_settings": "synthetic-only diagnostic; labelled not deployable; included to test activation-preservation upper diagnostic",
        },
    ]


def make_documentation_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    notes = {
        "README_v2.md": "Original Step 2 benchmark overview.",
        "Modification and propmts_15 May.md": "User prompt history and ImprovementV6/dynamic-basis requirements; retained for provenance, not treated as final narrative.",
        "Code/README.md": "Code-level benchmark instructions.",
        "Report/implementation_audit.md": "Historical implementation audit from the report folder.",
        "Report/current/implementation_audit.md": "Current report implementation audit.",
        "Results/current/IMPROVEMENTV6_AUDIT.md": "ImprovementV6 audit of existing/missing thesis-style criteria.",
        "Results/current/metrics/expanded/improvement_v6_summary.md": "Current benchmark V6 summary; superseded by integrated summary for final interpretation.",
        "Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md": "Dynamic-basis FC stress README; superseded by integrated summary for cross-regime interpretation.",
    }
    for rel_path in SOURCE_MARKDOWN_FILES:
        src = STEP_ROOT / rel_path
        rows.append(
            {
                "source_file": rel_path,
                "copied_to": f"documentation/source_markdown/{rel_path}",
                "exists": src.exists(),
                "final_status": "source provenance" if rel_path not in {"Results/current/metrics/expanded/improvement_v6_summary.md", "Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md"} else "source summary superseded by integrated summary",
                "note": notes.get(rel_path, ""),
            }
        )
    return rows


def table_md(rows: list[dict[str, object]], cols: list[str], max_rows: int | None = None) -> str:
    shown = rows if max_rows is None else rows[:max_rows]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = []
    for row in shown:
        vals = []
        for col in cols:
            val = row.get(col, "")
            if val is None:
                vals.append("--")
                continue
            if isinstance(val, float):
                vals.append(fmt(val, 4))
                continue
            maybe = safe_float(val)
            if maybe is not None and col not in {"method", "label", "source", "source_folder", "regime", "status", "method_or_regime", "key_settings", "method_label", "motion_regime"}:
                vals.append(fmt(maybe, 4))
            else:
                vals.append(str(val).replace("|", "\\|"))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def table_tex(rows: list[dict[str, object]], cols: list[str], headers: list[str], max_rows: int | None = None) -> str:
    shown = rows if max_rows is None else rows[:max_rows]
    spec = "p{0.22\\linewidth}" + "r" * (len(cols) - 1)
    lines = [r"\begin{tabular}{" + spec + r"}", r"\toprule"]
    lines.append(" & ".join(tex_escape(h) for h in headers) + r" \\")
    lines.append(r"\midrule")
    for row in shown:
        vals = []
        for col in cols:
            val = row.get(col, "")
            if isinstance(val, float):
                vals.append(fmt(val, 3))
            else:
                maybe = safe_float(val)
                vals.append(fmt(maybe, 3) if maybe is not None and col != cols[0] else tex_escape(val))
        lines.append(" & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def make_current_summary_tables() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    global_rows = read_csv_rows(CURRENT_ROOT / "metrics" / "global_summary.csv")
    selected = [
        "corrupted",
        "oracle_motion",
        "baseline_mcica",
        "adaptive_static",
        "adaptive_direct_refine",
        "adaptive_direct_refine_v2_mi",
        "adaptive_direct_refine_v2_activation_aware",
        "adaptive_hybrid",
        "adaptive_iterative",
        "fsl_mcflirt",
        "fsl_mcflirt_refmean",
        "fsl_mcflirt_refmean_sinc",
    ]
    by_method = {row.get("method"): row for row in global_rows}
    low_table: list[dict[str, object]] = []
    for method in selected:
        row = by_method.get(method)
        if not row:
            continue
        low_table.append(
            {
                "method": METHOD_LABELS.get(method, method),
                "ssim": safe_float(row.get("ssim_mean")),
                "psnr": safe_float(row.get("psnr_mean")),
                "rhoC": safe_float(row.get("activation_map_corr_cluster_mean")),
                "AttenC": safe_float(row.get("beta_attenuation_mean")),
                "FNm": safe_float(row.get("false_activation_outside_cluster_mean_norm_mean")),
                "runtime": safe_float(row.get("runtime_sec_mean")),
            }
        )

    fsl_rows = read_csv_rows(CURRENT_ROOT / "metrics" / "expanded" / "fsl_variant_summary_v6.csv")
    fsl_table = summarize_rows(fsl_rows, ["method"], ["ssim", "psnr", "mae", "rhoC", "attenC", "FNm", "runtime_sec"])
    for row in fsl_table:
        row["method_label"] = METHOD_LABELS.get(str(row.get("method")), str(row.get("method")))
    return low_table, fsl_table


def make_stress_summary_tables(stress_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    rows = summarize_rows(stress_rows, ["motion_regime", "method"], CORE_METRICS)
    for row in rows:
        row["method_label"] = METHOD_LABELS.get(str(row.get("method")), str(row.get("method")))
    return rows


def make_stats_highlights(stats_vs_corrupted: list[dict[str, str]], stats_vs_direct: list[dict[str, str]]) -> list[str]:
    lines: list[str] = []
    def pick(rows: list[dict[str, str]], metric: str, baseline: str) -> list[dict[str, str]]:
        return [r for r in rows if r.get("metric") == metric and r.get("baseline") == baseline]

    for metric in ["short_minus_long_FC", "mean_abs_FC", "SSIM", "rhoC", "FNm"]:
        rows = pick(stats_vs_corrupted, metric, "corrupted")
        if rows:
            best = sorted(rows, key=lambda r: safe_float(r.get("q_fdr")) if safe_float(r.get("q_fdr")) is not None else 999)[0]
            lines.append(
                f"- Versus corrupted, `{best.get('method')}` has {metric} mean delta {fmt(safe_float(best.get('mean_delta')), 4)} "
                f"(paired subject q={fmt(safe_float(best.get('q_fdr')), 4)}, n={best.get('n_pairs')})."
            )
    rows = pick(stats_vs_direct, "short_minus_long_FC", "adaptive_direct_refine")
    if rows:
        best = sorted(rows, key=lambda r: safe_float(r.get("mean_delta")) if safe_float(r.get("mean_delta")) is not None else 999)[0]
        lines.append(
            f"- Against Adaptive Direct Refine, `{best.get('method')}` has short-minus-long FC delta {fmt(safe_float(best.get('mean_delta')), 4)} "
            f"(q={fmt(safe_float(best.get('q_fdr')), 4)}); this is interpreted at the subject level, not voxel-pair level."
        )
    return lines


def write_integrated_markdown(
    path: Path,
    manifest: dict,
    current_table: list[dict[str, object]],
    stress_table: list[dict[str, object]],
    method_rows: list[dict[str, object]],
    hyper_rows: list[dict[str, object]],
    doc_rows: list[dict[str, object]],
    stats_lines: list[str],
) -> None:
    cfg_current = manifest["configurations"].get("current", {})
    cfg_stress = manifest["configurations"].get("stress_latest", {})
    completion = manifest["stress_completion"]

    top_low = sorted(current_table, key=lambda r: safe_float(r.get("ssim")) or -1, reverse=True)[:6]
    high_stress = [r for r in stress_table if r.get("motion_regime") == "high"]
    top_high = sorted(high_stress, key=lambda r: safe_float(r.get("SSIM_mean")) or -1, reverse=True)[:8]

    text = f"""# MCICA Step 2 Integrated Results Summary

Generated: {datetime.now().isoformat(timespec="seconds")}

## Overall goal

MCICA Step 2 evaluates whether motion-correction methods can improve corrupted fMRI volumes while preserving synthetic task activation. The final integrated story keeps the original low-motion activation-aware benchmark from `Results/current` and adds the Figure 75 FC stress rerun from `Results/figure75_fc_stress/dynamic_basis_v1`.

## Regime compatibility

The two result families are intentionally **not pooled into one universal ranking**.

- `Results/current` is the low-motion activation-preservation benchmark: {cfg_current.get("n_timepoints", "unknown")} sampled time points, K={cfg_current.get("k_ref", "unknown")} references when configured, and the original subtle motion regime.
- `Results/figure75_fc_stress/dynamic_basis_v1` is a moderate/high temporally smooth stress test: {cfg_stress.get("n_timepoints", "unknown")} time points, regimes `{", ".join(cfg_stress.get("motion_regimes", []))}`, and AR(1)-smooth motion with larger motion amplitudes.
- Therefore, current results are used for activation-aware method ranking under the original benchmark, while Figure 75 stress results are used to test whether FC distribution diagnostics separate methods under stronger motion.

## Methods compared

{table_md(method_rows, ["method", "label", "source_folder", "regime", "status"], max_rows=40)}

## Hyperparameter and provenance highlights

- Original/current run: subjects `{", ".join(cfg_current.get("subjects", []))}`, `n_timepoints={cfg_current.get("n_timepoints", "unknown")}`, `n_basis={cfg_current.get("n_basis", "unknown")}`, `reference_max_voxels={cfg_current.get("reference_max_voxels", "unknown")}`.
- Figure 75 stress run: subjects `{", ".join(cfg_stress.get("subjects", []))}`, regimes `{", ".join(cfg_stress.get("motion_regimes", []))}`, `n_timepoints={cfg_stress.get("n_timepoints", "unknown")}`, FSL enabled `{cfg_stress.get("enable_fsl", "unknown")}`.
- Dynamic recomputed-basis methods were added only in the stress-test folder: `DRB_B64`, `DRB_2pass_B64`, and `DRB_activation_aware_diagnostic`.
- The activation-aware DRB diagnostic is synthetic-only and **not deployable** because it can use known activation-truth information during diagnostic selection.

{table_md(hyper_rows, ["method_or_regime", "source", "key_settings"])}

## Method equations

- Baseline MCICA / basis methods solve a constrained mixing problem: `v_hat(t) = sum_m p_m B_m(t)`, with `p_m >= 0` and `sum_m p_m = 1`, where `B_m` are transformed corrupted-volume basis images.
- Adaptive Direct Refine estimates a single continuous rigid transform: `theta_hat = argmin_theta MSE_Omega(T_theta v_corr, R_mean)`.
- Direct Refine V2 tests `MSE - alpha*NCC` and MI-augmented objectives; activation-aware variants are synthetic diagnostics only.
- FSL refmean uses MCFLIRT with an explicit clean mean-reference NIfTI rather than MCFLIRT's default internal reference.
- DRB-MCICA uses `theta_seed` from Adaptive Direct Refine, recomputes local basis transforms around that seed, and optimizes nonnegative weights; two-pass DRB rebuilds the local cloud around the first-pass effective transform.

## Current low-motion benchmark findings

{table_md(top_low, ["method", "ssim", "psnr", "rhoC", "AttenC", "FNm", "runtime"])}

Interpretation:

- Adaptive Direct Refine, Adaptive Hybrid, and the Direct Refine V2 variants remain the strongest practical family in the original low-motion activation-aware benchmark.
- FSL refmean/refmean+sinc are fairer FSL comparators than the historical default because they use the same explicit clean mean-reference target.
- Adaptive Iterative remains unstable/poorly tuned relative to its runtime and should not be the preferred standalone method unless a later repaired variant clearly improves it.

## Figure 75 FC stress-test findings

Stress completion status:

- Subject/regime pairs complete: {completion.get("n_subject_regime_pairs")}/{completion.get("expected_subject_regime_pairs")}
- Metric rows: {completion.get("n_metric_rows")} / expected {completion.get("expected_metric_rows_if_complete")}
- Missing pairs: `{completion.get("missing_subject_regime_pairs")}`

High-motion summary by SSIM:

{table_md(top_high, ["motion_regime", "method_label", "SSIM_mean", "MAE_mean", "rhoC_mean", "AttenC_mean", "FNm_mean", "short_minus_long_FC_mean", "runtime_mean"])}

Subject-level paired highlights:

{chr(10).join(stats_lines) if stats_lines else "- Paired stress-test summary rows were not available yet."}

Interpretation:

- Figure 75 is now interpreted as a stress-test diagnostic, not as a replacement for the original benchmark.
- Stronger temporally smooth motion makes FC distributions more informative, but FC changes are accepted only when SSIM, MAE, rhoC, AttenC, FNm, and runtime remain defensible.
- Dynamic recomputed-basis variants are promising diagnostics when they improve FC metrics without sacrificing activation preservation; otherwise, the main contribution is the stronger FC stress-test design and the reference/basis ablation evidence.

## Main figures in the integrated folder

- `figures/current_low_motion/report_summary/motion_ssim_summary.png`: original low-motion SSIM comparison.
- `figures/current_low_motion/report_summary/activation_map_corr_summary.png`: cluster activation preservation.
- `figures/current_low_motion/expanded/mi_over_time_mean_sem.png`: ImprovementV6 MI-over-time stability.
- `figures/current_low_motion/expanded/mae_vs_interpolation_floor_scatter_v6.png`: interpolation-floor diagnostic.
- `figures/figure75_fc_stress/fig75F_dynamic_basis_fc_distribution.png`: high-motion Figure 75 dynamic-basis FC distributions.
- `figures/figure75_fc_stress/fig75G_dynamic_basis_group_fc_kde.png`: group-level FC KDE.
- `figures/figure75_fc_stress/fig75H_dynamic_basis_distance_binned_fc.png`: distance-binned FC.
- `figures/figure75_fc_stress/fig75I_activation_fc_tradeoff.png`: activation-vs-FC trade-off.
- `figures/figure75_fc_stress/fig75J_dynamic_basis_interpolation_floor_ratio.png`: stress-test interpolation-floor ratios.

## What supersedes what

- The `Results/current` V6 metrics supersede older current-only summaries for FSL fairness, MI, interpolation-floor, QC, convergence, and reference-count criteria.
- The `dynamic_basis_v1` stress report supersedes the minimal Figure 75-only report for moderate/high FC stress interpretation.
- The stress-test results do **not** supersede the original low-motion activation benchmark because their motion amplitudes, temporal sampling, and method set differ.

## Integrated markdown and report map

The integrated markdown below is the main reference file. Older markdown files are preserved as provenance in `Results/integrated_final/documentation/source_markdown`, but they should not be used as final standalone conclusions if they conflict with this integrated summary.

{table_md(doc_rows, ["source_file", "copied_to", "final_status", "note"])}

## Limitations

- The current and stress folders were generated under different motion regimes; pooled rankings across both would be scientifically misleading.
- The stress run may be incomplete if the Slurm resume job is still running; check `integration_manifest.json` and the stress metrics row counts.
- Reference-condition ablation output is empty in the selected full run when only `K10_medoid_current` was evaluated; pilot/reference metadata remain useful but should not be over-interpreted.
- Voxel pairs are not independent subjects. FC distribution evidence is interpreted through subject-level paired summaries.

## Final interpretation

The most defensible final conclusion is that Adaptive Direct Refine and Adaptive Hybrid remain the strongest practical methods in the original activation-aware Step 2 benchmark, with Direct Refine V2 variants and FSL refmean providing fairer updated comparators. The Figure 75 dynamic-basis stress rerun is a complementary stress test: it makes FC-distribution diagnostics more informative under stronger temporally smooth motion and tests whether DRB-MCICA can improve FC behavior without damaging activation preservation. If DRB variants do not beat Adaptive Direct Refine in paired subject-level summaries, they should be framed as useful diagnostics rather than new winners.
"""
    ensure_dir(path.parent)
    path.write_text(text)


def figure_block(path: str, caption: str, label: str, width: str = "0.92\\linewidth") -> str:
    return rf"""
\begin{{figure}}[H]
\centering
\includegraphics[width={width}]{{../Results/integrated_final/{path}}}
\caption{{{tex_escape(caption)}}}
\label{{{label}}}
\end{{figure}}
"""


def write_integrated_latex(
    path: Path,
    current_table: list[dict[str, object]],
    stress_table: list[dict[str, object]],
    method_rows: list[dict[str, object]],
    hyper_rows: list[dict[str, object]],
    doc_rows: list[dict[str, object]],
    manifest: dict,
) -> None:
    completion = manifest["stress_completion"]
    cfg_current = manifest["configurations"].get("current", {})
    cfg_stress = manifest["configurations"].get("stress_latest", {})

    current_tex_rows = [
        {
            "method": r["method"],
            "ssim": r["ssim"],
            "psnr": r["psnr"],
            "rhoC": r["rhoC"],
            "AttenC": r["AttenC"],
            "FNm": r["FNm"],
            "runtime": r["runtime"],
        }
        for r in current_table
    ]

    high_rows = [r for r in stress_table if r.get("motion_regime") == "high"]
    high_rows = sorted(high_rows, key=lambda r: safe_float(r.get("SSIM_mean")) or -1, reverse=True)
    stress_tex_rows = [
        {
            "method_label": r.get("method_label", r.get("method", "")),
            "SSIM_mean": r.get("SSIM_mean"),
            "MAE_mean": r.get("MAE_mean"),
            "rhoC_mean": r.get("rhoC_mean"),
            "AttenC_mean": r.get("AttenC_mean"),
            "FNm_mean": r.get("FNm_mean"),
            "short_minus_long_FC_mean": r.get("short_minus_long_FC_mean"),
        }
        for r in high_rows
    ]

    source_rows = []
    for row in method_rows:
        if len(source_rows) >= 18:
            break
        source_rows.append(
            {
                "method": row["label"],
                "source_folder": row["source_folder"],
                "regime": row["regime"],
                "status": row["status"],
            }
        )

    source_table_tex = table_tex(
        source_rows,
        ["method", "source_folder", "regime", "status"],
        ["Method", "Source", "Regime", "Status"],
        max_rows=18,
    )
    hyper_table_tex = table_tex(
        hyper_rows,
        ["method_or_regime", "source", "key_settings"],
        ["Method/regime", "Source", "Key settings"],
        max_rows=12,
    )
    doc_table_tex = table_tex(
        doc_rows,
        ["source_file", "final_status", "note"],
        ["Source markdown", "Status", "Note"],
        max_rows=10,
    )
    current_table_tex = table_tex(
        current_tex_rows,
        ["method", "ssim", "psnr", "rhoC", "AttenC", "FNm", "runtime"],
        ["Method", "SSIM", "PSNR", r"$\rho_C$", r"Atten$_C$", r"FN$_m$", "Runtime"],
        max_rows=14,
    )
    stress_table_tex = table_tex(
        stress_tex_rows,
        ["method_label", "SSIM_mean", "MAE_mean", "rhoC_mean", "AttenC_mean", "FNm_mean", "short_minus_long_FC_mean"],
        ["Method", "SSIM", "MAE", r"$\rho_C$", r"Atten$_C$", r"FN$_m$", "Short--long FC"],
        max_rows=12,
    )
    figures = {
        "current_ssim": figure_block("figures/current_low_motion/report_summary/motion_ssim_summary.png", "Low-motion SSIM comparison from the current benchmark.", "fig:current_ssim"),
        "current_rhoc": figure_block("figures/current_low_motion/report_summary/activation_map_corr_summary.png", "Activation-map correlation summary. These activation-aware metrics are the main guardrail against methods that improve anatomy while washing out task signal.", "fig:current_rhoc"),
        "current_atten": figure_block("figures/current_low_motion/report_summary/activation_beta_attenuation_summary.png", "Beta attenuation summary. Attenuation near one is preferred; values above one are not automatically better.", "fig:current_atten"),
        "current_rank": figure_block("figures/current_low_motion/expanded/fig_multicriteria_ranking.png", "Multicriteria ranking combining image similarity, activation preservation, leakage, and runtime criteria.", "fig:current_multicriteria"),
        "v6_mi_time": figure_block("figures/current_low_motion/expanded/mi_over_time_mean_sem.png", "Mutual information over time, mean plus SEM across subjects.", "fig:v6_mi_time"),
        "v6_pairwise_mi": figure_block("figures/current_low_motion/expanded/mean_pairwise_mi_v6.png", "Mean pairwise mutual information with subject-level uncertainty.", "fig:v6_pairwise_mi"),
        "v6_mae_floor": figure_block("figures/current_low_motion/expanded/mae_vs_interpolation_floor_scatter_v6.png", "MAE versus oracle interpolation floor. Practical methods near the identity line are closer to physically plausible inverse motion under this voxelwise metric.", "fig:v6_mae_floor"),
        "v6_distance_fc": figure_block("figures/current_low_motion/expanded/distance_binned_fc_v6.png", "Distance-binned ROI FC in the low-motion setting. Similar curves are not interpreted as method failure because the low-motion regime is intentionally mild.", "fig:v6_distance_fc"),
        "v6_qc": figure_block("figures/current_low_motion/expanded/subject_qc_violins_v6.png", "Subject-level QC stability violin plots.", "fig:v6_qc"),
        "stress_75f": figure_block("figures/figure75_fc_stress/fig75F_dynamic_basis_fc_distribution.png", "Figure 75F: dynamic-basis FC distribution panel under high motion.", "fig:stress_75f"),
        "stress_75g": figure_block("figures/figure75_fc_stress/fig75G_dynamic_basis_group_fc_kde.png", "Figure 75G: group-level FC KDE with dynamic methods.", "fig:stress_75g"),
        "stress_75h": figure_block("figures/figure75_fc_stress/fig75H_dynamic_basis_distance_binned_fc.png", "Figure 75H: distance-binned FC under the stress-test setting.", "fig:stress_75h"),
        "stress_75i": figure_block("figures/figure75_fc_stress/fig75I_activation_fc_tradeoff.png", "Figure 75I: activation-versus-FC trade-off. A method that narrows FC distributions but harms activation metrics is not considered a winner.", "fig:stress_75i"),
        "stress_75j": figure_block("figures/figure75_fc_stress/fig75J_dynamic_basis_interpolation_floor_ratio.png", "Figure 75J: interpolation-floor MAE ratio for dynamic methods.", "fig:stress_75j"),
        "stress_75k": figure_block("figures/figure75_fc_stress/fig75K_reference_condition_ablation.png", "Figure 75K: reference-condition ablation. Empty/full-run-limited panels are interpreted cautiously if only K10 was selected.", "fig:stress_75k"),
        "stress_75l": figure_block("figures/figure75_fc_stress/fig75L_dynamic_basis_weight_diagnostics.png", "Figure 75L: dynamic-basis weight diagnostics.", "fig:stress_75l"),
    }
    current_motion_regimes = ", ".join(cfg_stress.get("motion_regimes", []))

    tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.8in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{float}}
\usepackage{{hyperref}}
\usepackage{{array}}
\usepackage{{xcolor}}
\setlength{{\parskip}}{{0.55em}}
\setlength{{\parindent}}{{0pt}}
\title{{MCICA Step 2 Integrated Final Report}}
\author{{Generated from Results/current and Results/figure75\_fc\_stress}}
\date{{{tex_escape(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))}}}
\begin{{document}}
\maketitle

\begin{{abstract}}
This integrated report consolidates the MCICA Step 2 low-motion activation-aware benchmark with the newer Figure 75 dynamic-basis functional-connectivity stress test. The central scientific choice is to keep the two regimes distinct: the original current run supports activation-preservation ranking under subtle motion, while the Figure 75 rerun tests FC-distribution behaviour under stronger temporally smooth motion. This avoids a misleading pooled ranking while giving one coherent final narrative.
\end{{abstract}}

\section{{Integrated provenance and comparability}}
The integrated folder is \texttt{{Results/integrated\_final}}. It retains selected valid metrics and figures from \texttt{{Results/current}}, adds the newer \texttt{{dynamic\_basis\_v1}} Figure 75 stress-test outputs, and records raw/intermediate source directories as symlinks for reproducibility. No raw NIfTI, MAT, PKL, NPZ, or saved method output is deleted.

The original current benchmark used \texttt{{n\_timepoints={tex_escape(cfg_current.get("n_timepoints", "unknown"))}}}, \texttt{{n\_basis={tex_escape(cfg_current.get("n_basis", "unknown"))}}}, and the subtle Step 2 synthetic motion setting. The Figure 75 stress run used \texttt{{n\_timepoints={tex_escape(cfg_stress.get("n_timepoints", "unknown"))}}}, motion regimes \texttt{{{tex_escape(", ".join(cfg_stress.get("motion_regimes", [])))}}}, and larger AR(1)-smooth motion trajectories. Therefore the Figure 75 stress-test results are complementary and not direct replacements for low-motion activation-preservation results.

\begin{{table}}[H]
\centering
\small
{source_table_tex}
\caption{{Method provenance. The full machine-readable method/source list is in integration\_manifest.json.}}
\end{{table}}

\section{{Data and simulation setup}}
The low-motion benchmark evaluates ten subjects (\texttt{{sub-xp101}}--\texttt{{sub-xp110}}) using synthetic activation ground truth, brain-mask-restricted image metrics, activation-preservation metrics, regression leakage checks, variance-scatter diagnostics, and thesis-inspired ImprovementV6 diagnostics. The stress-test extension regenerates moderate and high motion conditions with 24 sampled time points for each subject/regime pair, keeping FC voxel-pair sampling fixed across methods within each subject/regime.

\section{{Methods}}
Baseline MCICA, Flow MCICA, Amortized MCICA, Adaptive Static, Adaptive Iterative, Adaptive Direct Refine, Adaptive Hybrid, and FSL MCFLIRT are retained from the current benchmark. ImprovementV6 adds explicit-reference FSL MCFLIRT, Direct Refine V2 NCC/MI/activation-aware diagnostic variants, MI-over-time, pairwise MI, interpolation-floor MAE, distance-binned FC, QC stability, convergence/failure flags, and reference-count sensitivity.

The Figure 75 rerun adds Dynamic Recomputed-Basis MCICA. DRB-MCICA seeds from Adaptive Direct Refine, builds a local transform cloud per subject and frame, creates recomputed basis images, and solves constrained nonnegative weights. DRB-MCICA-2pass repeats this once around the effective weighted transform. The activation-aware DRB diagnostic is synthetic-only and not deployable on real data.

\subsection{{Mathematical method summary}}
\begin{{itemize}}
\item \textbf{{Basis MCICA family:}} corrected frames are represented as $\hat v_t=\sum_m p_m B_{{m,t}}$ with $p_m\ge 0$ and $\sum_m p_m=1$, where each $B_{{m,t}}$ is a transformed copy or recomputed local basis image.
\item \textbf{{Adaptive Direct Refine:}} estimates a continuous 6-DoF transform by minimizing masked mismatch, $\hat\theta=\arg\min_\theta \mathrm{{MSE}}_\Omega(T_\theta v_t^{{corr}}, \bar R)$.
\item \textbf{{Direct Refine V2:}} tests robust objectives such as $\mathrm{{MSE}}_\Omega-\alpha\,\mathrm{{NCC}}_\Omega$ and MI-augmented variants; activation-aware terms are synthetic diagnostics only.
\item \textbf{{Adaptive Hybrid:}} combines adaptive seeding with direct local refinement, explaining its strong quality but higher runtime.
\item \textbf{{FSL refmean:}} runs MCFLIRT against the same clean mean reference used by MCICA-family methods, making it the fairer FSL comparator.
\item \textbf{{DRB-MCICA:}} starts from direct-refine $\theta_{{seed}}$, samples local transforms $\theta_m=\theta_{{seed}}+\epsilon_m$, builds $B_m=T_{{\theta_m}}v_t^{{corr}}$, and solves nonnegative convex weights. The 2-pass variant repeats once around $\sum_m p_m\theta_m$.
\end{{itemize}}

\begin{{table}}[H]
\centering
\small
{hyper_table_tex}
\caption{{Key hyperparameters and code provenance for the integrated comparison.}}
\end{{table}}

\section{{Original low-motion activation-aware results}}
The low-motion benchmark remains the primary evidence for activation preservation. High SSIM alone is not used as a sufficient criterion; the report also tracks cluster map correlation $\rho_C$, beta attenuation Atten$_C$, false normalized outside-cluster activation FN$_m$, MI stability, interpolation floor, QC, and convergence/failure diagnostics.

\begin{{table}}[H]
\centering
\small
{current_table_tex}
\caption{{Selected low-motion current benchmark means. Values are retained from Results/current/metrics/global\_summary.csv.}}
\end{{table}}

{figures["current_ssim"]}
{figures["current_rhoc"]}
{figures["current_atten"]}
{figures["current_rank"]}

\section{{Thesis-grounded feasibility diagnostics}}
ImprovementV6 adds metrics inspired by thesis-style feasibility and stability evaluation: mutual information over time, mean pairwise MI, six-parameter residual traces, interpolation-floor MAE, distance-binned ROI FC, subject-level QC, convergence/failure diagnostics, and reference-count sensitivity. These figures make clear whether methods are plausible and stable, not merely high-SSIM.

{figures["v6_mi_time"]}
{figures["v6_pairwise_mi"]}
{figures["v6_mae_floor"]}
{figures["v6_distance_fc"]}
{figures["v6_qc"]}

\section{{Figure 75 dynamic-basis FC stress test}}
The original Figure 75 was weakly separated because the default motion regime was mild. The stress rerun uses moderate/high temporally smooth motion to test whether FC distribution criteria become more informative. Completion at integration time: {tex_escape(completion.get("n_subject_regime_pairs"))}/{tex_escape(completion.get("expected_subject_regime_pairs"))} subject/regime pairs and {tex_escape(completion.get("n_metric_rows"))} metric rows.

\begin{{table}}[H]
\centering
\small
{stress_table_tex}
\caption{{High-motion Figure 75 stress-test means by method. These values are comparable within the stress-test regime only.}}
\end{{table}}

{figures["stress_75f"]}
{figures["stress_75g"]}
{figures["stress_75h"]}
{figures["stress_75i"]}
{figures["stress_75j"]}
{figures["stress_75k"]}
{figures["stress_75l"]}

\section{{Integrated interpretation}}
The original current benchmark and the Figure 75 stress test answer different questions. Under low motion, Adaptive Direct Refine, Adaptive Hybrid, and Direct Refine V2 remain the strongest practical family because they balance SSIM/PSNR/MAE with activation preservation. FSL refmean is the fairer FSL comparator because it uses an explicit clean mean-reference target. Adaptive Iterative remains unstable or poorly tuned relative to runtime.

Under moderate/high stress motion, FC distributions become more interpretable, but voxel pairs are not independent subjects; all inferential claims must use subject-level paired summaries. DRB-MCICA is scientifically useful if it improves short-distance FC inflation or distribution distance while preserving SSIM, MAE, $\rho_C$, Atten$_C$, FN$_m$, and runtime. If paired summaries do not support improvement over Adaptive Direct Refine, DRB should be described as a diagnostic extension rather than a new best method.

\section{{Limitations and next steps}}
\begin{{itemize}}
\item The two regimes should not be pooled into one ranking because motion amplitudes, temporal smoothness, and sampled time points differ.
\item The activation-aware diagnostic variants are synthetic upper diagnostics and not real-data deployable.
\item Reference-condition ablation is limited in the selected full run if only K10 was evaluated.
\item Future work should rerun any selected DRB/RADB method under the exact low-motion benchmark if a direct apples-to-apples replacement claim is needed.
\end{{itemize}}

\section{{Documentation consolidation}}
The integrated markdown file is the final narrative reference. Older markdown files and report artifacts are copied into \texttt{{Results/integrated\_final/documentation}} and \texttt{{Results/integrated\_final/reports}} for provenance, but they are not treated as independent final conclusions if they conflict with the integrated report.

\begin{{table}}[H]
\centering
\small
{doc_table_tex}
\caption{{Markdown provenance and supersession map.}}
\end{{table}}

\section{{Final conclusion}}
The clean final story is: Adaptive Direct Refine and Adaptive Hybrid remain the most defensible practical MCICA-family methods in the original activation-aware benchmark. ImprovementV6 makes the evaluation more stable and thesis-grounded. The Figure 75 dynamic-basis stress-test extension strengthens FC-distribution diagnostics under high motion and evaluates DRB-MCICA, but those stress-test findings are complementary unless methods are regenerated under one identical configuration.

\end{{document}}
"""
    ensure_dir(path.parent)
    path.write_text(tex)


def compile_pdf(tex_path: Path) -> bool:
    try:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=str(tex_path.parent),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=240,
            )
        return True
    except Exception as exc:
        log = tex_path.with_suffix(".compile_error.txt")
        log.write_text(str(exc))
        return False


def build_integrated(args: argparse.Namespace) -> dict:
    stamp = now_stamp()
    records: list[CopyRecord] = []
    backup_root = backup_existing_outputs(stamp, records)
    archive_root = RESULTS_ROOT / f"archive_old_generated_outputs_{stamp}"
    if INTEGRATED_ROOT.exists() or INTEGRATED_ROOT.is_symlink():
        archive_path(INTEGRATED_ROOT, archive_root, records)

    for folder in [
        INTEGRATED_ROOT / "metrics" / "current_low_motion",
        INTEGRATED_ROOT / "metrics" / "figure75_fc_stress",
        INTEGRATED_ROOT / "figures" / "current_low_motion",
        INTEGRATED_ROOT / "figures" / "figure75_fc_stress",
        INTEGRATED_ROOT / "configs",
        INTEGRATED_ROOT / "documentation" / "source_markdown",
        INTEGRATED_ROOT / "reports" / "source_reports",
        INTEGRATED_ROOT / "reports" / "legacy_report_outputs",
        INTEGRATED_ROOT / "raw_links",
        INTEGRATED_ROOT / "code_snapshot",
        INTEGRATED_ROOT / "report",
    ]:
        ensure_dir(folder)

    # Metrics, configs, source reports.
    copy_tree_files(CURRENT_ROOT / "metrics", INTEGRATED_ROOT / "metrics" / "current_low_motion", records, ("*.csv", "*.json", "*.md", "*.txt", "*.tex"), "current low-motion metrics")
    copy_tree_files(STRESS_ROOT / "metrics", INTEGRATED_ROOT / "metrics" / "figure75_fc_stress", records, ("*.csv", "*.json", "*.md", "*.txt"), "Figure 75 stress metrics")
    copy_tree_files(CURRENT_ROOT / "configs", INTEGRATED_ROOT / "configs" / "current", records, ("*.json", "*.yaml", "*.yml"), "current configs")
    copy_tree_files(STRESS_ROOT / "configs", INTEGRATED_ROOT / "configs" / "figure75_fc_stress", records, ("*.json",), "stress configs")
    copy_tree_files(REPORT_ROOT, INTEGRATED_ROOT / "reports" / "legacy_report_outputs" / "Report", records, LEGACY_REPORT_PATTERNS, "legacy/generated report outputs")
    copy_tree_files(STRESS_ROOT / "report", INTEGRATED_ROOT / "reports" / "legacy_report_outputs" / "figure75_dynamic_basis_report", records, LEGACY_REPORT_PATTERNS, "legacy stress report outputs")
    copy_file(CURRENT_ROOT / "IMPROVEMENTV6_AUDIT.md", INTEGRATED_ROOT / "reports" / "source_reports" / "IMPROVEMENTV6_AUDIT.md", records, "current V6 audit")
    copy_file(CURRENT_ROOT / "mcica_multisubject_v2_report.pdf", INTEGRATED_ROOT / "reports" / "source_reports" / "current_mcica_multisubject_v2_report.pdf", records, "source current PDF")
    copy_file(REPORT_ROOT / "mcica_multisubject_v2_report.tex", INTEGRATED_ROOT / "reports" / "source_reports" / "current_mcica_multisubject_v2_report.tex", records, "source current LaTeX")
    copy_file(STRESS_ROOT / "README_DYNAMIC_BASIS_FC_STRESS.md", INTEGRATED_ROOT / "reports" / "source_reports" / "README_DYNAMIC_BASIS_FC_STRESS.md", records, "source stress README")
    copy_file(STRESS_ROOT / "report" / "figure75_dynamic_basis_report.pdf", INTEGRATED_ROOT / "reports" / "source_reports" / "figure75_dynamic_basis_report.pdf", records, "source stress PDF")
    copy_file(STRESS_ROOT / "report" / "figure75_dynamic_basis_report.tex", INTEGRATED_ROOT / "reports" / "source_reports" / "figure75_dynamic_basis_report.tex", records, "source stress LaTeX")
    for rel_path in SOURCE_MARKDOWN_FILES:
        copy_file(STEP_ROOT / rel_path, INTEGRATED_ROOT / "documentation" / "source_markdown" / rel_path, records, "source markdown provenance")

    # Selected figures.
    for rel_path in CURRENT_SELECTED_FIGURES:
        copy_file(CURRENT_ROOT / rel_path, INTEGRATED_ROOT / "figures" / "current_low_motion" / Path(rel_path).relative_to("figures"), records, "selected current figure")
    for rel_path in STRESS_FIGURES:
        copy_file(STRESS_ROOT / rel_path, INTEGRATED_ROOT / "figures" / "figure75_fc_stress" / Path(rel_path).name, records, "selected stress figure")

    # Code snapshot.
    for rel_path in CODE_SNAPSHOT_FILES:
        copy_file(STEP_ROOT / rel_path, INTEGRATED_ROOT / "code_snapshot" / rel_path, records, "code snapshot for reproducibility")

    # Raw/intermediate reproducibility links.
    for name in ["activation_ground_truth", "corrected_outputs", "masks", "references"]:
        symlink_dir(CURRENT_ROOT / name, INTEGRATED_ROOT / "raw_links" / "current_low_motion" / name, records, "raw/current symlink")
    for name in ["activation_ground_truth", "corrected_outputs", "references", "logs"]:
        symlink_dir(STRESS_ROOT / name, INTEGRATED_ROOT / "raw_links" / "figure75_fc_stress" / name, records, "raw/stress symlink")

    current_case_rows = read_csv_rows(CURRENT_ROOT / "metrics" / "case_metrics.csv")
    stress_rows = read_csv_rows(STRESS_ROOT / "metrics" / "dynamic_basis_method_metrics_by_subject.csv")
    stats_corrupted = read_csv_rows(STRESS_ROOT / "metrics" / "dynamic_basis_stats_vs_corrupted.csv")
    stats_direct = read_csv_rows(STRESS_ROOT / "metrics" / "dynamic_basis_stats_vs_direct_refine.csv")
    current_table, fsl_table = make_current_summary_tables()
    stress_table = make_stress_summary_tables(stress_rows)
    method_rows = make_method_source_rows(current_case_rows, stress_rows)
    current_cfg = load_json(CURRENT_ROOT / "configs" / "config_resolved.json")
    stress_cfg = load_json(STRESS_ROOT / "configs" / "figure75_dynamic_basis_config_latest.json")
    hyper_rows = make_hyperparameter_rows(current_cfg, stress_cfg)
    doc_rows = make_documentation_rows()
    stats_lines = make_stats_highlights(stats_corrupted, stats_direct)

    write_csv(INTEGRATED_ROOT / "metrics" / "integrated_method_source_table.csv", method_rows)
    write_csv(INTEGRATED_ROOT / "metrics" / "integrated_hyperparameter_table.csv", hyper_rows)
    write_csv(INTEGRATED_ROOT / "documentation" / "source_markdown_index.csv", doc_rows)
    write_csv(INTEGRATED_ROOT / "metrics" / "current_low_motion_key_summary.csv", current_table)
    write_csv(INTEGRATED_ROOT / "metrics" / "figure75_fc_stress_key_summary.csv", stress_table)
    write_csv(INTEGRATED_ROOT / "metrics" / "fsl_refmean_fairness_summary.csv", fsl_table)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "step_root": str(STEP_ROOT),
        "integrated_root": str(INTEGRATED_ROOT),
        "inspected_folders": [rel(CURRENT_ROOT), rel(STRESS_ROOT), rel(REPORT_ROOT), rel(STEP_ROOT / "Code")],
        "backup_root": rel(backup_root),
        "archive_root": rel(archive_root) if archive_root.exists() else "",
        "source_reports": {
            "current_pdf": rel(CURRENT_ROOT / "mcica_multisubject_v2_report.pdf"),
            "current_tex": rel(REPORT_ROOT / "mcica_multisubject_v2_report.tex"),
            "stress_pdf": rel(STRESS_ROOT / "report" / "figure75_dynamic_basis_report.pdf"),
            "stress_tex": rel(STRESS_ROOT / "report" / "figure75_dynamic_basis_report.tex"),
        },
        "source_markdown_files": doc_rows,
        "configurations": {
            "current": current_cfg,
            "stress_latest": stress_cfg,
            "stress_selected_methods": load_json(STRESS_ROOT / "configs" / "selected_methods.json"),
        },
        "compatibility_assessment": {
            "directly_poolable": False,
            "reason": "Results/current uses the original low-motion activation-aware benchmark; figure75_fc_stress/dynamic_basis_v1 uses moderate/high AR(1)-smooth stress motion and a different selected method set.",
            "final_policy": "Retain current results for original benchmark conclusions and use Figure 75 stress outputs as a complementary FC stress test.",
        },
        "stress_completion": stress_completion(stress_rows),
        "slurm_status": job_status(args.job_id),
        "copied_or_linked_files": [record.__dict__ for record in records],
        "generated_outputs": {
            "markdown_summary": rel(REPORT_ROOT / "MCICA_Step2_integrated_results_summary.md"),
            "latex_report": rel(REPORT_ROOT / "MCICA_Step2_integrated_final_report.tex"),
            "pdf_report": rel(REPORT_ROOT / "MCICA_Step2_integrated_final_report.pdf"),
            "provenance": rel(INTEGRATED_ROOT / "INTEGRATION_PROVENANCE.md"),
            "manifest": rel(INTEGRATED_ROOT / "integration_manifest.json"),
        },
        "assumptions": [
            "FSL refmean/refmean+sinc are treated as fairer FSL comparators than historical default FSL.",
            "Activation-aware diagnostic methods are synthetic-only and not deployable.",
            "FC distribution evidence is interpreted with subject-level paired summaries, not voxel-pair-level independence.",
            "No raw/intermediate data were deleted; large source directories are referenced by symlink.",
        ],
    }

    summary_path = REPORT_ROOT / "MCICA_Step2_integrated_results_summary.md"
    tex_path = REPORT_ROOT / "MCICA_Step2_integrated_final_report.tex"
    write_integrated_markdown(summary_path, manifest, current_table, stress_table, method_rows, hyper_rows, doc_rows, stats_lines)
    write_integrated_latex(tex_path, current_table, stress_table, method_rows, hyper_rows, doc_rows, manifest)
    copy_file(summary_path, INTEGRATED_ROOT / "report" / summary_path.name, records, "generated integrated markdown")
    copy_file(tex_path, INTEGRATED_ROOT / "report" / tex_path.name, records, "generated integrated LaTeX")

    pdf_ok = False
    if args.compile_pdf:
        pdf_ok = compile_pdf(tex_path)
        pdf_path = tex_path.with_suffix(".pdf")
        if pdf_path.exists():
            copy_file(pdf_path, INTEGRATED_ROOT / "report" / pdf_path.name, records, "generated integrated PDF")
    manifest["pdf_compiled"] = pdf_ok
    manifest["copied_or_linked_files"] = [record.__dict__ for record in records]

    write_provenance(INTEGRATED_ROOT / "INTEGRATION_PROVENANCE.md", manifest)
    (INTEGRATED_ROOT / "integration_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def write_provenance(path: Path, manifest: dict) -> None:
    records = manifest.get("copied_or_linked_files", [])
    copied = [r for r in records if r.get("kind") == "copy"]
    symlinked = [r for r in records if r.get("kind") == "symlink"]
    archived = [r for r in records if r.get("kind") == "archive"]
    completion = manifest.get("stress_completion", {})
    lines = [
        "# MCICA Step 2 Integrated Final Provenance",
        "",
        f"Generated: {manifest.get('generated_at')}",
        "",
        "## Folders inspected",
        "",
    ]
    lines += [f"- `{folder}`" for folder in manifest.get("inspected_folders", [])]
    lines += [
        "",
        "## Compatibility decision",
        "",
        f"- Directly poolable: `{manifest.get('compatibility_assessment', {}).get('directly_poolable')}`",
        f"- Reason: {manifest.get('compatibility_assessment', {}).get('reason')}",
        f"- Final policy: {manifest.get('compatibility_assessment', {}).get('final_policy')}",
        "",
        "## Stress-test completion at integration time",
        "",
        f"- Subject/regime pairs: {completion.get('n_subject_regime_pairs')}/{completion.get('expected_subject_regime_pairs')}",
        f"- Metric rows: {completion.get('n_metric_rows')}/{completion.get('expected_metric_rows_if_complete')}",
        f"- Missing subject/regime pairs: `{completion.get('missing_subject_regime_pairs')}`",
        f"- Slurm status: `{manifest.get('slurm_status')}`",
        "",
        "## Generated outputs",
        "",
    ]
    lines += [f"- `{path}`" for path in manifest.get("generated_outputs", {}).values() if path]
    lines += [
        "",
        "## Integrated markdown/documentation sources",
        "",
    ]
    for row in manifest.get("source_markdown_files", []):
        lines.append(f"- `{row.get('source_file')}` -> `{row.get('copied_to')}` ({row.get('final_status')})")
    lines += [
        "",
        "## Archived old generated outputs",
        "",
    ]
    lines += [f"- `{r.get('source')}` -> `{r.get('destination')}`" for r in archived] or ["- None."]
    lines += [
        "",
        "## Copied files",
        "",
    ]
    lines += [f"- `{r.get('source')}` -> `{r.get('destination')}` ({r.get('note')})" for r in copied[:300]]
    if len(copied) > 300:
        lines.append(f"- ... {len(copied) - 300} additional copied files recorded in `integration_manifest.json`.")
    lines += [
        "",
        "## Symlinked raw/intermediate directories",
        "",
    ]
    lines += [f"- `{r.get('source')}` -> `{r.get('destination')}` ({r.get('note')})" for r in symlinked] or ["- None."]
    lines += [
        "",
        "## Assumptions and unresolved issues",
        "",
    ]
    lines += [f"- {item}" for item in manifest.get("assumptions", [])]
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create integrated final MCICA Step 2 results/report.")
    parser.add_argument("--compile-pdf", action="store_true", help="Compile the integrated LaTeX report with pdflatex.")
    parser.add_argument("--job-id", default="40782405", help="Optional Slurm job id to record in provenance.")
    args = parser.parse_args()
    manifest = build_integrated(args)
    print(json.dumps({
        "integrated_root": manifest["integrated_root"],
        "markdown_summary": manifest["generated_outputs"]["markdown_summary"],
        "latex_report": manifest["generated_outputs"]["latex_report"],
        "pdf_report": manifest["generated_outputs"]["pdf_report"],
        "pdf_compiled": manifest.get("pdf_compiled"),
        "stress_completion": manifest["stress_completion"],
    }, indent=2))


if __name__ == "__main__":
    main()
