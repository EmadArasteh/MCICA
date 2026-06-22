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
import textwrap
from pathlib import Path
from typing import Any

import numpy as np

import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

from synthetic_dataset_utils import (
    is_brainweb_dataset,
    load_brainweb_manifest,
    load_subject_manifest,
)


DEFAULT_RESULTS_ROOT = Path("/scratch/earasteh/MCICA/Step4_Syntehtic/Results/liao_integrated_one_subject_synthetic")
DEFAULT_REPORT_ROOT = Path("/scratch/earasteh/MCICA/Step4_Syntehtic/Report")
DEFAULT_STEP2_TEX = Path("/scratch/earasteh/MCICA/Step 2/Report/MCICA_Step2_liao_partial_xp101_xp109_20260525_043032.tex")
DEFAULT_ARCHIVE_ROOT = Path("/scratch/earasteh/MCICA/Step4_Syntehtic/Results/archive")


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


def _table(
    rows: list[dict[str, Any]],
    cols: list[tuple[str, str]],
    max_rows: int = 25,
    font: str = r"\scriptsize",
    raw_cols: set[str] | None = None,
) -> str:
    if not rows:
        return r"\begin{quote}\emph{No rows available.}\end{quote}"
    raw_cols = raw_cols or set()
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
            elif key in raw_cols:
                vals.append(str(val))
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


def _display_math(expr: str) -> str:
    cleaned_lines = [line.rstrip() for line in textwrap.dedent(expr).strip().splitlines()]
    cleaned = "\n".join(line for line in cleaned_lines if line.strip())
    return "\n".join([r"\[", cleaned, r"\]"])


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


def _summary_stats_text(values: Any, digits: int = 4) -> str:
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except Exception:
        return "NA"
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "NA"
    return f"n={arr.size}, min={_fmt(np.min(arr), digits)}, max={_fmt(np.max(arr), digits)}, mean={_fmt(np.mean(arr), digits)}"


def _unique_values_text(values: Any) -> str:
    try:
        arr = np.asarray(values).reshape(-1).tolist()
    except Exception:
        return "NA"
    uniq = []
    for v in arr:
        if v not in uniq:
            uniq.append(v)
    return ", ".join(str(v) for v in uniq[:16]) if uniq else "NA"


def _synthetic_manifest_bundle(meta: dict[str, Any]) -> dict[str, Any]:
    dataset_root = Path(meta.get("dataset_root", "/scratch/earasteh/MCICA/Data"))
    subject = str(meta.get("subject", "sub-bw01"))
    dataset_description = _read_json(dataset_root / "dataset_description.json")

    if is_brainweb_dataset(dataset_root):
        brainweb_manifest = load_brainweb_manifest(dataset_root)
        subject_manifest = load_subject_manifest(dataset_root, subject)
        qc_rows = _read_csv(dataset_root / "qc" / "brainweb_synthetic_qc_summary.csv")
        qc_row = next((r for r in qc_rows if r.get("subject") == subject), {})
        return {
            "dataset_kind": "brainweb",
            "dataset_root": dataset_root,
            "subject": subject,
            "export_manifest": {},
            "dataset_description": dataset_description,
            "raw_root": Path(),
            "variant_manifest": {},
            "subject_manifest": subject_manifest,
            "embedding_manifest": {},
            "brainweb_manifest": brainweb_manifest,
            "qc_row": qc_row,
            "export_subject": {},
        }

    export_manifest = _read_json(dataset_root / "dataset_export_manifest.json")
    raw_root = Path(export_manifest.get("raw_root", "")) if export_manifest.get("raw_root") else Path()
    variant_manifest = _read_json(raw_root / "variant_manifest.json") if raw_root else {}
    subject_manifest = _read_json(raw_root / subject / f"{subject}_simtb_subject_manifest.json") if raw_root else {}
    embedding_manifest = _read_json(dataset_root / "embedding_manifests" / f"{subject}_pseudo3d_embedding_manifest.json")
    qc_rows = _read_csv(dataset_root / "qc" / "subject_qc_summary.csv")
    qc_row = next((r for r in qc_rows if r.get("subject") == subject), {})
    export_subject = next((r for r in export_manifest.get("subjects", []) if str(r.get("subject")) == subject), {})
    return {
        "dataset_kind": "simtb",
        "dataset_root": dataset_root,
        "subject": subject,
        "export_manifest": export_manifest,
        "dataset_description": dataset_description,
        "raw_root": raw_root,
        "variant_manifest": variant_manifest,
        "subject_manifest": subject_manifest,
        "embedding_manifest": embedding_manifest,
        "brainweb_manifest": {},
        "qc_row": qc_row,
        "export_subject": export_subject,
    }


def _brainweb_dataset_provenance_text(bundle: dict[str, Any], meta: dict[str, Any]) -> str:
    brainweb_manifest = bundle["brainweb_manifest"]
    dataset_description = bundle["dataset_description"]
    subject_manifest = bundle["subject_manifest"]
    qc_row = bundle["qc_row"]
    dataset_root = bundle["dataset_root"]
    subject = bundle["subject"]
    anatomy = brainweb_manifest.get("anatomy", {})
    activation_components = brainweb_manifest.get("activation_components", [])

    dataset_rows = [
        {"item": "Dataset root", "value": str(dataset_root)},
        {"item": "BIDS derivative name", "value": dataset_description.get("Name", "NA")},
        {"item": "Source anatomy", "value": brainweb_manifest.get("brainweb_input", "NA")},
        {"item": "Real timing reference", "value": brainweb_manifest.get("real_reference_dataset", "NA")},
        {"item": "Number of subjects", "value": brainweb_manifest.get("n_subjects", "NA")},
        {"item": "BOLD model", "value": brainweb_manifest.get("bold_model", "NA")},
        {"item": "HRF model", "value": brainweb_manifest.get("hrf", "NA")},
        {"item": "Anatomy shape", "value": " x ".join(str(x) for x in anatomy.get("shape", [])) or "NA"},
        {"item": "Brain voxels", "value": anatomy.get("brain_voxels", "NA")},
        {"item": "Global seed", "value": brainweb_manifest.get("global_seed", "NA")},
        {"item": "Created at", "value": brainweb_manifest.get("created_at", "NA")},
    ]

    component_rows = [
        {
            "name": comp.get("name", "NA"),
            "norm_coords": str(comp.get("norm_coords", "NA")),
            "sigma_vox": str(comp.get("sigma_vox", "NA")),
            "base_beta": _fmt(comp.get("base_beta")),
        }
        for comp in activation_components[:12]
    ]

    subject_rows = [
        {"item": "Subject", "value": subject},
        {"item": "Mapped real subject id", "value": brainweb_manifest.get("subject_mapping", {}).get(subject, "NA")},
        {"item": "Subject manifest", "value": str(dataset_root / "derivatives" / "ground_truth" / subject / f"{subject}_manifest.json")},
        {"item": "BOLD shape (this run)", "value": str(meta.get("bold_shape", "NA"))},
    ]
    if subject_manifest:
        subject_rows.extend(
            [
                {"item": "n_timepoints", "value": subject_manifest.get("n_timepoints", "NA")},
                {"item": "TR seconds", "value": subject_manifest.get("tr_seconds", "NA")},
            ]
        )

    qc_rows_table = [
        {"item": k, "value": _fmt(v) if isinstance(v, (int, float)) else str(v or "NA")}
        for k, v in qc_row.items()
        if k != "subject"
    ]

    return "\n".join(
        [
            _section("Synthetic Dataset Provenance (BrainWeb Anatomical BOLD)"),
            "This Step4 Synthetic report uses the BrainWeb anatomical synthetic motorloc dataset. BrainWeb ICBM Normal T1 anatomy is resampled to the real motorloc fMRI grid, scaled to BOLD-like intensity, and multiplied by an HRF-convolved activation model with six 3D Gaussian blobs. Unlike the legacy SimTB export, this is a native 3D volume simulation rather than a pseudo-3D embedding of a 2D plane stack.",
            "",
            _subsection("Dataset-Level Provenance"),
            _table(dataset_rows, [("item", "Item"), ("value", "Saved value")], max_rows=24, font=r"\scriptsize"),
            _subsection("Activation Components"),
            _table(
                component_rows,
                [("name", "Component"), ("norm_coords", "Norm coords"), ("sigma_vox", "Sigma (vox)"), ("base_beta", "Base beta")],
                max_rows=12,
                font=r"\scriptsize",
            ),
            _subsection("Subject-Level Ground Truth"),
            _table(subject_rows, [("item", "Item"), ("value", "Saved value")], max_rows=24, font=r"\scriptsize"),
            _subsection("Export QC for This Subject"),
            _table(qc_rows_table, [("item", "QC quantity"), ("value", "Saved value")], max_rows=20, font=r"\scriptsize"),
            r"The interpretation safeguard for BrainWeb synthetic data is different from SimTB pseudo-3D: the volume is anatomically 3D, but it is still not real fMRI. Through-plane variation comes from resampled BrainWeb anatomy and 3D activation blobs, not from measured BOLD physiology.",
        ]
    )


def _synthetic_dataset_provenance_text(meta: dict[str, Any]) -> str:
    bundle = _synthetic_manifest_bundle(meta)
    if bundle.get("dataset_kind") == "brainweb":
        return _brainweb_dataset_provenance_text(bundle, meta)
    export_manifest = bundle["export_manifest"]
    dataset_description = bundle["dataset_description"]
    variant_manifest = bundle["variant_manifest"]
    subject_manifest = bundle["subject_manifest"]
    embedding_manifest = bundle["embedding_manifest"]
    qc_row = bundle["qc_row"]
    export_subject = bundle["export_subject"]
    dataset_root = bundle["dataset_root"]
    subject = bundle["subject"]

    sim_params = variant_manifest.get("simtb_parameters", {})
    event_summary = variant_manifest.get("events_summary", {})
    subject_events = subject_manifest.get("events_summary", {})
    subject_seeds = subject_manifest.get("seeds", {})
    slice_embedding = embedding_manifest.get("slice_embedding", {})

    dataset_rows = [
        {"item": "Dataset root", "value": str(dataset_root)},
        {"item": "BIDS derivative name", "value": dataset_description.get("Name", "NA")},
        {"item": "Variant", "value": export_manifest.get("variant", "NA")},
        {"item": "Label", "value": export_manifest.get("label", "NA")},
        {"item": "Benchmark context", "value": export_manifest.get("benchmark_context", "NA")},
        {"item": "Number of exported subjects", "value": len(export_manifest.get("subjects", []))},
        {"item": "Source simulator", "value": "2D SimTB with later pseudo-3D embedding"},
        {"item": "Raw root", "value": export_manifest.get("raw_root", "NA")},
        {"item": "BIDS root", "value": export_manifest.get("bids_root", "NA")},
        {"item": "Motion in SimTB", "value": sim_params.get("D_motion_FLAG", "NA")},
        {"item": "Noise in SimTB", "value": sim_params.get("D_noise_FLAG", "NA")},
        {"item": "nV x nT x TR", "value": f"{sim_params.get('nV', 'NA')} x {sim_params.get('nT', 'NA')} x {sim_params.get('TR', 'NA')}"},
        {"item": "nC components", "value": sim_params.get("nC", "NA")},
        {"item": "Mean baseline", "value": _fmt(sim_params.get("mean_baseline"))},
        {"item": "Mean CNR", "value": _fmt(sim_params.get("mean_cnr"))},
    ]

    event_rows = [
        {"item": "Events source", "value": event_summary.get("events_path", "NA")},
        {"item": "Task rows", "value": event_summary.get("task_rows", "NA")},
        {"item": "Task TR count", "value": event_summary.get("task_tr_count", "NA")},
        {"item": "TR seconds", "value": event_summary.get("tr_seconds", "NA")},
        {"item": "Task onsets seconds", "value": event_summary.get("task_onsets_seconds", "NA")},
        {"item": "Task durations seconds", "value": event_summary.get("task_durations_seconds", "NA")},
        {"item": "Task component gains", "value": sim_params.get("task_component_gains", "NA")},
    ]

    subject_rows = [
        {"item": "Subject", "value": subject},
        {"item": "Raw 2D NIfTI", "value": subject_manifest.get("raw_2d_nifti", "NA")},
        {"item": "SIM.mat source", "value": subject_manifest.get("sim_mat", "NA")},
        {"item": "Raw 2D shape", "value": subject_manifest.get("raw_2d_shape", "NA")},
        {"item": "Noise std", "value": _fmt(subject_manifest.get("noise_std"))},
        {"item": "Spatial seed", "value": subject_seeds.get("spatial_seed", "NA")},
        {"item": "TC seed", "value": subject_seeds.get("tc_seed", "NA")},
        {"item": "Noise seed", "value": subject_seeds.get("noise_seed", "NA")},
        {"item": "Component gains", "value": subject_manifest.get("component_gains", "NA")},
        {"item": "Subject event onsets", "value": subject_events.get("task_onsets_seconds", "NA")},
        {"item": "Subject event durations", "value": subject_events.get("task_durations_seconds", "NA")},
    ]

    embedding_rows = [
        {"item": "Exported BOLD path", "value": export_subject.get("bold_path", "NA")},
        {"item": "Raw shape", "value": embedding_manifest.get("raw_2d_shape", export_subject.get("raw_shape", "NA"))},
        {"item": "Pseudo-3D shape", "value": embedding_manifest.get("pseudo3d_shape", export_subject.get("bids_shape", "NA"))},
        {"item": "Embedding formula", "value": embedding_manifest.get("formula", "NA")},
        {"item": "z-envelope summary", "value": _summary_stats_text(slice_embedding.get("z_envelope"))},
        {"item": "Slice scale summary", "value": _summary_stats_text(slice_embedding.get("slice_scale"))},
        {"item": "Unique x-offsets", "value": _unique_values_text(slice_embedding.get("slice_x_offsets_vox"))},
        {"item": "Unique y-offsets", "value": _unique_values_text(slice_embedding.get("slice_y_offsets_vox"))},
        {"item": "Unique z-rotations", "value": _unique_values_text(slice_embedding.get("slice_rotation_deg"))},
        {"item": "Transform note", "value": slice_embedding.get("transform_note", "NA")},
        {"item": "Embedding manifest", "value": export_subject.get("embedding_manifest", "NA")},
    ]

    qc_rows = [
        {"item": "clean_mean", "value": _fmt(qc_row.get("clean_mean"))},
        {"item": "clean_std", "value": _fmt(qc_row.get("clean_std"))},
        {"item": "noisy_mean", "value": _fmt(qc_row.get("noisy_mean"))},
        {"item": "noisy_std", "value": _fmt(qc_row.get("noisy_std"))},
        {"item": "clean_noisy_corr", "value": _fmt(qc_row.get("clean_noisy_corr"))},
        {"item": "delta_rmse", "value": _fmt(qc_row.get("delta_rmse"))},
        {"item": "delta_std", "value": _fmt(qc_row.get("delta_std"))},
        {"item": "snr_like_clean_over_noise_delta", "value": _fmt(qc_row.get("snr_like_clean_over_noise_delta"))},
        {"item": "final_bids_shape", "value": qc_row.get("final_bids_shape", "NA")},
    ]

    return "\n".join(
        [
            _section("Synthetic Dataset Provenance and Pseudo-3D Construction"),
            "This Step4 Synthetic report is not just a copy of the Step3 report with a different dataset root. The underlying data are generated in two explicit stages: raw 2D SimTB simulation with real motorloc timing, followed by deterministic pseudo-3D embedding into the BIDS-like geometry consumed by the Step4 pipeline.",
            "",
            "The tables below record the provenance information saved alongside the dataset. They make the report auditable back to the raw SimTB outputs, the embedding manifests, and the QC summaries produced during export.",
            "",
            _subsection("Dataset-Level Provenance"),
            _table(dataset_rows, [("item", "Item"), ("value", "Saved value")], max_rows=24, font=r"\scriptsize"),
            _subsection("Task Timing and SimTB Generation"),
            _table(event_rows, [("item", "Item"), ("value", "Saved value")], max_rows=20, font=r"\scriptsize"),
            _subsection("Subject-Level Raw SimTB Source"),
            _table(subject_rows, [("item", "Item"), ("value", "Saved value")], max_rows=24, font=r"\scriptsize"),
            _subsection("Pseudo-3D Embedding Manifest"),
            _table(embedding_rows, [("item", "Item"), ("value", "Saved value")], max_rows=24, font=r"\scriptsize"),
            _subsection("Export QC for This Subject"),
            _table(qc_rows, [("item", "QC quantity"), ("value", "Saved value")], max_rows=20, font=r"\scriptsize"),
            r"The most important interpretation safeguard is that the exported 32-slice volume is \emph{not} a genuine 3D fMRI simulation. The saved embedding manifest makes this explicit: each z-slice is a deterministic slice-wise scaling and integer-translation transform of the same 2D SimTB plane stack. This is suitable for a controlled MCICA benchmark, but not for claims about realistic slice physics or realistic through-plane BOLD variation.",
        ]
    )


def _brainweb_mathematical_formulation_text(meta: dict[str, Any], mi_meta: dict[str, Any], bundle: dict[str, Any]) -> str:
    brainweb_manifest = bundle["brainweb_manifest"]
    bold_shape = meta.get("bold_shape", ["?", "?", "?", "?"])
    n_t = bold_shape[-1] if isinstance(bold_shape, list) and bold_shape else "NA"
    tr = bundle["subject_manifest"].get("tr_seconds", 2)
    n_comp = len(brainweb_manifest.get("activation_components", []))
    mi_bins = mi_meta.get("n_bins", "NA")
    mi_ref = mi_meta.get("reference_timepoint", "NA")

    notation_rows = [
        {"symbol": r"$A(x,y,z)$", "meaning": "Scaled BrainWeb T1 anatomy on the motorloc grid", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$M_k(x,y,z)$", "meaning": "3D Gaussian activation map $k$", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$h_k(t)$", "meaning": "HRF-convolved task regressor for component $k$", "shape": str(n_t)},
        {"symbol": r"$V_t(x,y,z)$", "meaning": "Clean native 3D BOLD volume before Step4 motion overlay", "shape": str(bold_shape)},
        {"symbol": r"$S(x,y,z)$", "meaning": "Retained Step3-style synthetic activation spatial map", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$X_t$", "meaning": "Clean target volume before synthetic motion corruption", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$Y_t$", "meaning": "Motion-corrupted observed volume", "shape": r"$106\times 106\times 32$"},
    ]

    prefix = [
        _section("Mathematical Formulation and Method Details"),
        "This section makes the Step4 Synthetic report mathematically explicit for the BrainWeb anatomical synthetic dataset and the MCICA-family implementations used in the Step4 code path.",
        _subsection("Notation"),
        _table(
            notation_rows,
            [("symbol", "Symbol"), ("meaning", "Meaning"), ("shape", "Typical shape")],
            max_rows=20,
            font=r"\scriptsize",
            raw_cols={"symbol", "meaning", "shape"},
        ),
        _subsection("BrainWeb Anatomical BOLD Generation"),
        rf"The generator uses BrainWeb ICBM Normal T1 anatomy resampled to the real motorloc grid with $n_T={_tex_escape(n_t)}$ frames at $\mathrm{{TR}}={_tex_escape(tr)}$ seconds and {n_comp} activation components. The saved bold model is",
        _display_math(
            r"""
            V_t(x,y,z) = A(x,y,z)\left(1 + \sum_k \beta_k M_k(x,y,z)\, h_k(t)\right).
            """
        ),
        rf"The HRF model recorded in the manifest is {_tex_escape(brainweb_manifest.get('hrf', 'NA'))}.",
        _subsection("Step4 Activation Overlay and Synthetic Motion Corruption"),
        _display_math(
            r"""
            X_t = V_t + h_{\mathrm{step3}}(t)\,S,
            \qquad
            Y_t = \mathcal{T}_{\theta_t}(X_t),
            """
        ),
        r"where $S$ is the Step3-style synthetic activation spatial map, $h_{\mathrm{step3}}(t)$ is the event/HRF regressor used by the Step4 overlay, and $\mathcal{T}_{\theta_t}$ is the rigid transform with parameter vector $\theta_t=[t_x,t_y,t_z,r_x,r_y,r_z]$.",
    ]
    return "\n".join(prefix + _shared_step4_mcica_formulation(meta, mi_meta, mi_bins, mi_ref))


def _shared_step4_mcica_formulation(meta: dict[str, Any], mi_meta: dict[str, Any], mi_bins: Any, mi_ref: Any) -> list[str]:
    return [
        _subsection("Reference Selection and Liao PCA/Eigenimage Basis"),
        r"The reference ensemble is selected by ranking frames with principal-axis discrepancy under sign-consistent rigid comparison, choosing a medoid, and retaining its nearest neighbors. For one target frame $Y_t$, the full Liao basis pool is",
        _display_math(
            r"""
            \Phi = \{\phi_m\}_{m=1}^{M},
            \qquad
            B_m = \operatorname{vec}\!\bigl(\mathcal{T}_{\phi_m}(Y_t)\bigr),
            \qquad
            \mu = \frac{1}{M}\sum_{m=1}^{M} B_m .
            """
        ),
        r"The centered pool matrix is decomposed by SVD/PCA on a masked voxel subset. Retaining $K$ components gives eigenimage rows $e_k$ and the weighted reconstruction family",
        _display_math(
            r"""
            \hat X_t(p) = \mu + \sum_{k=1}^{K} p_k e_k .
            """
        ),
        rf"In the full paper-like Step4 setting this uses the transform grid in \texttt{{{_tex_escape(meta.get('paper_config', 'liao_full_375_pca100'))}}}: Euler-axis rotation grid $\{{-2,-1,0,1,2\}}^\circ$, two random translations per rotation, identity inclusion, and PCA retention up to 100 components at 99.9 percent explained variance.",
        _subsection("LMS/PCA Diagnostic Reconstruction"),
        r"The non-deployable LMS/PCA diagnostic fits weights directly against the clean target volume. If $M(\cdot)$ denotes masking/flattening to the brain mask and $x_0$ is the clean target vector, then",
        _display_math(
            r"""
            \hat p_{\mathrm{LMS}}
            =
            \arg\min_{p}\;
            \left\lVert
            M\!\left(\hat X_t(p)\right)-M(x_0)
            \right\rVert_2^2 .
            """
        ),
        r"This is intentionally an oracle representational diagnostic: it asks whether the Liao PCA span contains a lower-interpolation-error reconstruction than known-transform cubic inverse, but it is not a deployable motion-correction method because it uses the truth image.",
        _subsection("Deployable Baseline MCICA on the Liao PCA Basis"),
        r"For the deployable baseline, the target reconstruction and the selected reference frames are stacked as observations in an Infomax-style objective. Let",
        _display_math(
            r"""
            x(p)=
            \begin{bmatrix}
            \hat X_t(p) \\
            R_1 \\
            \vdots \\
            R_L
            \end{bmatrix},
            \qquad
            u = W x,
            \qquad
            \sigma(u)=\frac{1}{1+e^{-u}} .
            """
        ),
        r"The implemented score follows the code-level logistic Infomax surrogate",
        _display_math(
            r"""
            J_{\mathrm{MCICA}}(W,p)
            =
            \log |\det W|
            + \frac{1}{N}
            \sum_{j=1}^{N}
            \sum_{i=1}^{L+1}
            \log\!\Bigl(\sigma(u_{ij})\bigl(1-\sigma(u_{ij})\bigr)+\varepsilon\Bigr) ,
            """
        ),
        r"with a projected weight constraint on $p$ (unit-$\ell_2$ in the Liao-PCA baseline, simplex/softmax style in some legacy/adaptive variants). The optimization alternates natural-gradient style updates for $W$ with projected updates for $p$, and the report records the resulting objective traces in the metrics directory.",
        _subsection("Legacy Baseline, Adaptive Static, and Iterative/Hybrid Variants"),
        r"The legacy baseline uses the same entropy-style scoring family but builds its candidate basis from explicitly transformed copies rather than from the Liao PCA/eigenimage span. Adaptive Static MCICA changes the candidate construction by using a coarse-to-local proposal stage (legacy raw basis or Liao dense PCA weighted-sum rows), then optimizes",
        _display_math(
            r"""
            \hat p
            =
            \arg\max_{p}\;
            J_{\mathrm{MCICA}}(p^\top B,\;R)
            """
        ),
        r"with the cross-entropy method (CEM). The iterative/hybrid variants repeat proposal/refinement rounds in transform space, keep the highest-scoring candidates, and optionally pass the resulting estimate to direct continuous rigid refinement.",
        _subsection("Flow MCICA Objective"),
        r"Flow MCICA replaces the linear ICA scoring family with a small invertible nonlinear map $f_\psi$. For voxel-wise stacked observations $d_j=[x_{\mathrm{corr}}(j),R_1(j),\dots,R_L(j)]^\top$, the code computes",
        _display_math(
            r"""
            z_j = f_\psi(d_j),
            \qquad
            J_{\mathrm{flow}}(p,\psi)
            =
            H_G(z) + \frac{1}{N}\sum_{j=1}^{N}\log\left|\det J_{f_\psi}(d_j)\right| - H_G(d),
            """
        ),
        r"where $H_G$ is the Gaussian-covariance entropy surrogate used in the code. The optimized loss is $-J_{\mathrm{flow}}+\lambda_H H(p)$ with a small entropy penalty on the basis weights. As in the Step2/Step3 reports, flow-objective magnitudes are not numerically comparable to the baseline Infomax objective magnitudes because they belong to different objective families.",
        _subsection("Direct Continuous Rigid Refinement"),
        r"The direct-refine stage optimizes rigid parameters $\theta$ by minimizing a masked image discrepancy to the reference mean. In the default Step4 benchmark the dominant term is normalized masked MSE, yielding",
        _display_math(
            r"""
            \mathcal{L}_{\mathrm{direct}}(\theta)
            =
            \frac{1}{\sigma_R^2}
            \operatorname{MSE}\!\left(M\!\left(\mathcal{T}_\theta(Y_t)\right),\,M(\bar R)\right)
            - \lambda_{\mathrm{NCC}}\operatorname{NCC}
            - \lambda_{\mathrm{MI}}\operatorname{MI}
            - \lambda_{\mathrm{act}}\operatorname{NCC}_{\mathrm{act}},
            """
        ),
        r"where the final three terms are optional and default to zero in the benchmark path. Powell search is used for the full setting, while smoke runs switch to a bounded coordinate-search shortcut.",
        _subsection("Activation-Preservation Metrics"),
        r"The report's activation-preservation block is computed from GLM beta maps on the recovered activation component. If $C_t$ is the corrected 4D output, $X_t$ the clean reference 4D signal, and $A_t$ the synthetic activation-only 4D signal, then the recovered activation is $\hat A_t=C_t-X_t$. The voxelwise beta maps are obtained by regressing each voxel's time series onto $h(t)$ plus intercept. The saved report metrics then include",
        _display_math(
            r"""
            \beta_{\mathrm{hat}} = \operatorname{GLM}(\hat A_t,h),
            \qquad
            \beta_{\mathrm{true}} = \operatorname{GLM}(A_t,h),
            """
        ),
        r"followed by whole-mask and cluster-restricted map correlation, asymmetric Dice overlap, centroid error, retained activation mass, false outside-cluster activation, and beta attenuation. This is why the report can discuss motion fidelity and activation fidelity separately.",
        _subsection("Mutual Information and Functional-Connectivity Diagnostics"),
        rf"The Fig. 15-style MI estimator uses {mi_bins} histogram bins and a fixed reference frame {mi_ref}. For two masked intensity vectors $a$ and $b$, the code computes",
        _display_math(
            r"""
            \operatorname{MI}(a,b)
            =
            \sum_{u,v} p_{ab}(u,v)
            \log\frac{p_{ab}(u,v)}{p_a(u)\,p_b(v)} .
            """
        ),
        r"Functional-connectivity summaries in this report are exploratory one-subject diagnostics: time-series pairs are sampled from saved corrected outputs, pairwise correlations are summarized, and Wasserstein distance to the truth/reference distribution is reported. These FC diagnostics are useful for consistency checks but are not the primary correctness criterion for Step4 Synthetic.",
    ]


def _mathematical_formulation_text(meta: dict[str, Any], mi_meta: dict[str, Any]) -> str:
    bundle = _synthetic_manifest_bundle(meta)
    if bundle.get("dataset_kind") == "brainweb":
        return _brainweb_mathematical_formulation_text(meta, mi_meta, bundle)
    sim_params = bundle["variant_manifest"].get("simtb_parameters", {})
    event_summary = bundle["variant_manifest"].get("events_summary", {})
    subject = bundle["subject"]
    tr = sim_params.get("TR", 2)
    n_t = sim_params.get("nT", meta.get("bold_shape", ["?", "?", "?", "?"])[-1] if meta.get("bold_shape") else "NA")
    n_c = sim_params.get("nC", "NA")

    notation_rows = [
        {"symbol": r"$I_s(x,y,t)$", "meaning": "Raw 2D SimTB image series for subject $s$", "shape": r"$106\times 106\times 166$"},
        {"symbol": r"$V_s(x,y,z,t)$", "meaning": "Pseudo-3D embedded volume derived from the 2D SimTB series", "shape": r"$106\times 106\times 32\times 166$"},
        {"symbol": r"$S(x,y,z)$", "meaning": "Synthetic activation spatial map used by the retained Step3 overlay", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$h(t)$", "meaning": "Task regressor from motorloc events and HRF model", "shape": r"$166$"},
        {"symbol": r"$X_t$", "meaning": "Clean target volume before synthetic motion corruption", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$Y_t$", "meaning": "Motion-corrupted observed volume", "shape": r"$106\times 106\times 32$"},
        {"symbol": r"$R=\{R_\ell\}_{\ell=1}^{L}$", "meaning": "Reference-volume ensemble selected from low-motion frames", "shape": r"$L=9$ or similar"},
        {"symbol": r"$\Phi=\{\phi_m\}_{m=1}^{M}$", "meaning": "Liao transform pool", "shape": r"$M\approx 375$ in full setting"},
        {"symbol": r"$B_m$", "meaning": "Flattened transformed candidate image associated with $\phi_m$", "shape": r"$N_{\mathrm{vox}}$"},
        {"symbol": r"$p$", "meaning": "Basis-combination weights", "shape": r"$K$ or $M$"},
        {"symbol": r"$W$", "meaning": "Linear ICA/unmixing matrix in the Infomax objective", "shape": r"$(L+1)\times(L+1)$"},
    ]

    mi_bins = mi_meta.get("n_bins", "NA")
    mi_ref = mi_meta.get("reference_timepoint", "NA")

    return "\n".join(
        [
            _section("Mathematical Formulation and Method Details"),
            "This section makes the Step4 Synthetic report mathematically explicit. The equations below are not abstract placeholders; they are tailored to the actual SimTB-to-pseudo-3D data construction and the MCICA-family implementations used in the Step4 code path.",
            _subsection("Notation"),
            _table(
                notation_rows,
                [("symbol", "Symbol"), ("meaning", "Meaning"), ("shape", "Typical shape")],
                max_rows=20,
                font=r"\scriptsize",
                raw_cols={"symbol", "meaning", "shape"},
            ),
            _subsection("Raw SimTB Generation and Pseudo-3D Embedding"),
            rf"The raw simulator produces a 2D subject-level time series $I_s(x,y,t)$ with $n_T={_tex_escape(n_t)}$ frames at $\mathrm{{TR}}={_tex_escape(tr)}$ seconds and $n_C={_tex_escape(n_c)}$ latent components. Real motorloc timing is injected at the simulation stage through task onsets {event_summary.get('task_onsets_seconds', 'NA')} seconds and task durations {event_summary.get('task_durations_seconds', 'NA')} seconds.",
            _display_math(
                r"""
                V_s(x,y,z,t) = a_z \, I_s\!\left(x-\Delta x_z,\; y-\Delta y_z,\; t\right),
                """
            ),
            r"where $a_z$ is the fixed slice-scale coefficient recorded in the embedding manifest and $(\Delta x_z,\Delta y_z)$ are the deterministic integer slice offsets. In the saved dataset, all slice-wise rotations are zero and only the scale/translation terms vary with $z$.",
            _subsection("Activation Overlay and Synthetic Motion Corruption"),
            _display_math(
                r"""
                X_t = V_t + h(t)\,S,
                \qquad
                Y_t = \mathcal{T}_{\theta_t}(X_t),
                """
            ),
            r"where $S$ is the Step3-style synthetic activation spatial map, $h(t)$ is the event/HRF regressor, and $\mathcal{T}_{\theta_t}$ is the rigid transform with parameter vector $\theta_t=[t_x,t_y,t_z,r_x,r_y,r_z]$. The known-transform inverse method applies $\mathcal{T}_{\theta_t}^{-1}$ with cubic interpolation and is therefore an interpolation-floor comparator rather than a deployable estimator.",
        ]
        + _shared_step4_mcica_formulation(meta, mi_meta, mi_bins, mi_ref)
    )


def _methodology_text(meta: dict[str, Any], mi_meta: dict[str, Any]) -> str:
    bold_shape = meta.get("bold_shape", ["?", "?", "?", "?"])
    subject = meta.get("subject", "sub-bw01")
    dataset_root = meta.get("dataset_root", "/scratch/earasteh/MCICA/Data")
    paper_config = meta.get("paper_config", "liao_full_375_pca100")
    refs = meta.get("reference_metadata", {}).get("reference_indices", [])
    mask = meta.get("reference_metadata", {}).get("mask", {})
    brainweb = is_brainweb_dataset(str(dataset_root))
    dataset_label = "BrainWeb anatomical synthetic motorloc BOLD" if brainweb else "pseudo-3D SimTB"
    base_signal = (
        r"The base signal comes from BrainWeb T1 anatomy resampled to the motorloc grid with injected HRF-convolved 3D activation blobs, and Step4 Synthetic then applies controlled synthetic motion plus the retained Step3-style activation overlay."
        if brainweb
        else r"The base signal comes from clean\_noiseless pseudo-3D SimTB data, and Step4 Synthetic then applies controlled synthetic motion plus the retained Step3-style activation overlay."
    )
    return "\n".join(
        [
            _section("Data, Reference Frames, Mask, and Motion Model"),
            rf"The Step4 Synthetic final report uses subject \texttt{{{_tex_escape(subject)}}} from the {dataset_label} dataset root \texttt{{{_tex_escape(dataset_root)}}}. The BOLD shape recorded by the integrated run is \texttt{{{_tex_escape(bold_shape)}}}. The paper configuration is \texttt{{{_tex_escape(paper_config)}}}.",
            "",
            rf"The selected low-motion reference ensemble was \texttt{{{_tex_escape(refs)}}}. Selection follows the Step2/Liao principal-axis discrepancy logic: compute downsampled weighted principal-axis features for each time point, estimate pairwise rigid discrepancy under sign-consistent axes, choose the medoid, and keep the nearest neighbours. This is the one-subject analogue of the Step2 v2 report's medoid-neighbour reference logic.",
            "",
            rf"The analysis mask was built from the selected-reference mean and a clean frame using the Step4 Synthetic \texttt{{auto\_union}} brain-mask rule. The saved mask metadata reports {int(mask.get('n_voxels', 0) or 0)} voxels out of {int(mask.get('total_voxels', 0) or 0)} total voxels, with volume fraction {_fmt(mask.get('mask_volume_fraction'))}. Metrics are computed inside this mask unless explicitly marked as display-only.",
            "",
            base_signal + " Synthetic motion uses six rigid parameters $[t_x,t_y,t_z,r_x,r_y,r_z]$ in voxel and degree units. Rotations are applied about the image center using the Step4 transform convention. The known-transform inverse is not a deployable method; it is a comparator with perfect physical motion knowledge but still pays interpolation cost.",
            "",
            r"Step4 Synthetic explicitly separates three scientific objects: (i) known-transform cubic inverse interpolation, (ii) LMS/PCA diagnostic reconstructions that use the truth volume and are therefore non-deployable, and (iii) deployable MCICA/PCA estimators that use reference frames and an Infomax-style objective. This separation is the central interpretive safeguard in the final report.",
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
            "The following table gives the method-level interpretation and the hyperparameter settings that matter for reading the Step4 Synthetic results. Exact per-run metadata are also saved in the metrics JSON and CSV files in the integrated results folder.",
            _table(rows, [("method", "Method"), ("deployable", "Deployable?"), ("basis", "Basis / model"), ("key", "Technical details and hyperparameters")], max_rows=20, font=r"\scriptsize"),
            r"The Liao PCA/eigenbasis pool follows the paper-inspired full setting: rotations on $[-2,-1,0,1,2]^\circ$ for each Euler axis plus two random translations per rotation in $[-0.25,0.25]$ voxels, with identity included and duplicate transforms removed. PCA retains up to 100 components at 99.9 percent variance, with a minimum of 20 components unless a method-specific cap is used.",
        ]
    )


def _synthetic_benchmark_audit_text(results_root: Path) -> str:
    metrics = results_root / "metrics"
    benchmark_meta = _read_json(metrics / "one_subject_benchmark_meta.json")
    validation_meta = _read_json(metrics / "liao_fig11_fig15_validation_meta.json")
    diag_meta = _read_json(metrics / "liao_diagnostics_meta.json")
    fig11_meta = _read_json(metrics / "liao_fig11_metadata.json")
    fig11_repr = _read_json(metrics / "liao_fig11_representative_meta.json")
    liao_usage = _read_csv(metrics / "method_liao_usage_audit.csv")
    activation = _read_csv(metrics / "activation_preservation_summary.csv")
    better_oracle = _read_csv(metrics / "better_than_oracle_voxel_summary.csv")
    fig11_transform = _read_csv(metrics / "fig11_transform_metadata.csv")
    variance_audit = _read_csv(metrics / "variance_diagnostic_audit.csv")
    pca_rank = _read_csv(metrics / "pca_sweep_rank_audit.csv")
    oracle_inclusion = _read_csv(metrics / "oracle_candidate_inclusion.csv")
    case_rows = _read_csv(metrics / "one_subject_case_metrics.csv")

    benchmark_rows = [
        {"item": "Dataset name", "value": benchmark_meta.get("dataset_name", "NA")},
        {"item": "Dataset description", "value": benchmark_meta.get("dataset_description", "NA")},
        {"item": "Benchmark family", "value": benchmark_meta.get("benchmark_family", "NA")},
        {"item": "Run subject", "value": benchmark_meta.get("subject", "NA")},
        {"item": "BOLD shape", "value": benchmark_meta.get("bold_shape", "NA")},
        {"item": "Time indices used", "value": benchmark_meta.get("time_indices", "NA")},
        {"item": "Reference indices", "value": benchmark_meta.get("reference_indices", "NA")},
        {"item": "Mask source", "value": benchmark_meta.get("mask", {}).get("source", "NA")},
        {"item": "Mask voxels", "value": benchmark_meta.get("mask", {}).get("n_voxels", "NA")},
        {"item": "Mask volume fraction", "value": _fmt(benchmark_meta.get("mask", {}).get("mask_volume_fraction"))},
        {"item": "Method profile", "value": benchmark_meta.get("method_profile", "NA")},
        {"item": "Device", "value": benchmark_meta.get("device", "NA")},
        {"item": "Fig11/Fig15 paper config", "value": validation_meta.get("paper_config", "NA")},
        {"item": "Diagnostic paper config", "value": diag_meta.get("paper_config", "NA")},
        {"item": "Fig11 selected frames", "value": fig11_meta.get("selected_frames", "NA")},
        {"item": "Fig11 motion cases", "value": fig11_meta.get("motion_cases", "NA")},
        {"item": "Representative delta params", "value": fig11_repr.get("delta_params_json", "NA")},
        {"item": "Representative pool / PCA", "value": f"n_pool={fig11_repr.get('n_pool', 'NA')}, n_pca={fig11_repr.get('n_pca_components', 'NA')}, var={_fmt(fig11_repr.get('pca_variance_captured'))}"},
    ]

    return "\n".join(
        [
            _section("Step4 Synthetic Benchmark Audit and Saved Configuration"),
            "This section is the Step4 Synthetic counterpart of the dense methodological bookkeeping in the Step3 report. It records the exact benchmark profile, method-family usage, transform metadata, and audit tables saved during the run so the final report remains self-contained even when the underlying code evolves later.",
            _subsection("Benchmark Metadata Snapshot"),
            _table(benchmark_rows, [("item", "Item"), ("value", "Saved value")], max_rows=24, font=r"\scriptsize"),
            _subsection("Method-to-Basis Audit"),
            _table(
                liao_usage,
                [
                    ("method_label", "Method"),
                    ("basis_mode", "Basis mode"),
                    ("deployable", "Deployable"),
                    ("n_pool", "Pool size"),
                    ("n_pca", "PCA count"),
                    ("p_constraint", "Weight constraint"),
                    ("notes", "Notes"),
                ],
                max_rows=40,
                font=r"\scriptsize",
            ),
            _subsection("One-Subject Saved Case Metrics"),
            _table(
                case_rows,
                [
                    ("display_name", "Method"),
                    ("time_index", "Time index"),
                    ("ssim", "SSIM"),
                    ("psnr", "PSNR"),
                    ("mae", "MAE"),
                    ("activation_map_corr", "Activation corr."),
                ],
                max_rows=24,
                font=r"\scriptsize",
            ),
            _subsection("Activation-Preservation Audit Table"),
            _table(
                activation,
                [
                    ("display_name", "Method"),
                    ("activation_map_corr", "Map corr."),
                    ("activation_map_corr_cluster", "Cluster corr."),
                    ("activation_percent_retained", "Percent retained"),
                    ("beta_attenuation", "Beta attenuation"),
                    ("false_activation_outside_cluster_mean_norm", "False outside norm."),
                    ("activation_centroid_error", "Centroid error"),
                ],
                max_rows=20,
                font=r"\scriptsize",
            ),
            _subsection("Fig. 11 Transform and Better-Than-Cubic Audit"),
            _table(
                fig11_transform,
                [
                    ("frame_label", "Frame label"),
                    ("motion_case", "Motion case"),
                    ("transform_params_json", "Forward params"),
                    ("inverse_params_json", "Exact inverse params"),
                    ("interpolation_order_for_corruption", "Corruption interp."),
                    ("transform_direction", "Convention"),
                ],
                max_rows=10,
                font=r"\scriptsize",
            ),
            _table(
                better_oracle,
                [
                    ("method", "Diagnostic"),
                    ("mae", "MAE"),
                    ("oracle_cubic_mae", "Cubic MAE"),
                    ("pct_whole_mask_better_than_cubic", "Whole-mask % better"),
                    ("pct_boundary_better_than_cubic", "Boundary % better"),
                    ("pct_interior_better_than_cubic", "Interior % better"),
                    ("deployment_note", "Interpretation"),
                ],
                max_rows=10,
                font=r"\scriptsize",
            ),
            _subsection("PCA Sweep, Oracle-Inclusion, and Variance Audits"),
            _table(
                pca_rank,
                [
                    ("requested_k", "Requested K"),
                    ("actual_k", "Actual K"),
                    ("n_pool_unique", "Unique pool"),
                    ("pca_variance_captured", "Variance captured"),
                    ("lms_mae", "LMS MAE"),
                    ("oracle_cubic_mae", "Cubic MAE"),
                    ("lms_better_than_cubic", "LMS below cubic?"),
                ],
                max_rows=20,
                font=r"\scriptsize",
            ),
            _table(
                oracle_inclusion,
                [
                    ("diagnostic_label", "Diagnostic"),
                    ("n_pool", "Pool"),
                    ("n_pca_components", "PCA count"),
                    ("pca_variance_captured", "Variance captured"),
                    ("lms_pca_mae", "LMS MAE"),
                    ("oracle_cubic_mae", "Cubic MAE"),
                ],
                max_rows=10,
                font=r"\scriptsize",
            ),
            _table(
                variance_audit,
                [
                    ("display_name", "Method"),
                    ("corrected_variance_median", "Corrected var median"),
                    ("corrupted_variance_median", "Corrupted var median"),
                    ("corrected_variance_max", "Corrected var max"),
                    ("n_timepoints_used", "Timepoints"),
                    ("variance_status", "Status"),
                ],
                max_rows=20,
                font=r"\scriptsize",
            ),
            r"The audit tables above are especially important for Step4 because the current saved result root is smoke-profile rather than a full production run. The report therefore exposes the exact reduced profile directly, instead of hiding it behind generic prose.",
        ]
    )


def _visual_overlay_section(results_root: Path) -> str:
    return "\n\n".join(
        [
            _section("Visual Intuition and Residual Overlay Figures"),
            "These panels bring back the visual report style from Version1, but tailored to Step4 Synthetic. The first figure shows how rigid corruption creates signed and absolute mismatch patterns on the synthetic truth volume. The second figure compares residual anatomy left after correction across representative Step4 methods and corrupted input.",
            _figure(
                results_root / "figures" / "figure2_motion_intuition.png",
                "Synthetic motion intuition: translation, rotation, and combined rigid-motion examples on the Step4 synthetic truth volume. Absolute and signed mismatch maps show where interpolation error appears after corruption.",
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
        _section("Overall Step4 Synthetic Method Comparison"),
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
        _figure(results_root / "figures" / "M1_one_subject_ssim_psnr_mae_bar.png", "One-subject SSIM, PSNR, and MAE summary for all Step4 Synthetic methods."),
            _figure(results_root / "figures" / "M2_motion_fidelity_vs_activation_preservation.png", "Motion fidelity versus activation preservation."),
            _figure(results_root / "figures" / "M3_activation_attenuation_vs_false_outside.png", "Activation attenuation versus false outside activation."),
            _figure(results_root / "figures" / "M5_extended_methods_basis_audit_plot.png", "Extended-method audit showing which methods use the Liao PCA/eigenbasis versus legacy or seed-only logic."),
            _figure(results_root / "figures" / "L7_mcica_pca_objective_trace.png", "Objective trace for the baseline Liao PCA/eigenbasis MCICA optimization."),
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
            "Liao Fig. 15 plots mutual information between a fixed reference time point and subsequent time points. Step4 Synthetic computes this for corrupted input, known inverse cubic, and Baseline MCICA (Liao PCA/eigenbasis). Higher MI is a registration-style diagnostic, not a full biological-validity proof.",
            _table(mi_summary, [("method_label", "Method"), ("mean_MI", "Mean MI"), ("median_MI", "Median MI"), ("delta_mean_MI_vs_corrupted", "Delta vs corrupted"), ("percent_timepoints_MI_increased_vs_corrupted", "% timepoints increased")], max_rows=20),
            _figure(results_root / "figures" / "liao_fig15_baseline_mcica_liao_pca_mi_curve.png", "Liao Fig. 15-style MI curve for Baseline MCICA (Liao PCA/eigenbasis)."),
            _figure(results_root / "figures" / "liao_fig15_all_methods_mi_spaghetti.png", "All-method MI spaghetti plot with distinct markers and colors."),
            _figure(results_root / "figures" / "liao_fig15_all_methods_mi_spaghetti_split.png", "Split/compact MI spaghetti plot."),
            _figure(results_root / "figures" / "liao_fig15_mi_summary_bar.png", "MI summary: delta mean MI relative to corrupted input."),
            _subsection("Extended MCICA-Family Mutual Information on Saved Corrected Outputs"),
            "The preceding Fig. 15-style plot is the paper-style synthetic sequence. To make all extended MCICA methods directly comparable without recomputing correction, Step4 Synthetic also computes MI from the saved benchmark corrected-output 4D files. Every curve below uses the same saved benchmark timepoints, the same fixed clean/true reference frame, the same brain mask, the same histogram MI estimator, and includes corrupted input as the comparator.",
            _table(ext_mi, [("method_label", "Method"), ("mean_MI", "Mean MI"), ("median_MI", "Median MI"), ("delta_mean_MI_vs_corrupted", "Delta vs corrupted"), ("percent_timepoints_MI_increased_vs_corrupted", "% timepoints increased")], max_rows=40),
            _figure(results_root / "figures" / "liao_fig15_extended_core_methods_mi.png", "Extended MI for corrupted input, known-transform cubic inverse, Baseline MCICA legacy, and Baseline MCICA (Liao PCA/eigenbasis)."),
            _figure(results_root / "figures" / "liao_fig15_extended_liao_methods_mi.png", "Extended MI for Liao PCA/eigenbasis and Liao-seeded MCICA-family methods, with corrupted input and cubic inverse shown for comparison."),
            _figure(results_root / "figures" / "liao_fig15_extended_all_methods_mi_spaghetti.png", "Extended all-method MI spaghetti plot from saved corrected outputs. Corrupted input is the baseline comparator."),
            _figure(results_root / "figures" / "liao_fig15_extended_mi_summary_bar.png", "Extended MI summary: delta mean MI relative to corrupted input for all saved Step3 methods."),
            _subsection("Paper-Faithful First-Time-Point Mutual Information"),
            "The paper's Fig. 15 wording is MI between the first time point and subsequent time points, before and after correction. To match that convention directly, Step4 Synthetic also computes MI within each saved method output: the first saved/corrected time point is the reference for that same method's subsequent saved/corrected time points. The corrupted input curve is included as the before-correction comparator. Because the integrated benchmark saved six representative volumes, the x-axis uses their original source frame indices rather than every acquired frame.",
            _table(first_tp_mi, [("method_label", "Method"), ("mean_MI", "Mean MI"), ("median_MI", "Median MI"), ("delta_mean_MI_vs_corrupted", "Delta vs corrupted"), ("percent_timepoints_MI_increased_vs_corrupted", "% timepoints increased")], max_rows=40),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_core_methods_mi.png", "Paper-faithful Fig. 15-style MI: each curve compares its first saved time point with subsequent saved time points; core methods shown with corrupted input."),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_liao_methods_mi.png", "Paper-faithful Fig. 15-style MI for Liao PCA/eigenbasis and Liao-seeded MCICA-family methods."),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_all_methods_mi_spaghetti.png", "Paper-faithful Fig. 15-style all-method spaghetti plot: first time point versus subsequent time points, with corrupted input as comparator."),
            _figure(results_root / "figures" / "liao_fig15_first_timepoint_mi_summary_bar.png", "Paper-faithful first-timepoint MI summary: delta mean MI relative to corrupted input."),
            _section("Functional Connectivity and Variance Diagnostics"),
            "FC distribution summaries are exploratory in this one-subject Step4 Synthetic run. They are included to match the Step2 reporting style, but they should not be over-interpreted as a full FC-cleaning validation.",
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
        _section("Figure Appendix: Full Step4 Synthetic Output Inventory"),
        f"This appendix includes {len(ordered)} saved figures from the integrated Step4 Synthetic run. The repeated Fig. 11 signed and absolute panels are intentionally included to make the report auditable across frames, motion cases, and method subsets.",
    ]
    for i, path in enumerate(ordered, start=1):
        parts.append(_figure(path, f"Appendix Figure {i}: {path.name}", height=r"0.78\textheight"))
    return "\n\n".join(parts)


def _build_tex(results_root: Path, step2_tex: Path, max_appendix_figures: int | None = None) -> str:
    metrics = results_root / "metrics"
    figs = _figure_inventory(results_root / "figures")
    meta = _read_json(metrics / "liao_fig11_fig15_validation_meta.json")
    bench_meta = _read_json(metrics / "one_subject_benchmark_meta.json")
    if not meta.get("dataset_root") and bench_meta.get("dataset_root"):
        meta = {**bench_meta, **meta}
    mi_meta = _read_json(metrics / "mi_estimator_metadata.json")
    brainweb = is_brainweb_dataset(str(meta.get("dataset_root", "")))
    if brainweb:
        report_title = r"MCICA Step4 Synthetic Liao Final One-Subject Long-Form Report\\BrainWeb Anatomical Synthetic BOLD, Cubic Interpolation, Liao PCA/MCICA, Mutual Information, and FC Diagnostics"
        scope_focus = "BrainWeb anatomical synthetic motorloc BOLD-based Liao PCA/eigenimage diagnostics"
        scope_note = r"\textbf{Synthetic scope note.} The base dataset is BrainWeb anatomical synthetic BOLD resampled to the motorloc grid rather than the real ds002336 motor-localizer dataset or legacy SimTB pseudo-3D embedding."
    else:
        report_title = r"MCICA Step4 Synthetic Liao Final One-Subject Long-Form Report\\Pseudo-3D SimTB Base Signal, Cubic Interpolation, Liao PCA/MCICA, Mutual Information, and FC Diagnostics"
        scope_focus = "pseudo-3D SimTB-based Liao PCA/eigenimage diagnostics"
        scope_note = r"\textbf{Synthetic scope note.} The base dataset is clean\_noiseless pseudo-3D SimTB rather than the real ds002336 motor-localizer dataset, and the retained activation overlay remains a controlled synthetic diagnostic layer."
    step2_note = f"The Step2 long-form report used as a style anchor is {step2_tex}." if step2_tex.exists() else "The Step2 style anchor file was not found; Step4 Synthetic still uses the same report organization."
    run_profile_note = r"\textbf{Run-profile note.} This report was built from a smoke-profile Step4 result root, so the methodology sections are complete but some result grids/appendix inventories are intentionally smaller than a full integrated production run." if "smoke" in results_root.name else ""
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
        r"\title{" + report_title + "}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\tableofcontents",
        r"\clearpage",
        _section("Scope and Step2-Style Anchor"),
        rf"This final Step4 Synthetic report is generated from \texttt{{{_tex_escape(results_root)}}}. {_tex_escape(step2_note)} Step4 Synthetic keeps the Step2 habit of explicit methodology, metrics, figures, and limitations, but updates the scientific focus to {scope_focus}, known-transform cubic interpolation, Fig. 10/Fig. 11-style validation, mutual information, and one-subject robustness panels.",
        scope_note,
        run_profile_note,
        r"\textbf{Central caution.} The report never treats LMS/PCA diagnostic wins as deployable MCICA wins. LMS/PCA uses the truth image. Deployable MCICA/PCA uses reference frames and an Infomax objective.",
        _methodology_text(meta, mi_meta),
        _synthetic_dataset_provenance_text(meta),
        _mathematical_formulation_text(meta, mi_meta),
        _hyperparameter_text(),
        _synthetic_benchmark_audit_text(results_root),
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
    archive_root = Path(args.archive_root)
    archive_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"MCICA_Step4_Synthetic_Liao_Final_OneSubject_{stamp}"
    build_dir = archive_root / f"_report_build_{stamp}"
    build_dir.mkdir(parents=True, exist_ok=True)
    tex_path = build_dir / f"{base}.tex"
    pdf_path = build_dir / f"{base}.pdf"

    tex_path.write_text(_build_tex(results_root, Path(args.step2_tex), max_appendix_figures=None), encoding="utf-8")
    _compile(tex_path, timeout=int(args.compile_timeout))
    pages = _page_count(pdf_path)
    if pages < int(args.min_pages):
        tex_path.write_text(_build_tex(results_root, Path(args.step2_tex), max_appendix_figures=None), encoding="utf-8")
        _compile(tex_path, timeout=int(args.compile_timeout))
        pages = _page_count(pdf_path)
    if pages < int(args.min_pages):
        raise RuntimeError(f"Final report has {pages} pages, below required minimum {args.min_pages}.")

    archive = _archive_report(report_root, archive_root)
    latest_tex = report_root / "latest_step4_synthetic_liao_final_report.tex"
    latest_pdf = report_root / "latest_step4_synthetic_liao_final_report.pdf"
    archived_tex = archive / tex_path.name
    archived_pdf = archive / pdf_path.name
    for path in sorted(build_dir.iterdir()):
        shutil.move(str(path), str(archive / path.name))
    shutil.rmtree(build_dir, ignore_errors=True)

    shutil.copyfile(archived_tex, latest_tex)
    shutil.copyfile(archived_pdf, latest_pdf)

    manifest = {
        "source_results_root": str(results_root),
        "build_time": dt.datetime.now().isoformat(timespec="seconds"),
        "page_count": pages,
        "archived_previous_report_files": str(archive),
        "archived_timestamped_tex": str(archived_tex),
        "archived_timestamped_pdf": str(archived_pdf),
        "latest_tex": str(latest_tex),
        "latest_pdf": str(latest_pdf),
    }
    (report_root / "FINAL_REPORT_MANIFEST.txt").write_text("\n".join(f"{k}: {v}" for k, v in manifest.items()) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Step4 Synthetic final long-form LaTeX/PDF report.")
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
