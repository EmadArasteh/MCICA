#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from mcica.activation_mass_metrics import activation_mass_trajectory
from mcica.activation_metrics import activation_preservation_metrics
from mcica.fsl_integration import load_4d_nifti_txyz
from mcica.regression_leakage_analysis import regression_leakage_summary
from mcica.variance_scatter_analysis import (
    variance_scatter_outside_cluster_only,
    variance_scatter_outside_corrected_vs_clean,
    variance_scatter_outside_corrupted_vs_clean,
    variance_scatter_summary,
)
from run_benchmark_v2 import (
    ITERATIVE_DIAG_FILE,
    METHOD_LABELS,
    V2Config,
    _aggregate,
    _case_metrics,
    _implementation_audit,
    _params6,
    _params_from_row,
    _params_to_row,
    _read_config,
    _read_csv_dicts,
    _write_csv,
    _write_report,
)


STEP_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _load_mask(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32) > 0.5


def _method_from_corrected_path(subject: str, path: Path) -> str | None:
    name = path.name
    prefix = f"{subject}_"
    suffix = ".nii.gz"
    if not name.startswith(prefix) or not name.endswith(suffix):
        return None
    method = name[len(prefix) : -len(suffix)]
    if method == "fsl_input":
        return None
    return method


def _detected_methods(out_root: Path, subject: str, configured: list[str]) -> list[str]:
    corrected_dir = out_root / "corrected_outputs"
    found = {
        m
        for p in corrected_dir.glob(f"{subject}_*.nii.gz")
        for m in [_method_from_corrected_path(subject, p)]
        if m
    }
    ordered = [m for m in configured if m in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered


def _has_required_payload(out_root: Path, subject: str) -> bool:
    gt = out_root / "activation_ground_truth"
    required = [
        gt / f"{subject}_activation_ground_truth.json",
        gt / f"{subject}_clean_4d.nii.gz",
        gt / f"{subject}_true_4d.nii.gz",
        gt / f"{subject}_corrupted_4d.nii.gz",
        gt / f"{subject}_activation_4d.nii.gz",
        gt / f"{subject}_activation_cluster.nii.gz",
        out_root / "masks" / f"{subject}_brain_mask.nii.gz",
    ]
    return all(p.exists() for p in required)


def _clean_derived(out_root: Path) -> list[str]:
    removed: list[str] = []
    patterns = [
        "metrics/case_metrics.csv",
        "metrics/global_summary.csv",
        "metrics/activation_preservation_summary.csv",
        "metrics/basis_interpretability_summary.csv",
        "metrics/fsl_regression_leakage_summary.csv",
        "metrics/variance_scatter_summary.csv",
        "metrics/adaptive_iterative_diagnostics_summary.csv",
        "metrics/implementation_audit.csv",
        "mcica_multisubject_v2_report.*",
        "mcica_multisubject_v2_summary.json",
    ]
    for pattern in patterns:
        for path in out_root.glob(pattern):
            if path.is_file():
                path.unlink()
                removed.append(str(path))
    report_dir = STEP_ROOT / "Report"
    if report_dir.exists():
        for pattern in [
            "mcica_multisubject_v2_report*",
            "mcica_multisubject_v2_summary.json",
            "implementation_audit.md",
            "figure_manifest.txt",
        ]:
            for path in report_dir.glob(pattern):
                if path.is_file():
                    path.unlink()
                    removed.append(str(path))
        current = report_dir / "current"
        if current.exists():
            shutil.rmtree(current)
            removed.append(str(current))
    return removed


def _clean_partial_subject_artifacts(out_root: Path, configured_subjects: list[str], completed: list[str]) -> list[str]:
    completed_set = set(completed)
    removed: list[str] = []
    for subject in configured_subjects:
        if subject in completed_set:
            continue
        corrected = list((out_root / "corrected_outputs").glob(f"{subject}_*.nii.gz"))
        if corrected:
            continue
        subject_dir = out_root / subject
        if subject_dir.exists():
            shutil.rmtree(subject_dir)
            removed.append(str(subject_dir))
        for folder, pattern in [
            (out_root / "activation_ground_truth", f"{subject}_*"),
            (out_root / "masks", f"{subject}_brain_mask.nii.gz"),
            (out_root / "figures" / "mask_diagnostics", f"{subject}_*"),
            (out_root / "figures" / "variance_scatter", f"{subject}_*"),
            (out_root / "figures" / "adaptive_iterative_diagnostics", f"{subject}_*"),
            (out_root / "figures" / "basis_interpretability", f"{subject}_*"),
            (out_root / subject, ITERATIVE_DIAG_FILE),
        ]:
            if not folder.exists():
                continue
            for path in folder.glob(pattern):
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                removed.append(str(path))
    return removed


def _read_basis_rows(out_root: Path, completed_subjects: list[str]) -> list[dict]:
    rows: list[dict] = []
    fig_dir = out_root / "figures" / "basis_interpretability"
    for subject in completed_subjects:
        for path in sorted(fig_dir.glob(f"{subject}_*_topk.csv")):
            with open(path, "r", newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row.setdefault("subject", subject)
                    rows.append(row)
    return rows


def _rebuild_subject(out_root: Path, cfg: V2Config, subject: str, methods: list[str]) -> dict:
    gt_dir = out_root / "activation_ground_truth"
    metrics_dir = out_root / "metrics"
    fig_dir = out_root / "figures"
    subject_dir = out_root / subject
    corrected_dir = out_root / "corrected_outputs"
    subject_dir.mkdir(parents=True, exist_ok=True)
    prior_case_rows = _read_csv_dicts(subject_dir / "case_metrics_v2.csv")
    prior_case_lookup = {}
    for row in prior_case_rows:
        try:
            ti = int(float(row.get("time_index", -1)))
        except Exception:
            continue
        prior_case_lookup[(str(row.get("method", "")), ti)] = row
    prior_iterative_rows = _read_csv_dicts(subject_dir / ITERATIVE_DIAG_FILE)

    sidecar = _load_json(gt_dir / f"{subject}_activation_ground_truth.json")
    clean_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_clean_4d.nii.gz")
    true_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_true_4d.nii.gz")
    corr_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_corrupted_4d.nii.gz")
    activation_4d = load_4d_nifti_txyz(gt_dir / f"{subject}_activation_4d.nii.gz")
    cluster = _load_mask(gt_dir / f"{subject}_activation_cluster.nii.gz")
    mask = _load_mask(out_root / "masks" / f"{subject}_brain_mask.nii.gz")
    h = np.asarray(sidecar.get("h", []), dtype=np.float32)
    inv_params = np.asarray(sidecar.get("inverse_params", []), dtype=np.float32)
    motion_params = np.asarray(sidecar.get("motion_params", []), dtype=np.float32)
    time_indices = np.asarray(sidecar.get("time_indices", np.arange(true_4d.shape[0])), dtype=int)
    n_obj = int(np.count_nonzero(mask))

    corrected_by_method: dict[str, np.ndarray] = {}
    for method in methods:
        p = corrected_dir / f"{subject}_{method}.nii.gz"
        if p.exists():
            vol = load_4d_nifti_txyz(p)
            if vol.shape[0] == true_4d.shape[0]:
                corrected_by_method[method] = vol.astype(np.float32)

    case_rows: list[dict] = []
    for method, vol4d in corrected_by_method.items():
        for ti in range(vol4d.shape[0]):
            prior = prior_case_lookup.get((method, int(time_indices[ti]) if time_indices.shape[0] > ti else int(ti)), {})
            est = _params_from_row(prior, "estimated")
            if est is None:
                if method == "corrupted":
                    est = np.zeros(6, dtype=np.float32)
                elif method == "oracle_motion":
                    est = inv_params[ti] if inv_params.shape[0] > ti else None
            row = {
                "subject": subject,
                "case_id": f"{subject}_tp{int(time_indices[ti]):03d}" if time_indices.shape[0] > ti else f"{subject}_tp{ti:03d}",
                "time_index": int(time_indices[ti]) if time_indices.shape[0] > ti else int(ti),
                "method": method,
                "objective": prior.get("objective"),
                "runtime_sec": prior.get("runtime_sec"),
                "n_basis": 0,
                "n_objective_voxels": n_obj,
                "cpu_rss_mb": prior.get("cpu_rss_mb"),
            }
            row.update(_case_metrics(true_4d[ti], vol4d[ti], est, inv_params[ti], mask))
            row.update(_params_to_row("estimated", est))
            row.update(_params_to_row("true_inv", inv_params[ti]))
            row.update(
                {
                    "status_flag": prior.get("status_flag") or ("success" if est is not None and np.all(np.isfinite(_params6(est))) else "warning"),
                    "success_bool": prior.get("success_bool") if prior.get("success_bool") not in (None, "") else (est is not None and np.all(np.isfinite(_params6(est)))),
                    "status_note": prior.get("status_note") or ("rebuilt_from_corrected_outputs" if method not in {"corrupted", "oracle_motion"} else "ok"),
                }
            )
            case_rows.append(row)

    activation_rows: list[dict] = []
    for method, vol4d in corrected_by_method.items():
        am = activation_preservation_metrics(vol4d, clean_4d, activation_4d, h, mask, cluster)
        mass = activation_mass_trajectory(vol4d - clean_4d, activation_4d, mask, cluster)
        activation_rows.append({"subject": subject, "method": method, **am, **mass})
        for row in case_rows:
            if row["method"] == method:
                row.update(am)

    variance_rows = variance_scatter_summary(
        corr_4d,
        corrected_by_method,
        mask,
        cluster,
        metrics_dir / f"{subject}_variance_scatter_summary.csv",
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter.png",
        fig_dir / "variance_scatter" / f"{subject}_variance_case_study.png",
    )
    variance_scatter_outside_cluster_only(
        corr_4d,
        corrected_by_method,
        mask,
        cluster,
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter_outside_cluster.png",
    )
    variance_scatter_outside_corrected_vs_clean(
        clean_4d,
        corrected_by_method,
        corr_4d,
        mask,
        cluster,
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter_outside_corrected_vs_clean.png",
    )
    variance_scatter_outside_corrupted_vs_clean(
        clean_4d,
        corr_4d,
        mask,
        cluster,
        fig_dir / "variance_scatter" / f"{subject}_variance_scatter_outside_corrupted_vs_clean.png",
    )
    leakage_rows = regression_leakage_summary(
        corrected_by_method,
        activation_4d,
        h,
        motion_params,
        mask,
        cluster,
        metrics_dir / f"{subject}_fsl_regression_leakage_summary.csv",
    )
    basis_rows = _read_basis_rows(out_root, [subject])

    old_summary = _load_json(subject_dir / "summary_v2.json")
    subject_summary = {
        **old_summary,
        "subject": subject,
        "n_timepoints": int(true_4d.shape[0]),
        "time_indices": time_indices.astype(int).tolist(),
        "rebuild_from_corrected_outputs": True,
        "case_rows": len(case_rows),
        "activation_rows": activation_rows,
        "variance_rows": variance_rows,
        "leakage_rows": leakage_rows,
        "basis_rows": basis_rows,
        "iterative_rows": prior_iterative_rows,
    }
    _write_csv(case_rows, subject_dir / "case_metrics_v2.csv")
    _write_csv(activation_rows, subject_dir / "activation_preservation_summary_v2.csv")
    _write_csv(basis_rows, subject_dir / "basis_interpretability_summary_v2.csv")
    _write_csv([{"subject": subject, **r} for r in leakage_rows], subject_dir / "fsl_regression_leakage_summary_v2.csv")
    _write_csv([{"subject": subject, **r} for r in variance_rows], subject_dir / "variance_scatter_summary_v2.csv")
    _write_csv(prior_iterative_rows, subject_dir / ITERATIVE_DIAG_FILE)
    (subject_dir / "summary_v2.json").write_text(json.dumps(subject_summary, indent=2, default=str) + "\n")
    return {
        "summary": subject_summary,
        "case_rows": case_rows,
        "activation_rows": activation_rows,
        "basis_rows": basis_rows,
        "leakage_rows": [{"subject": subject, **r} for r in leakage_rows],
        "variance_rows": [{"subject": subject, **r} for r in variance_rows],
        "iterative_rows": prior_iterative_rows,
    }


def rebuild_from_corrected(cfg: V2Config, output_root: str | Path, clean_derived: bool = False) -> dict:
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for subdir in ["metrics", "figures/report_summary", "figures/variance_scatter"]:
        (out_root / subdir).mkdir(parents=True, exist_ok=True)

    if clean_derived:
        removed = _clean_derived(out_root)
        print(f"[v2-rebuild] removed {len(removed)} stale derived artifacts")
        for path in removed[:80]:
            print(f"[v2-rebuild] removed: {path}")
        if len(removed) > 80:
            print(f"[v2-rebuild] removed: ... {len(removed) - 80} more")

    configured = list(cfg.methods)
    completed_subjects: list[str] = []
    subject_methods: dict[str, list[str]] = {}
    for subject in cfg.subjects:
        methods = _detected_methods(out_root, subject, configured)
        if not _has_required_payload(out_root, subject):
            continue
        if "baseline_mcica" not in methods:
            continue
        completed_subjects.append(subject)
        subject_methods[subject] = methods

    removed_partial = _clean_partial_subject_artifacts(out_root, cfg.subjects, completed_subjects) if clean_derived else []
    if removed_partial:
        print(f"[v2-rebuild] removed {len(removed_partial)} partial subject artifacts")
        for path in removed_partial[:80]:
            print(f"[v2-rebuild] removed partial: {path}")
        if len(removed_partial) > 80:
            print(f"[v2-rebuild] removed partial: ... {len(removed_partial) - 80} more")

    if not completed_subjects:
        raise RuntimeError(f"No completed subjects with baseline_mcica corrected outputs were found in {out_root}")

    all_case_rows: list[dict] = []
    all_activation_rows: list[dict] = []
    all_basis_rows: list[dict] = []
    all_leakage_rows: list[dict] = []
    all_variance_rows: list[dict] = []
    all_iterative_rows: list[dict] = []
    subject_summaries: list[dict] = []
    method_seen: list[str] = []

    for subject in completed_subjects:
        methods = subject_methods[subject]
        print(f"[v2-rebuild:{subject}] rebuilding metrics for {len(methods)} methods")
        result = _rebuild_subject(out_root, cfg, subject, methods)
        subject_summaries.append(result["summary"])
        all_case_rows.extend(result["case_rows"])
        all_activation_rows.extend(result["activation_rows"])
        all_basis_rows.extend(result["basis_rows"])
        all_leakage_rows.extend(result["leakage_rows"])
        all_variance_rows.extend(result["variance_rows"])
        all_iterative_rows.extend(result.get("iterative_rows", []))
        for method in methods:
            if method not in method_seen:
                method_seen.append(method)

    _write_csv(all_case_rows, out_root / "metrics" / "case_metrics.csv")
    _write_csv(all_activation_rows, out_root / "metrics" / "activation_preservation_summary.csv")
    _write_csv(all_basis_rows, out_root / "metrics" / "basis_interpretability_summary.csv")
    _write_csv(all_leakage_rows, out_root / "metrics" / "fsl_regression_leakage_summary.csv")
    _write_csv(all_variance_rows, out_root / "metrics" / "variance_scatter_summary.csv")
    _write_csv(all_iterative_rows, out_root / "metrics" / "adaptive_iterative_diagnostics_summary.csv")
    global_summary = _aggregate(all_case_rows)
    activation_summary = _aggregate(all_activation_rows)
    _write_csv(global_summary, out_root / "metrics" / "global_summary.csv")

    missing = [s for s in cfg.subjects if s not in completed_subjects]
    method_labels = ", ".join(METHOD_LABELS.get(m, m) for m in method_seen)
    summary = {
        "results_root": str(out_root),
        "n_subjects": len(completed_subjects),
        "subjects": completed_subjects,
        "methods": method_seen,
        "subject_summaries": subject_summaries,
        "global_summary": global_summary,
        "activation_summary": activation_summary,
        "leakage_rows": all_leakage_rows,
        "variance_rows": all_variance_rows,
        "iterative_rows": all_iterative_rows,
        "basis_rows": all_basis_rows,
        "completed_subject_note": (
            f"Rebuilt from completed corrected outputs for {len(completed_subjects)} subject(s): "
            f"{', '.join(completed_subjects)}. Missing/incomplete configured subjects: {', '.join(missing) if missing else 'none'}."
        ),
        "rebuild_note": (
            "Aggregate CSVs and the report were rebuilt from saved corrected NIfTI outputs after a prior full run exceeded "
            "the Slurm time limit before writing final aggregate metrics. Methods included: "
            f"{method_labels}."
        ),
        "param_l2_note": (
            "This rebuilt report recomputes image and activation metrics from corrected outputs. Estimated transforms were not "
            "checkpointed by the earlier runner, so Param L2 is only available for corrupted/oracle controls in rebuilt rows. "
            "The runner now writes per-subject case_metrics_v2.csv during future runs to preserve Param L2 and runtime if a job times out."
        ),
    }
    summary["implementation_audit"] = _implementation_audit(summary)
    _write_csv(summary["implementation_audit"], out_root / "metrics" / "implementation_audit.csv")
    (out_root / "mcica_multisubject_v2_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    _write_report(out_root, summary, compile_pdf=bool(cfg.compile_pdf))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Rebuild MCICA Step 2 v2 metrics/report from completed corrected outputs")
    ap.add_argument("--config", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--clean-derived", action="store_true", help="Remove stale aggregate/report artifacts before rebuilding")
    ap.add_argument("--no-compile-pdf", action="store_true")
    ap.add_argument("--enable-fsl", action="store_true", help="Accepted for launcher compatibility; no-op here")
    ap.add_argument("--no-fsl", action="store_true", help="Accepted for launcher compatibility; no-op here")
    args = ap.parse_args()

    cfg = _read_config(args.config)
    if args.no_compile_pdf:
        cfg.compile_pdf = False
    summary = rebuild_from_corrected(cfg, args.output_root, clean_derived=bool(args.clean_derived))
    print(
        json.dumps(
            {
                "results_root": summary["results_root"],
                "n_subjects": summary["n_subjects"],
                "methods": summary["methods"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
