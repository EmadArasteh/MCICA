#!/usr/bin/env python3
"""Gate J executable paired metrics, guardrails, and QC outputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml

from dynamic_adaptive_mcica.hcp_metrics import (
    MetricError,
    branch_motion_summary,
    component_metrics,
    evaluate_false_win_guardrails,
    fixed_template_dual_regression,
    paired_reproducibility_metrics,
    registration_metrics,
    signal_preservation_metrics,
)
from dynamic_adaptive_mcica.nifti_adapter import sha256_file, write_json


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
CONFIG_PATH = PROJECT_ROOT / "HCP_validation/config/metrics/gate_j_metrics.yaml"
WORKFLOW_PATH = Path(__file__).resolve()
MODULE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/hcp_metrics.py"
SYNTHETIC_ROOT = PROJECT_ROOT / "HCP_validation/tmp/gate_j_synthetic_smoke"
AUTHORIZATION_VARIABLE = "GATE_J_REAL_DATA_AUTHORIZED"
AUTHORIZATION_VALUE = "YES"
WORKFLOW_VERSION = "1.0.0"
BRANCHES = ("H0", "D0")
MATRIX_PATTERN = "MAT_*"

COMPONENT_COLUMNS = [
    "subject_id",
    "run",
    "branch",
    "component",
    "r_fd_abs",
    "r_fd_lagged_max_abs",
    "r_fd_lag_minus1_abs",
    "r_fd_lag_zero_abs",
    "r_fd_lag_plus1_abs",
    "gm_concentration",
    "wm_concentration",
    "csf_concentration",
    "edge_concentration",
    "network_amplitude",
]
SUMMARY_COLUMNS = [
    "subject_id",
    "run",
    "branch",
    "mean_r_fd_abs",
    "mean_r_fd_lagged_max_abs",
    "mean_gm_concentration",
    "mean_wm_concentration",
    "mean_csf_concentration",
    "mean_edge_concentration",
    "spatial_fwhm_mm",
    "edge_sharpness_normalized",
    "temporal_sd_median",
    "tsnr_median",
    "lag1_autocorrelation_median",
    "effective_temporal_dof",
    "gm_bold_variance",
    "registration_ncc",
    "registration_nmi",
    "failed_or_censored_frames",
    "failed_or_censored_fraction",
    "contamination_score",
]


class GateJError(RuntimeError):
    """Gate J workflow or output-validation error."""


def timestamp() -> str:
    from datetime import datetime

    return datetime.now().astimezone().isoformat()


def load_configuration(path: Path = CONFIG_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("gate") != "J":
        raise GateJError(f"Invalid Gate J configuration: {path}")
    if payload["analysis"]["mode"] != "no-gdc-sensitivity":
        raise GateJError("Gate J development mode must remain explicit no-GDC")
    if payload["missing_values"]["imputation"] != "forbidden":
        raise GateJError("Gate J primary metrics must not impute missing values")
    return payload


def _write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: (
                        "NA"
                        if row.get(column) is None
                        or (
                            isinstance(row.get(column), float)
                            and not np.isfinite(row[column])
                        )
                        else row.get(column)
                    )
                    for column in columns
                }
            )


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    values = np.asarray([row[field] for row in rows], dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise GateJError(f"Primary component metric is missing or non-finite: {field}")
    return float(np.mean(values))


def _validate_pair_geometry(h0: nib.Nifti1Image, d0: nib.Nifti1Image) -> None:
    if h0.shape != d0.shape:
        raise GateJError(f"H0/D0 shapes differ: {h0.shape} != {d0.shape}")
    if not np.allclose(h0.affine, d0.affine, atol=1e-6, rtol=0.0):
        raise GateJError("H0/D0 NIfTI affines differ")
    if len(h0.shape) != 4:
        raise GateJError("H0/D0 inputs must be 4D")


def _load_templates(path: Path, spatial_shape: tuple[int, int, int]) -> np.ndarray:
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim == 3:
        data = data[..., None]
    if data.ndim != 4 or data.shape[:3] != spatial_shape:
        raise GateJError(
            f"template image must be [X,Y,Z,K] on branch grid, got {data.shape}"
        )
    return np.moveaxis(data, -1, 0)


def _load_3d(path: Path, spatial_shape: tuple[int, int, int], label: str) -> np.ndarray:
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.shape != spatial_shape:
        raise GateJError(f"{label} shape {data.shape} != {spatial_shape}")
    if not np.all(np.isfinite(data)):
        raise GateJError(f"{label} contains NaN or infinity")
    return data


def _load_world_matrices(directory: Path, expected_frames: int) -> np.ndarray:
    paths = sorted(directory.glob(MATRIX_PATTERN))
    if len(paths) != int(expected_frames):
        raise GateJError(
            f"world matrix count {len(paths)} != {expected_frames}: {directory}"
        )
    matrices = []
    for index, path in enumerate(paths):
        try:
            matrix = np.loadtxt(path, dtype=np.float64)
        except Exception as exc:
            raise GateJError(f"cannot read world matrix {path}: {exc}") from exc
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise GateJError(f"invalid world matrix {index}: {path}")
        matrices.append(matrix)
    return np.stack(matrices, axis=0)


def _summary_row(
    subject_id: str,
    run: str,
    branch: str,
    components: list[dict[str, Any]],
    signal: dict[str, Any],
    registration: dict[str, float],
) -> dict[str, Any]:
    mean_rfd = _mean(components, "r_fd_abs")
    mean_rfd_lag = _mean(components, "r_fd_lagged_max_abs")
    mean_gm = _mean(components, "gm_concentration")
    mean_wm = _mean(components, "wm_concentration")
    mean_csf = _mean(components, "csf_concentration")
    mean_edge = _mean(components, "edge_concentration")
    return {
        "subject_id": subject_id,
        "run": run,
        "branch": branch,
        "mean_r_fd_abs": mean_rfd,
        "mean_r_fd_lagged_max_abs": mean_rfd_lag,
        "mean_gm_concentration": mean_gm,
        "mean_wm_concentration": mean_wm,
        "mean_csf_concentration": mean_csf,
        "mean_edge_concentration": mean_edge,
        **{
            key: signal[key]
            for key in (
                "spatial_fwhm_mm",
                "edge_sharpness_normalized",
                "temporal_sd_median",
                "tsnr_median",
                "lag1_autocorrelation_median",
                "effective_temporal_dof",
                "gm_bold_variance",
                "failed_or_censored_frames",
                "failed_or_censored_fraction",
            )
        },
        **registration,
        "contamination_score": mean_rfd + mean_wm + mean_csf + mean_edge,
    }


def validate_resampling_audit_pair(
    h0_path: Path,
    d0_path: Path,
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        h0 = json.loads(h0_path.read_text(encoding="utf-8"))
        d0 = json.loads(d0_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "FAIL", "errors": [f"cannot read resampling audit: {exc}"]}
    for branch, audit in (("H0", h0), ("D0", d0)):
        if audit.get("operation_count_per_frame") != 1:
            errors.append(f"{branch} resampling count is not one")
        if audit.get("interpolation") != "FSL applywarp spline":
            errors.append(f"{branch} interpolation is not frozen spline")
        if audit.get("temporary_gate_e_series_used") is not False:
            errors.append(f"{branch} used the Gate E temporary series")
        if "NONE" not in str(audit.get("gradient_distortion_mode", "")):
            errors.append(f"{branch} is not explicitly no-GDC")
    for field in (
        "operation_count_per_frame",
        "interpolation",
        "wb_resample",
        "input_is_original_raw_series",
        "temporary_gate_e_series_used",
        "gradient_distortion_mode",
        "transform_order",
        "installed_one_step_script_sha256",
    ):
        if h0.get(field) != d0.get(field):
            errors.append(f"H0/D0 resampling audits differ in {field}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "h0_path": str(h0_path.resolve()),
        "d0_path": str(d0_path.resolve()),
    }


def evaluate_pair_arrays(
    h0_time_first: np.ndarray,
    d0_time_first: np.ndarray,
    templates: np.ndarray,
    reference_fd: np.ndarray,
    gm_probability: np.ndarray,
    wm_probability: np.ndarray,
    csf_probability: np.ndarray,
    brain_mask: np.ndarray,
    registration_reference: np.ndarray,
    *,
    voxel_sizes_mm: tuple[float, float, float],
    subject_id: str,
    run: str,
    censored_h0: np.ndarray | None = None,
    censored_d0: np.ndarray | None = None,
) -> dict[str, Any]:
    config = load_configuration()
    minimum_frames = int(config["technical_acceptance"]["minimum_frames"])
    h0 = np.asarray(h0_time_first, dtype=np.float32)
    d0 = np.asarray(d0_time_first, dtype=np.float32)
    if h0.shape != d0.shape or h0.ndim != 4:
        raise GateJError("H0/D0 arrays must share [T,X,Y,Z] shape")
    if h0.shape[0] < minimum_frames:
        raise GateJError(
            f"Metric input has {h0.shape[0]} frames; minimum is {minimum_frames}"
        )
    fd = np.asarray(reference_fd, dtype=np.float64).reshape(-1)
    if fd.size != h0.shape[0] or not np.all(np.isfinite(fd)):
        raise GateJError("Reference FD length or finite-value validation failed")
    mask = np.asarray(brain_mask, dtype=bool)
    registration_target = np.asarray(registration_reference, dtype=np.float64)
    if registration_target.shape != h0.shape[1:] or not np.all(
        np.isfinite(registration_target)
    ):
        raise GateJError("Registration reference does not match branch geometry")
    edge_iterations = int(config["tissue_and_edge"]["edge_erosion_iterations"])

    component_rows: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    outputs: dict[str, dict[str, np.ndarray]] = {}
    started = time.perf_counter()
    usage_started = resource.getrusage(resource.RUSAGE_SELF)
    for branch, data, censored in (
        ("H0", h0, censored_h0),
        ("D0", d0, censored_d0),
    ):
        regression = fixed_template_dual_regression(data, templates, mask)
        outputs[branch] = regression
        branch_components = component_metrics(
            regression["maps"],
            regression["timecourses"],
            fd,
            gm_probability,
            wm_probability,
            csf_probability,
            mask,
            edge_iterations=edge_iterations,
        )
        for row in branch_components:
            row.update(
                {
                    "subject_id": subject_id,
                    "run": run,
                    "branch": branch,
                }
            )
            component_rows.append(row)
        signal = signal_preservation_metrics(
            data,
            mask,
            gm_probability,
            voxel_sizes_mm=voxel_sizes_mm,
            edge_iterations=edge_iterations,
            censored_frames=censored,
        )
        registration = registration_metrics(
            np.mean(data, axis=0),
            registration_target,
            mask,
        )
        summaries[branch] = _summary_row(
            subject_id,
            run,
            branch,
            branch_components,
            signal,
            registration,
        )
    runtime = time.perf_counter() - started
    usage_finished = resource.getrusage(resource.RUSAGE_SELF)
    cpu_seconds = (
        usage_finished.ru_utime
        + usage_finished.ru_stime
        - usage_started.ru_utime
        - usage_started.ru_stime
    )
    peak_ram_gb = float(usage_finished.ru_maxrss) / (1024.0**2)
    contamination_improved = (
        summaries["D0"]["contamination_score"]
        < summaries["H0"]["contamination_score"]
    )
    guardrails = evaluate_false_win_guardrails(
        summaries["H0"],
        summaries["D0"],
        config["stage1_technical_guardrails"],
        contamination_improved=contamination_improved,
    )
    return {
        "component_rows": component_rows,
        "summary_rows": [summaries["H0"], summaries["D0"]],
        "guardrails": guardrails,
        "dual_regression": outputs,
        "runtime_seconds": runtime,
        "cpu_seconds": cpu_seconds,
        "peak_ram_gb": peak_ram_gb,
        "contamination_improved": contamination_improved,
    }


def write_evaluation(
    output_dir: Path,
    result: dict[str, Any],
    *,
    subject_id: str,
    run: str,
    synthetic: bool,
    reference_fd: np.ndarray,
    branch_motion: dict[str, dict[str, float]],
    resampling_audit: dict[str, Any],
    geometry_qc: dict[str, Any],
) -> dict[str, Any]:
    if output_dir.exists():
        raise GateJError(f"Metric output path already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.partial.", dir=str(output_dir.parent))
    )
    try:
        _write_tsv(
            partial / "component_metrics.tsv",
            result["component_rows"],
            COMPONENT_COLUMNS,
        )
        _write_tsv(
            partial / "subject_summary.tsv",
            result["summary_rows"],
            SUMMARY_COLUMNS,
        )
        fd = np.asarray(reference_fd, dtype=np.float64).reshape(-1)
        motion_rows = [
            {
                "subject_id": subject_id,
                "run": run,
                "branch": "REFERENCE",
                "role": "PRIMARY_FROZEN_EXTERNAL_TRACE",
                "source": "official HCP movement trace",
                "reference_fd_mean": float(np.mean(fd)),
                "reference_fd_median": float(np.median(fd)),
                "reference_fd_max": float(np.max(fd)),
                "reference_fd_nonzero_fraction": float(np.mean(fd > 0)),
            }
        ]
        for branch in BRANCHES:
            motion_rows.append(
                {
                    "subject_id": subject_id,
                    "run": run,
                    "branch": branch,
                    "role": "DIAGNOSTIC_ONLY_NOT_A_COMPARATIVE_SCORE",
                    "source": "branch NIfTI/world rigid matrices",
                    **branch_motion[branch],
                }
            )
        _write_tsv(
            partial / "motion_metrics.tsv",
            motion_rows,
            [
                "subject_id",
                "run",
                "branch",
                "role",
                "source",
                "reference_fd_mean",
                "reference_fd_median",
                "reference_fd_max",
                "reference_fd_nonzero_fraction",
                "power_fd_mean",
                "power_fd_median",
                "power_fd_max",
                "jenkinson_fd_mean",
                "jenkinson_fd_median",
                "jenkinson_fd_max",
            ],
        )
        _write_tsv(
            partial / "reproducibility_metrics.tsv",
            [],
            [
                "subject_id",
                "branch",
                "component",
                "run_pair",
                "spatial_correlation",
                "thresholded_dice",
                "connectivity_reliability",
                "status",
                "missing_reason",
            ],
        )
        _write_tsv(
            partial / "runtime_metrics.tsv",
            [
                {
                    "subject_id": subject_id,
                    "run": run,
                    "stage": "gate_j_metrics_and_fixed_template_dual_regression",
                    "wall_time_seconds": result["runtime_seconds"],
                    "cpu_hours": result["cpu_seconds"] / 3600.0,
                    "gpu_hours": 0.0,
                    "time_per_volume_seconds": result["runtime_seconds"]
                    / len(result["dual_regression"]["H0"]["timecourses"]),
                }
            ],
            [
                "subject_id",
                "run",
                "stage",
                "wall_time_seconds",
                "cpu_hours",
                "gpu_hours",
                "time_per_volume_seconds",
            ],
        )
        _write_tsv(
            partial / "resource_metrics.tsv",
            [
                {
                    "subject_id": subject_id,
                    "run": run,
                    "peak_ram_gb": result["peak_ram_gb"],
                    "peak_vram_gb": None,
                    "disk_read_gb": None,
                    "disk_write_gb": None,
                    "temporary_storage_gb": None,
                    "final_storage_gb": None,
                    "missing_reason": (
                        "peak RSS measured in-process; VRAM, disk I/O, and storage "
                        "require Slurm accounting/final aggregation"
                    ),
                }
            ],
            [
                "subject_id",
                "run",
                "peak_ram_gb",
                "peak_vram_gb",
                "disk_read_gb",
                "disk_write_gb",
                "temporary_storage_gb",
                "final_storage_gb",
                "missing_reason",
            ],
        )
        _write_tsv(
            partial / "failures.tsv",
            [],
            [
                "subject_id",
                "run",
                "branch",
                "failure_stage",
                "error_type",
                "message",
                "retry_count",
                "manual_intervention",
            ],
        )
        shutil.copy2(CONFIG_PATH, partial / "analysis_config.yaml")
        for branch in BRANCHES:
            np.save(
                partial / f"{branch}_dual_regression_timecourses.npy",
                result["dual_regression"][branch]["timecourses"],
                allow_pickle=False,
            )
            np.save(
                partial / f"{branch}_dual_regression_maps.npy",
                result["dual_regression"][branch]["maps"],
                allow_pickle=False,
            )
        write_json(partial / "guardrails.json", result["guardrails"])
        technical_qc = {
            "status": (
                "PASS"
                if resampling_audit["status"] == "PASS"
                and geometry_qc["status"] == "PASS"
                and not result["guardrails"][
                    "likely_smoothing_or_signal_loss_false_win"
                ]
                else "FAIL"
            ),
            "geometry": geometry_qc,
            "resampling": resampling_audit,
            "guardrails": result["guardrails"],
            "warnings": list(result["guardrails"]["triggered"]),
            "lr_flip_detected": geometry_qc.get("lr_flip_detected"),
            "extra_resampling_detected": resampling_audit["status"] != "PASS",
            "gdc_mismatch_detected": any(
                "no-GDC" in error or "audits differ" in error
                for error in resampling_audit["errors"]
            ),
        }
        write_json(partial / "technical_qc.json", technical_qc)
        report_lines = [
            "# Gate J Paired QC Report",
            "",
            f"Subject: `{subject_id}`",
            "",
            f"Run: `{run}`",
            "",
            "Mode: `NO-GDC SENSITIVITY / NON-PARITY`",
            "",
            f"Contamination score improved: `{result['contamination_improved']}`",
            "",
            (
                "Likely smoothing/signal-loss false win: "
                f"`{result['guardrails']['likely_smoothing_or_signal_loss_false_win']}`"
            ),
            "",
            f"Geometry/LR QC: `{geometry_qc['status']}`",
            "",
            f"Resampling/GDC QC: `{resampling_audit['status']}`",
            "",
            "Triggered technical guardrails: "
            + (
                ", ".join(result["guardrails"]["triggered"])
                if result["guardrails"]["triggered"]
                else "none"
            ),
            "",
            "These are Stage-1 technical guardrails, not confirmatory efficacy cutoffs.",
            "",
        ]
        (partial / "qc_report.md").write_text("\n".join(report_lines), encoding="utf-8")
        provenance = {
            "schema_version": 1,
            "gate": "J",
            "created_at": timestamp(),
            "workflow_version": WORKFLOW_VERSION,
            "subject_id": subject_id,
            "run": run,
            "synthetic": synthetic,
            "config_sha256": sha256_file(CONFIG_PATH),
            "metrics_module_sha256": sha256_file(MODULE_PATH),
            "workflow_sha256": sha256_file(WORKFLOW_PATH),
            "primary_analysis": "fixed-template volumetric dual regression",
            "reference_fd": "frozen external reference trace",
            "branch_estimated_fd_role": "diagnostic only; never the primary score",
            "missing_value_policy": "no imputation; optional resources serialized NA",
            "guardrail_interpretation": (
                "Stage-1 technical warnings, not confirmatory efficacy cutoffs"
            ),
            "technical_qc": technical_qc,
        }
        write_json(partial / "provenance.json", provenance)
        validation = validate_outputs(partial, require_validation_report=False)
        if validation["status"] != "PASS":
            raise GateJError(f"Gate J output validation failed: {validation['errors']}")
        validation["output_dir"] = str(output_dir.resolve())
        write_json(partial / "output_validation.json", validation)
        os.replace(partial, output_dir)
    except Exception:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return json.loads((output_dir / "output_validation.json").read_text())


def validate_outputs(
    output_dir: Path,
    *,
    require_validation_report: bool = True,
) -> dict[str, Any]:
    config = load_configuration()
    errors: list[str] = []
    required = list(config["outputs"]) + [
        "guardrails.json",
        "provenance.json",
        "H0_dual_regression_timecourses.npy",
        "D0_dual_regression_timecourses.npy",
        "H0_dual_regression_maps.npy",
        "D0_dual_regression_maps.npy",
    ]
    if not require_validation_report:
        required = [name for name in required if name != "output_validation.json"]
    for name in required:
        path = output_dir / name
        if not path.is_file() or path.stat().st_size <= 0:
            errors.append(f"missing or empty output: {name}")
    component_count = 0
    component_path = output_dir / "component_metrics.tsv"
    if component_path.is_file():
        rows = list(csv.DictReader(component_path.open(encoding="utf-8"), delimiter="\t"))
        component_count = len(rows)
        if not rows:
            errors.append("component_metrics.tsv contains no rows")
        for row in rows:
            for field in (
                "r_fd_abs",
                "r_fd_lagged_max_abs",
                "gm_concentration",
                "wm_concentration",
                "csf_concentration",
                "edge_concentration",
                "network_amplitude",
            ):
                try:
                    value = float(row[field])
                    if not np.isfinite(value):
                        raise ValueError
                except Exception:
                    errors.append(f"missing/non-finite primary metric {field}")
                    break
    summary_path = output_dir / "subject_summary.tsv"
    if summary_path.is_file():
        summaries = list(csv.DictReader(summary_path.open(encoding="utf-8"), delimiter="\t"))
        if {row.get("branch") for row in summaries} != {"H0", "D0"}:
            errors.append("subject_summary.tsv must contain exactly H0 and D0 rows")
    guardrail_path = output_dir / "guardrails.json"
    if guardrail_path.is_file():
        try:
            guardrail = json.loads(guardrail_path.read_text())
            if guardrail.get("status") not in {"PASS", "WARN"}:
                errors.append("guardrails.json has invalid status")
        except Exception as exc:
            errors.append(f"invalid guardrails.json: {exc}")
    technical_qc_path = output_dir / "technical_qc.json"
    if technical_qc_path.is_file():
        try:
            technical_qc = json.loads(technical_qc_path.read_text())
            if technical_qc.get("status") != "PASS":
                errors.append("technical_qc.json did not pass")
        except Exception as exc:
            errors.append(f"invalid technical_qc.json: {exc}")
    return {
        "validated_at": timestamp(),
        "output_dir": str(output_dir.resolve()),
        "component_metric_rows": component_count,
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }


def evaluate_reproducibility_outputs(
    first_output: Path,
    second_output: Path,
    output_path: Path,
    *,
    subject_id: str,
    branch: str,
    run_pair: str,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Compare two fixed-template Gate J outputs for one branch."""

    if branch not in BRANCHES:
        raise GateJError(f"branch must be one of {BRANCHES}, got {branch}")
    if not synthetic and os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE:
        raise GateJError(
            "Real-data Gate J reproducibility analysis is not authorized. Set "
            f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only after explicit approval."
        )
    if output_path.exists():
        raise GateJError(f"Reproducibility output already exists: {output_path}")
    for directory in (first_output, second_output):
        validation = validate_outputs(directory)
        if validation["status"] != "PASS":
            raise GateJError(
                f"Input Gate J output failed validation: {directory}: "
                f"{validation['errors']}"
            )
    first_maps = np.load(
        first_output / f"{branch}_dual_regression_maps.npy",
        allow_pickle=False,
    )
    second_maps = np.load(
        second_output / f"{branch}_dual_regression_maps.npy",
        allow_pickle=False,
    )
    first_timecourses = np.load(
        first_output / f"{branch}_dual_regression_timecourses.npy",
        allow_pickle=False,
    )
    second_timecourses = np.load(
        second_output / f"{branch}_dual_regression_timecourses.npy",
        allow_pickle=False,
    )
    threshold = float(load_configuration()["tissue_and_edge"]["map_threshold_abs_z"])
    metrics = paired_reproducibility_metrics(
        first_maps,
        second_maps,
        first_timecourses,
        second_timecourses,
        map_threshold=threshold,
    )
    rows = [
        {
            "subject_id": subject_id,
            "branch": branch,
            "component": row["component"],
            "run_pair": run_pair,
            "spatial_correlation": row["spatial_correlation"],
            "thresholded_dice": row["thresholded_dice"],
            "connectivity_reliability": row["connectivity_reliability"],
            "status": "PASS",
            "missing_reason": "",
        }
        for row in metrics
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_tsv(
        output_path,
        rows,
        [
            "subject_id",
            "branch",
            "component",
            "run_pair",
            "spatial_correlation",
            "thresholded_dice",
            "connectivity_reliability",
            "status",
            "missing_reason",
        ],
    )
    return {
        "status": "PASS",
        "output": str(output_path.resolve()),
        "row_count": len(rows),
        "branch": branch,
        "run_pair": run_pair,
        "synthetic": bool(synthetic),
    }


def evaluate_pair_files(
    h0_path: Path,
    d0_path: Path,
    templates_path: Path,
    fd_path: Path,
    gm_path: Path,
    wm_path: Path,
    csf_path: Path,
    brain_mask_path: Path,
    registration_reference_path: Path,
    h0_resampling_audit_path: Path,
    d0_resampling_audit_path: Path,
    h0_world_matrices_dir: Path,
    d0_world_matrices_dir: Path,
    output_dir: Path,
    *,
    subject_id: str,
    run: str,
    synthetic: bool = False,
) -> dict[str, Any]:
    if not synthetic and os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE:
        raise GateJError(
            "Real-data Gate J execution is not authorized. Set "
            f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only after explicit approval."
        )
    h0_image = nib.load(h0_path)
    d0_image = nib.load(d0_path)
    _validate_pair_geometry(h0_image, d0_image)
    h0_codes = tuple(str(value) for value in nib.aff2axcodes(h0_image.affine))
    d0_codes = tuple(str(value) for value in nib.aff2axcodes(d0_image.affine))
    h0_determinant = float(np.linalg.det(h0_image.affine[:3, :3]))
    d0_determinant = float(np.linalg.det(d0_image.affine[:3, :3]))
    lr_flip = h0_codes != d0_codes or np.sign(h0_determinant) != np.sign(
        d0_determinant
    )
    geometry_qc = {
        "status": "FAIL" if lr_flip else "PASS",
        "h0_axis_codes": list(h0_codes),
        "d0_axis_codes": list(d0_codes),
        "h0_affine_determinant": h0_determinant,
        "d0_affine_determinant": d0_determinant,
        "lr_flip_detected": bool(lr_flip),
        "shape_match": h0_image.shape == d0_image.shape,
        "affine_match": bool(
            np.allclose(h0_image.affine, d0_image.affine, atol=1e-6, rtol=0.0)
        ),
    }
    resampling_audit = validate_resampling_audit_pair(
        h0_resampling_audit_path,
        d0_resampling_audit_path,
    )
    if resampling_audit["status"] != "PASS":
        raise GateJError(
            f"Gate I resampling audits do not match: {resampling_audit['errors']}"
        )
    spatial_shape = tuple(int(value) for value in h0_image.shape[:3])
    h0 = np.moveaxis(np.asarray(h0_image.dataobj, dtype=np.float32), -1, 0)
    d0 = np.moveaxis(np.asarray(d0_image.dataobj, dtype=np.float32), -1, 0)
    templates = _load_templates(templates_path, spatial_shape)
    gm = _load_3d(gm_path, spatial_shape, "GM probability")
    wm = _load_3d(wm_path, spatial_shape, "WM probability")
    csf = _load_3d(csf_path, spatial_shape, "CSF probability")
    mask = _load_3d(brain_mask_path, spatial_shape, "brain mask") > 0
    registration_reference = _load_3d(
        registration_reference_path,
        spatial_shape,
        "registration reference",
    )
    fd = np.loadtxt(fd_path, dtype=np.float64).reshape(-1)
    motion_config = load_configuration()["motion"]
    branch_motion = {
        "H0": branch_motion_summary(
            _load_world_matrices(h0_world_matrices_dir, h0.shape[0]),
            power_radius_mm=float(motion_config["power_fd_head_radius_mm"]),
            jenkinson_radius_mm=float(motion_config["jenkinson_fd_head_radius_mm"]),
        ),
        "D0": branch_motion_summary(
            _load_world_matrices(d0_world_matrices_dir, d0.shape[0]),
            power_radius_mm=float(motion_config["power_fd_head_radius_mm"]),
            jenkinson_radius_mm=float(motion_config["jenkinson_fd_head_radius_mm"]),
        ),
    }
    result = evaluate_pair_arrays(
        h0,
        d0,
        templates,
        fd,
        gm,
        wm,
        csf,
        mask,
        registration_reference,
        voxel_sizes_mm=tuple(float(value) for value in h0_image.header.get_zooms()[:3]),
        subject_id=subject_id,
        run=run,
    )
    return write_evaluation(
        output_dir,
        result,
        subject_id=subject_id,
        run=run,
        synthetic=synthetic,
        reference_fd=fd,
        branch_motion=branch_motion,
        resampling_audit=resampling_audit,
        geometry_qc=geometry_qc,
    )


def _synthetic_inputs(root: Path) -> dict[str, Path]:
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    shape = (13, 15, 17)
    frames = 100
    grid = np.indices(shape, dtype=np.float64)
    center = np.array([(value - 1) / 2 for value in shape], dtype=np.float64)
    radius = np.sqrt(
        sum(((grid[axis] - center[axis]) / (0.46 * shape[axis])) ** 2 for axis in range(3))
    )
    brain = radius <= 1.0
    gm = (radius <= 0.62).astype(np.float32)
    wm = ((radius > 0.62) & (radius <= 0.78)).astype(np.float32)
    csf = ((radius > 0.78) & brain).astype(np.float32)
    templates = []
    locations = (
        (0.36, 0.48, 0.54),
        (0.62, 0.45, 0.49),
        (0.50, 0.64, 0.58),
    )
    for x, y, z in locations:
        template = np.exp(
            -0.5
            * (
                ((grid[0] - x * shape[0]) / 1.6) ** 2
                + ((grid[1] - y * shape[1]) / 2.0) ** 2
                + ((grid[2] - z * shape[2]) / 2.3) ** 2
            )
        )
        templates.append((template * gm).astype(np.float32))
    template_array = np.stack(templates, axis=0)
    time = np.linspace(0.0, 8.0 * np.pi, frames)
    signals = np.stack(
        [
            np.sin(time),
            np.cos(0.73 * time + 0.2),
            np.sin(0.41 * time - 0.4),
        ],
        axis=1,
    )
    fd = np.abs(np.sin(0.53 * time)) + 0.15 * np.abs(np.cos(1.3 * time))
    fd_centered = fd - np.mean(fd)
    artifact = (
        0.5 * csf + 0.8 * (brain & ~binary_erosion_local(brain))
    ).astype(np.float32)
    rng = np.random.default_rng(20260619)
    clean = 100.0 * brain[None, ...].astype(np.float32)
    clean = np.repeat(clean, frames, axis=0)
    for component in range(template_array.shape[0]):
        clean += (
            3.0
            * signals[:, component, None, None, None]
            * template_array[component][None, ...]
        ).astype(np.float32)
    noise = rng.normal(0.0, 0.8, size=clean.shape).astype(np.float32) * brain[None, ...]
    motion_pattern = artifact + 0.8 * template_array[0]
    h0 = clean + noise + 1.1 * fd_centered[:, None, None, None] * motion_pattern[None, ...]
    d0 = clean + noise + 0.15 * fd_centered[:, None, None, None] * motion_pattern[None, ...]

    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    paths = {
        "h0": inputs / "H0.nii.gz",
        "d0": inputs / "D0.nii.gz",
        "templates": inputs / "templates.nii.gz",
        "gm": inputs / "gm.nii.gz",
        "wm": inputs / "wm.nii.gz",
        "csf": inputs / "csf.nii.gz",
        "brain": inputs / "brain.nii.gz",
        "registration_reference": inputs / "registration_reference.nii.gz",
        "fd": inputs / "fd.txt",
        "h0_resampling_audit": inputs / "H0_resampling_audit.json",
        "d0_resampling_audit": inputs / "D0_resampling_audit.json",
        "h0_world_matrices": inputs / "H0_world_matrices",
        "d0_world_matrices": inputs / "D0_world_matrices",
    }
    for key, data in (
        ("h0", np.moveaxis(h0, 0, -1)),
        ("d0", np.moveaxis(d0, 0, -1)),
        ("templates", np.moveaxis(template_array, 0, -1)),
        ("gm", gm),
        ("wm", wm),
        ("csf", csf),
        ("brain", brain.astype(np.uint8)),
        ("registration_reference", np.mean(clean, axis=0)),
    ):
        image = nib.Nifti1Image(np.asarray(data), affine)
        if key in {"h0", "d0"}:
            image.header.set_zooms((2.0, 2.0, 2.0, 0.72))
        image.set_qform(affine, code=1)
        image.set_sform(affine, code=1)
        nib.save(image, paths[key])
    np.savetxt(paths["fd"], fd, fmt="%.17g")
    audit = {
        "operation_count_per_frame": 1,
        "interpolation": "FSL applywarp spline",
        "wb_resample": False,
        "input_is_original_raw_series": True,
        "temporary_gate_e_series_used": False,
        "gradient_distortion_mode": "NONE / zero relative warp",
        "transform_order": [
            "zero no-GDC relative warp",
            "per-frame FLIRT motion matrix",
            "EPI-distortion/EPI-to-T1w warp",
            "T1w-to-standard warp",
        ],
        "installed_one_step_script_sha256": (
            "5916767340958dead222101466a5207437ff08cddab3b3e318d5c9cf75590066"
        ),
    }
    write_json(paths["h0_resampling_audit"], audit)
    write_json(paths["d0_resampling_audit"], audit)
    for branch in ("h0", "d0"):
        directory = paths[f"{branch}_world_matrices"]
        directory.mkdir()
        for index in range(frames):
            matrix = np.eye(4, dtype=np.float64)
            scale = 0.03 if branch == "h0" else 0.02
            matrix[0, 3] = scale * np.sin(index / 9.0)
            matrix[1, 3] = scale * np.cos(index / 13.0)
            np.savetxt(directory / f"MAT_{index:04d}", matrix, fmt="%.17g")
    return paths


def binary_erosion_local(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion

    return binary_erosion(mask, iterations=1, border_value=0)


def synthetic_smoke(root: Path = SYNTHETIC_ROOT) -> dict[str, Any]:
    if root.exists():
        raise GateJError(f"Synthetic Gate J root already exists: {root}")
    root.mkdir(parents=True)
    paths = _synthetic_inputs(root)
    validation = evaluate_pair_files(
        paths["h0"],
        paths["d0"],
        paths["templates"],
        paths["fd"],
        paths["gm"],
        paths["wm"],
        paths["csf"],
        paths["brain"],
        paths["registration_reference"],
        paths["h0_resampling_audit"],
        paths["d0_resampling_audit"],
        paths["h0_world_matrices"],
        paths["d0_world_matrices"],
        root / "outputs",
        subject_id="synthetic",
        run="synthetic_rest",
        synthetic=True,
    )
    guardrails = json.loads((root / "outputs/guardrails.json").read_text())
    summaries = list(
        csv.DictReader(
            (root / "outputs/subject_summary.tsv").open(encoding="utf-8"),
            delimiter="\t",
        )
    )
    by_branch = {row["branch"]: row for row in summaries}
    if float(by_branch["D0"]["contamination_score"]) >= float(
        by_branch["H0"]["contamination_score"]
    ):
        raise GateJError("Synthetic D0 contamination score did not improve")
    if guardrails["likely_smoothing_or_signal_loss_false_win"]:
        raise GateJError("Synthetic clean improvement triggered false-win guardrails")
    reproducibility = evaluate_reproducibility_outputs(
        root / "outputs",
        root / "outputs",
        root / "synthetic_reproducibility_metrics.tsv",
        subject_id="synthetic",
        branch="D0",
        run_pair="synthetic_repeat",
        synthetic=True,
    )
    report = {
        "created_at": timestamp(),
        "status": "PASS",
        "root": str(root.resolve()),
        "validation": validation,
        "guardrails": guardrails,
        "h0_contamination_score": float(by_branch["H0"]["contamination_score"]),
        "d0_contamination_score": float(by_branch["D0"]["contamination_score"]),
        "reproducibility": reproducibility,
        "real_data_processing_started": False,
    }
    write_json(root / "synthetic_smoke_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("synthetic-smoke")
    smoke.add_argument("--root", type=Path, default=SYNTHETIC_ROOT)
    validate = subparsers.add_parser("validate-output")
    validate.add_argument("--output-dir", type=Path, required=True)
    reproducibility = subparsers.add_parser("evaluate-reproducibility")
    reproducibility.add_argument("--first-output", type=Path, required=True)
    reproducibility.add_argument("--second-output", type=Path, required=True)
    reproducibility.add_argument("--output", type=Path, required=True)
    reproducibility.add_argument("--subject-id", required=True)
    reproducibility.add_argument("--branch", choices=BRANCHES, required=True)
    reproducibility.add_argument("--run-pair", required=True)
    evaluate = subparsers.add_parser("evaluate-pair")
    evaluate.add_argument("--h0", type=Path, required=True)
    evaluate.add_argument("--d0", type=Path, required=True)
    evaluate.add_argument("--templates", type=Path, required=True)
    evaluate.add_argument("--fd", type=Path, required=True)
    evaluate.add_argument("--gm", type=Path, required=True)
    evaluate.add_argument("--wm", type=Path, required=True)
    evaluate.add_argument("--csf", type=Path, required=True)
    evaluate.add_argument("--brain-mask", type=Path, required=True)
    evaluate.add_argument("--registration-reference", type=Path, required=True)
    evaluate.add_argument("--h0-resampling-audit", type=Path, required=True)
    evaluate.add_argument("--d0-resampling-audit", type=Path, required=True)
    evaluate.add_argument("--h0-world-matrices", type=Path, required=True)
    evaluate.add_argument("--d0-world-matrices", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--subject-id", required=True)
    evaluate.add_argument("--run", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "synthetic-smoke":
            result = synthetic_smoke(args.root)
        elif args.command == "validate-output":
            result = validate_outputs(args.output_dir)
        elif args.command == "evaluate-reproducibility":
            result = evaluate_reproducibility_outputs(
                args.first_output,
                args.second_output,
                args.output,
                subject_id=args.subject_id,
                branch=args.branch,
                run_pair=args.run_pair,
                synthetic=False,
            )
        else:
            result = evaluate_pair_files(
                args.h0,
                args.d0,
                args.templates,
                args.fd,
                args.gm,
                args.wm,
                args.csf,
                args.brain_mask,
                args.registration_reference,
                args.h0_resampling_audit,
                args.d0_resampling_audit,
                args.h0_world_matrices,
                args.d0_world_matrices,
                args.output_dir,
                subject_id=args.subject_id,
                run=args.run,
                synthetic=False,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    except (GateJError, MetricError) as exc:
        print(f"Gate J error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
