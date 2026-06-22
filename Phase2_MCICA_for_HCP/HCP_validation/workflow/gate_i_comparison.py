#!/usr/bin/env python3
"""Gate I isolated H0/D0 harness and one-final-resampling validator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml

from dynamic_adaptive_mcica.nifti_adapter import sha256_file, write_json


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
DATA_ROOT = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
CONFIG_PATH = PROJECT_ROOT / "HCP_validation/config/comparison/gate_i_no_gdc_nonparity.yaml"
MANIFEST_PATH = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
RUNNER_PATH = PROJECT_ROOT / "HCP_validation/bin/run_gate_i_one_step_container.sh"
SIF = PROJECT_ROOT / "HCP_validation/containers/qunex_suite-1.4.3.sif"
OUTPUT_ROOT = PROJECT_ROOT / "HCP_validation/outputs/comparison_no_gdc_nonparity"
SYNTHETIC_ROOT = PROJECT_ROOT / "HCP_validation/tmp/gate_i_synthetic_smoke"
ONE_STEP_SHA256 = "5916767340958dead222101466a5207437ff08cddab3b3e318d5c9cf75590066"
SIF_SHA256 = "af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34"
AUTHORIZATION_VARIABLE = "GATE_I_REAL_DATA_AUTHORIZED"
AUTHORIZATION_VALUE = "YES"
WORKFLOW_VERSION = "1.0.0"
BRANCHES = ("H0", "D0")


class GateIError(RuntimeError):
    """Gate I fail-closed validation or execution error."""


@dataclass(frozen=True)
class BranchSpec:
    branch: str
    workdir: str
    input_fmri: str
    t1_image: str
    final_resolution: float
    fmri_folder: str
    fmri2struct: str
    struct2std: str
    output_warp: str
    output_inverse_warp: str
    motion_dir: str
    motion_prefix: str
    output_fmri: str
    brain_mask_no_ext: str
    bias_field: str
    zero_gdc_warp: str
    scout: str
    scout_gdc: str
    output_scout: str
    output_jacobian: str
    expected_frames: int


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def load_configuration(path: Path = CONFIG_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("gate") != "I":
        raise GateIError(f"Invalid Gate I configuration: {path}")
    if payload["analysis"]["GradientDistortionCoeffs"] != "NONE":
        raise GateIError("Gate I development configuration must be explicit no-GDC")
    resampling = payload["resampling"]
    if resampling["use_workbench_resample"] is not False:
        raise GateIError("Frozen historical Gate I path requires wb-resample=FALSE")
    if resampling["interpolation"] != "FSL applywarp spline":
        raise GateIError("Gate I interpolation must remain FSL applywarp spline")
    if resampling["scientific_resampling_operations_per_frame"] != 1:
        raise GateIError("Gate I must perform exactly one scientific resampling per frame")
    return payload


def canonical_sha256(payload: Any) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def discover_units(manifest_path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8"), delimiter="\t"))
    if len(rows) != 8:
        raise GateIError(f"Expected exactly eight run units, found {len(rows)}")
    if len({(row["subject_id"], row["run"]) for row in rows}) != 8:
        raise GateIError("Duplicate subject/run unit in Gate I manifest")
    return rows


def planned_motion_directories(row: dict[str, str]) -> dict[str, str]:
    subject = row["subject_id"]
    run = row["run"]
    return {
        "H0": str(
            PROJECT_ROOT
            / "HCP_validation/outputs"
            / "historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity"
            / f"sub-{subject}"
            / run
            / "motion/matrices"
        ),
        "D0": str(
            PROJECT_ROOT
            / "HCP_validation/outputs"
            / "dynamic_adaptive_mcica_no_gdc_nonparity"
            / f"sub-{subject}"
            / run
            / "gate_g/flirt_matrices"
        ),
    }


def dry_run_all(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    config = load_configuration()
    records: list[dict[str, Any]] = []
    for row in discover_units(manifest_path):
        motions = planned_motion_directories(row)
        records.append(
            {
                "subject_id": row["subject_id"],
                "run": row["run"],
                "raw_fmri": row["raw_fmri"],
                "run_specific_sbref": row["sbref"],
                "branches": {
                    branch: {
                        "motion_dir": motions[branch],
                        "output_dir": str(
                            OUTPUT_ROOT
                            / f"sub-{row['subject_id']}"
                            / row["run"]
                            / branch
                        ),
                    }
                    for branch in BRANCHES
                },
                "invariants": config["invariants"],
                "resampling": config["resampling"],
                "processing_started": False,
            }
        )
    return {
        "created_at": timestamp(),
        "status": "PASS" if len(records) == 8 else "FAIL",
        "run_count": len(records),
        "records": records,
        "processing_started": False,
        "real_data_smoke": "NOT YET AUTHORIZED",
        "full_eight_run_comparison": "NOT AUTHORIZED",
    }


def nonmotion_contract(spec: BranchSpec) -> dict[str, Any]:
    record = asdict(spec)
    for field in (
        "branch",
        "workdir",
        "fmri_folder",
        "output_warp",
        "output_inverse_warp",
        "motion_dir",
        "output_fmri",
        "output_scout",
        "output_jacobian",
    ):
        record.pop(field)
    return record


def validate_branch_pair(h0: BranchSpec, d0: BranchSpec) -> dict[str, Any]:
    errors: list[str] = []
    if h0.branch != "H0" or d0.branch != "D0":
        errors.append("branch labels must be H0 and D0")
    if nonmotion_contract(h0) != nonmotion_contract(d0):
        errors.append("H0 and D0 non-motion contracts differ")
    if Path(h0.motion_dir).resolve() == Path(d0.motion_dir).resolve():
        errors.append("H0 and D0 motion directories must be isolated")
    if Path(h0.output_fmri).resolve() == Path(d0.output_fmri).resolve():
        errors.append("H0 and D0 output paths collide")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "nonmotion_contract_sha256": canonical_sha256(nonmotion_contract(h0)),
    }


def _container_command(spec: BranchSpec) -> list[str]:
    return [
        "apptainer",
        "exec",
        "--cleanenv",
        "--bind",
        f"{PROJECT_ROOT}:{PROJECT_ROOT}",
        "--bind",
        f"{DATA_ROOT}:{DATA_ROOT}",
        "--env",
        "HCPPIPEDIR=/opt/HCP/HCPpipelines",
        "--env",
        "HCPPIPEDIR_Global=/opt/HCP/HCPpipelines/global/scripts",
        "--env",
        "FSLDIR=/opt/fsl/fsl",
        "--env",
        (
            "PATH=/opt/fsl/fsl/bin:/opt/HCP/HCPpipelines/global/scripts:"
            "/opt/HCP/HCPpipelines/fMRIVolume/scripts:/usr/local/bin:/usr/bin:/bin"
        ),
        str(SIF),
        str(RUNNER_PATH),
        spec.workdir,
        spec.input_fmri,
        spec.t1_image,
        str(spec.final_resolution),
        spec.fmri_folder,
        spec.fmri2struct,
        spec.struct2std,
        spec.output_warp,
        spec.output_inverse_warp,
        spec.motion_dir,
        spec.motion_prefix,
        spec.output_fmri,
        spec.brain_mask_no_ext,
        spec.bias_field,
        spec.zero_gdc_warp,
        spec.scout,
        spec.scout_gdc,
        spec.output_scout,
        spec.output_jacobian,
        str(spec.expected_frames),
    ]


def _completion_contract(spec: BranchSpec) -> dict[str, Any]:
    input_paths = [
        Path(spec.input_fmri),
        Path(spec.t1_image),
        Path(spec.fmri2struct),
        Path(spec.struct2std),
        Path(f"{spec.brain_mask_no_ext}.nii.gz"),
        Path(spec.bias_field),
        Path(spec.zero_gdc_warp),
        Path(spec.scout),
        Path(spec.scout_gdc),
    ]
    matrices = sorted(Path(spec.motion_dir).glob(f"{spec.motion_prefix}[0-9][0-9][0-9][0-9]"))
    return {
        "branch": spec.branch,
        "spec": asdict(spec),
        "config_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "sif_sha256": sha256_file(SIF),
        "inputs": {str(path.resolve()): sha256_file(path) for path in input_paths},
        "motion_matrices": {
            str(path.resolve()): sha256_file(path)
            for path in matrices
        },
    }


def _output_image_path(spec: BranchSpec) -> Path:
    path = Path(spec.output_fmri)
    return path if path.name.endswith(".nii.gz") else Path(f"{path}.nii.gz")


def validate_branch_output(spec: BranchSpec) -> dict[str, Any]:
    errors: list[str] = []
    output = _output_image_path(spec)
    coverage = Path(f"{spec.output_fmri}_mask.nii.gz")
    for label, path in (
        ("resampled fMRI", output),
        ("common coverage mask", coverage),
        ("exact command", Path(spec.workdir) / "exact_command.sh"),
        ("runtime versions", Path(spec.workdir) / "runtime_versions.txt"),
    ):
        if not path.is_file() or path.stat().st_size <= 0:
            errors.append(f"missing or empty {label}: {path}")
    shape: list[int] | None = None
    tr: float | None = None
    if output.is_file():
        try:
            image = nib.load(output)
            shape = list(image.shape)
            if len(image.shape) != 4 or int(image.shape[3]) != spec.expected_frames:
                errors.append(
                    f"resampled output shape {image.shape} does not contain "
                    f"{spec.expected_frames} frames"
                )
            tr = float(image.header.get_zooms()[3])
            source_tr = float(nib.load(spec.input_fmri).header.get_zooms()[3])
            if not np.isclose(tr, source_tr, atol=1e-6, rtol=0.0):
                errors.append(f"resampled TR {tr} != source TR {source_tr}")
            if not np.all(np.isfinite(image.affine)):
                errors.append("resampled output has a non-finite affine")
        except Exception as exc:
            errors.append(f"cannot read resampled output: {exc}")
    if coverage.is_file():
        try:
            mask = nib.load(coverage)
            if len(mask.shape) != 3:
                errors.append(f"coverage mask is not 3D: {mask.shape}")
            values = np.asarray(mask.dataobj)
            if not np.all(np.isfinite(values)):
                errors.append("coverage mask contains NaN or infinity")
        except Exception as exc:
            errors.append(f"cannot read coverage mask: {exc}")
    return {
        "validated_at": timestamp(),
        "branch": spec.branch,
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "output_fmri": str(output),
        "coverage_mask": str(coverage),
        "shape": shape,
        "tr": tr,
    }


def run_branch(
    spec: BranchSpec,
    *,
    synthetic: bool,
    allow_resume: bool = True,
) -> dict[str, Any]:
    if not synthetic and os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE:
        raise GateIError(
            "Real-data Gate I execution is not authorized. Set "
            f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only after explicit approval."
        )
    completion_path = Path(spec.workdir).parent / "completion.json"
    contract = _completion_contract(spec)
    contract_hash = canonical_sha256(contract)
    if completion_path.is_file():
        existing = json.loads(completion_path.read_text(encoding="utf-8"))
        if allow_resume and existing.get("contract_sha256") == contract_hash:
            validation = validate_branch_output(spec)
            if validation["status"] == "PASS":
                return {
                    "status": "PASS",
                    "resume": "SKIPPED_VALID_COMPLETE_OUTPUT",
                    "contract_sha256": contract_hash,
                    "validation": validation,
                }
        raise GateIError(
            f"Existing branch output is incomplete or contract-mismatched: {completion_path.parent}"
        )
    if Path(spec.workdir).parent.exists():
        raise GateIError(
            f"Branch output path already exists without valid completion: {Path(spec.workdir).parent}"
        )
    Path(spec.workdir).parent.mkdir(parents=True)
    command = _container_command(spec)
    started = time.perf_counter()
    process = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    runtime = time.perf_counter() - started
    log_path = Path(spec.workdir).parent / "container.log"
    log_path.write_text(process.stdout, encoding="utf-8")
    if process.returncode != 0:
        failure = {
            "status": "FAIL",
            "exit_status": process.returncode,
            "runtime_seconds": runtime,
            "command": command,
            "contract_sha256": contract_hash,
            "log": str(log_path),
        }
        write_json(Path(spec.workdir).parent / "failure.json", failure)
        raise GateIError(
            f"{spec.branch} one-step resampling failed with exit {process.returncode}"
        )
    validation = validate_branch_output(spec)
    if validation["status"] != "PASS":
        write_json(Path(spec.workdir).parent / "failure.json", validation)
        raise GateIError(f"{spec.branch} output validation failed: {validation['errors']}")
    audit = {
        "schema_version": 1,
        "branch": spec.branch,
        "operation_count_per_frame": 1,
        "interpolation": "FSL applywarp spline",
        "wb_resample": False,
        "input_is_original_raw_series": True,
        "temporary_gate_e_series_used": False,
        "gradient_distortion_mode": "NONE / zero relative warp",
        "motion_matrix_source": spec.motion_dir,
        "transform_order": [
            "zero no-GDC relative warp",
            "per-frame FLIRT motion matrix",
            "EPI-distortion/EPI-to-T1w warp",
            "T1w-to-standard warp",
        ],
        "target_grid_reference": validation["output_fmri"],
        "installed_one_step_script_sha256": ONE_STEP_SHA256,
    }
    write_json(Path(spec.workdir).parent / "resampling_audit.json", audit)
    provenance = {
        "schema_version": 1,
        "gate": "I",
        "created_at": timestamp(),
        "workflow_version": WORKFLOW_VERSION,
        "branch": spec.branch,
        "synthetic": synthetic,
        "contract": contract,
        "contract_sha256": contract_hash,
        "command": command,
        "exit_status": process.returncode,
        "runtime_seconds": runtime,
        "validation": validation,
        "resampling_audit": audit,
        "config_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "workflow_sha256": sha256_file(Path(__file__).resolve()),
        "sif_sha256": sha256_file(SIF),
    }
    write_json(Path(spec.workdir).parent / "provenance.json", provenance)
    completion = {
        "status": "PASS",
        "completed_at": timestamp(),
        "contract_sha256": contract_hash,
        "provenance_sha256": sha256_file(Path(spec.workdir).parent / "provenance.json"),
        "resampling_audit_sha256": sha256_file(
            Path(spec.workdir).parent / "resampling_audit.json"
        ),
    }
    write_json(completion_path, completion)
    return {
        "status": "PASS",
        "resume": "EXECUTED",
        "contract_sha256": contract_hash,
        "validation": validation,
        "runtime_seconds": runtime,
    }


def compare_branch_outputs(h0: BranchSpec, d0: BranchSpec) -> dict[str, Any]:
    pair = validate_branch_pair(h0, d0)
    errors = list(pair["errors"])
    h0_validation = validate_branch_output(h0)
    d0_validation = validate_branch_output(d0)
    if h0_validation["status"] != "PASS":
        errors.extend(f"H0: {item}" for item in h0_validation["errors"])
    if d0_validation["status"] != "PASS":
        errors.extend(f"D0: {item}" for item in d0_validation["errors"])
    maximum: float | None = None
    if not errors:
        h0_image = nib.load(_output_image_path(h0))
        d0_image = nib.load(_output_image_path(d0))
        if h0_image.shape != d0_image.shape:
            errors.append(f"branch output shapes differ: {h0_image.shape} != {d0_image.shape}")
        elif not np.allclose(h0_image.affine, d0_image.affine, atol=1e-7, rtol=0.0):
            errors.append("branch output affines differ")
        else:
            h0_data = np.asarray(h0_image.dataobj, dtype=np.float64)
            d0_data = np.asarray(d0_image.dataobj, dtype=np.float64)
            maximum = float(np.max(np.abs(h0_data - d0_data)))
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "nonmotion_contract_sha256": pair["nonmotion_contract_sha256"],
        "max_abs_branch_difference": maximum,
        "h0_validation": h0_validation,
        "d0_validation": d0_validation,
    }


def load_pair_spec(path: Path) -> tuple[BranchSpec, BranchSpec]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise GateIError(f"Cannot read Gate I pair spec {path}: {exc}") from exc
    if set(payload) != {"H0", "D0"}:
        raise GateIError("Gate I pair spec must contain exactly H0 and D0")
    try:
        h0 = BranchSpec(**payload["H0"])
        d0 = BranchSpec(**payload["D0"])
    except (TypeError, KeyError) as exc:
        raise GateIError(f"Invalid Gate I pair spec fields: {exc}") from exc
    pair = validate_branch_pair(h0, d0)
    if pair["status"] != "PASS":
        raise GateIError(f"Gate I pair spec violates invariants: {pair['errors']}")
    return h0, d0


def execute_pair_spec(path: Path, *, synthetic: bool = False) -> dict[str, Any]:
    h0, d0 = load_pair_spec(path)
    h0_result = run_branch(h0, synthetic=synthetic)
    d0_result = run_branch(d0, synthetic=synthetic)
    comparison = compare_branch_outputs(h0, d0)
    if comparison["status"] != "PASS":
        raise GateIError(f"Gate I branch comparison failed: {comparison['errors']}")
    result = {
        "created_at": timestamp(),
        "status": "PASS",
        "pair_spec": str(path.resolve()),
        "pair_spec_sha256": sha256_file(path),
        "h0": h0_result,
        "d0": d0_result,
        "comparison": comparison,
        "synthetic": bool(synthetic),
    }
    result_path = Path(h0.workdir).parent.parent / "pair_completion.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(result_path, result)
    return result


def validate_pair_spec_outputs(path: Path) -> dict[str, Any]:
    h0, d0 = load_pair_spec(path)
    comparison = compare_branch_outputs(h0, d0)
    return {
        "created_at": timestamp(),
        "status": comparison["status"],
        "pair_spec": str(path.resolve()),
        "pair_spec_sha256": sha256_file(path),
        "comparison": comparison,
        "processing_started": False,
    }


def _save_nifti(path: Path, data: np.ndarray, affine: np.ndarray, tr: float | None = None) -> None:
    image = nib.Nifti1Image(np.asarray(data), affine)
    if data.ndim == 4 and tr is not None:
        image.header.set_zooms(
            tuple(float(value) for value in nib.affines.voxel_sizes(affine)) + (tr,)
        )
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, path)


def _synthetic_phantom(shape: tuple[int, int, int]) -> np.ndarray:
    grid = np.indices(shape, dtype=np.float64)
    return (
        np.exp(
            -0.5
            * (
                ((grid[0] - 3.0) / 1.4) ** 2
                + ((grid[1] - 5.0) / 2.0) ** 2
                + ((grid[2] - 6.0) / 2.5) ** 2
            )
        )
        + 0.4
        * np.exp(
            -0.5
            * (
                ((grid[0] - 6.0) / 1.0) ** 2
                + ((grid[1] - 3.0) / 1.3) ** 2
                + ((grid[2] - 3.0) / 1.1) ** 2
            )
        )
    ).astype(np.float32)


def _prepare_synthetic_fixture(root: Path) -> tuple[BranchSpec, BranchSpec]:
    if root.exists():
        raise GateIError(f"Synthetic Gate I root already exists: {root}")
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    shape = (9, 10, 11)
    frames = 5
    tr = 0.72
    affine = np.diag([-2.2, 2.2, 2.2, 1.0])
    reference = _synthetic_phantom(shape)
    series = np.stack(
        [reference * (1.0 + 0.01 * index) for index in range(frames)],
        axis=-1,
    )
    raw = inputs / "raw.nii.gz"
    t1 = inputs / "t1.nii.gz"
    scout = inputs / "scout.nii.gz"
    brain_mask = inputs / "brainmask"
    bias = inputs / "bias.nii.gz"
    zero_gdc = inputs / "zero_gdc_warp.nii.gz"
    fmri2struct = inputs / "fmri2struct.nii.gz"
    struct2std = inputs / "struct2std.nii.gz"
    _save_nifti(raw, series, affine, tr=tr)
    _save_nifti(t1, reference, affine)
    _save_nifti(scout, reference, affine)
    _save_nifti(Path(f"{brain_mask}.nii.gz"), np.ones(shape, dtype=np.uint8), affine)
    _save_nifti(bias, np.ones(shape, dtype=np.float32), affine)
    zero_warp = np.zeros(shape + (3,), dtype=np.float32)
    for path in (zero_gdc, fmri2struct, struct2std):
        _save_nifti(path, zero_warp, affine)

    branch_specs: dict[str, BranchSpec] = {}
    for branch in BRANCHES:
        branch_root = root / branch
        motion_dir = branch_root / "motion"
        motion_dir.mkdir(parents=True)
        result_root = branch_root / "result"
        for index in range(frames):
            np.savetxt(motion_dir / f"MAT_{index:04d}", np.eye(4), fmt="%.17g")
        branch_specs[branch] = BranchSpec(
            branch=branch,
            workdir=str(result_root / "work"),
            input_fmri=str(raw),
            t1_image=str(t1),
            final_resolution=2.2,
            fmri_folder=str(result_root / "fmri"),
            fmri2struct=str(fmri2struct),
            struct2std=str(struct2std),
            output_warp=str(result_root / "xfms/fmri2standard"),
            output_inverse_warp=str(result_root / "xfms/standard2fmri"),
            motion_dir=str(motion_dir),
            motion_prefix="MAT_",
            output_fmri=str(result_root / "output/resampled"),
            brain_mask_no_ext=str(brain_mask),
            bias_field=str(bias),
            zero_gdc_warp=str(zero_gdc),
            scout=str(scout),
            scout_gdc=str(scout),
            output_scout=str(result_root / "output/scout"),
            output_jacobian=str(result_root / "output/jacobian"),
            expected_frames=frames,
        )
    return branch_specs["H0"], branch_specs["D0"]


def synthetic_smoke(root: Path = SYNTHETIC_ROOT) -> dict[str, Any]:
    h0, d0 = _prepare_synthetic_fixture(root)
    pair = validate_branch_pair(h0, d0)
    if pair["status"] != "PASS":
        raise GateIError(f"Synthetic branch pair is invalid: {pair['errors']}")
    h0_result = run_branch(h0, synthetic=True)
    d0_result = run_branch(d0, synthetic=True)
    comparison = compare_branch_outputs(h0, d0)
    if comparison["status"] != "PASS":
        raise GateIError(f"Synthetic branch comparison failed: {comparison['errors']}")
    if comparison["max_abs_branch_difference"] != 0.0:
        raise GateIError(
            "H0/D0 outputs differ despite identical synthetic motion matrices"
        )
    resume_h0 = run_branch(h0, synthetic=True, allow_resume=True)
    resume_d0 = run_branch(d0, synthetic=True, allow_resume=True)
    report = {
        "created_at": timestamp(),
        "status": "PASS",
        "root": str(root.resolve()),
        "pair_contract": pair,
        "h0": h0_result,
        "d0": d0_result,
        "comparison": comparison,
        "resume": {"H0": resume_h0, "D0": resume_d0},
        "real_data_processing_started": False,
        "slurm_submitted": False,
    }
    write_json(root / "synthetic_smoke_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("dry-run-all")
    smoke = subparsers.add_parser("synthetic-smoke")
    smoke.add_argument("--root", type=Path, default=SYNTHETIC_ROOT)
    execute_pair = subparsers.add_parser("execute-pair-spec")
    execute_pair.add_argument("--spec", type=Path, required=True)
    validate_pair = subparsers.add_parser("validate-pair-spec")
    validate_pair.add_argument("--spec", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "dry-run-all":
            result = dry_run_all()
        elif args.command == "synthetic-smoke":
            result = synthetic_smoke(args.root)
        elif args.command == "validate-pair-spec":
            result = validate_pair_spec_outputs(args.spec)
        else:
            result = execute_pair_spec(args.spec, synthetic=False)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    except GateIError as exc:
        print(f"Gate I error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
