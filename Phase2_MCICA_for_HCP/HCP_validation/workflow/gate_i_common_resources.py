#!/usr/bin/env python3
"""Build shared no-GDC TOPUP/EPI-to-T1w resources for Gate I.

This stage estimates no motion and resamples no scientific fMRI time series.
Its outputs are consumed unchanged by both H0 and D0.
"""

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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
DATA_ROOT = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
MANIFEST_PATH = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
CONFIG_PATH = PROJECT_ROOT / (
    "HCP_validation/config/comparison/gate_i_common_no_gdc_resources.yaml"
)
RUNNER_PATH = PROJECT_ROOT / "HCP_validation/bin/run_gate_i_common_resources_container.sh"
SIF = PROJECT_ROOT / "HCP_validation/containers/qunex_suite-1.4.3.sif"
LICENSE = DATA_ROOT / "resources/licenses/freesurfer/license.txt"
OUTPUT_ROOT = PROJECT_ROOT / "HCP_validation/outputs/common_no_gdc_nonparity"
AUTHORIZATION_VARIABLE = "GATE_I_COMMON_REAL_DATA_AUTHORIZED"
AUTHORIZATION_VALUE = "YES"
SIF_SHA256 = "af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34"


class CommonResourceError(RuntimeError):
    """Fail-closed common-resource preparation error."""


@dataclass(frozen=True)
class RunInput:
    subject_id: str
    motion_group: str
    run: str
    phase_encoding: str
    raw_fmri: str
    sbref: str
    spin_echo_lr: str
    spin_echo_rl: str
    expected_frames: int
    expected_tr: float


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def load_configuration() -> dict[str, Any]:
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("component") != "common_nonmotion_resources":
        raise CommonResourceError(f"Invalid common-resource configuration: {CONFIG_PATH}")
    if payload["analysis"]["GradientDistortionCoeffs"] != "NONE":
        raise CommonResourceError("Common-resource configuration must remain explicit no-GDC")
    return payload


def discover_units(manifest_path: Path = MANIFEST_PATH) -> list[RunInput]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8"), delimiter="\t"))
    units = [
        RunInput(
            subject_id=row["subject_id"],
            motion_group=row["motion_group"],
            run=row["run"],
            phase_encoding=row["phase_encoding"],
            raw_fmri=row["raw_fmri"],
            sbref=row["sbref"],
            spin_echo_lr=row["spin_echo_lr"],
            spin_echo_rl=row["spin_echo_rl"],
            expected_frames=int(row["expected_frames"]),
            expected_tr=float(row["expected_tr"]),
        )
        for row in rows
    ]
    if len(units) != 8 or len({(unit.subject_id, unit.run) for unit in units}) != 8:
        raise CommonResourceError("Expected exactly eight unique selected run units")
    return units


def unit_by_key(subject_id: str, run: str) -> RunInput:
    matches = [
        unit
        for unit in discover_units()
        if unit.subject_id == subject_id and unit.run == run
    ]
    if len(matches) != 1:
        raise CommonResourceError(f"Unknown or duplicate run unit: {subject_id}/{run}")
    return matches[0]


def output_dir(unit: RunInput, root: Path = OUTPUT_ROOT) -> Path:
    return root / f"sub-{unit.subject_id}" / unit.run


def required_inputs(unit: RunInput) -> list[Path]:
    subject_root = DATA_ROOT / "subjects" / unit.subject_id
    return [
        Path(unit.raw_fmri),
        Path(unit.sbref),
        Path(unit.spin_echo_lr),
        Path(unit.spin_echo_rl),
        subject_root / "T1w/T1w_acpc_dc.nii.gz",
        subject_root / "T1w/T1w_acpc_dc_restore.nii.gz",
        subject_root / "T1w/T1w_acpc_dc_restore_brain.nii.gz",
        subject_root / "T1w/BiasField_acpc_dc.nii.gz",
        subject_root / f"T1w/{unit.subject_id}/mri/transforms/eye.dat",
        subject_root / f"T1w/{unit.subject_id}/surf/lh.white.deformed",
        subject_root / f"T1w/{unit.subject_id}/surf/rh.white.deformed",
        subject_root / "MNINonLinear/xfms/acpc_dc2standard.nii.gz",
        subject_root / "MNINonLinear/T1w_restore.nii.gz",
        subject_root / "MNINonLinear/BiasField.nii.gz",
        subject_root / "MNINonLinear/brainmask_fs.nii.gz",
        SIF,
        LICENSE,
        RUNNER_PATH,
    ]


def validate_inputs(unit: RunInput) -> dict[str, Any]:
    errors: list[str] = []
    for path in required_inputs(unit):
        if not path.is_file() or path.stat().st_size <= 0:
            errors.append(f"missing or empty input: {path}")
    if unit.phase_encoding not in {"LR", "RL"}:
        errors.append(f"unsupported phase encoding: {unit.phase_encoding}")
    try:
        raw = nib.load(unit.raw_fmri)
        sbref = nib.load(unit.sbref)
        if raw.shape[:3] != sbref.shape or len(raw.shape) != 4:
            errors.append("raw fMRI and SBRef spatial grids differ")
        if int(raw.shape[3]) != unit.expected_frames:
            errors.append(f"raw frame count {raw.shape[3]} != {unit.expected_frames}")
        if not np.allclose(raw.affine, sbref.affine, atol=1e-5, rtol=0.0):
            errors.append("raw fMRI and SBRef affines differ")
    except Exception as exc:
        errors.append(f"NIfTI validation failed: {exc}")
    return {"status": "PASS" if not errors else "FAIL", "errors": errors}


def contract(unit: RunInput) -> dict[str, Any]:
    subject_root = DATA_ROOT / "subjects" / unit.subject_id
    hashed_inputs = [
        Path(unit.sbref),
        Path(unit.spin_echo_lr),
        Path(unit.spin_echo_rl),
        subject_root / "T1w/T1w_acpc_dc.nii.gz",
        subject_root / "T1w/T1w_acpc_dc_restore.nii.gz",
        subject_root / "T1w/T1w_acpc_dc_restore_brain.nii.gz",
        subject_root / "T1w/BiasField_acpc_dc.nii.gz",
        subject_root / "MNINonLinear/xfms/acpc_dc2standard.nii.gz",
    ]
    raw = Path(unit.raw_fmri)
    return {
        "subject_id": unit.subject_id,
        "run": unit.run,
        "phase_encoding": unit.phase_encoding,
        "analysis": "NO-GDC SENSITIVITY / NON-PARITY",
        "GradientDistortionCoeffs": "NONE",
        "susceptibility_method": "TOPUP",
        "effective_echo_spacing_seconds": 0.00058,
        "bias_correction": "LEGACY",
        "raw_fmri": {
            "path": str(raw.resolve()),
            "size_bytes": raw.stat().st_size,
            "mtime_ns": raw.stat().st_mtime_ns,
        },
        "inputs": {str(path.resolve()): sha256_file(path) for path in hashed_inputs},
        "configuration_sha256": sha256_file(CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "sif_sha256": sha256_file(SIF),
    }


def container_command(unit: RunInput, target: Path) -> list[str]:
    subject_root = DATA_ROOT / "subjects" / unit.subject_id
    return [
        "apptainer",
        "exec",
        "--cleanenv",
        "--bind",
        f"{PROJECT_ROOT}:{PROJECT_ROOT}",
        "--bind",
        f"{DATA_ROOT}:{DATA_ROOT}",
        "--bind",
        f"{LICENSE}:/opt/freesurfer/freesurfer/license.txt:ro",
        "--env",
        "HCPPIPEDIR=/opt/HCP/HCPpipelines",
        "--env",
        "HCPPIPEDIR_Global=/opt/HCP/HCPpipelines/global/scripts",
        "--env",
        "FSLDIR=/opt/fsl/fsl",
        "--env",
        "FREESURFER_HOME=/opt/freesurfer/freesurfer",
        "--env",
        "FS_LICENSE=/opt/freesurfer/freesurfer/license.txt",
        "--env",
        (
            "PATH=/opt/freesurfer/freesurfer/bin:/opt/fsl/fsl/bin:"
            "/opt/HCP/HCPpipelines/global/scripts:/usr/local/bin:/usr/bin:/bin"
        ),
        str(SIF),
        str(RUNNER_PATH),
        unit.subject_id,
        unit.run,
        unit.sbref,
        unit.spin_echo_lr,
        unit.spin_echo_rl,
        str(subject_root),
        str(target),
    ]


def expected_outputs(root: Path) -> dict[str, Path]:
    return {
        "fmri2struct": root / "fmri2struct.nii.gz",
        "zero_gdc_warp": root / "zero_gdc_warp.nii.gz",
        "registered_sbref": root / "registered_sbref.nii.gz",
        "topup_jacobian_t1w": root / "topup_jacobian_t1w.nii.gz",
        "qa": root / "qa_t1w_mul_epi.nii.gz",
        "exact_command": root / "exact_command.sh",
        "runtime_versions": root / "runtime_versions.txt",
    }


def validate_outputs(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    outputs = expected_outputs(root)
    for label, path in outputs.items():
        if not path.is_file() or path.stat().st_size <= 0:
            errors.append(f"missing or empty {label}: {path}")
    shapes: dict[str, list[int]] = {}
    for label in ("fmri2struct", "zero_gdc_warp", "registered_sbref", "topup_jacobian_t1w", "qa"):
        path = outputs[label]
        if not path.is_file():
            continue
        try:
            image = nib.load(path)
            shapes[label] = list(image.shape)
            data = np.asarray(image.dataobj)
            if not np.all(np.isfinite(data)):
                errors.append(f"{label} contains NaN or infinity")
            if label in {"fmri2struct", "zero_gdc_warp"} and (
                len(image.shape) != 4 or image.shape[3] != 3
            ):
                errors.append(f"{label} is not a three-component warp: {image.shape}")
            if label == "zero_gdc_warp" and np.any(data != 0):
                errors.append("zero_gdc_warp is not exactly zero")
        except Exception as exc:
            errors.append(f"cannot validate {label}: {exc}")
    return {
        "validated_at": timestamp(),
        "output_dir": str(root.resolve()),
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "shapes": shapes,
    }


def execute(unit: RunInput, root: Path, *, safe_resume: bool = True) -> dict[str, Any]:
    if os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE:
        raise CommonResourceError(
            f"Real-data common-resource execution is not authorized; set "
            f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only through the approved launcher"
        )
    input_validation = validate_inputs(unit)
    if input_validation["status"] != "PASS":
        raise CommonResourceError(f"Input validation failed: {input_validation['errors']}")
    frozen = contract(unit)
    if frozen["sif_sha256"] != SIF_SHA256:
        raise CommonResourceError("QuNex SIF SHA-256 mismatch")
    frozen_hash = canonical_sha256(frozen)
    if root.exists():
        provenance_path = root / "provenance.json"
        validation = validate_outputs(root)
        if safe_resume and provenance_path.is_file() and validation["status"] == "PASS":
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            if provenance.get("contract_sha256") == frozen_hash:
                return {
                    "status": "PASS",
                    "resume": "SKIPPED_VALID_IDENTICAL_OUTPUT",
                    "output_dir": str(root.resolve()),
                    "validation": validation,
                }
        raise CommonResourceError(f"Existing common-resource output is unsafe: {root}")

    root.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix=f".{root.name}.partial.", dir=str(root.parent)))
    command = container_command(unit, partial)
    started = time.perf_counter()
    process = subprocess.run(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    runtime = time.perf_counter() - started
    (partial / "container.log").write_text(process.stdout, encoding="utf-8")
    if process.returncode != 0:
        raise CommonResourceError(
            f"Common-resource container failed with exit {process.returncode}; "
            f"preserved partial output: {partial}"
        )
    validation = validate_outputs(partial)
    if validation["status"] != "PASS":
        raise CommonResourceError(
            f"Common-resource output validation failed: {validation['errors']}; "
            f"preserved partial output: {partial}"
        )
    provenance = {
        "schema_version": 1,
        "gate": "I",
        "component": "common_nonmotion_resources",
        "created_at": timestamp(),
        "subject_id": unit.subject_id,
        "run": unit.run,
        "analysis": "NO-GDC SENSITIVITY / NON-PARITY",
        "GradientDistortionCoeffs": "NONE",
        "shared_unchanged_by_h0_and_d0": True,
        "motion_estimation_performed": False,
        "scientific_timeseries_resampling_performed": False,
        "contract": frozen,
        "contract_sha256": frozen_hash,
        "command": command,
        "exit_status": process.returncode,
        "runtime_seconds": runtime,
        "validation": validation,
    }
    (partial / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    validation["output_dir"] = str(root.resolve())
    (partial / "output_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(partial, root)
    return {
        "status": "PASS",
        "resume": "NEW_OUTPUT",
        "output_dir": str(root.resolve()),
        "validation": validate_outputs(root),
    }


def dry_run(unit: RunInput, root: Path) -> dict[str, Any]:
    validation = validate_inputs(unit)
    return {
        "status": validation["status"],
        "subject_id": unit.subject_id,
        "run": unit.run,
        "output_dir": str(root.resolve()),
        "input_validation": validation,
        "command": container_command(unit, root),
        "processing_started": False,
        "GradientDistortionCoeffs": "NONE",
        "shared_unchanged_by_h0_and_d0": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dry = subparsers.add_parser("dry-run")
    execute_parser = subparsers.add_parser("execute")
    validate = subparsers.add_parser("validate-output")
    for selected in (dry, execute_parser):
        selected.add_argument("--subject-id", required=True, choices=("151526", "792564"))
        selected.add_argument(
            "--run",
            required=True,
            choices=(
                "rfMRI_REST1_LR",
                "rfMRI_REST1_RL",
                "rfMRI_REST2_LR",
                "rfMRI_REST2_RL",
            ),
        )
        selected.add_argument("--output-dir", type=Path)
    validate.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        load_configuration()
        if args.command == "validate-output":
            result = validate_outputs(args.output_dir)
        else:
            unit = unit_by_key(args.subject_id, args.run)
            root = args.output_dir or output_dir(unit)
            result = dry_run(unit, root) if args.command == "dry-run" else execute(unit, root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    except CommonResourceError as exc:
        print(f"Gate I common-resource error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
