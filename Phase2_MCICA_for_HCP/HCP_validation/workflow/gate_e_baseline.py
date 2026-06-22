#!/usr/bin/env python3
"""Gate E historical HCP-YA FLIRT-to-SBRef baseline orchestration.

Discovery and dry-run modes do not launch image processing. Execution is
limited to one explicitly selected unit or the synthetic smoke fixture.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np
import yaml

from gdc_policy import CANONICAL_GRADIENT_FILE, GDCPolicyError, resolve_gdc_policy


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
DATA_ROOT = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
CONFIG_ROOT = PROJECT_ROOT / "HCP_validation/config/baseline"
NO_GDC_CONFIG = CONFIG_ROOT / "hcp_style_sbref_no_gdc_nonparity.yaml"
PARITY_CONFIG = CONFIG_ROOT / "hcp_style_sbref_gdc_parity.yaml"
PROVENANCE_SCHEMA = CONFIG_ROOT / "gate_e_provenance_schema.json"
MANIFEST_PATH = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
OUTPUT_ROOT = PROJECT_ROOT / "HCP_validation/outputs"
SIF = PROJECT_ROOT / "HCP_validation/containers/qunex_suite-1.4.3.sif"
QUNEX_WRAPPER = PROJECT_ROOT / "HCP_validation/bin/qunex_container"
CONTAINER_RUNNER = PROJECT_ROOT / "HCP_validation/bin/run_gate_e_flirt_container.sh"
HOST_WRAPPER = Path(__file__)
HOST_ENVIRONMENT = PROJECT_ROOT / "HCP_validation/config/environment.sh"
LICENSE = DATA_ROOT / "resources/licenses/freesurfer/license.txt"
PAPER = PROJECT_ROOT / "references/papers/nihms479144.pdf"
ROADMAP = PROJECT_ROOT / "Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md"
METHOD_DOCUMENT = PROJECT_ROOT / "DYNAMIC_ADAPTIVE_MCICA_METHOD.md"

SUBJECTS = {"151526": "high", "792564": "mid"}
RUNS = (
    "rfMRI_REST1_LR",
    "rfMRI_REST1_RL",
    "rfMRI_REST2_LR",
    "rfMRI_REST2_RL",
)
VALID_GDC_MODES = ("no-gdc-sensitivity", "parity")
METHOD_ID = "historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity"
METHOD_DESCRIPTION = (
    "Historical 3T HCP-YA FLIRT-to-SBRef motion-estimation baseline, "
    "reproduced using the installed official HCP/FSL implementation under "
    "an explicit no-GDC, non-parity configuration."
)
WRAPPER_VERSION = "1.0.0"
AUTHORIZATION_VARIABLE = "GATE_E_REAL_DATA_AUTHORIZED"
AUTHORIZATION_VALUE = "YES"
MANDATORY_PROVENANCE_FIELDS = tuple(
    json.loads(PROVENANCE_SCHEMA.read_text(encoding="utf-8"))["required"]
)


class GateEError(RuntimeError):
    """Gate E fail-closed validation or execution error."""


@dataclass(frozen=True)
class RunUnit:
    subject_id: str
    motion_group: str
    run: str
    phase_encoding: str
    raw_fmri: str
    sbref: str
    spin_echo_lr: str
    spin_echo_rl: str
    official_result_dir: str
    expected_frames: int
    expected_tr: float
    input_status: str

    @property
    def key(self) -> tuple[str, str]:
        return self.subject_id, self.run


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configuration_contract_sha256(payload: dict[str, Any]) -> str:
    canonical = deepcopy(payload)
    canonical.setdefault("integrity", {}).pop("configuration_contract_sha256", None)
    rendered = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def load_configuration(mode: str) -> tuple[Path, dict[str, Any]]:
    if mode not in VALID_GDC_MODES:
        raise GateEError(f"Unknown GDC mode: {mode}")
    path = NO_GDC_CONFIG if mode == "no-gdc-sensitivity" else PARITY_CONFIG
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GateEError(f"Invalid YAML configuration: {path}")
    if mode == "parity":
        try:
            resolve_gdc_policy("parity", CANONICAL_GRADIENT_FILE)
        except GDCPolicyError as exc:
            raise GateEError(str(exc)) from exc
        raise GateEError(
            "Parity mode is unavailable in Gate E until authorized GDC-corrected "
            "motion-estimation inputs are integrated; no no-GDC fallback is allowed."
        )
    policy = resolve_gdc_policy("no-gdc-sensitivity", CANONICAL_GRADIENT_FILE)
    if policy.gradient_distortion_coeffs != "NONE":
        raise GateEError("No-GDC policy did not resolve to GradientDistortionCoeffs=NONE")
    return path, payload


def nifti_header_fingerprint(path: Path) -> str:
    image = nib.load(path)
    header = image.header
    payload = {
        "relative_name": path.name,
        "size_bytes": path.stat().st_size,
        "shape": list(image.shape),
        "zooms": [float(value) for value in header.get_zooms()],
        "dtype": str(header.get_data_dtype()),
        "affine": np.asarray(image.affine, dtype=np.float64).round(10).tolist(),
        "qform_code": int(header["qform_code"]),
        "sform_code": int(header["sform_code"]),
    }
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def validate_unit(unit: RunUnit, *, tr_tolerance: float = 1e-5) -> dict[str, Any]:
    errors: list[str] = []
    raw = Path(unit.raw_fmri)
    sbref = Path(unit.sbref)
    fields = (Path(unit.spin_echo_lr), Path(unit.spin_echo_rl))
    for label, path in (("raw", raw), ("SBRef", sbref), ("spin_echo_lr", fields[0]), ("spin_echo_rl", fields[1])):
        if not path.is_file() or path.stat().st_size <= 0:
            errors.append(f"{label} missing or empty: {path}")
    if "MNINonLinear/Results" in str(raw) or "T1w/Results" in str(raw):
        errors.append("raw input points into an official recommended-output tree")
    if unit.subject_id not in SUBJECTS:
        errors.append(f"unexpected subject: {unit.subject_id}")
    if unit.motion_group != SUBJECTS.get(unit.subject_id):
        errors.append(f"incorrect motion group: {unit.motion_group}")
    if unit.run not in RUNS:
        errors.append(f"unexpected run: {unit.run}")
    phase = unit.run.rsplit("_", 1)[-1]
    if phase != unit.phase_encoding:
        errors.append(f"phase encoding {unit.phase_encoding} disagrees with run {unit.run}")

    raw_shape: list[int] | None = None
    sbref_shape: list[int] | None = None
    raw_affine: list[list[float]] | None = None
    sbref_affine: list[list[float]] | None = None
    tr: float | None = None
    if raw.is_file() and sbref.is_file():
        try:
            raw_image = nib.load(raw)
            ref_image = nib.load(sbref)
            raw_shape = list(raw_image.shape)
            sbref_shape = list(ref_image.shape)
            raw_affine_array = np.asarray(raw_image.affine, dtype=np.float64)
            ref_affine_array = np.asarray(ref_image.affine, dtype=np.float64)
            raw_affine = raw_affine_array.tolist()
            sbref_affine = ref_affine_array.tolist()
            if raw_image.ndim != 4 or raw_image.shape[3] != unit.expected_frames:
                errors.append(
                    f"raw frame count is {raw_image.shape if raw_image.ndim else 'invalid'}; "
                    f"expected {unit.expected_frames}"
                )
            tr = float(raw_image.header.get_zooms()[3]) if raw_image.ndim == 4 else None
            if tr is None or abs(tr - unit.expected_tr) > tr_tolerance:
                errors.append(f"raw TR is {tr}; expected {unit.expected_tr} ± {tr_tolerance}")
            if ref_image.ndim != 3:
                errors.append(f"SBRef must contain exactly one 3D volume; shape={ref_image.shape}")
            if raw_image.shape[:3] != ref_image.shape[:3]:
                errors.append("raw and SBRef spatial shapes differ")
            if not np.isfinite(raw_affine_array).all() or not np.isfinite(ref_affine_array).all():
                errors.append("raw or SBRef affine contains NaN/Inf")
            if not np.allclose(raw_affine_array, ref_affine_array, atol=1e-5, rtol=0):
                errors.append("raw and SBRef affines differ")
        except Exception as exc:  # nibabel provides useful detail in the message
            errors.append(f"NIfTI validation error: {type(exc).__name__}: {exc}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "raw_shape": raw_shape,
        "sbref_shape": sbref_shape,
        "raw_affine": raw_affine,
        "sbref_affine": sbref_affine,
        "tr_seconds": tr,
        "raw_header_fingerprint_sha256": nifti_header_fingerprint(raw) if raw.is_file() else None,
        "sbref_header_fingerprint_sha256": nifti_header_fingerprint(sbref) if sbref.is_file() else None,
    }


def discover_units(data_root: Path = DATA_ROOT, *, validate: bool = True) -> list[RunUnit]:
    units: list[RunUnit] = []
    for subject_id, motion_group in SUBJECTS.items():
        for run in RUNS:
            run_dir = data_root / "subjects" / subject_id / "unprocessed/3T" / run
            unit = RunUnit(
                subject_id=subject_id,
                motion_group=motion_group,
                run=run,
                phase_encoding=run.rsplit("_", 1)[-1],
                raw_fmri=str(run_dir / f"{subject_id}_3T_{run}.nii.gz"),
                sbref=str(run_dir / f"{subject_id}_3T_{run}_SBRef.nii.gz"),
                spin_echo_lr=str(run_dir / f"{subject_id}_3T_SpinEchoFieldMap_LR.nii.gz"),
                spin_echo_rl=str(run_dir / f"{subject_id}_3T_SpinEchoFieldMap_RL.nii.gz"),
                official_result_dir=str(
                    data_root / "subjects" / subject_id / "MNINonLinear/Results" / run
                ),
                expected_frames=1200,
                expected_tr=0.72,
                input_status="NOT_VALIDATED",
            )
            if validate:
                result = validate_unit(unit)
                unit = RunUnit(**{**asdict(unit), "input_status": result["status"]})
                if result["status"] != "PASS":
                    raise GateEError(
                        f"Input validation failed for {subject_id}/{run}: "
                        + "; ".join(result["errors"])
                    )
            units.append(unit)
    if len(units) != 8 or len({unit.key for unit in units}) != 8:
        raise GateEError("Discovery did not produce exactly eight unique run units")
    if any(unit.subject_id not in SUBJECTS for unit in units):
        raise GateEError("Discovery produced an unexpected subject")
    return units


def write_manifest(units: Iterable[RunUnit], path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(RunUnit.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(asdict(unit) for unit in units)


def verify_configured_local_hashes(config_path: Path, config: dict[str, Any], *, hash_sif: bool) -> dict[str, str]:
    integrity = config["integrity"]
    actual = {
        "configuration_file_sha256": sha256_file(config_path),
        "configuration_contract_sha256": configuration_contract_sha256(config),
        "wrapper_sha256": sha256_file(HOST_WRAPPER),
        "container_runner_sha256": sha256_file(CONTAINER_RUNNER),
        "source_paper_sha256": sha256_file(PAPER),
        "roadmap_sha256_current": sha256_file(ROADMAP),
        "dynamic_method_document_sha256_current": sha256_file(METHOD_DOCUMENT),
    }
    if hash_sif:
        actual["container_sha256"] = sha256_file(SIF)
        if actual["container_sha256"] != config["runtime"]["expected_container_sha256"]:
            raise GateEError("QuNex SIF SHA-256 mismatch")
    checks = {
        "configuration_contract_sha256": integrity["configuration_contract_sha256"],
        "wrapper_sha256": integrity["wrapper_sha256"],
        "container_runner_sha256": integrity["container_runner_sha256"],
        "source_paper_sha256": integrity["source_paper_sha256"],
    }
    for key, expected in checks.items():
        if expected == "TO_BE_FINALIZED" or actual[key] != expected:
            raise GateEError(f"Configured {key} mismatch: expected {expected}, got {actual[key]}")
    return actual


def apptainer_checksum_command(config: dict[str, Any]) -> list[str]:
    checks = config["integrity"]["installed_official_scripts"]
    shell = "sha256sum " + " ".join(shlex.quote(path) for path in checks)
    return [
        "apptainer",
        "exec",
        "--cleanenv",
        str(SIF),
        "bash",
        "-lc",
        shell,
    ]


def verify_installed_script_hashes(config: dict[str, Any]) -> dict[str, str]:
    expected = config["integrity"]["installed_official_scripts"]
    env_script = (
        f"source {shlex.quote(str(HOST_ENVIRONMENT))} >/dev/null 2>&1; "
        + " ".join(shlex.quote(part) for part in apptainer_checksum_command(config))
    )
    result = subprocess.run(
        ["bash", "-lc", env_script],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise GateEError(f"Cannot verify installed scripts: {result.stderr.strip()}")
    actual: dict[str, str] = {}
    for line in result.stdout.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+(.+)", line.strip())
        if match:
            actual[match.group(2)] = match.group(1)
    if actual != expected:
        raise GateEError(f"Installed HCP script checksum mismatch: {actual}")
    return actual


def run_output_root(unit: RunUnit, config: dict[str, Any], output_root: Path = OUTPUT_ROOT) -> Path:
    component = str(config["outputs"]["root_component"])
    if "no_gdc" not in component or "nonparity" not in component:
        raise GateEError("No-GDC output component must contain no_gdc and nonparity")
    root = output_root / component / f"sub-{unit.subject_id}" / unit.run
    lowered = str(root).lower()
    if "dynamic" in lowered or "mninonlinear/results" in lowered or "t1w/results" in lowered:
        raise GateEError(f"Unsafe or colliding baseline output root: {root}")
    return root


def unit_by_key(units: Iterable[RunUnit], subject_id: str, run: str) -> RunUnit:
    matches = [unit for unit in units if unit.subject_id == subject_id and unit.run == run]
    if len(matches) != 1:
        raise GateEError(f"Expected one unit for {subject_id}/{run}, found {len(matches)}")
    return matches[0]


def validate_resume_directory(root: Path, *, safe_resume: bool, identity: str) -> None:
    if not root.exists() or not any(root.iterdir()):
        return
    prior_path = root / "provenance.json"
    if not safe_resume or not prior_path.is_file():
        raise GateEError(f"Existing nonempty output directory: {root}")
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if prior.get("run_identity_sha256") != identity or (root / "COMPLETE").exists():
        raise GateEError("Safe resume refused: identity mismatch or run already complete")


def script_checksum_file(run_root: Path, config: dict[str, Any]) -> Path:
    path = run_root / "installed_official_scripts.sha256"
    lines = [
        f"{digest}  {script}"
        for script, digest in config["integrity"]["installed_official_scripts"].items()
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def render_container_payload(unit: RunUnit, run_root: Path, config: dict[str, Any]) -> str:
    checksums = run_root / "installed_official_scripts.sha256"
    args = [
        "bash",
        str(CONTAINER_RUNNER),
        "--input",
        unit.raw_fmri,
        "--sbref",
        unit.sbref,
        "--run-root",
        str(run_root),
        "--expected-frames",
        str(unit.expected_frames),
        "--expected-tr",
        str(unit.expected_tr),
        "--script-checksums",
        str(checksums),
    ]
    return "#!/usr/bin/env bash\nset -eo pipefail\n" + shlex.join(args) + "\n"


def render_host_command(run_root: Path) -> str:
    payload = run_root / "container_payload.sh"
    binds = (
        f"{PROJECT_ROOT.parent.parent}:{PROJECT_ROOT.parent.parent},"
        f"{LICENSE}:/opt/freesurfer/freesurfer/license.txt:ro"
    )
    args = [
        sys.executable,
        str(QUNEX_WRAPPER),
        f"--container={SIF}",
        f"--bind={binds}",
        f"--script={payload}",
        f"--logfolder={run_root / 'logs/qunex'}",
    ]
    return (
        "#!/usr/bin/env bash\n"
        "set -eo pipefail\n"
        f"source {shlex.quote(str(HOST_ENVIRONMENT))}\n"
        f"export FSL_FIXDIR=/opt/fsl/fsl/bin\n"
        + shlex.join(args)
        + "\n"
    )


def dry_run_record(unit: RunUnit, config_path: Path, config: dict[str, Any], output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    root = run_output_root(unit, config, output_root)
    return {
        "subject_id": unit.subject_id,
        "run": unit.run,
        "gdc_mode": config["analysis"]["gdc_mode"],
        "GradientDistortionCoeffs": config["analysis"]["GradientDistortionCoeffs"],
        "method_id": config["method_id"],
        "output_root": str(root),
        "configuration_path": str(config_path),
        "container_payload": render_container_payload(unit, root, config),
        "host_command": render_host_command(root),
        "processing_started": False,
    }


def project_git_commit() -> str | None:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def prepare_run(
    unit: RunUnit,
    config_path: Path,
    config: dict[str, Any],
    *,
    output_root: Path,
    safe_resume: bool,
    hash_sif: bool,
) -> tuple[Path, dict[str, Any]]:
    validation = (
        validate_synthetic_unit(unit)
        if unit.subject_id == "synthetic"
        else validate_unit(unit)
    )
    if validation["status"] != "PASS":
        raise GateEError("; ".join(validation["errors"]))
    hashes = verify_configured_local_hashes(config_path, config, hash_sif=hash_sif)
    installed = verify_installed_script_hashes(config)
    root = run_output_root(unit, config, output_root)
    identity_payload = {
        "unit": asdict(unit),
        "configuration_contract_sha256": hashes["configuration_contract_sha256"],
        "configuration_file_sha256": hashes["configuration_file_sha256"],
        "wrapper_sha256": hashes["wrapper_sha256"],
        "container_runner_sha256": hashes["container_runner_sha256"],
    }
    identity = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    validate_resume_directory(root, safe_resume=safe_resume, identity=identity)
    root.mkdir(parents=True, exist_ok=True)
    for child in ("motion/matrices", "diagnostics", "logs", "validation", "workspace"):
        (root / child).mkdir(parents=True, exist_ok=True)
    resolved = deepcopy(config)
    resolved["resolved_at"] = timestamp()
    resolved["resolved_configuration_file_sha256"] = hashes["configuration_file_sha256"]
    resolved["resolved_wrapper_sha256"] = hashes["wrapper_sha256"]
    resolved["resolved_container_runner_sha256"] = hashes["container_runner_sha256"]
    resolved["resolved_installed_script_sha256"] = installed
    (root / "config_resolved.yaml").write_text(
        yaml.safe_dump(resolved, sort_keys=False),
        encoding="utf-8",
    )
    script_checksum_file(root, config)
    (root / "container_payload.sh").write_text(
        render_container_payload(unit, root, config), encoding="utf-8"
    )
    (root / "command.sh").write_text(render_host_command(root), encoding="utf-8")
    os.chmod(root / "container_payload.sh", 0o755)
    os.chmod(root / "command.sh", 0o755)
    input_manifest = {
        **asdict(unit),
        **validation,
        "raw_size_bytes": Path(unit.raw_fmri).stat().st_size,
        "sbref_size_bytes": Path(unit.sbref).stat().st_size,
        "trusted_source_manifest_policy": (
            "Use extracted path, size, and stable NIfTI header fingerprint; "
            "do not repeatedly hash full multi-gigabyte NIfTI inputs."
        ),
    }
    (root / "input_manifest.json").write_text(
        json.dumps(input_manifest, indent=2) + "\n", encoding="utf-8"
    )
    provenance = build_provenance(
        unit, root, config_path, config, hashes, installed, validation, identity
    )
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return root, provenance


def build_provenance(
    unit: RunUnit,
    root: Path,
    config_path: Path,
    config: dict[str, Any],
    hashes: dict[str, str],
    installed: dict[str, str],
    validation: dict[str, Any],
    identity: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "subject_id": unit.subject_id,
        "motion_group": unit.motion_group,
        "run": unit.run,
        "phase_encoding": unit.phase_encoding,
        "method_id": METHOD_ID,
        "method_description": METHOD_DESCRIPTION,
        "motion_correction_type": "FLIRT",
        "degrees_of_freedom": 6,
        "raw_fmri_path": unit.raw_fmri,
        "sbref_path": unit.sbref,
        "raw_shape": validation["raw_shape"],
        "sbref_shape": validation["sbref_shape"],
        "frame_count": unit.expected_frames,
        "tr_seconds": validation["tr_seconds"],
        "raw_header_fingerprint_sha256": validation["raw_header_fingerprint_sha256"],
        "sbref_header_fingerprint_sha256": validation["sbref_header_fingerprint_sha256"],
        "gdc_mode": "no-gdc-sensitivity",
        "GradientDistortionCoeffs": "NONE",
        "gdc_enabled": False,
        "hcp_parity": False,
        "scientific_label": "HCP-STYLE BASELINE / NO-GDC / NON-PARITY",
        "cross_run_reference_used": False,
        "fMRIReferenceReg_argument": "linear",
        "fMRIReferenceReg_effective_role": "NOT_APPLICABLE",
        "container_path": str(SIF),
        "container_sha256": config["runtime"]["expected_container_sha256"],
        "qunex_version": "1.4.3",
        "hcp_pipelines_version": "Post-v5.0.0-2463d59",
        "hcp_pipelines_commit": "2463d59492a4552874f94a318358614b44cce5bc",
        "fsl_version": "6.0.7.19",
        "official_script_paths": list(installed),
        "official_script_sha256": installed,
        "exact_host_command": str(root / "command.sh"),
        "exact_official_invocation": str(root / "exact_official_invocation.sh"),
        "configuration_path": str(config_path),
        "configuration_sha256": hashes["configuration_file_sha256"],
        "configuration_contract_sha256": hashes["configuration_contract_sha256"],
        "wrapper_path": str(HOST_WRAPPER),
        "wrapper_sha256": hashes["wrapper_sha256"],
        "container_runner_path": str(CONTAINER_RUNNER),
        "container_runner_sha256": hashes["container_runner_sha256"],
        "source_paper_sha256": config["integrity"]["source_paper_sha256"],
        "roadmap_sha256_at_decision": config["integrity"]["roadmap_sha256_at_decision"],
        "dynamic_method_document_sha256_at_decision": config["integrity"][
            "dynamic_method_document_sha256_at_decision"
        ],
        "output_parameter_path": str(root / "motion/motion_parameters.par"),
        "matrix_directory": str(root / "motion/matrices"),
        "matrix_count": 0,
        "parameter_units": {"translation": "millimetres", "rotation": "degrees"},
        "parameter_order": ["tx", "ty", "tz", "rx", "ry", "rz"],
        "matrix_convention": "FSL FLIRT scaled-mm fixed-handedness coordinates",
        "transform_direction": "x_sbref_FSL = MAT_t × x_frame_FSL",
        "reference_image": unit.sbref,
        "temporary_series_scientific_output": False,
        "temporary_series_deleted_after_validation": False,
        "timestamp": timestamp(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "project_git_commit": project_git_commit(),
        "project_git_status": (
            "AVAILABLE" if project_git_commit() else "NOT_A_GIT_REPOSITORY"
        ),
        "wrapper_version": WRAPPER_VERSION,
        "run_identity_sha256": identity,
        "exit_status": None,
        "warnings": [
            "NO-GDC SENSITIVITY / NON-PARITY",
            "Temporary FLIRT-resampled series is not a scientific comparison output.",
            "Common NIfTI/world conversion is not implemented; it remains Gate G.",
        ],
    }


def _load_numeric_table(path: Path, columns: int) -> np.ndarray:
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != columns:
        raise GateEError(f"{path} has {values.shape[1]} columns; expected {columns}")
    if not np.isfinite(values).all():
        raise GateEError(f"{path} contains NaN/Inf")
    return values


def _validate_matrix(path: Path) -> float:
    matrix = np.loadtxt(path)
    if matrix.shape != (4, 4):
        raise GateEError(f"Malformed matrix {path}: shape={matrix.shape}")
    if not np.isfinite(matrix).all():
        raise GateEError(f"Matrix contains NaN/Inf: {path}")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5, rtol=0):
        raise GateEError(f"Invalid homogeneous last row: {path}")
    determinant = float(np.linalg.det(matrix[:3, :3]))
    if not np.isfinite(determinant):
        raise GateEError(f"Non-finite determinant: {path}")
    return determinant


def validate_temporary_series(path: Path, unit: RunUnit) -> dict[str, Any]:
    errors: list[str] = []
    shape: list[int] | None = None
    tr: float | None = None
    try:
        image = nib.load(path)
        shape = list(image.shape)
        header_values = np.asarray(image.header.structarr.tolist(), dtype=object)
        affine = np.asarray(image.affine, dtype=np.float64)
        if image.ndim != 4 or image.shape[:3] != nib.load(unit.raw_fmri).shape[:3]:
            errors.append(f"temporary series has wrong spatial/4D shape: {image.shape}")
        if image.ndim != 4 or image.shape[3] != unit.expected_frames:
            errors.append(f"temporary series frame count is not {unit.expected_frames}")
        tr = float(image.header.get_zooms()[3]) if image.ndim == 4 else None
        if tr is None or abs(tr - unit.expected_tr) > 1e-5:
            errors.append(f"temporary series TR is {tr}; expected {unit.expected_tr}")
        if not np.isfinite(affine).all():
            errors.append("temporary series affine contains NaN/Inf")
        del header_values  # Header was parsed successfully; affine/zooms are checked explicitly.
    except Exception as exc:
        errors.append(f"temporary series unreadable: {type(exc).__name__}: {exc}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "path": str(path),
        "shape": shape,
        "tr_seconds": tr,
        "finite_header": not errors,
        "scientific_output": False,
        "errors": errors,
    }


def validate_outputs(root: Path, unit: RunUnit, *, require_temporary: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    parameter_path = root / "motion/motion_parameters.par"
    regressor_path = root / "motion/movement_regressors.txt"
    detrended_path = root / "motion/movement_regressors_dt.txt"
    matrix_dir = root / "motion/matrices"
    try:
        parameters = _load_numeric_table(parameter_path, 6)
        if len(parameters) != unit.expected_frames:
            errors.append(f"motion parameter rows={len(parameters)}")
    except Exception as exc:
        errors.append(str(exc))
    try:
        regressors = _load_numeric_table(regressor_path, 12)
        if len(regressors) != unit.expected_frames:
            errors.append(f"movement regressor rows={len(regressors)}")
    except Exception as exc:
        errors.append(str(exc))
    if not detrended_path.is_file():
        errors.append("missing detrended movement regressors")
    matrices = sorted(
        path for path in matrix_dir.glob("MAT_*") if re.fullmatch(r"MAT_\d{4}", path.name)
    )
    if len(matrices) != unit.expected_frames:
        errors.append(f"matrix count={len(matrices)}; expected={unit.expected_frames}")
    determinants: list[float] = []
    for matrix in matrices:
        try:
            determinants.append(_validate_matrix(matrix))
        except GateEError as exc:
            errors.append(str(exc))
            break
    required = [
        root / "diagnostics/ecclog",
        root / "diagnostics/transformed_fov_coverage_count.nii.gz",
        root / "diagnostics/common_transformed_fov_coverage_mask.nii.gz",
        root / "config_resolved.yaml",
        root / "command.sh",
        root / "provenance.json",
        root / "runtime_versions.txt",
        root / "validation/installed_script_checksum_verification.txt",
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty required output: {path}")
    for path in required[1:3]:
        if path.is_file():
            try:
                image = nib.load(path)
                if image.ndim != 3 or image.shape != nib.load(unit.sbref).shape:
                    errors.append(f"coverage diagnostic has wrong shape: {path}")
                if not np.isfinite(np.asarray(image.affine)).all():
                    errors.append(f"coverage diagnostic has non-finite affine: {path}")
            except Exception as exc:
                errors.append(f"coverage diagnostic unreadable {path}: {exc}")
    temporary = root / "workspace/temporary_resampled_series.nii.gz"
    temp_summary = (
        validate_temporary_series(temporary, unit)
        if require_temporary
        else {
            "status": "DELETED_AFTER_VALIDATION",
            "path": str(temporary),
            "scientific_output": False,
            "errors": [],
        }
    )
    if require_temporary and temp_summary["status"] != "PASS":
        errors.extend(temp_summary["errors"])
    if "no_gdc" not in str(root) or "nonparity" not in str(root):
        errors.append("output path lacks no_gdc/nonparity marker")
    provenance = {}
    if (root / "provenance.json").is_file():
        provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
        missing_fields = [field for field in MANDATORY_PROVENANCE_FIELDS if field not in provenance]
        if missing_fields:
            errors.append(f"provenance missing fields: {missing_fields}")
    report = {
        "schema_version": 1,
        "status": "PASS" if not errors else "FAIL",
        "validated_at": timestamp(),
        "subject_id": unit.subject_id,
        "run": unit.run,
        "motion_parameter_rows": (
            int(len(parameters)) if "parameters" in locals() else None
        ),
        "matrix_count": len(matrices),
        "matrix_determinant_min": min(determinants) if determinants else None,
        "matrix_determinant_max": max(determinants) if determinants else None,
        "temporary_series": temp_summary,
        "temporary_series_scientific_output": False,
        "coverage_diagnostic_is_brain_mask": False,
        "errors": errors,
    }
    if require_temporary:
        (root / "validation/temporary_series_validation.json").write_text(
            json.dumps(temp_summary, indent=2) + "\n", encoding="utf-8"
        )
    (root / "validation/output_validation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def execute_unit(
    unit: RunUnit,
    *,
    output_root: Path = OUTPUT_ROOT,
    safe_resume: bool = False,
    hash_sif: bool = True,
    synthetic: bool = False,
) -> Path:
    if (
        not synthetic
        and os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE
    ):
        raise GateEError(
            "Real-data Gate E execution is not authorized. Set "
            f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only after explicit approval."
        )
    config_path, config = load_configuration("no-gdc-sensitivity")
    root, provenance = prepare_run(
        unit,
        config_path,
        config,
        output_root=output_root,
        safe_resume=safe_resume,
        hash_sif=hash_sif,
    )
    result = subprocess.run(
        ["bash", str(root / "command.sh")],
        check=False,
        capture_output=True,
        text=True,
    )
    (root / "logs/host_stdout.log").write_text(result.stdout, encoding="utf-8")
    (root / "logs/host_stderr.log").write_text(result.stderr, encoding="utf-8")
    provenance["exit_status"] = result.returncode
    provenance["completed_at"] = timestamp()
    if result.returncode != 0:
        provenance["warnings"].append("Execution failed; complete workspace preserved.")
        (root / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        raise GateEError(f"Container execution failed with exit code {result.returncode}")
    report = validate_outputs(root, unit, require_temporary=True)
    provenance["matrix_count"] = report["matrix_count"]
    if report["status"] != "PASS":
        provenance["warnings"].append("Output validation failed; complete workspace preserved.")
        (root / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        raise GateEError("Output validation failed: " + "; ".join(report["errors"]))
    provenance["output_validation_status"] = "PASS"
    provenance["temporary_series_validation_status"] = "PASS"
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    temporary = root / "workspace/temporary_resampled_series.nii.gz"
    temporary.unlink()
    provenance["temporary_series_deleted_after_validation"] = True
    provenance["exit_status"] = 0
    (root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    final_report = validate_outputs(root, unit, require_temporary=False)
    final_report["temporary_series_validation_status_before_deletion"] = "PASS"
    final_report["temporary_series_deleted_after_validation"] = True
    (root / "validation/output_validation.json").write_text(
        json.dumps(final_report, indent=2) + "\n", encoding="utf-8"
    )
    (root / "COMPLETE").write_text(timestamp() + "\n", encoding="utf-8")
    return root


def create_synthetic_fixture(root: Path) -> RunUnit:
    root.mkdir(parents=True, exist_ok=True)
    shape = (24, 22, 18)
    grid = np.indices(shape, dtype=np.float32)
    phantom = (
        np.exp(-((grid[0] - 8) ** 2 + (grid[1] - 10) ** 2 + (grid[2] - 8) ** 2) / 22)
        + 0.65
        * np.exp(-((grid[0] - 17) ** 2 + (grid[1] - 7) ** 2 + (grid[2] - 12) ** 2) / 12)
    ).astype(np.float32)
    frames = [
        phantom,
        np.roll(phantom, 1, axis=0),
        np.roll(phantom, -1, axis=1),
        np.roll(phantom, 1, axis=2),
        np.roll(np.roll(phantom, 1, axis=0), -1, axis=1),
    ]
    affine = np.array(
        [[2, 0, 0, -20], [0, 2, 0, -22], [0, 0, 2, -18], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    raw = root / "synthetic_3T_rfMRI_REST1_LR.nii.gz"
    sbref = root / "synthetic_3T_rfMRI_REST1_LR_SBRef.nii.gz"
    raw_image = nib.Nifti1Image(np.stack(frames, axis=3), affine)
    raw_image.header.set_zooms((2.0, 2.0, 2.0, 0.72))
    nib.save(raw_image, raw)
    nib.save(nib.Nifti1Image(phantom, affine), sbref)
    field_lr = root / "synthetic_3T_SpinEchoFieldMap_LR.nii.gz"
    field_rl = root / "synthetic_3T_SpinEchoFieldMap_RL.nii.gz"
    nib.save(nib.Nifti1Image(phantom, affine), field_lr)
    nib.save(nib.Nifti1Image(phantom, affine), field_rl)
    return RunUnit(
        subject_id="synthetic",
        motion_group="synthetic",
        run="rfMRI_REST1_LR",
        phase_encoding="LR",
        raw_fmri=str(raw),
        sbref=str(sbref),
        spin_echo_lr=str(field_lr),
        spin_echo_rl=str(field_rl),
        official_result_dir="NOT_APPLICABLE",
        expected_frames=5,
        expected_tr=0.72,
        input_status="PASS",
    )


def validate_synthetic_unit(unit: RunUnit) -> dict[str, Any]:
    # Synthetic smoke uses an explicit test identity but all imaging checks.
    raw = nib.load(unit.raw_fmri)
    ref = nib.load(unit.sbref)
    errors = []
    if raw.shape != (*ref.shape, unit.expected_frames):
        errors.append("synthetic raw/SBRef shape mismatch")
    if abs(float(raw.header.get_zooms()[3]) - unit.expected_tr) > 1e-5:
        errors.append("synthetic TR mismatch")
    if not np.allclose(raw.affine, ref.affine):
        errors.append("synthetic affine mismatch")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "raw_shape": list(raw.shape),
        "sbref_shape": list(ref.shape),
        "raw_affine": raw.affine.tolist(),
        "sbref_affine": ref.affine.tolist(),
        "tr_seconds": float(raw.header.get_zooms()[3]),
        "raw_header_fingerprint_sha256": nifti_header_fingerprint(Path(unit.raw_fmri)),
        "sbref_header_fingerprint_sha256": nifti_header_fingerprint(Path(unit.sbref)),
    }


def synthetic_smoke(smoke_root: Path) -> Path:
    fixture_root = smoke_root / "fixture"
    unit = create_synthetic_fixture(fixture_root)
    return execute_unit(
        unit,
        output_root=smoke_root / "outputs",
        hash_sif=True,
        synthetic=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--discover", action="store_true")
    action.add_argument("--validate-inputs", action="store_true")
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--validate-outputs", action="store_true")
    action.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--gdc-mode", choices=VALID_GDC_MODES)
    parser.add_argument("--subject-id", choices=tuple(SUBJECTS))
    parser.add_argument("--run-name", choices=RUNS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--safe-resume", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--smoke-root",
        type=Path,
        default=PROJECT_ROOT / "HCP_validation/tmp/gate_e_synthetic_smoke",
    )
    args = parser.parse_args()

    try:
        if args.synthetic_smoke:
            print(synthetic_smoke(args.smoke_root))
            return 0
        if args.gdc_mode is None:
            parser.error("--gdc-mode is required")
        config_path, config = load_configuration(args.gdc_mode)
        units = discover_units(validate=True)
        if args.discover:
            write_manifest(units)
            print(MANIFEST_PATH)
            return 0
        if args.validate_inputs:
            write_manifest(units)
            print(json.dumps({"status": "PASS", "unit_count": len(units)}, indent=2))
            return 0
        selected = units if args.all else [
            unit_by_key(units, args.subject_id or "", args.run_name or "")
        ]
        if args.dry_run:
            verify_configured_local_hashes(config_path, config, hash_sif=True)
            verify_installed_script_hashes(config)
            records = [
                dry_run_record(unit, config_path, config, args.output_root)
                for unit in selected
            ]
            print(json.dumps(records, indent=2))
            return 0
        if len(selected) != 1:
            raise GateEError("Execution and output validation require exactly one run")
        unit = selected[0]
        if args.execute:
            print(
                execute_unit(
                    unit,
                    output_root=args.output_root,
                    safe_resume=args.safe_resume,
                    hash_sif=True,
                )
            )
            return 0
        root = run_output_root(unit, config, args.output_root)
        report = validate_outputs(root, unit, require_temporary=False)
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "PASS" else 1
    except GateEError as exc:
        print(f"Gate E error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
