#!/usr/bin/env python3
"""Project-owned Gate I D0 trajectory runner (Gate H -> Method B -> Gate G)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml

from dynamic_adaptive_mcica.initializer import (
    PrincipalAxesInitializerConfig,
    build_pair_mask,
    initialize_trajectory,
)
from dynamic_adaptive_mcica.motion import DynamicSmootherConfig
from dynamic_adaptive_mcica.nifti_adapter import (
    TransformAdapterError,
    dynamic_params_to_matrices,
    load_nifti_geometry,
    sha256_file,
    validate_dynamic_geometry,
    write_json,
    write_matrix_series,
)
from dynamic_adaptive_mcica.pipeline import run_dynamic_adaptive_mcica_b
from dynamic_adaptive_mcica.seed import DirectRefineConfig
from dynamic_adaptive_mcica.transforms import apply_transform_from_array


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
CONFIG_PATH = PROJECT_ROOT / (
    "HCP_validation/config/comparison/dynamic_method_b_no_gdc_nonparity.yaml"
)
INITIALIZER_CONFIG_PATH = PROJECT_ROOT / (
    "HCP_validation/config/initializer/phase1_principal_axes_to_sbref.yaml"
)
MANIFEST_PATH = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
OUTPUT_ROOT = PROJECT_ROOT / (
    "HCP_validation/outputs/dynamic_adaptive_mcica_no_gdc_nonparity"
)
SYNTHETIC_ROOT = PROJECT_ROOT / (
    "HCP_validation/tmp/gate_i_dynamic_trajectory_smoke"
)
WORKFLOW_PATH = Path(__file__).resolve()
PIPELINE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/pipeline.py"
SEED_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/seed.py"
MOTION_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/motion.py"
METHOD_B_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/method_b.py"
INITIALIZER_MODULE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/initializer.py"
GATE_G_MODULE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/nifti_adapter.py"
METHOD_ID = "adaptive_dynamic_mcica_B_confidence_adaptive_no_gdc_nonparity"
AUTHORIZATION_VARIABLE = "GATE_I_DYNAMIC_REAL_DATA_AUTHORIZED"
AUTHORIZATION_VALUE = "YES"
WORKFLOW_VERSION = "1.0.0"
PARAMETER_NAMES = ("tx_vox", "ty_vox", "tz_vox", "rx_deg", "ry_deg", "rz_deg")


class GateIDynamicError(RuntimeError):
    """Fail-closed D0 trajectory orchestration or validation error."""


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def load_configuration(path: Path = CONFIG_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("gate") != "I"
        or payload.get("component") != "dynamic_method_b_trajectory"
    ):
        raise GateIDynamicError(f"Invalid Gate I D0 configuration: {path}")
    if payload["method"]["identifier"] != METHOD_ID:
        raise GateIDynamicError("D0 method identifier does not match the frozen method")
    if payload["analysis"]["mode"] != "no-gdc-sensitivity":
        raise GateIDynamicError("D0 must remain explicitly no-GDC/non-parity")
    if payload["resampling"]["performed"] is not False:
        raise GateIDynamicError("The D0 trajectory runner must not resample images")
    expected = payload["initializer"]["configuration_sha256"]
    actual = sha256_file(INITIALIZER_CONFIG_PATH)
    if expected != actual:
        raise GateIDynamicError(
            "Frozen Gate H initializer configuration checksum mismatch: "
            f"{actual} != {expected}"
        )
    return payload


def initializer_config() -> PrincipalAxesInitializerConfig:
    payload = yaml.safe_load(INITIALIZER_CONFIG_PATH.read_text(encoding="utf-8"))
    return PrincipalAxesInitializerConfig(**payload["settings"])


def production_configs(
    payload: dict[str, Any],
) -> tuple[DirectRefineConfig, DynamicSmootherConfig, int, int]:
    settings = payload["production_settings"]
    direct = DirectRefineConfig(**settings["direct_refine"])
    smoother = DynamicSmootherConfig(**settings["temporal_smoother"])
    quadratic = settings["local_quadratic"]
    return (
        direct,
        smoother,
        int(quadratic["maximum_voxels"]),
        int(quadratic["random_seed"]),
    )


def synthetic_configs(
    payload: dict[str, Any],
) -> tuple[DirectRefineConfig, DynamicSmootherConfig, int, int]:
    direct, smoother, _, _ = production_configs(payload)
    profile = payload["synthetic_validation_profile"]
    direct.maxiter = int(profile["direct_refine_maxiter"])
    smoother.irls_iterations = int(profile["temporal_smoother_irls_iterations"])
    return (
        direct,
        smoother,
        int(profile["maximum_quadratic_voxels"]),
        int(profile["random_seed"]),
    )


def discover_units(manifest_path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8"), delimiter="\t"))
    if len(rows) != 8:
        raise GateIDynamicError(f"Expected exactly eight run units, found {len(rows)}")
    if len({(row["subject_id"], row["run"]) for row in rows}) != 8:
        raise GateIDynamicError("Duplicate subject/run unit in D0 manifest")
    return rows


def initializer_output_for(row: dict[str, str]) -> Path:
    identifier = load_configuration()["initializer"]["identifier"]
    return (
        OUTPUT_ROOT
        / "initializers"
        / identifier
        / f"sub-{row['subject_id']}"
        / row["run"]
    )


def output_for(row: dict[str, str]) -> Path:
    return OUTPUT_ROOT / f"sub-{row['subject_id']}" / row["run"]


def validate_inputs(
    raw_path: Path,
    sbref_path: Path,
    initializer_params_path: Path,
    *,
    expected_frames: int,
    require_initializer: bool,
) -> dict[str, Any]:
    errors: list[str] = []
    frame_count = -1
    try:
        source = load_nifti_geometry(raw_path)
        reference = load_nifti_geometry(sbref_path)
        validate_dynamic_geometry(source, reference)
        raw = nib.load(raw_path)
        sbref = nib.load(sbref_path)
        if len(raw.shape) != 4:
            errors.append(f"raw fMRI is not 4D: {raw.shape}")
        else:
            frame_count = int(raw.shape[3])
            if frame_count != int(expected_frames):
                errors.append(f"raw frame count {frame_count} != {expected_frames}")
        if len(sbref.shape) != 3:
            errors.append(f"SBRef is not a singleton 3D image: {sbref.shape}")
        if not np.isfinite(raw.affine).all() or not np.isfinite(sbref.affine).all():
            errors.append("raw/SBRef affine contains NaN or infinity")
    except (TransformAdapterError, OSError, ValueError) as exc:
        errors.append(str(exc))
    if require_initializer:
        if not initializer_params_path.is_file():
            errors.append(f"missing Gate H initializer: {initializer_params_path}")
        else:
            try:
                params = np.load(initializer_params_path, allow_pickle=False)
                if params.shape != (int(expected_frames), 6):
                    errors.append(
                        f"initializer shape {params.shape} != ({expected_frames}, 6)"
                    )
                elif not np.all(np.isfinite(params)):
                    errors.append("initializer contains NaN or infinity")
            except Exception as exc:
                errors.append(f"cannot read initializer: {exc}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "frame_count": frame_count,
        "processing_started": False,
    }


def dry_run_all(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    payload = load_configuration()
    records: list[dict[str, Any]] = []
    for row in discover_units(manifest_path):
        initial_dir = initializer_output_for(row)
        validation = validate_inputs(
            Path(row["raw_fmri"]),
            Path(row["sbref"]),
            initial_dir / "initial_params.npy",
            expected_frames=int(row["expected_frames"]),
            require_initializer=False,
        )
        records.append(
            {
                "subject_id": row["subject_id"],
                "motion_group": row["motion_group"],
                "run": row["run"],
                "raw_fmri": row["raw_fmri"],
                "run_specific_sbref": row["sbref"],
                "initializer_output": str(initial_dir),
                "initializer_present": (initial_dir / "initial_params.npy").is_file(),
                "planned_output": str(output_for(row)),
                "input_validation": validation,
                "production_settings": payload["production_settings"],
                "processing_started": False,
            }
        )
    errors = [
        f"{record['subject_id']}/{record['run']}: "
        f"{record['input_validation']['errors']}"
        for record in records
        if record["input_validation"]["status"] != "PASS"
    ]
    return {
        "created_at": timestamp(),
        "status": "PASS" if not errors and len(records) == 8 else "FAIL",
        "run_count": len(records),
        "records": records,
        "errors": errors,
        "processing_started": False,
        "real_data_smoke": "NOT YET AUTHORIZED",
        "note": (
            "Gate H initializer artifacts are planned prerequisites and are not "
            "required for the no-processing dry run."
        ),
    }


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
        writer.writerows(rows)


def _contract(
    raw_path: Path,
    sbref_path: Path,
    initializer_params_path: Path,
    *,
    expected_frames: int,
    synthetic: bool,
) -> dict[str, Any]:
    return {
        "method_id": METHOD_ID,
        "raw_path": str(raw_path.resolve()),
        "raw_sha256": sha256_file(raw_path),
        "sbref_path": str(sbref_path.resolve()),
        "sbref_sha256": sha256_file(sbref_path),
        "initializer_params_path": str(initializer_params_path.resolve()),
        "initializer_params_sha256": sha256_file(initializer_params_path),
        "expected_frames": int(expected_frames),
        "synthetic": bool(synthetic),
        "configuration_sha256": sha256_file(CONFIG_PATH),
        "initializer_configuration_sha256": sha256_file(INITIALIZER_CONFIG_PATH),
        "workflow_sha256": sha256_file(WORKFLOW_PATH),
        "pipeline_sha256": sha256_file(PIPELINE_PATH),
        "seed_module_sha256": sha256_file(SEED_PATH),
        "motion_module_sha256": sha256_file(MOTION_PATH),
        "method_b_module_sha256": sha256_file(METHOD_B_PATH),
        "initializer_module_sha256": sha256_file(INITIALIZER_MODULE_PATH),
        "gate_g_module_sha256": sha256_file(GATE_G_MODULE_PATH),
    }


def _contract_sha256(contract: dict[str, Any]) -> str:
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _atomic_output(output_dir: Path) -> Path:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial.",
            dir=str(output_dir.parent),
        )
    )


def validate_outputs(
    output_dir: Path,
    *,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    required_arrays = (
        "trajectory/initial_params.npy",
        "trajectory/refined_seed_params.npy",
        "trajectory/final_params.npy",
        "trajectory/lambda_velocity.npy",
        "trajectory/lambda_acceleration.npy",
        "trajectory/seed_reference_loss.npy",
        "trajectory/curvature.npy",
        "estimator_mask.npy",
    )
    arrays: dict[str, np.ndarray] = {}
    for name in required_arrays:
        path = output_dir / name
        if not path.is_file():
            errors.append(f"missing {name}")
            continue
        try:
            array = np.load(path, allow_pickle=False)
            if not np.all(np.isfinite(array)):
                errors.append(f"{name} contains NaN or infinity")
            arrays[name] = array
        except Exception as exc:
            errors.append(f"cannot read {name}: {exc}")
    final = arrays.get("trajectory/final_params.npy")
    frame_count = -1
    if final is not None:
        if final.ndim != 2 or final.shape[1] != 6:
            errors.append(f"final_params.npy has invalid shape {final.shape}")
        else:
            frame_count = int(final.shape[0])
            if expected_frames is not None and frame_count != int(expected_frames):
                errors.append(f"final frame count {frame_count} != {expected_frames}")
    for name in (
        "trajectory/initial_params.npy",
        "trajectory/refined_seed_params.npy",
    ):
        array = arrays.get(name)
        if array is not None and final is not None and array.shape != final.shape:
            errors.append(f"{name} shape {array.shape} != final shape {final.shape}")
    for name in (
        "trajectory/lambda_velocity.npy",
        "trajectory/lambda_acceleration.npy",
        "trajectory/seed_reference_loss.npy",
        "trajectory/curvature.npy",
    ):
        array = arrays.get(name)
        if array is not None and array.shape != (frame_count,):
            errors.append(f"{name} shape {array.shape} != ({frame_count},)")
    for name in ("voxel_matrices", "world_matrices", "flirt_matrices"):
        files = sorted((output_dir / "gate_g" / name).glob("MAT_*"))
        if len(files) != frame_count:
            errors.append(f"{name} matrix count {len(files)} != {frame_count}")
        for path in files:
            try:
                matrix = np.loadtxt(path)
                if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
                    errors.append(f"invalid matrix {path}")
                    break
            except Exception as exc:
                errors.append(f"cannot read matrix {path}: {exc}")
                break
    for name in (
        "trajectory/trajectory.tsv",
        "trajectory/stage_runtime.tsv",
        "estimator_mask.nii.gz",
        "provenance.json",
    ):
        if not (output_dir / name).is_file():
            errors.append(f"missing {name}")
    provenance_path = output_dir / "provenance.json"
    if provenance_path.is_file():
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            if provenance.get("method_id") != METHOD_ID:
                errors.append("provenance method identifier mismatch")
            if provenance.get("scientific_resampling_performed") is not False:
                errors.append("D0 trajectory runner must not resample")
            if provenance.get("corrected_image_generated") is not False:
                errors.append("D0 trajectory runner must not generate corrected images")
            for field, value in provenance.get("contract", {}).items():
                if field.endswith("_sha256") and (
                    not isinstance(value, str) or len(value) != 64
                ):
                    errors.append(f"invalid full SHA-256 in contract: {field}")
            if provenance.get("frame_count") != frame_count:
                errors.append("provenance frame count mismatch")
        except Exception as exc:
            errors.append(f"invalid provenance.json: {exc}")
    return {
        "validated_at": timestamp(),
        "output_dir": str(output_dir.resolve()),
        "frame_count": frame_count,
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }


def _resume_if_identical(
    output_dir: Path,
    contract: dict[str, Any],
    *,
    expected_frames: int,
) -> dict[str, Any] | None:
    if not output_dir.exists():
        return None
    validation = validate_outputs(output_dir, expected_frames=expected_frames)
    if validation["status"] != "PASS":
        raise GateIDynamicError(
            f"Existing D0 output is invalid; refusing overwrite: {validation['errors']}"
        )
    provenance = json.loads((output_dir / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("contract_sha256") != _contract_sha256(contract):
        raise GateIDynamicError(
            "Existing D0 output contract differs; refusing collision or unsafe resume"
        )
    return {
        "status": "PASS",
        "output_dir": str(output_dir.resolve()),
        "safe_resume": "SKIPPED_VALID_IDENTICAL_OUTPUT",
        "processing_started": False,
        "validation": validation,
    }


def execute(
    raw_path: Path,
    sbref_path: Path,
    initializer_params_path: Path,
    output_dir: Path,
    *,
    expected_frames: int,
    synthetic: bool = False,
) -> dict[str, Any]:
    payload = load_configuration()
    if not synthetic and os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE:
        raise GateIDynamicError(
            "Real-data D0 trajectory execution is not authorized. Set "
            f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only after explicit approval."
        )
    input_validation = validate_inputs(
        raw_path,
        sbref_path,
        initializer_params_path,
        expected_frames=expected_frames,
        require_initializer=True,
    )
    if input_validation["status"] != "PASS":
        raise GateIDynamicError(f"Input validation failed: {input_validation['errors']}")
    contract = _contract(
        raw_path,
        sbref_path,
        initializer_params_path,
        expected_frames=expected_frames,
        synthetic=synthetic,
    )
    resumed = _resume_if_identical(
        output_dir,
        contract,
        expected_frames=expected_frames,
    )
    if resumed is not None:
        return resumed

    source = load_nifti_geometry(raw_path)
    reference_geometry = load_nifti_geometry(sbref_path)
    validate_dynamic_geometry(source, reference_geometry)
    raw_image = nib.load(raw_path)
    sbref_image = nib.load(sbref_path)
    load_started = time.perf_counter()
    data = np.moveaxis(np.asarray(raw_image.dataobj, dtype=np.float32), -1, 0)
    reference = np.asarray(sbref_image.dataobj, dtype=np.float32)
    initial = np.load(initializer_params_path, allow_pickle=False).astype(np.float32)
    load_runtime = time.perf_counter() - load_started
    if not np.all(np.isfinite(data)) or not np.all(np.isfinite(reference)):
        raise GateIDynamicError("Raw fMRI or SBRef contains NaN or infinity")

    mask, mask_record = build_pair_mask(reference, reference, initializer_config())
    direct, smoother, quadratic_voxels, random_seed = (
        synthetic_configs(payload) if synthetic else production_configs(payload)
    )
    method_result = run_dynamic_adaptive_mcica_b(
        data,
        reference[None, ...],
        mask,
        initial,
        seed_config=direct,
        smoother_config=smoother,
        quadratic_voxels=quadratic_voxels,
        random_seed=random_seed,
    )
    final = np.asarray(method_result["params"], dtype=np.float32)
    refined = np.asarray(method_result["refined_seed_params"], dtype=np.float32)
    quadratic = method_result["quadratic_terms"]
    if final.shape != (int(expected_frames), 6) or not np.all(np.isfinite(final)):
        raise GateIDynamicError(f"Method B returned invalid parameters: {final.shape}")
    voxel, world, flirt = dynamic_params_to_matrices(
        final,
        source,
        reference_geometry,
    )

    partial = _atomic_output(output_dir)
    try:
        trajectory_dir = partial / "trajectory"
        trajectory_dir.mkdir(parents=True)
        np.save(trajectory_dir / "initial_params.npy", initial, allow_pickle=False)
        np.save(trajectory_dir / "refined_seed_params.npy", refined, allow_pickle=False)
        np.save(trajectory_dir / "final_params.npy", final, allow_pickle=False)
        for name in (
            "lambda_velocity",
            "lambda_acceleration",
            "q_badness",
            "q_normalized",
        ):
            np.save(
                trajectory_dir / f"{name}.npy",
                np.asarray(method_result[name], dtype=np.float64),
                allow_pickle=False,
            )
        np.save(
            trajectory_dir / "seed_reference_loss.npy",
            np.asarray(quadratic.seed_ref_loss, dtype=np.float64),
            allow_pickle=False,
        )
        np.save(
            trajectory_dir / "curvature.npy",
            np.asarray(quadratic.curvature, dtype=np.float64),
            allow_pickle=False,
        )
        np.save(partial / "estimator_mask.npy", mask.astype(np.uint8), allow_pickle=False)
        mask_image = nib.Nifti1Image(mask.astype(np.uint8), reference_geometry.affine)
        mask_image.set_qform(reference_geometry.affine, code=1)
        mask_image.set_sform(reference_geometry.affine, code=1)
        nib.save(mask_image, partial / "estimator_mask.nii.gz")

        seed_records = method_result["seed_records"]
        rows: list[dict[str, Any]] = []
        for index in range(int(expected_frames)):
            row: dict[str, Any] = {"timepoint": index}
            for prefix, values in (
                ("initial", initial),
                ("refined", refined),
                ("final", final),
            ):
                row.update(
                    {
                        f"{prefix}_{name}": float(values[index, column])
                        for column, name in enumerate(PARAMETER_NAMES)
                    }
                )
            row.update(
                {
                    "seed_initial_loss": float(seed_records[index]["initial_loss"]),
                    "seed_final_loss": float(seed_records[index]["final_loss"]),
                    "seed_optimizer_success": bool(seed_records[index]["success"]),
                    "seed_reverted_or_failed": not bool(
                        seed_records[index]["success"]
                    ),
                    "seed_reference_loss": float(quadratic.seed_ref_loss[index]),
                    "quadratic_curvature": float(quadratic.curvature[index]),
                    "lambda_velocity": float(method_result["lambda_velocity"][index]),
                    "lambda_acceleration": float(
                        method_result["lambda_acceleration"][index]
                    ),
                }
            )
            rows.append(row)
        _write_tsv(
            trajectory_dir / "trajectory.tsv",
            rows,
            ["timepoint"]
            + [f"initial_{name}" for name in PARAMETER_NAMES]
            + [f"refined_{name}" for name in PARAMETER_NAMES]
            + [f"final_{name}" for name in PARAMETER_NAMES]
            + [
                "seed_initial_loss",
                "seed_final_loss",
                "seed_optimizer_success",
                "seed_reverted_or_failed",
                "seed_reference_loss",
                "quadratic_curvature",
                "lambda_velocity",
                "lambda_acceleration",
            ],
        )
        stage_runtime = {
            "load_time_first_float32": float(load_runtime),
            **{
                key: float(value)
                for key, value in method_result["stage_runtime_seconds"].items()
            },
        }
        _write_tsv(
            trajectory_dir / "stage_runtime.tsv",
            [
                {"stage": stage, "wall_time_seconds": value}
                for stage, value in stage_runtime.items()
            ],
            ["stage", "wall_time_seconds"],
        )
        output_files = {
            "voxel_matrices": write_matrix_series(
                partial / "gate_g/voxel_matrices", voxel
            ),
            "world_matrices": write_matrix_series(
                partial / "gate_g/world_matrices", world
            ),
            "flirt_matrices": write_matrix_series(
                partial / "gate_g/flirt_matrices", flirt
            ),
        }
        provenance = {
            "schema_version": 1,
            "gate": "I",
            "component": "dynamic_method_b_trajectory",
            "created_at": timestamp(),
            "workflow_version": WORKFLOW_VERSION,
            "method_id": METHOD_ID,
            "method_implementation": method_result["method"],
            "synthetic": bool(synthetic),
            "frame_count": int(expected_frames),
            "processing_started": True,
            "scientific_resampling_performed": False,
            "corrected_image_generated": False,
            "input_array_order": "[T,X,Y,Z]",
            "reference_count": 1,
            "cross_run_reference_used": False,
            "fMRIReferenceReg_argument": "linear",
            "fMRIReferenceReg_effective_role": "NOT_APPLICABLE",
            "estimator_mask": {
                **mask_record,
                "source": "run-specific SBRef only",
                "fixed_across_frames": True,
                "brain_mask_claim": False,
            },
            "parameter_contract": payload["transform"],
            "production_settings": payload["production_settings"],
            "settings_used": {
                "profile": "synthetic_validation" if synthetic else "production",
                "direct_refine": asdict(direct),
                "temporal_smoother": asdict(smoother),
                "quadratic_voxels": int(quadratic_voxels),
                "random_seed": int(random_seed),
            },
            "stage_runtime_seconds": stage_runtime,
            "brain_radius_vox_95pct": method_result["brain_radius_vox_95pct"],
            "rotation_voxel_scale": method_result["rotation_voxel_scale"],
            "seed_reverted_or_failed_count": int(
                sum(not bool(record["success"]) for record in seed_records)
            ),
            "source_geometry": source.manifest_record(),
            "reference_geometry": reference_geometry.manifest_record(),
            "contract": contract,
            "contract_sha256": _contract_sha256(contract),
            "output_files": output_files,
            "real_data_smoke": (
                "SYNTHETIC ONLY" if synthetic else "EXPLICITLY AUTHORIZED"
            ),
        }
        rendered = json.dumps(provenance).replace(
            str(partial.resolve()),
            str(output_dir.resolve()),
        )
        write_json(partial / "provenance.json", json.loads(rendered))
        validation = validate_outputs(partial, expected_frames=expected_frames)
        if validation["status"] != "PASS":
            raise GateIDynamicError(
                f"Generated D0 output failed validation: {validation['errors']}"
            )
        validation["output_dir"] = str(output_dir.resolve())
        write_json(partial / "output_validation.json", validation)
        os.replace(partial, output_dir)
    except Exception:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return {
        "status": "PASS",
        "output_dir": str(output_dir.resolve()),
        "safe_resume": "NEW_OUTPUT",
        "processing_started": True,
        "validation": validate_outputs(output_dir, expected_frames=expected_frames),
    }


def _synthetic_reference(shape: tuple[int, int, int]) -> np.ndarray:
    grid = np.indices(shape, dtype=np.float64)
    first = np.exp(
        -(
            ((grid[0] - 0.32 * shape[0]) / 1.7) ** 2
            + ((grid[1] - 0.53 * shape[1]) / 2.1) ** 2
            + ((grid[2] - 0.61 * shape[2]) / 2.4) ** 2
        )
    )
    second = 0.6 * np.exp(
        -(
            ((grid[0] - 0.70 * shape[0]) / 1.4) ** 2
            + ((grid[1] - 0.31 * shape[1]) / 1.6) ** 2
            + ((grid[2] - 0.36 * shape[2]) / 1.5) ** 2
        )
    )
    return (first + second).astype(np.float32)


def synthetic_smoke(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise GateIDynamicError(f"Synthetic smoke output already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    fixture = Path(
        tempfile.mkdtemp(prefix="gate_i_dynamic_fixture_", dir=str(output_dir.parent))
    )
    try:
        shape = (11, 12, 13)
        reference = _synthetic_reference(shape)
        imposed = np.array(
            [
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
                [0.20, -0.10, 0.05, 0.10, -0.05, 0.10],
                [0.35, -0.15, 0.10, 0.15, -0.10, 0.20],
                [0.20, -0.05, 0.05, 0.05, -0.05, 0.10],
                [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
                [-0.20, 0.10, -0.05, -0.10, 0.05, -0.10],
            ],
            dtype=np.float32,
        )
        frames = np.stack(
            [
                apply_transform_from_array(reference, row, order=3)
                for row in imposed
            ],
            axis=-1,
        )
        affine = np.diag([-2.0, 2.0, 2.0, 1.0])
        raw_path = fixture / "synthetic_raw.nii.gz"
        sbref_path = fixture / "synthetic_sbref.nii.gz"
        raw_image = nib.Nifti1Image(frames, affine)
        raw_image.header.set_zooms((2.0, 2.0, 2.0, 0.72))
        raw_image.set_qform(affine, code=1)
        raw_image.set_sform(affine, code=1)
        sbref_image = nib.Nifti1Image(reference, affine)
        sbref_image.set_qform(affine, code=1)
        sbref_image.set_sform(affine, code=1)
        nib.save(raw_image, raw_path)
        nib.save(sbref_image, sbref_path)
        initial, _ = initialize_trajectory(
            np.moveaxis(frames, -1, 0),
            reference,
            initializer_config(),
        )
        initial_path = fixture / "initial_params.npy"
        np.save(initial_path, initial, allow_pickle=False)
        result = execute(
            raw_path,
            sbref_path,
            initial_path,
            output_dir,
            expected_frames=imposed.shape[0],
            synthetic=True,
        )
        resumed = execute(
            raw_path,
            sbref_path,
            initial_path,
            output_dir,
            expected_frames=imposed.shape[0],
            synthetic=True,
        )
        return {
            "status": result["validation"]["status"],
            "output_dir": str(output_dir.resolve()),
            "frame_count": int(imposed.shape[0]),
            "validation": result["validation"],
            "safe_resume": resumed["safe_resume"],
            "production_settings_unchanged": True,
            "scientific_resampling_performed": False,
            "real_data_processing_started": False,
        }
    finally:
        if fixture.exists():
            shutil.rmtree(fixture)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("dry-run-all")

    validate = subparsers.add_parser("validate-output")
    validate.add_argument("--output-dir", type=Path, required=True)
    validate.add_argument("--expected-frames", type=int)

    smoke = subparsers.add_parser("synthetic-smoke")
    smoke.add_argument("--output-dir", type=Path, required=True)

    execute_parser = subparsers.add_parser("execute-single")
    execute_parser.add_argument("--raw", type=Path, required=True)
    execute_parser.add_argument("--sbref", type=Path, required=True)
    execute_parser.add_argument("--initializer-params", type=Path, required=True)
    execute_parser.add_argument("--output-dir", type=Path, required=True)
    execute_parser.add_argument("--expected-frames", type=int, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "dry-run-all":
            result = dry_run_all()
        elif args.command == "validate-output":
            result = validate_outputs(
                args.output_dir,
                expected_frames=args.expected_frames,
            )
        elif args.command == "synthetic-smoke":
            result = synthetic_smoke(args.output_dir)
        else:
            result = execute(
                args.raw,
                args.sbref,
                args.initializer_params,
                args.output_dir,
                expected_frames=args.expected_frames,
                synthetic=False,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("status", "PASS") == "PASS" else 1
    except (GateIDynamicError, TransformAdapterError) as exc:
        print(f"Gate I D0 error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
