#!/usr/bin/env python3
"""Gate H frozen physical initializer orchestration.

Discovery, validation, dry-run, and synthetic-smoke modes are safe development
operations. Real HCP frame processing requires an explicit command flag and
the external authorization environment variable documented below.
"""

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
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml

from dynamic_adaptive_mcica.initializer import (
    InitializerError,
    PrincipalAxesInitializerConfig,
    estimate_principal_axes_initializer,
)
from dynamic_adaptive_mcica.nifti_adapter import (
    TransformAdapterError,
    dynamic_params_to_matrices,
    load_nifti_geometry,
    sha256_file,
    validate_dynamic_geometry,
    write_json,
    write_matrix_series,
)
from dynamic_adaptive_mcica.transforms import apply_transform_from_array


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
CONFIG_PATH = (
    PROJECT_ROOT
    / "HCP_validation/config/initializer/phase1_principal_axes_to_sbref.yaml"
)
MANIFEST_PATH = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
OUTPUT_ROOT = PROJECT_ROOT / "HCP_validation/outputs"
MODULE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/initializer.py"
GATE_G_MODULE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/nifti_adapter.py"
WORKFLOW_PATH = Path(__file__).resolve()
PHASE1_SYNTHETIC_SOURCE = Path(
    "/scratch/earasteh/MCICA/Phase1_Extended MCICA/"
    "Step3/Code/mcica/synthetic.py"
)
PHASE1_LIAO_SOURCE = Path(
    "/scratch/earasteh/MCICA/Phase1_Extended MCICA/"
    "Step3/Code/mcica/methods/baseline_mcica_liao.py"
)
METHOD_ID = "phase1_principal_axes_to_run_specific_sbref_physical_initializer"
AUTHORIZATION_VARIABLE = "GATE_H_REAL_DATA_AUTHORIZED"
AUTHORIZATION_VALUE = "YES"
WORKFLOW_VERSION = "1.0.0"


class GateHError(RuntimeError):
    """Gate H orchestration or output validation error."""


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def load_configuration(path: Path = CONFIG_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("gate") != "H":
        raise GateHError(f"Invalid Gate H configuration: {path}")
    if payload["method"]["identifier"] != METHOD_ID:
        raise GateHError("Gate H method identifier does not match the frozen method")
    if payload["failure_policy"]["identity_fallback"] is not False:
        raise GateHError("Gate H configuration must fail closed without identity fallback")
    return payload


def initializer_config(payload: dict[str, Any]) -> PrincipalAxesInitializerConfig:
    return PrincipalAxesInitializerConfig(**payload["settings"])


def discover_units(manifest_path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8"), delimiter="\t"))
    if len(rows) != 8:
        raise GateHError(f"Expected exactly eight run units, found {len(rows)}")
    keys = {(row["subject_id"], row["run"]) for row in rows}
    if len(keys) != 8:
        raise GateHError("Gate H manifest contains duplicate subject/run units")
    return rows


def validate_unit(row: dict[str, str]) -> dict[str, Any]:
    errors: list[str] = []
    try:
        source = load_nifti_geometry(row["raw_fmri"])
        reference = load_nifti_geometry(row["sbref"])
        validate_dynamic_geometry(source, reference)
        image = nib.load(row["raw_fmri"])
        if len(image.shape) != 4:
            errors.append(f"raw fMRI is not 4D: {image.shape}")
        elif int(image.shape[3]) != int(row["expected_frames"]):
            errors.append(
                f"raw frame count {image.shape[3]} != {row['expected_frames']}"
            )
        sbref_image = nib.load(row["sbref"])
        if len(sbref_image.shape) != 3:
            errors.append(f"SBRef is not a singleton 3D image: {sbref_image.shape}")
    except (TransformAdapterError, OSError, ValueError) as exc:
        errors.append(str(exc))
    return {
        "subject_id": row["subject_id"],
        "run": row["run"],
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "processing_started": False,
    }


def dry_run_record(row: dict[str, str], output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    config = load_configuration()
    validation = validate_unit(row)
    output = (
        output_root
        / "dynamic_adaptive_mcica_no_gdc_nonparity"
        / "initializers"
        / METHOD_ID
        / f"sub-{row['subject_id']}"
        / row["run"]
    )
    return {
        "subject_id": row["subject_id"],
        "run": row["run"],
        "input_validation": validation,
        "source": row["raw_fmri"],
        "reference": row["sbref"],
        "expected_frames": int(row["expected_frames"]),
        "output_dir": str(output),
        "method_id": METHOD_ID,
        "gdc_mode": config["analysis"]["gdc_mode"],
        "hcp_parity": config["analysis"]["hcp_parity"],
        "processing_started": False,
        "real_data_smoke": "NOT YET AUTHORIZED",
    }


def dry_run_all(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    records = [dry_run_record(row) for row in discover_units(manifest_path)]
    errors = [
        f"{record['subject_id']}/{record['run']}: {record['input_validation']['errors']}"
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
    }


def _atomic_output(output_dir: Path) -> Path:
    if output_dir.exists():
        raise GateHError(f"Output path already exists; refusing collision: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial.",
            dir=str(output_dir.parent),
        )
    )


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


def _process_frames(
    raw_path: Path,
    sbref_path: Path,
    config: PrincipalAxesInitializerConfig,
    *,
    expected_frames: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    raw = nib.load(str(raw_path))
    sbref_image = nib.load(str(sbref_path))
    if len(raw.shape) != 4 or int(raw.shape[3]) != int(expected_frames):
        raise GateHError(
            f"raw image shape {raw.shape} does not match expected frame count {expected_frames}"
        )
    if tuple(sbref_image.shape) != tuple(raw.shape[:3]):
        raise GateHError("raw/SBRef spatial shapes differ")
    reference = np.asarray(sbref_image.dataobj, dtype=np.float32)
    params: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for index in range(int(expected_frames)):
        started = time.perf_counter()
        frame = np.asarray(raw.dataobj[..., index], dtype=np.float32)
        estimate, record = estimate_principal_axes_initializer(
            frame,
            reference,
            config,
        )
        params.append(estimate)
        records.append(
            {
                "timepoint": index,
                "runtime_seconds": time.perf_counter() - started,
                "tx_vox": float(estimate[0]),
                "ty_vox": float(estimate[1]),
                "tz_vox": float(estimate[2]),
                "rx_deg": float(estimate[3]),
                "ry_deg": float(estimate[4]),
                "rz_deg": float(estimate[5]),
                **record,
            }
        )
    return np.stack(params, axis=0).astype(np.float32), records


def execute(
    raw_path: Path,
    sbref_path: Path,
    output_dir: Path,
    *,
    expected_frames: int,
    synthetic: bool = False,
) -> dict[str, Any]:
    payload = load_configuration()
    if not synthetic:
        if os.environ.get(AUTHORIZATION_VARIABLE) != AUTHORIZATION_VALUE:
            raise GateHError(
                "Real-data Gate H execution is not authorized. Set "
                f"{AUTHORIZATION_VARIABLE}={AUTHORIZATION_VALUE} only after explicit approval."
            )
    source = load_nifti_geometry(raw_path)
    reference = load_nifti_geometry(sbref_path)
    validate_dynamic_geometry(source, reference)
    params, records = _process_frames(
        raw_path,
        sbref_path,
        initializer_config(payload),
        expected_frames=expected_frames,
    )
    voxel, world, flirt = dynamic_params_to_matrices(params, source, reference)

    partial = _atomic_output(output_dir)
    try:
        np.save(partial / "initial_params.npy", params, allow_pickle=False)
        parameter_rows = [
            {
                "timepoint": index,
                "tx_vox": float(row[0]),
                "ty_vox": float(row[1]),
                "tz_vox": float(row[2]),
                "rx_deg": float(row[3]),
                "ry_deg": float(row[4]),
                "rz_deg": float(row[5]),
            }
            for index, row in enumerate(params)
        ]
        parameter_columns = [
            "timepoint",
            "tx_vox",
            "ty_vox",
            "tz_vox",
            "rx_deg",
            "ry_deg",
            "rz_deg",
        ]
        _write_tsv(partial / "initial_params.tsv", parameter_rows, parameter_columns)
        diagnostic_columns = [
            "timepoint",
            "runtime_seconds",
            "tx_vox",
            "ty_vox",
            "tz_vox",
            "rx_deg",
            "ry_deg",
            "rz_deg",
            "mask_policy",
            "mask_threshold",
            "mask_voxel_count",
            "sampled_score_voxel_count",
            "mean_coordinate_displacement_vox",
            "success",
            "fallback_used",
            "failure_reason",
        ]
        _write_tsv(partial / "frame_diagnostics.tsv", records, diagnostic_columns)
        output_files = {
            "voxel_matrices": write_matrix_series(partial / "voxel_matrices", voxel),
            "world_matrices": write_matrix_series(partial / "world_matrices", world),
            "flirt_matrices": write_matrix_series(partial / "flirt_matrices", flirt),
        }
        provenance = {
            "schema_version": 1,
            "gate": "H",
            "created_at": timestamp(),
            "workflow_version": WORKFLOW_VERSION,
            "method_id": METHOD_ID,
            "method_description": payload["method"]["description"],
            "source_frame": str(raw_path.resolve()),
            "run_specific_sbref": str(sbref_path.resolve()),
            "frame_count": int(expected_frames),
            "synthetic": bool(synthetic),
            "processing_started": True,
            "scientific_resampling_performed": False,
            "corrected_image_generated": False,
            "pca_weights_used_as_motion_parameters": False,
            "transform_direction": "source frame to run-specific SBRef",
            "parameter_contract": {
                "order": payload["transform"]["parameter_order"],
                "translation": "voxels",
                "rotation": "degrees",
                "euler_composition": "Rz @ Ry @ Rx",
                "rotation_center": "(spatial_shape - 1) / 2",
            },
            "settings": payload["settings"],
            "failure_policy": payload["failure_policy"],
            "source_geometry": source.manifest_record(),
            "reference_geometry": reference.manifest_record(),
            "configuration_sha256": sha256_file(CONFIG_PATH),
            "initializer_module_sha256": sha256_file(MODULE_PATH),
            "gate_g_module_sha256": sha256_file(GATE_G_MODULE_PATH),
            "workflow_sha256": sha256_file(WORKFLOW_PATH),
            "phase1_principal_axes_source_sha256": sha256_file(
                PHASE1_SYNTHETIC_SOURCE
            ),
            "phase1_liao_source_sha256": sha256_file(PHASE1_LIAO_SOURCE),
            "input_header_fingerprints": {
                "source": hashlib.sha256(
                    json.dumps(
                        source.manifest_record(),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
                "reference": hashlib.sha256(
                    json.dumps(
                        reference.manifest_record(),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            },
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
            raise GateHError(f"Gate H output validation failed: {validation['errors']}")
        validation["output_dir"] = str(output_dir.resolve())
        write_json(partial / "output_validation.json", validation)
        os.replace(partial, output_dir)
    except Exception:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return json.loads((output_dir / "provenance.json").read_text(encoding="utf-8"))


def validate_outputs(output_dir: Path, *, expected_frames: int | None = None) -> dict[str, Any]:
    errors: list[str] = []
    params_path = output_dir / "initial_params.npy"
    frame_count = -1
    if not params_path.is_file():
        errors.append("missing initial_params.npy")
    else:
        try:
            params = np.load(params_path, allow_pickle=False)
            if params.ndim != 2 or params.shape[1] != 6:
                errors.append(f"initial_params.npy has invalid shape {params.shape}")
            elif not np.all(np.isfinite(params)):
                errors.append("initial_params.npy contains NaN or infinity")
            else:
                frame_count = int(params.shape[0])
                if expected_frames is not None and frame_count != int(expected_frames):
                    errors.append(
                        f"initializer frame count {frame_count} != {expected_frames}"
                    )
        except Exception as exc:
            errors.append(f"cannot read initial_params.npy: {exc}")
    for name in ("initial_params.tsv", "frame_diagnostics.tsv", "provenance.json"):
        if not (output_dir / name).is_file():
            errors.append(f"missing {name}")
    for directory_name in ("voxel_matrices", "world_matrices", "flirt_matrices"):
        directory = output_dir / directory_name
        files = sorted(directory.glob("MAT_*")) if directory.is_dir() else []
        if len(files) != frame_count:
            errors.append(
                f"{directory_name} matrix count {len(files)} != {frame_count}"
            )
        for path in files:
            try:
                matrix = np.loadtxt(path)
                if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
                    errors.append(f"invalid matrix: {path}")
                    break
            except Exception as exc:
                errors.append(f"cannot read matrix {path}: {exc}")
                break
    provenance_path = output_dir / "provenance.json"
    if provenance_path.is_file():
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            for field in (
                "configuration_sha256",
                "initializer_module_sha256",
                "gate_g_module_sha256",
                "workflow_sha256",
                "phase1_principal_axes_source_sha256",
                "phase1_liao_source_sha256",
            ):
                if not isinstance(provenance.get(field), str) or len(provenance[field]) != 64:
                    errors.append(f"invalid provenance checksum field: {field}")
            if provenance.get("scientific_resampling_performed") is not False:
                errors.append("Gate H must not perform scientific resampling")
            if provenance.get("pca_weights_used_as_motion_parameters") is not False:
                errors.append("Gate H must not use PCA weights as motion parameters")
        except Exception as exc:
            errors.append(f"invalid provenance.json: {exc}")
    return {
        "validated_at": timestamp(),
        "output_dir": str(output_dir.resolve()),
        "frame_count": frame_count,
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }


def _synthetic_reference(shape: tuple[int, int, int]) -> np.ndarray:
    grid = np.indices(shape, dtype=np.float64)
    first = np.exp(
        -0.5
        * (
            ((grid[0] - 0.33 * shape[0]) / 2.8) ** 2
            + ((grid[1] - 0.53 * shape[1]) / 4.1) ** 2
            + ((grid[2] - 0.61 * shape[2]) / 5.4) ** 2
        )
    )
    second = 0.55 * np.exp(
        -0.5
        * (
            ((grid[0] - 0.69 * shape[0]) / 2.0) ** 2
            + ((grid[1] - 0.31 * shape[1]) / 2.6) ** 2
            + ((grid[2] - 0.38 * shape[2]) / 2.3) ** 2
        )
    )
    return (first + second).astype(np.float32)


def synthetic_smoke(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise GateHError(f"Synthetic smoke output already exists: {output_dir}")
    fixture = Path(tempfile.mkdtemp(prefix="gate_h_fixture_", dir=str(output_dir.parent)))
    try:
        shape = (25, 27, 29)
        reference = _synthetic_reference(shape)
        imposed = np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.5, -0.25, 0.1, 0.0, 0.0, 0.0],
                [-0.75, 0.4, -0.2, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, -0.5, 0.75],
                [0.25, 0.1, -0.3, -0.75, 0.5, -0.5],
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
        provenance = execute(
            raw_path,
            sbref_path,
            output_dir,
            expected_frames=imposed.shape[0],
            synthetic=True,
        )
        validation = validate_outputs(output_dir, expected_frames=imposed.shape[0])
        return {
            "status": validation["status"],
            "output_dir": str(output_dir.resolve()),
            "frame_count": imposed.shape[0],
            "validation": validation,
            "provenance": provenance,
            "processing_started": True,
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
            args.output_dir.parent.mkdir(parents=True, exist_ok=True)
            result = synthetic_smoke(args.output_dir)
        else:
            result = execute(
                args.raw,
                args.sbref,
                args.output_dir,
                expected_frames=args.expected_frames,
                synthetic=False,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("status", "PASS") == "PASS" else 1
    except (GateHError, InitializerError, TransformAdapterError) as exc:
        print(f"Gate H error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

