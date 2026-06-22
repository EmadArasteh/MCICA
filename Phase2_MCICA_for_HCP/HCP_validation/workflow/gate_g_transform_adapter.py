#!/usr/bin/env python3
"""Gate G affine-aware Dynamic/FSL to NIfTI-world transform adapter.

This workflow converts transforms only.  It never reads image voxel data,
resamples a frame, launches HCP processing, or submits a scheduler job.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from dynamic_adaptive_mcica.nifti_adapter import (
    TransformAdapterError,
    convert_flirt_series_to_world,
    dynamic_params_to_matrices,
    load_matrix_series,
    load_nifti_geometry,
    matrix_series_roundtrip_error,
    sha256_file,
    validate_rigid_world_matrix,
    world_parameter_diagnostics,
    write_json,
    write_matrix_series,
)


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
CONFIG_PATH = PROJECT_ROOT / "HCP_validation/config/transform/gate_g_transform_adapter.yaml"
MANIFEST_PATH = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
MODULE_PATH = PROJECT_ROOT / "src/dynamic_adaptive_mcica/nifti_adapter.py"
SCRIPT_PATH = Path(__file__).resolve()
MAT_PATTERN = re.compile(r"^MAT_(\d+)$")
ADAPTER_VERSION = "1.0.0"


class GateGError(RuntimeError):
    """Gate G orchestration or output-validation failure."""


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def load_configuration(path: Path = CONFIG_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("gate") != "G":
        raise GateGError(f"Invalid Gate G configuration: {path}")
    return payload


def canonical_json_sha256(payload: dict[str, Any]) -> str:
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def geometry_fingerprint(geometry: object) -> str:
    record = geometry.manifest_record()
    record.pop("path", None)
    return canonical_json_sha256(record)


def load_dynamic_params(path: Path) -> np.ndarray:
    if not path.is_file():
        raise GateGError(f"Dynamic parameter file does not exist: {path}")
    try:
        if path.suffix == ".npy":
            params = np.load(path, allow_pickle=False)
        else:
            params = np.loadtxt(path, dtype=np.float64)
    except Exception as exc:
        raise GateGError(f"Cannot load Dynamic parameters {path}: {exc}") from exc
    params = np.asarray(params, dtype=np.float64)
    if params.ndim == 1 and params.size == 6:
        params = params.reshape(1, 6)
    if params.ndim != 2 or params.shape[1] != 6 or params.shape[0] < 1:
        raise GateGError(f"Dynamic parameters must have shape [T,6], got {params.shape}")
    if not np.all(np.isfinite(params)):
        raise GateGError("Dynamic parameters contain NaN or infinity")
    return params


def discover_flirt_matrices(directory: Path, expected_count: int | None = None) -> list[Path]:
    if not directory.is_dir():
        raise GateGError(f"FLIRT matrix directory does not exist: {directory}")
    indexed: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = MAT_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            indexed.append((int(match.group(1)), path))
    indexed.sort()
    if not indexed:
        raise GateGError(f"No MAT_NNNN files found in {directory}")
    indices = [index for index, _ in indexed]
    if indices != list(range(len(indices))):
        raise GateGError(f"FLIRT matrix indices are not contiguous from zero: {indices[:10]}")
    if expected_count is not None and len(indexed) != expected_count:
        raise GateGError(
            f"Expected {expected_count} FLIRT matrices, found {len(indexed)} in {directory}"
        )
    return [path for _, path in indexed]


def _prepare_atomic_output(output_dir: Path) -> Path:
    if output_dir.exists():
        raise GateGError(f"Output path already exists; refusing collision: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial.",
            dir=str(output_dir.parent),
        )
    )


def _commit_atomic_output(partial: Path, output_dir: Path) -> None:
    os.replace(partial, output_dir)


def _write_parameter_table(
    path: Path,
    params: np.ndarray,
    diagnostics: np.ndarray,
) -> None:
    columns = (
        "timepoint",
        "tx_vox",
        "ty_vox",
        "tz_vox",
        "rx_deg",
        "ry_deg",
        "rz_deg",
        "tx_mm_ras",
        "ty_mm_ras",
        "tz_mm_ras",
        "rx_rad_ras",
        "ry_rad_ras",
        "rz_rad_ras",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        for index, (original, converted) in enumerate(zip(params, diagnostics, strict=True)):
            writer.writerow(
                [index]
                + [f"{float(value):.17g}" for value in original]
                + [f"{float(value):.17g}" for value in converted]
            )


def _base_provenance(
    *,
    mode: str,
    source: object,
    reference: object,
    input_path: Path,
    frame_count: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "gate": "G",
        "adapter_version": ADAPTER_VERSION,
        "created_at": timestamp(),
        "mode": mode,
        "processing_started": False,
        "resampling_performed": False,
        "common_transform_contract": {
            "direction": "source frame to run-specific SBRef",
            "equation": "x_reference_world = W_t × x_source_world",
            "coordinates": "NIfTI RAS+ world millimetres",
            "representation": "active 4x4 homogeneous rigid matrix",
        },
        "fsl_matrix_contract": {
            "equation": "x_sbref_FSL = MAT_t × x_frame_FSL",
            "coordinates": "FSL scaled-mm, fixed-handedness",
            "direct_nifti_voxel_or_world_affine": False,
        },
        "source_geometry": source.manifest_record(),
        "reference_geometry": reference.manifest_record(),
        "source_geometry_fingerprint_sha256": geometry_fingerprint(source),
        "reference_geometry_fingerprint_sha256": geometry_fingerprint(reference),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path) if input_path.is_file() else None,
        "frame_count": int(frame_count),
        "configuration_path": str(CONFIG_PATH),
        "configuration_sha256": sha256_file(CONFIG_PATH),
        "configuration_contract_sha256": canonical_json_sha256(config),
        "adapter_module_sha256": sha256_file(MODULE_PATH),
        "workflow_sha256": sha256_file(SCRIPT_PATH),
    }


def validate_output_directory(output_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    manifest_path = output_dir / "provenance.json"
    validation: dict[str, Any] = {
        "validated_at": timestamp(),
        "output_dir": str(output_dir.resolve()),
        "status": "FAIL",
        "errors": errors,
    }
    if not manifest_path.is_file():
        errors.append("missing provenance.json")
        return validation
    try:
        provenance = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid provenance.json: {exc}")
        return validation

    expected = int(provenance.get("frame_count", -1))
    mode = provenance.get("mode")
    required_directories = ["world_matrices"]
    if mode == "dynamic":
        required_directories.extend(["voxel_matrices", "flirt_matrices"])
        if not (output_dir / "motion_parameters.tsv").is_file():
            errors.append("missing motion_parameters.tsv")
    for name in required_directories:
        directory = output_dir / name
        try:
            paths = discover_flirt_matrices(directory, expected_count=expected)
            matrices = load_matrix_series(paths, label=name)
            if name == "world_matrices":
                for index, matrix in enumerate(matrices):
                    validate_rigid_world_matrix(
                        matrix,
                        label=f"world matrix {index}",
                    )
        except (GateGError, TransformAdapterError) as exc:
            errors.append(str(exc))

    listed = provenance.get("output_files", {})
    for category, records in listed.items():
        if not isinstance(records, list):
            errors.append(f"invalid output file record category: {category}")
            continue
        for record in records:
            path = Path(record.get("path", ""))
            expected_hash = record.get("sha256")
            if not path.is_file():
                candidate = output_dir / category / path.name
                if candidate.is_file():
                    path = candidate
            if not path.is_file():
                errors.append(f"missing recorded output: {path}")
            elif expected_hash != sha256_file(path):
                errors.append(f"checksum mismatch: {path}")

    parameter_record = provenance.get("motion_parameters_tsv")
    if isinstance(parameter_record, dict):
        parameter_path = Path(parameter_record.get("path", ""))
        if not parameter_path.is_file():
            candidate = output_dir / "motion_parameters.tsv"
            if candidate.is_file():
                parameter_path = candidate
        if not parameter_path.is_file():
            errors.append(f"missing recorded output: {parameter_path}")
        elif parameter_record.get("sha256") != sha256_file(parameter_path):
            errors.append(f"checksum mismatch: {parameter_path}")

    validation["frame_count"] = expected
    validation["mode"] = mode
    validation["status"] = "PASS" if not errors else "FAIL"
    return validation


def convert_dynamic(
    params_path: Path,
    source_path: Path,
    reference_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    config = load_configuration()
    params = load_dynamic_params(params_path)
    source = load_nifti_geometry(source_path)
    reference = load_nifti_geometry(reference_path)
    voxel, world, flirt = dynamic_params_to_matrices(params, source, reference)
    diagnostics = world_parameter_diagnostics(params, world, source)
    roundtrip = matrix_series_roundtrip_error(world, source, reference)
    partial = _prepare_atomic_output(output_dir)
    try:
        output_files = {
            "voxel_matrices": write_matrix_series(partial / "voxel_matrices", voxel),
            "world_matrices": write_matrix_series(partial / "world_matrices", world),
            "flirt_matrices": write_matrix_series(partial / "flirt_matrices", flirt),
        }
        parameter_table = partial / "motion_parameters.tsv"
        _write_parameter_table(parameter_table, params, diagnostics)
        provenance = _base_provenance(
            mode="dynamic",
            source=source,
            reference=reference,
            input_path=params_path,
            frame_count=params.shape[0],
            config=config,
        )
        provenance.update(
            {
                "dynamic_parameter_contract": {
                    "input_order": [
                        "tx_vox",
                        "ty_vox",
                        "tz_vox",
                        "rx_deg",
                        "ry_deg",
                        "rz_deg",
                    ],
                    "euler_composition": "Rz @ Ry @ Rx",
                    "rotation_center": "(spatial_shape - 1) / 2 in voxel coordinates",
                    "original_parameters_preserved": True,
                },
                "world_to_flirt_to_world_max_abs_error": roundtrip,
                "motion_parameters_tsv": {
                    "path": str((output_dir / "motion_parameters.tsv").resolve()),
                    "sha256": sha256_file(parameter_table),
                },
                "output_files": output_files,
            }
        )
        # Output paths are recorded using their final rather than partial names.
        rendered = json.dumps(provenance)
        provenance = json.loads(rendered.replace(str(partial.resolve()), str(output_dir.resolve())))
        write_json(partial / "provenance.json", provenance)
        validation = validate_output_directory(partial)
        if validation["status"] != "PASS":
            raise GateGError(f"Generated Dynamic output failed validation: {validation['errors']}")
        validation["output_dir"] = str(output_dir.resolve())
        write_json(partial / "output_validation.json", validation)
        _commit_atomic_output(partial, output_dir)
    except Exception:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return json.loads((output_dir / "provenance.json").read_text(encoding="utf-8"))


def convert_flirt(
    matrix_dir: Path,
    source_path: Path,
    reference_path: Path,
    output_dir: Path,
    *,
    expected_count: int | None = None,
) -> dict[str, Any]:
    config = load_configuration()
    paths = discover_flirt_matrices(matrix_dir, expected_count=expected_count)
    source = load_nifti_geometry(source_path)
    reference = load_nifti_geometry(reference_path)
    flirt = load_matrix_series(paths, label="FLIRT")
    world = convert_flirt_series_to_world(flirt, source, reference)
    roundtrip = matrix_series_roundtrip_error(world, source, reference)
    partial = _prepare_atomic_output(output_dir)
    try:
        output_files = {
            "world_matrices": write_matrix_series(partial / "world_matrices", world),
        }
        provenance = _base_provenance(
            mode="flirt",
            source=source,
            reference=reference,
            input_path=matrix_dir,
            frame_count=flirt.shape[0],
            config=config,
        )
        provenance.update(
            {
                "input_matrix_files": [
                    {
                        "index": index,
                        "path": str(path.resolve()),
                        "sha256": sha256_file(path),
                    }
                    for index, path in enumerate(paths)
                ],
                "world_to_flirt_to_world_max_abs_error": roundtrip,
                "output_files": output_files,
            }
        )
        rendered = json.dumps(provenance)
        provenance = json.loads(rendered.replace(str(partial.resolve()), str(output_dir.resolve())))
        write_json(partial / "provenance.json", provenance)
        validation = validate_output_directory(partial)
        if validation["status"] != "PASS":
            raise GateGError(f"Generated FLIRT output failed validation: {validation['errors']}")
        validation["output_dir"] = str(output_dir.resolve())
        write_json(partial / "output_validation.json", validation)
        _commit_atomic_output(partial, output_dir)
    except Exception:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return json.loads((output_dir / "provenance.json").read_text(encoding="utf-8"))


def audit_hcp_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    rows = list(csv.DictReader(manifest_path.open(encoding="utf-8"), delimiter="\t"))
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    if len(rows) != 8:
        errors.append(f"expected exactly eight manifest rows, found {len(rows)}")
    for row in rows:
        try:
            source = load_nifti_geometry(row["raw_fmri"])
            reference = load_nifti_geometry(row["sbref"])
            dynamic_params_to_matrices(np.zeros((1, 6)), source, reference)
            records.append(
                {
                    "subject_id": row["subject_id"],
                    "run": row["run"],
                    "shape": list(source.shape),
                    "source_affine_determinant": source.affine_determinant,
                    "reference_affine_determinant": reference.affine_determinant,
                    "voxel_sizes_mm": list(source.voxel_sizes_mm),
                    "source_affine_policy": source.affine_source,
                    "reference_affine_policy": reference.affine_source,
                    "status": "PASS",
                }
            )
        except (TransformAdapterError, GateGError) as exc:
            errors.append(f"{row.get('subject_id')}/{row.get('run')}: {exc}")
    return {
        "audited_at": timestamp(),
        "manifest": str(manifest_path.resolve()),
        "run_count": len(rows),
        "records": records,
        "errors": errors,
        "status": "PASS" if not errors and len(records) == 8 else "FAIL",
        "processing_started": False,
        "resampling_performed": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    dynamic = subparsers.add_parser("dynamic", help="convert Dynamic [T,6] parameters")
    dynamic.add_argument("--params", type=Path, required=True)
    dynamic.add_argument("--source", type=Path, required=True)
    dynamic.add_argument("--reference", type=Path, required=True)
    dynamic.add_argument("--output-dir", type=Path, required=True)

    flirt = subparsers.add_parser("flirt", help="convert Gate E FLIRT matrices")
    flirt.add_argument("--matrix-dir", type=Path, required=True)
    flirt.add_argument("--source", type=Path, required=True)
    flirt.add_argument("--reference", type=Path, required=True)
    flirt.add_argument("--output-dir", type=Path, required=True)
    flirt.add_argument("--expected-count", type=int)

    validate = subparsers.add_parser("validate-output", help="validate an adapter output")
    validate.add_argument("--output-dir", type=Path, required=True)

    audit = subparsers.add_parser("audit-hcp-geometry", help="validate all eight HCP headers")
    audit.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    audit.add_argument("--json-output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "dynamic":
            result = convert_dynamic(args.params, args.source, args.reference, args.output_dir)
        elif args.command == "flirt":
            result = convert_flirt(
                args.matrix_dir,
                args.source,
                args.reference,
                args.output_dir,
                expected_count=args.expected_count,
            )
        elif args.command == "validate-output":
            result = validate_output_directory(args.output_dir)
        else:
            result = audit_hcp_manifest(args.manifest)
            if args.json_output:
                args.json_output.parent.mkdir(parents=True, exist_ok=True)
                write_json(args.json_output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("status", "PASS") == "PASS" else 1
    except (GateGError, TransformAdapterError) as exc:
        print(f"Gate G error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
