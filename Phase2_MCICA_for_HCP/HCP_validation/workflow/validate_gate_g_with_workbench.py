#!/usr/bin/env python3
"""Bounded independent Gate G cross-check with frozen-container Workbench."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np

from dynamic_adaptive_mcica.nifti_adapter import (
    flirt_to_world_matrix,
    load_nifti_geometry,
    sha256_file,
    world_to_flirt_matrix,
    write_json,
)
from dynamic_adaptive_mcica.transforms import rotation_matrix_from_euler_deg


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
SIF = PROJECT_ROOT / "HCP_validation/containers/qunex_suite-1.4.3.sif"
WORKBENCH = "/opt/workbench/workbench/bin_linux64/wb_command"
EXPECTED_SIF_SHA256 = "af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34"
DEFAULT_REPORT = PROJECT_ROOT / "HCP_validation/reports/gate_g_workbench_crosscheck.json"


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def save_image(path: Path, shape: tuple[int, int, int], affine: np.ndarray) -> None:
    image = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, path)


def validate(report_path: Path) -> dict[str, object]:
    actual_hash = sha256_file(SIF)
    if actual_hash != EXPECTED_SIF_SHA256:
        raise RuntimeError(
            f"Frozen QuNex SIF checksum mismatch: {actual_hash} != {EXPECTED_SIF_SHA256}"
        )

    with tempfile.TemporaryDirectory(prefix="gate_g_workbench_") as temporary:
        root = Path(temporary)
        source_path = root / "source.nii.gz"
        reference_path = root / "reference.nii.gz"
        world_path = root / "world.txt"
        workbench_flirt_path = root / "workbench_flirt.txt"
        workbench_world_path = root / "workbench_world.txt"

        source_affine = np.array(
            [
                [-1.931851653, -0.51763809, 0.0, 90.0],
                [-0.51763809, 1.931851653, 0.0, -126.0],
                [0.0, 0.0, 2.0, -72.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        reference_affine = np.array(
            [
                [2.0, 0.0, 0.0, -30.0],
                [0.0, 2.0, 0.0, -40.0],
                [0.0, 0.0, 2.0, -50.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        save_image(source_path, (11, 12, 13), source_affine)
        save_image(reference_path, (14, 15, 16), reference_affine)
        source = load_nifti_geometry(source_path)
        reference = load_nifti_geometry(reference_path)

        world = np.eye(4, dtype=np.float64)
        world[:3, :3] = rotation_matrix_from_euler_deg(1.25, -2.5, 3.75)
        world[:3, 3] = [4.5, -6.25, 7.75]
        np.savetxt(world_path, world, fmt="%.17g")

        command_to_flirt = [
            "apptainer",
            "exec",
            "--cleanenv",
            "--bind",
            f"{root}:{root}",
            str(SIF),
            WORKBENCH,
            "-convert-affine",
            "-from-world",
            str(world_path),
            "-to-flirt",
            str(workbench_flirt_path),
            str(source_path),
            str(reference_path),
        ]
        to_flirt_result = run(command_to_flirt)
        workbench_flirt = np.loadtxt(workbench_flirt_path)
        python_flirt = world_to_flirt_matrix(
            world,
            source.shape,
            source.affine,
            reference.shape,
            reference.affine,
        )
        flirt_max_abs = float(np.max(np.abs(workbench_flirt - python_flirt)))

        command_to_world = [
            "apptainer",
            "exec",
            "--cleanenv",
            "--bind",
            f"{root}:{root}",
            str(SIF),
            WORKBENCH,
            "-convert-affine",
            "-from-flirt",
            str(workbench_flirt_path),
            str(source_path),
            str(reference_path),
            "-to-world",
            str(workbench_world_path),
        ]
        to_world_result = run(command_to_world)
        workbench_world = np.loadtxt(workbench_world_path)
        python_world = flirt_to_world_matrix(
            workbench_flirt,
            source.shape,
            source.affine,
            reference.shape,
            reference.affine,
        )
        world_max_abs = float(np.max(np.abs(workbench_world - python_world)))
        input_world_recovery_max_abs = float(np.max(np.abs(workbench_world - world)))

        version = run(
            [
                "apptainer",
                "exec",
                "--cleanenv",
                str(SIF),
                WORKBENCH,
                "-version",
            ]
        ).stdout.strip()
        # Synthetic NIfTI affines are serialized through float32 header fields
        # and Workbench writes ten decimal places.  A 2e-5 absolute tolerance
        # is below 0.00002 mm while covering that independent I/O roundoff.
        tolerance = 2e-5
        status = (
            "PASS"
            if flirt_max_abs <= tolerance
            and world_max_abs <= tolerance
            and input_world_recovery_max_abs <= tolerance
            else "FAIL"
        )
        report: dict[str, object] = {
            "validated_at": timestamp(),
            "status": status,
            "tolerance": tolerance,
            "tolerance_rationale": (
                "Covers float32 NIfTI affine serialization and Workbench's "
                "ten-decimal ASCII output; remains below 0.00002 mm."
            ),
            "frozen_qunex_sif": str(SIF),
            "frozen_qunex_sif_sha256": actual_hash,
            "workbench_version": version,
            "source_affine_determinant": float(np.linalg.det(source.affine[:3, :3])),
            "reference_affine_determinant": float(
                np.linalg.det(reference.affine[:3, :3])
            ),
            "python_vs_workbench_flirt_max_abs_difference": flirt_max_abs,
            "python_vs_workbench_world_max_abs_difference": world_max_abs,
            "workbench_roundtrip_to_input_world_max_abs_difference": (
                input_world_recovery_max_abs
            ),
            "commands": {
                "world_to_flirt": command_to_flirt,
                "flirt_to_world": command_to_world,
            },
            "command_output": {
                "world_to_flirt": to_flirt_result.stdout,
                "flirt_to_world": to_world_result.stdout,
            },
            "processing_started": False,
            "resampling_performed": False,
        }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = validate(args.report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
