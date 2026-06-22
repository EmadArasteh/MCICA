#!/usr/bin/env python3
"""Execute one dependency-ordered Phase 2 no-GDC stage.

The companion submit script is the public entry point. This worker is
deliberately fail-closed and never chooses parity/no-GDC implicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
DATA_ROOT = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
PYTHON = DATA_ROOT / "resources/software/phase2_env/bin/python"
MANIFEST = PROJECT_ROOT / "HCP_validation/manifests/hcp_selected_runs.tsv"
WORKFLOW = PROJECT_ROOT / "HCP_validation/workflow"
OUTPUTS = PROJECT_ROOT / "HCP_validation/outputs"
RUN_SPECS = PROJECT_ROOT / "HCP_validation/run_specs/no_gdc_nonparity"
STAGE_REPORTS = PROJECT_ROOT / "HCP_validation/reports/phase2_stage_runs"
AUTHORIZED_VARIABLE = "PHASE2_NO_GDC_AUTHORIZED"
AUTHORIZED_VALUE = "YES"
VALID_STAGES = (
    "preflight",
    "common",
    "gate_e",
    "gate_h",
    "dynamic",
    "gate_g_h0",
    "gate_i",
    "gate_j",
    "reproducibility",
    "final",
)


class Phase2StageError(RuntimeError):
    """Fail-closed stage planning or execution error."""


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def manifest_rows() -> list[dict[str, str]]:
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8"), delimiter="\t"))
    if len(rows) != 8 or len({(row["subject_id"], row["run"]) for row in rows}) != 8:
        raise Phase2StageError("Selected-run manifest is not exactly eight unique units")
    return rows


def selected_row(index: int) -> dict[str, str]:
    rows = manifest_rows()
    if index < 0 or index >= len(rows):
        raise Phase2StageError(f"Run index {index} is outside 0..{len(rows) - 1}")
    return rows[index]


def paths(row: dict[str, str]) -> dict[str, Path]:
    subject = row["subject_id"]
    run = row["run"]
    subject_root = DATA_ROOT / "subjects" / subject
    gate_e = (
        OUTPUTS
        / "historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity"
        / f"sub-{subject}"
        / run
    )
    initializer = (
        OUTPUTS
        / "dynamic_adaptive_mcica_no_gdc_nonparity/initializers"
        / "phase1_principal_axes_to_run_specific_sbref_physical_initializer"
        / f"sub-{subject}"
        / run
    )
    dynamic = (
        OUTPUTS
        / "dynamic_adaptive_mcica_no_gdc_nonparity"
        / f"sub-{subject}"
        / run
    )
    common = OUTPUTS / "common_no_gdc_nonparity" / f"sub-{subject}" / run
    comparison = OUTPUTS / "comparison_no_gdc_nonparity" / f"sub-{subject}" / run
    h0 = comparison / "H0"
    d0 = comparison / "D0"
    metric_resources = (
        OUTPUTS / "metrics_resources_no_gdc_nonparity" / f"sub-{subject}" / run
    )
    metrics = OUTPUTS / "metrics_no_gdc_nonparity" / f"sub-{subject}" / run
    return {
        "subject_root": subject_root,
        "gate_e": gate_e,
        "initializer": initializer,
        "dynamic": dynamic,
        "common": common,
        "gate_g_h0": gate_e / "gate_g",
        "comparison": comparison,
        "h0": h0,
        "d0": d0,
        "metric_resources": metric_resources,
        "metrics": metrics,
        "pair_spec": RUN_SPECS / f"sub-{subject}" / run / "pair_spec.json",
        "t1_standard": subject_root / "MNINonLinear/T1w_restore.nii.gz",
        "struct2std": subject_root / "MNINonLinear/xfms/acpc_dc2standard.nii.gz",
        "brain_no_ext": subject_root / "MNINonLinear/brainmask_fs",
        "bias_standard": subject_root / "MNINonLinear/BiasField.nii.gz",
    }


def command_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    if extra:
        env.update(extra)
    return env


def run(command: list[str], *, extra_env: dict[str, str] | None = None) -> None:
    print("+", " ".join(command), flush=True)
    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=command_env(extra_env),
        check=False,
    )
    if process.returncode != 0:
        raise Phase2StageError(
            f"Command failed with exit {process.returncode}: {' '.join(command)}"
        )


def write_pair_spec(row: dict[str, str], run_paths: dict[str, Path]) -> Path:
    from gate_i_comparison import BranchSpec, validate_branch_pair

    common_fields: dict[str, Any] = {
        "input_fmri": row["raw_fmri"],
        "t1_image": str(run_paths["t1_standard"]),
        "final_resolution": 2.0,
        "fmri2struct": str(run_paths["common"] / "fmri2struct.nii.gz"),
        "struct2std": str(run_paths["struct2std"]),
        "brain_mask_no_ext": str(run_paths["brain_no_ext"]),
        "bias_field": str(run_paths["bias_standard"]),
        "zero_gdc_warp": str(run_paths["common"] / "zero_gdc_warp.nii.gz"),
        "scout": row["sbref"],
        "scout_gdc": row["sbref"],
        "expected_frames": int(row["expected_frames"]),
        "motion_prefix": "MAT_",
    }
    specs: dict[str, BranchSpec] = {}
    for branch, root, motion in (
        ("H0", run_paths["h0"], run_paths["gate_e"] / "motion/matrices"),
        ("D0", run_paths["d0"], run_paths["dynamic"] / "gate_g/flirt_matrices"),
    ):
        specs[branch] = BranchSpec(
            branch=branch,
            workdir=str(root / "work"),
            fmri_folder=str(root / "fmri"),
            output_warp=str(root / "xfms/fmri2standard"),
            output_inverse_warp=str(root / "xfms/standard2fmri"),
            motion_dir=str(motion),
            output_fmri=str(root / "output/resampled"),
            output_scout=str(root / "output/scout"),
            output_jacobian=str(root / "output/jacobian"),
            **common_fields,
        )
    validation = validate_branch_pair(specs["H0"], specs["D0"])
    if validation["status"] != "PASS":
        raise Phase2StageError(f"Generated Gate I pair violates invariants: {validation}")
    payload = {"H0": asdict(specs["H0"]), "D0": asdict(specs["D0"])}
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    target = run_paths["pair_spec"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding="utf-8") != rendered:
        raise Phase2StageError(f"Existing pair spec differs; refusing overwrite: {target}")
    target.write_text(rendered, encoding="utf-8")
    return target


def require_authorization() -> None:
    if os.environ.get(AUTHORIZED_VARIABLE) != AUTHORIZED_VALUE:
        raise Phase2StageError(
            f"{AUTHORIZED_VARIABLE} must be exactly {AUTHORIZED_VALUE}; "
            "use the reviewed submit script"
        )


def preflight() -> dict[str, Any]:
    require_authorization()
    run([str(PYTHON), str(WORKFLOW / "verify_environment.py")])
    run(
        [
            str(PYTHON),
            str(WORKFLOW / "validate_hcp_data.py"),
            "--data-root",
            str(DATA_ROOT),
            "--stage",
            "subjects",
        ]
    )
    run(
        [
            str(PYTHON),
            str(WORKFLOW / "gate_e_baseline.py"),
            "--validate-inputs",
            "--gdc-mode",
            "no-gdc-sensitivity",
        ]
    )
    run(
        [
            str(PYTHON),
            str(WORKFLOW / "gate_g_transform_adapter.py"),
            "audit-hcp-geometry",
        ]
    )
    for row in manifest_rows():
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_i_common_resources.py"),
                "dry-run",
                "--subject-id",
                row["subject_id"],
                "--run",
                row["run"],
            ]
        )
    run([str(PYTHON), str(WORKFLOW / "gate_h_initializer.py"), "dry-run-all"])
    run([str(PYTHON), str(WORKFLOW / "gate_i_dynamic_trajectory.py"), "dry-run-all"])
    run([str(PYTHON), str(WORKFLOW / "gate_i_comparison.py"), "dry-run-all"])
    run(
        [
            str(PYTHON),
            "-m",
            "pytest",
            "-q",
            str(PROJECT_ROOT / "HCP_validation/tests"),
        ]
    )
    return {"status": "PASS", "stage": "preflight", "processing_started": False}


def execute_indexed(stage: str, index: int) -> dict[str, Any]:
    require_authorization()
    row = selected_row(index)
    run_paths = paths(row)
    subject = row["subject_id"]
    run_name = row["run"]
    if stage == "common":
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_i_common_resources.py"),
                "execute",
                "--subject-id",
                subject,
                "--run",
                run_name,
                "--output-dir",
                str(run_paths["common"]),
            ],
            extra_env={"GATE_I_COMMON_REAL_DATA_AUTHORIZED": "YES"},
        )
    elif stage == "gate_e":
        if (run_paths["gate_e"] / "COMPLETE").is_file():
            run(
                [
                    str(PYTHON),
                    str(WORKFLOW / "gate_e_baseline.py"),
                    "--validate-outputs",
                    "--gdc-mode",
                    "no-gdc-sensitivity",
                    "--subject-id",
                    subject,
                    "--run-name",
                    run_name,
                ]
            )
        else:
            run(
                [
                    str(PYTHON),
                    str(WORKFLOW / "gate_e_baseline.py"),
                    "--execute",
                    "--gdc-mode",
                    "no-gdc-sensitivity",
                    "--subject-id",
                    subject,
                    "--run-name",
                    run_name,
                    "--safe-resume",
                ],
                extra_env={"GATE_E_REAL_DATA_AUTHORIZED": "YES"},
            )
    elif stage == "gate_h":
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_h_initializer.py"),
                "execute-single",
                "--raw",
                row["raw_fmri"],
                "--sbref",
                row["sbref"],
                "--output-dir",
                str(run_paths["initializer"]),
                "--expected-frames",
                row["expected_frames"],
            ],
            extra_env={"GATE_H_REAL_DATA_AUTHORIZED": "YES"},
        )
    elif stage == "dynamic":
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_i_dynamic_trajectory.py"),
                "execute-single",
                "--raw",
                row["raw_fmri"],
                "--sbref",
                row["sbref"],
                "--initializer-params",
                str(run_paths["initializer"] / "initial_params.npy"),
                "--output-dir",
                str(run_paths["dynamic"]),
                "--expected-frames",
                row["expected_frames"],
            ],
            extra_env={"GATE_I_DYNAMIC_REAL_DATA_AUTHORIZED": "YES"},
        )
    elif stage == "gate_g_h0":
        validation_path = run_paths["gate_g_h0"] / "output_validation.json"
        if validation_path.is_file():
            run(
                [
                    str(PYTHON),
                    str(WORKFLOW / "gate_g_transform_adapter.py"),
                    "validate-output",
                    "--output-dir",
                    str(run_paths["gate_g_h0"]),
                ]
            )
        else:
            run(
                [
                    str(PYTHON),
                    str(WORKFLOW / "gate_g_transform_adapter.py"),
                    "flirt",
                    "--matrix-dir",
                    str(run_paths["gate_e"] / "motion/matrices"),
                    "--source",
                    row["raw_fmri"],
                    "--reference",
                    row["sbref"],
                    "--output-dir",
                    str(run_paths["gate_g_h0"]),
                    "--expected-count",
                    row["expected_frames"],
                ]
            )
    elif stage == "gate_i":
        pair_spec = write_pair_spec(row, run_paths)
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_i_comparison.py"),
                "execute-pair-spec",
                "--spec",
                str(pair_spec),
            ],
            extra_env={"GATE_I_REAL_DATA_AUTHORIZED": "YES"},
        )
    elif stage == "gate_j":
        h0_coverage = Path(f"{run_paths['h0'] / 'output/resampled'}_mask.nii.gz")
        d0_coverage = Path(f"{run_paths['d0'] / 'output/resampled'}_mask.nii.gz")
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_j_resources.py"),
                "prepare",
                "--subject-id",
                subject,
                "--run",
                run_name,
                "--h0-coverage",
                str(h0_coverage),
                "--d0-coverage",
                str(d0_coverage),
                "--output-dir",
                str(run_paths["metric_resources"]),
            ]
        )
        if (run_paths["metrics"] / "output_validation.json").is_file():
            run(
                [
                    str(PYTHON),
                    str(WORKFLOW / "gate_j_metrics.py"),
                    "validate-output",
                    "--output-dir",
                    str(run_paths["metrics"]),
                ]
            )
        else:
            resources = run_paths["metric_resources"]
            run(
                [
                    str(PYTHON),
                    str(WORKFLOW / "gate_j_metrics.py"),
                    "evaluate-pair",
                    "--h0",
                    str(run_paths["h0"] / "output/resampled.nii.gz"),
                    "--d0",
                    str(run_paths["d0"] / "output/resampled.nii.gz"),
                    "--templates",
                    str(resources / "templates_smith2009_rsn10.nii.gz"),
                    "--fd",
                    str(resources / "reference_fd_official_hcp_movement_relative_rms.txt"),
                    "--gm",
                    str(resources / "gm_hard_mask.nii.gz"),
                    "--wm",
                    str(resources / "wm_hard_mask.nii.gz"),
                    "--csf",
                    str(resources / "csf_hard_mask.nii.gz"),
                    "--brain-mask",
                    str(resources / "shared_brain_coverage_mask.nii.gz"),
                    "--registration-reference",
                    str(resources / "registration_reference_t1w_restore_2mm.nii.gz"),
                    "--h0-resampling-audit",
                    str(run_paths["h0"] / "resampling_audit.json"),
                    "--d0-resampling-audit",
                    str(run_paths["d0"] / "resampling_audit.json"),
                    "--h0-world-matrices",
                    str(run_paths["gate_g_h0"] / "world_matrices"),
                    "--d0-world-matrices",
                    str(run_paths["dynamic"] / "gate_g/world_matrices"),
                    "--output-dir",
                    str(run_paths["metrics"]),
                    "--subject-id",
                    subject,
                    "--run",
                    run_name,
                ],
                extra_env={"GATE_J_REAL_DATA_AUTHORIZED": "YES"},
            )
    else:
        raise Phase2StageError(f"Stage {stage} is not indexed")
    return {
        "status": "PASS",
        "stage": stage,
        "index": index,
        "subject_id": subject,
        "run": run_name,
    }


def reproducibility() -> dict[str, Any]:
    require_authorization()
    rows = manifest_rows()
    generated = 0
    for subject in ("151526", "792564"):
        for phase in ("LR", "RL"):
            first = next(
                row for row in rows if row["subject_id"] == subject and row["run"] == f"rfMRI_REST1_{phase}"
            )
            second = next(
                row for row in rows if row["subject_id"] == subject and row["run"] == f"rfMRI_REST2_{phase}"
            )
            first_output = paths(first)["metrics"]
            second_output = paths(second)["metrics"]
            for branch in ("H0", "D0"):
                output = (
                    OUTPUTS
                    / "metrics_no_gdc_nonparity/reproducibility"
                    / f"sub-{subject}"
                    / f"REST1_vs_REST2_{phase}_{branch}.tsv"
                )
                if output.is_file() and output.stat().st_size > 0:
                    continue
                run(
                    [
                        str(PYTHON),
                        str(WORKFLOW / "gate_j_metrics.py"),
                        "reproducibility",
                        "--first-output",
                        str(first_output),
                        "--second-output",
                        str(second_output),
                        "--output",
                        str(output),
                        "--subject-id",
                        subject,
                        "--branch",
                        branch,
                        "--run-pair",
                        f"REST1_{phase}:REST2_{phase}",
                    ],
                    extra_env={"GATE_J_REAL_DATA_AUTHORIZED": "YES"},
                )
                generated += 1
    return {"status": "PASS", "stage": "reproducibility", "new_outputs": generated}


def final_validation(indices: list[int]) -> dict[str, Any]:
    require_authorization()
    records: list[dict[str, Any]] = []
    for index in indices:
        row = selected_row(index)
        run_paths = paths(row)
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_e_baseline.py"),
                "--validate-outputs",
                "--gdc-mode",
                "no-gdc-sensitivity",
                "--subject-id",
                row["subject_id"],
                "--run-name",
                row["run"],
            ]
        )
        run(
            [
                str(PYTHON),
                str(WORKFLOW / "gate_i_comparison.py"),
                "validate-pair-spec",
                "--spec",
                str(run_paths["pair_spec"]),
            ]
        )
        checks = [
            ("common", WORKFLOW / "gate_i_common_resources.py", "validate-output", run_paths["common"]),
            ("initializer", WORKFLOW / "gate_h_initializer.py", "validate-output", run_paths["initializer"]),
            ("dynamic", WORKFLOW / "gate_i_dynamic_trajectory.py", "validate-output", run_paths["dynamic"]),
            ("gate_g_h0", WORKFLOW / "gate_g_transform_adapter.py", "validate-output", run_paths["gate_g_h0"]),
            ("metrics_resources", WORKFLOW / "gate_j_resources.py", "validate", run_paths["metric_resources"]),
            ("metrics", WORKFLOW / "gate_j_metrics.py", "validate-output", run_paths["metrics"]),
        ]
        for label, script, command, target in checks:
            run(
                [
                    str(PYTHON),
                    str(script),
                    command,
                    "--output-dir",
                    str(target),
                    *(
                        ["--expected-frames", row["expected_frames"]]
                        if label in {"initializer", "dynamic"}
                        else []
                    ),
                ]
            )
        records.append(
            {
                "index": index,
                "subject_id": row["subject_id"],
                "run": row["run"],
                "status": "PASS",
            }
        )
    result = {
        "created_at": timestamp(),
        "status": "PASS",
        "analysis": "NO-GDC SENSITIVITY / NON-PARITY",
        "records": records,
        "scientific_interpretation": "PENDING REVIEW; completion is not evidence of superiority",
    }
    STAGE_REPORTS.mkdir(parents=True, exist_ok=True)
    report = STAGE_REPORTS / f"phase2_no_gdc_completion_{datetime.now():%Y%m%d_%H%M%S}.json"
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    result["report"] = str(report)
    return result


def parse_indices(value: str) -> list[int]:
    try:
        if "-" in value and "," not in value:
            start_text, stop_text = value.split("-", 1)
            start = int(start_text)
            stop = int(stop_text)
            indices = list(range(start, stop + 1))
        else:
            indices = [int(item) for item in value.split(",") if item != ""]
    except ValueError as exc:
        raise Phase2StageError(f"Invalid index list: {value}") from exc
    if not indices:
        raise Phase2StageError("At least one final-validation index is required")
    for index in indices:
        selected_row(index)
    return indices


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=VALID_STAGES, required=True)
    parser.add_argument("--index", type=int)
    parser.add_argument("--indices", default=os.environ.get("PHASE2_INDICES", "0"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.stage == "preflight":
            result = preflight()
        elif args.stage == "reproducibility":
            result = reproducibility()
        elif args.stage == "final":
            result = final_validation(parse_indices(args.indices))
        else:
            if args.index is None:
                raise Phase2StageError(f"--index is required for stage {args.stage}")
            result = execute_indexed(args.stage, args.index)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Phase2StageError as exc:
        print(f"Phase 2 stage error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
