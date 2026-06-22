#!/usr/bin/env python3
"""Prepare a future HCP run manifest without launching image processing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gdc_policy import (
    CANONICAL_GRADIENT_FILE,
    GDCPolicyError,
    VALID_GDC_MODES,
    build_run_metadata,
    resolve_gdc_policy,
)


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an explicit GDC mode and write a future-run metadata "
            "manifest. No HCP/MCICA processing is started."
        )
    )
    parser.add_argument("--gdc-mode", required=True, choices=VALID_GDC_MODES)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--motion-group", required=True, choices=("high", "mid"))
    parser.add_argument("--gradient-file", type=Path, default=CANONICAL_GRADIENT_FILE)
    parser.add_argument("--pipeline-name", default="HCP fMRIVolume")
    parser.add_argument("--pipeline-version", default="v5.0.0")
    parser.add_argument("--runtime-name", default="UNRESOLVED")
    parser.add_argument("--runtime-version", default="UNRESOLVED")
    parser.add_argument("--interpolation", default="spline")
    parser.add_argument("--reference-image", default="UNRESOLVED")
    parser.add_argument("--motion-initializer", default="UNRESOLVED")
    parser.add_argument(
        "--mcica-method",
        default="adaptive_dynamic_mcica_B_confidence_adaptive",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    try:
        policy = resolve_gdc_policy(args.gdc_mode, args.gradient_file)
    except GDCPolicyError as exc:
        parser.error(str(exc))

    run_root = args.output_root / policy.output_directory_component / args.subject_id
    metadata = build_run_metadata(
        policy,
        subject_id=args.subject_id,
        motion_group=args.motion_group,
        pipeline_name=args.pipeline_name,
        pipeline_version=args.pipeline_version,
        runtime_name=args.runtime_name,
        runtime_version=args.runtime_version,
        interpolation=args.interpolation,
        reference_image=args.reference_image,
        motion_initializer=args.motion_initializer,
        mcica_method=args.mcica_method,
        project_root=PROJECT_ROOT,
    )
    metadata["run_output_directory"] = str(run_root)
    metadata["processing_started"] = False

    run_root.mkdir(parents=True, exist_ok=True)
    output = run_root / f"{policy.filename_prefix}_run_metadata.json"
    output.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
