#!/usr/bin/env python3
"""Prepare frozen, branch-identical volumetric resources for Gate J."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


PROJECT_ROOT = Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP")
DATA_ROOT = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
TEMPLATE = DATA_ROOT / "resources/templates/Smith2009_PNAS_rsn10.nii.gz"
OUTPUT_ROOT = PROJECT_ROOT / "HCP_validation/outputs/metrics_resources_no_gdc_nonparity"

CSF_LABELS = frozenset({4, 5, 14, 15, 24, 31, 43, 44, 63, 72, 213, 221})
SUBCORTICAL_GM_LABELS = frozenset(
    {
        8,
        10,
        11,
        12,
        13,
        16,
        17,
        18,
        26,
        28,
        47,
        49,
        50,
        51,
        52,
        53,
        54,
        58,
        60,
    }
)
WM_LABELS = frozenset({2, 41, 77, 78, 79, 85, 251, 252, 253, 254, 255})


class GateJResourceError(RuntimeError):
    """Fail-closed metric-resource preparation error."""


def timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_like(path: Path, data: np.ndarray, reference: nib.Nifti1Image) -> None:
    image = nib.Nifti1Image(np.asarray(data), reference.affine, reference.header.copy())
    image.set_data_dtype(np.asarray(data).dtype)
    image.set_qform(reference.affine, code=1)
    image.set_sform(reference.affine, code=1)
    nib.save(image, path)


def _assert_same_grid(
    first: nib.Nifti1Image,
    second: nib.Nifti1Image,
    *,
    first_label: str,
    second_label: str,
) -> None:
    if first.shape[:3] != second.shape[:3]:
        raise GateJResourceError(
            f"{first_label}/{second_label} shapes differ: "
            f"{first.shape[:3]} != {second.shape[:3]}"
        )
    if not np.allclose(first.affine, second.affine, atol=1e-6, rtol=0.0):
        raise GateJResourceError(f"{first_label}/{second_label} affines differ")


def resource_paths(subject_id: str, run: str, output_root: Path = OUTPUT_ROOT) -> dict[str, Path]:
    root = output_root / f"sub-{subject_id}" / run
    return {
        "root": root,
        "templates": root / "templates_smith2009_rsn10.nii.gz",
        "fd": root / "reference_fd_official_hcp_movement_relative_rms.txt",
        "gm": root / "gm_hard_mask.nii.gz",
        "wm": root / "wm_hard_mask.nii.gz",
        "csf": root / "csf_hard_mask.nii.gz",
        "brain": root / "shared_brain_coverage_mask.nii.gz",
        "registration": root / "registration_reference_t1w_restore_2mm.nii.gz",
        "manifest": root / "resource_manifest.json",
        "validation": root / "output_validation.json",
    }


def source_paths(
    subject_id: str,
    run: str,
    h0_coverage: Path,
    d0_coverage: Path,
) -> dict[str, Path]:
    subject = DATA_ROOT / "subjects" / subject_id
    results = subject / "MNINonLinear/Results" / run
    return {
        "template": TEMPLATE,
        "wmparc": subject / "MNINonLinear/ROIs/Atlas_wmparc.2.nii.gz",
        "subject_brain": subject / "MNINonLinear/ROIs/brainmask_fs.2.nii.gz",
        "registration": subject / "MNINonLinear/T1w_restore.2.nii.gz",
        "fd": results / "Movement_RelativeRMS.txt",
        "h0_coverage": h0_coverage,
        "d0_coverage": d0_coverage,
    }


def _is_gm(labels: np.ndarray) -> np.ndarray:
    cortical = ((labels >= 1000) & (labels < 3000))
    subcortical = np.isin(labels, np.asarray(sorted(SUBCORTICAL_GM_LABELS)))
    return cortical | subcortical


def _is_wm(labels: np.ndarray) -> np.ndarray:
    cortical_wm = (labels >= 3000) & (labels < 5000)
    named_wm = np.isin(labels, np.asarray(sorted(WM_LABELS)))
    return cortical_wm | named_wm


def _is_csf(labels: np.ndarray) -> np.ndarray:
    return np.isin(labels, np.asarray(sorted(CSF_LABELS)))


def prepare(
    subject_id: str,
    run: str,
    h0_coverage: Path,
    d0_coverage: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if subject_id not in {"151526", "792564"}:
        raise GateJResourceError(f"Unexpected subject: {subject_id}")
    if run not in {
        "rfMRI_REST1_LR",
        "rfMRI_REST1_RL",
        "rfMRI_REST2_LR",
        "rfMRI_REST2_RL",
    }:
        raise GateJResourceError(f"Unexpected run: {run}")
    sources = source_paths(subject_id, run, h0_coverage, d0_coverage)
    for label, path in sources.items():
        if not path.is_file() or path.stat().st_size <= 0:
            raise GateJResourceError(f"Missing or empty {label}: {path}")

    contract = {
        "subject_id": subject_id,
        "run": run,
        "tissue_policy": {
            "gm": "FreeSurfer cortical labels 1000-2999 plus frozen subcortical GM labels",
            "wm": "FreeSurfer white-matter labels 3000-4999 plus frozen named WM labels",
            "csf": f"FreeSurfer CSF labels {sorted(CSF_LABELS)}",
            "weights": "binary hard masks serialized as float32 0/1",
        },
        "shared_mask": "subject brain mask ∩ H0 all-frame coverage ∩ D0 all-frame coverage",
        "sources": {label: {"path": str(path.resolve()), "sha256": sha256_file(path)} for label, path in sources.items()},
    }
    contract_hash = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if output_dir.exists():
        validation = validate(output_dir)
        if validation["status"] == "PASS":
            manifest = json.loads((output_dir / "resource_manifest.json").read_text())
            if manifest.get("contract_sha256") == contract_hash:
                return {
                    "status": "PASS",
                    "resume": "SKIPPED_VALID_IDENTICAL_OUTPUT",
                    "output_dir": str(output_dir.resolve()),
                    "validation": validation,
                }
        raise GateJResourceError(f"Existing metric-resource directory is unsafe: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.partial.", dir=str(output_dir.parent))
    )
    try:
        template_image = nib.load(sources["template"])
        wmparc_image = nib.load(sources["wmparc"])
        brain_image = nib.load(sources["subject_brain"])
        registration_image = nib.load(sources["registration"])
        h0_image = nib.load(sources["h0_coverage"])
        d0_image = nib.load(sources["d0_coverage"])
        for label, image in (
            ("wmparc", wmparc_image),
            ("subject brain", brain_image),
            ("registration reference", registration_image),
            ("H0 coverage", h0_image),
            ("D0 coverage", d0_image),
        ):
            _assert_same_grid(template_image, image, first_label="template", second_label=label)

        labels = np.rint(np.asarray(wmparc_image.dataobj)).astype(np.int32)
        subject_brain = np.asarray(brain_image.dataobj) > 0
        h0 = np.asarray(h0_image.dataobj) > 0
        d0 = np.asarray(d0_image.dataobj) > 0
        shared = subject_brain & h0 & d0
        if np.count_nonzero(shared) < 1000:
            raise GateJResourceError("Shared branch coverage contains fewer than 1000 voxels")
        gm = _is_gm(labels) & shared
        wm = _is_wm(labels) & shared
        csf = _is_csf(labels) & shared
        if np.any(gm & wm) or np.any(gm & csf) or np.any(wm & csf):
            raise GateJResourceError("Frozen tissue masks overlap")
        for label, mask in (("GM", gm), ("WM", wm), ("CSF", csf)):
            if np.count_nonzero(mask) == 0:
                raise GateJResourceError(f"{label} mask is empty")

        shutil.copy2(sources["template"], partial / "templates_smith2009_rsn10.nii.gz")
        shutil.copy2(
            sources["registration"],
            partial / "registration_reference_t1w_restore_2mm.nii.gz",
        )
        fd = np.loadtxt(sources["fd"], dtype=np.float64).reshape(-1)
        if fd.size != 1200 or not np.all(np.isfinite(fd)):
            raise GateJResourceError(
                f"Official movement trace has shape {fd.shape}; expected 1200 finite values"
            )
        np.savetxt(
            partial / "reference_fd_official_hcp_movement_relative_rms.txt",
            fd,
            fmt="%.10g",
        )
        _save_like(partial / "gm_hard_mask.nii.gz", gm.astype(np.float32), template_image)
        _save_like(partial / "wm_hard_mask.nii.gz", wm.astype(np.float32), template_image)
        _save_like(partial / "csf_hard_mask.nii.gz", csf.astype(np.float32), template_image)
        _save_like(
            partial / "shared_brain_coverage_mask.nii.gz",
            shared.astype(np.uint8),
            template_image,
        )
        manifest = {
            "schema_version": 1,
            "gate": "J",
            "created_at": timestamp(),
            "subject_id": subject_id,
            "run": run,
            "analysis": "NO-GDC SENSITIVITY / NON-PARITY",
            "template": "Smith2009_PNAS_rsn10, all ten frozen components",
            "reference_fd": "official HCP Movement_RelativeRMS.txt; external frozen trace",
            "tissue_weights": "binary hard masks, not probabilistic segmentations",
            "shared_mask_policy": contract["shared_mask"],
            "voxel_counts": {
                "shared": int(np.count_nonzero(shared)),
                "gm": int(np.count_nonzero(gm)),
                "wm": int(np.count_nonzero(wm)),
                "csf": int(np.count_nonzero(csf)),
            },
            "contract": contract,
            "contract_sha256": contract_hash,
        }
        (partial / "resource_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        validation = validate(partial, require_validation=False)
        if validation["status"] != "PASS":
            raise GateJResourceError(
                f"Generated metric resources failed validation: {validation['errors']}"
            )
        validation["output_dir"] = str(output_dir.resolve())
        (partial / "output_validation.json").write_text(
            json.dumps(validation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(partial, output_dir)
    except Exception:
        if partial.exists():
            shutil.rmtree(partial)
        raise
    return {
        "status": "PASS",
        "resume": "NEW_OUTPUT",
        "output_dir": str(output_dir.resolve()),
        "validation": validate(output_dir),
    }


def validate(output_dir: Path, *, require_validation: bool = True) -> dict[str, Any]:
    required = [
        "templates_smith2009_rsn10.nii.gz",
        "reference_fd_official_hcp_movement_relative_rms.txt",
        "gm_hard_mask.nii.gz",
        "wm_hard_mask.nii.gz",
        "csf_hard_mask.nii.gz",
        "shared_brain_coverage_mask.nii.gz",
        "registration_reference_t1w_restore_2mm.nii.gz",
        "resource_manifest.json",
    ]
    if require_validation:
        required.append("output_validation.json")
    errors = [
        f"missing or empty resource: {name}"
        for name in required
        if not (output_dir / name).is_file() or (output_dir / name).stat().st_size <= 0
    ]
    images: dict[str, nib.Nifti1Image] = {}
    for name in (
        "templates_smith2009_rsn10.nii.gz",
        "gm_hard_mask.nii.gz",
        "wm_hard_mask.nii.gz",
        "csf_hard_mask.nii.gz",
        "shared_brain_coverage_mask.nii.gz",
        "registration_reference_t1w_restore_2mm.nii.gz",
    ):
        path = output_dir / name
        if path.is_file():
            try:
                images[name] = nib.load(path)
            except Exception as exc:
                errors.append(f"cannot read {name}: {exc}")
    template = images.get("templates_smith2009_rsn10.nii.gz")
    if template is not None:
        if len(template.shape) != 4 or template.shape[3] != 10:
            errors.append(f"template shape is not [X,Y,Z,10]: {template.shape}")
        for name, image in images.items():
            if name == "templates_smith2009_rsn10.nii.gz":
                continue
            try:
                _assert_same_grid(template, image, first_label="template", second_label=name)
            except GateJResourceError as exc:
                errors.append(str(exc))
    fd_path = output_dir / "reference_fd_official_hcp_movement_relative_rms.txt"
    if fd_path.is_file():
        try:
            fd = np.loadtxt(fd_path).reshape(-1)
            if fd.size != 1200 or not np.all(np.isfinite(fd)):
                errors.append("reference FD is not 1200 finite values")
        except Exception as exc:
            errors.append(f"cannot read reference FD: {exc}")
    return {
        "validated_at": timestamp(),
        "output_dir": str(output_dir.resolve()),
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--subject-id", required=True)
    prepare_parser.add_argument("--run", required=True)
    prepare_parser.add_argument("--h0-coverage", type=Path, required=True)
    prepare_parser.add_argument("--d0-coverage", type=Path, required=True)
    prepare_parser.add_argument("--output-dir", type=Path)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            result = validate(args.output_dir)
        else:
            target = args.output_dir or resource_paths(args.subject_id, args.run)["root"]
            result = prepare(
                args.subject_id,
                args.run,
                args.h0_coverage,
                args.d0_coverage,
                target,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["status"] == "PASS" else 1
    except GateJResourceError as exc:
        print(f"Gate J resource error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
