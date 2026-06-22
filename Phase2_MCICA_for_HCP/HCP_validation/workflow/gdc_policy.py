#!/usr/bin/env python3
"""Fail-closed GDC policy and provenance helpers for Phase 2.

This module resolves configuration and metadata only. It does not launch HCP
Pipelines or perform image processing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


CANONICAL_GRADIENT_FILE = Path(
    "/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/"
    "gradient_coefficients/coeff_SC72C_Skyra.grad"
)
CONFIG_ROOT = Path(__file__).parents[1] / "config" / "gdc"
PARITY_CONFIG = CONFIG_ROOT / "hcp_fmrivolume_gdc_parity.yaml"
NO_GDC_CONFIG = CONFIG_ROOT / "hcp_fmrivolume_no_gdc_sensitivity.yaml"
VALID_GDC_MODES = ("parity", "no-gdc-sensitivity")
NO_GDC_WARNING = (
    "This result was generated without scanner gradient-nonlinearity "
    "correction because the proprietary Siemens SC72 coefficient file was "
    "not available. It is a non-parity sensitivity analysis and must not be "
    "reported as reproduction of the official HCP minimal preprocessing "
    "pipeline."
)
PARITY_BLOCKED_MESSAGE = (
    "HCP-parity processing requested, but the authorized SC72 gradient "
    "coefficient file is unavailable or invalid. The primary parity run is "
    "blocked. Use the explicitly selected no-GDC sensitivity configuration "
    "only for non-parity analysis."
)


class GDCPolicyError(ValueError):
    """Raised when a requested GDC policy is unsafe or unavailable."""


@dataclass(frozen=True)
class GradientFileStatus:
    canonical_path: str
    present: bool
    readable: bool
    nonempty: bool
    basic_format_valid: bool
    valid_for_configuration: bool
    size_bytes: int | None
    sha256: str | None
    validation_detail: str
    source_requirement: str = "authorized Siemens or authorized HCP source"
    redistribution_allowed: bool = False


@dataclass(frozen=True)
class GDCPolicy:
    gdc_mode: str
    configuration_id: str
    configuration_file: str
    analysis_class: str
    hcp_parity: bool
    gdc_enabled: bool
    scientific_label: str
    gradient_distortion_coeffs: str
    gradient_coefficient_path: str | None
    gradient_coefficient_sha256: str | None
    output_directory_component: str
    filename_prefix: str
    report_title_suffix: str
    warning: str | None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _looks_like_forbidden_download(data: bytes) -> str | None:
    stripped = data.lstrip()
    lowered = stripped[:8192].lower()
    if stripped.startswith(b"%PDF-"):
        return "PDF content detected"
    if stripped.startswith(b"PK\x03\x04"):
        return "ZIP content detected"
    if stripped.startswith(b"MZ"):
        return "Windows executable content detected"
    if stripped.startswith(bytes.fromhex("4c0000000114020000000000")):
        return "Windows shortcut content detected"
    if b"<html" in lowered or b"<!doctype html" in lowered:
        return "HTML content detected"
    if any(
        marker in lowered
        for marker in (b"<title>login", b"sign in", b"access denied", b"captcha")
    ):
        return "login/error-page content detected"
    return None


def validate_gradient_file(path: Path = CANONICAL_GRADIENT_FILE) -> GradientFileStatus:
    """Perform basic safety/configuration validation without exposing contents.

    This deliberately does not claim scientific validation of Siemens
    coefficients. It catches absent, unreadable, empty, obvious download-error,
    archive/PDF/shortcut, and implausibly non-text files.
    """

    path = Path(path)
    present = path.is_file()
    if not present:
        return GradientFileStatus(
            canonical_path=str(path),
            present=False,
            readable=False,
            nonempty=False,
            basic_format_valid=False,
            valid_for_configuration=False,
            size_bytes=None,
            sha256=None,
            validation_detail="File is absent",
        )

    try:
        mode = path.stat().st_mode
        readable = os.access(path, os.R_OK) and stat.S_ISREG(mode)
        size = path.stat().st_size
    except OSError as exc:
        return GradientFileStatus(
            canonical_path=str(path),
            present=True,
            readable=False,
            nonempty=False,
            basic_format_valid=False,
            valid_for_configuration=False,
            size_bytes=None,
            sha256=None,
            validation_detail=f"Cannot stat file: {type(exc).__name__}",
        )

    if not readable:
        return GradientFileStatus(
            canonical_path=str(path),
            present=True,
            readable=False,
            nonempty=size > 0,
            basic_format_valid=False,
            valid_for_configuration=False,
            size_bytes=size,
            sha256=None,
            validation_detail="File is not readable",
        )
    if size == 0:
        return GradientFileStatus(
            canonical_path=str(path),
            present=True,
            readable=True,
            nonempty=False,
            basic_format_valid=False,
            valid_for_configuration=False,
            size_bytes=0,
            sha256=None,
            validation_detail="File is empty",
        )

    try:
        with path.open("rb") as handle:
            sample = handle.read(64 * 1024)
    except OSError as exc:
        return GradientFileStatus(
            canonical_path=str(path),
            present=True,
            readable=False,
            nonempty=True,
            basic_format_valid=False,
            valid_for_configuration=False,
            size_bytes=size,
            sha256=None,
            validation_detail=f"Cannot read file: {type(exc).__name__}",
        )

    forbidden = _looks_like_forbidden_download(sample)
    if forbidden:
        return GradientFileStatus(
            canonical_path=str(path),
            present=True,
            readable=True,
            nonempty=True,
            basic_format_valid=False,
            valid_for_configuration=False,
            size_bytes=size,
            sha256=sha256(path),
            validation_detail=forbidden,
        )

    printable = sum(
        byte in b"\t\n\r" or 32 <= byte <= 126
        for byte in sample
    )
    printable_fraction = printable / max(len(sample), 1)
    text = sample.decode("ascii", errors="ignore")
    numeric_tokens = re.findall(
        r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?",
        text,
    )
    suffix_ok = path.suffix.lower() == ".grad"
    plausible = (
        size >= 64
        and printable_fraction >= 0.90
        and len(numeric_tokens) >= 6
        and suffix_ok
    )
    detail = (
        "Basic configuration checks passed; scientific coefficient validity "
        "is not established by this check"
        if plausible
        else (
            "File is not a plausible Siemens text coefficient file "
            f"(size={size}, printable_fraction={printable_fraction:.3f}, "
            f"numeric_tokens_in_sample={len(numeric_tokens)}, "
            f"grad_suffix={suffix_ok})"
        )
    )
    return GradientFileStatus(
        canonical_path=str(path),
        present=True,
        readable=True,
        nonempty=True,
        basic_format_valid=plausible,
        valid_for_configuration=plausible,
        size_bytes=size,
        sha256=sha256(path),
        validation_detail=detail,
    )


def load_policy_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GDCPolicyError(f"Invalid GDC configuration: {path}")
    return payload


def resolve_gdc_policy(
    mode: str,
    gradient_file: Path = CANONICAL_GRADIENT_FILE,
) -> GDCPolicy:
    if mode not in VALID_GDC_MODES:
        raise GDCPolicyError(
            f"Unknown GDC mode {mode!r}; choose one of: {', '.join(VALID_GDC_MODES)}"
        )

    if mode == "parity":
        config_path = PARITY_CONFIG
        config = load_policy_config(config_path)
        status = validate_gradient_file(gradient_file)
        if not status.valid_for_configuration:
            raise GDCPolicyError(
                f"{PARITY_BLOCKED_MESSAGE} Reason: {status.validation_detail}"
            )
        return GDCPolicy(
            gdc_mode=mode,
            configuration_id=str(config["configuration_id"]),
            configuration_file=str(config_path),
            analysis_class="primary",
            hcp_parity=True,
            gdc_enabled=True,
            scientific_label="HCP-PARITY / GDC-ENABLED",
            gradient_distortion_coeffs=str(gradient_file),
            gradient_coefficient_path=str(gradient_file),
            gradient_coefficient_sha256=status.sha256,
            output_directory_component=str(config["output_directory_component"]),
            filename_prefix=str(config["filename_prefix"]),
            report_title_suffix="[HCP-PARITY / GDC-ENABLED]",
            warning=None,
        )

    config_path = NO_GDC_CONFIG
    config = load_policy_config(config_path)
    return GDCPolicy(
        gdc_mode=mode,
        configuration_id=str(config["configuration_id"]),
        configuration_file=str(config_path),
        analysis_class="sensitivity",
        hcp_parity=False,
        gdc_enabled=False,
        scientific_label="NO-GDC SENSITIVITY / NON-PARITY",
        gradient_distortion_coeffs="NONE",
        gradient_coefficient_path=None,
        gradient_coefficient_sha256=None,
        output_directory_component=str(config["output_directory_component"]),
        filename_prefix=str(config["filename_prefix"]),
        report_title_suffix="[NO-GDC SENSITIVITY / NON-PARITY]",
        warning=NO_GDC_WARNING,
    )


def git_commit(project_root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(project_root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_run_metadata(
    policy: GDCPolicy,
    *,
    subject_id: str,
    motion_group: str,
    pipeline_name: str,
    pipeline_version: str,
    runtime_name: str,
    runtime_version: str,
    interpolation: str,
    reference_image: str,
    motion_initializer: str,
    mcica_method: str,
    project_root: Path,
) -> dict[str, Any]:
    return {
        "subject_id": subject_id,
        "motion_group": motion_group,
        "pipeline_name": pipeline_name,
        "pipeline_version": pipeline_version,
        "runtime_name": runtime_name,
        "runtime_version": runtime_version,
        "hcp_gdc_mode": policy.gdc_mode,
        "gdc_enabled": policy.gdc_enabled,
        "hcp_parity": policy.hcp_parity,
        "scientific_label": policy.scientific_label,
        "GradientDistortionCoeffs": policy.gradient_distortion_coeffs,
        "gradient_coefficient_path": policy.gradient_coefficient_path,
        "gradient_coefficient_sha256": policy.gradient_coefficient_sha256,
        "output_directory_component": policy.output_directory_component,
        "filename_prefix": policy.filename_prefix,
        "interpolation": interpolation,
        "reference_image": reference_image,
        "motion_initializer": motion_initializer,
        "mcica_method": mcica_method,
        "analysis_timestamp": datetime.now().astimezone().isoformat(),
        "git_commit": git_commit(project_root),
        "configuration_file": policy.configuration_file,
        "report_title": f"{pipeline_name} {policy.report_title_suffix}",
        "figure_caption_warning": policy.warning,
        "warning": policy.warning,
    }


def gradient_status_record(path: Path = CANONICAL_GRADIENT_FILE) -> dict[str, Any]:
    status = validate_gradient_file(path)
    return {
        "gradient_distortion": {
            "generated_at": datetime.now().astimezone().isoformat(),
            **asdict(status),
            "selected_primary_mode": (
                "gdc_enabled" if status.valid_for_configuration else "blocked"
            ),
            "sensitivity_mode_available": True,
            "sensitivity_scientific_label": "NO-GDC SENSITIVITY / NON-PARITY",
            "implicit_fallback_allowed": False,
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve explicit Phase 2 GDC policy and emit metadata. "
            "This command does not start processing."
        )
    )
    parser.add_argument("--gdc-mode", choices=VALID_GDC_MODES)
    parser.add_argument(
        "--gradient-file",
        type=Path,
        default=CANONICAL_GRADIENT_FILE,
    )
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        if args.status_only:
            payload: dict[str, Any] = gradient_status_record(args.gradient_file)
        else:
            if args.gdc_mode is None:
                parser.error(
                    "--gdc-mode is required unless --status-only is selected"
                )
            payload = asdict(resolve_gdc_policy(args.gdc_mode, args.gradient_file))
    except GDCPolicyError as exc:
        parser.error(str(exc))

    rendered = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
