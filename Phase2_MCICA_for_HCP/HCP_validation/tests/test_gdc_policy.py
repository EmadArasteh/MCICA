from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "workflow" / "gdc_policy.py"
SPEC = importlib.util.spec_from_file_location("gdc_policy", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def plausible_dummy_gradient(path: Path) -> Path:
    # Non-proprietary fixture for path/format policy tests only.
    lines = [
        "# Synthetic coefficient-like fixture; not scientifically valid",
        "R0 250.0",
        "A 1 0 0 1.0e-4",
        "A 0 1 0 -2.0e-4",
        "B 0 0 1 3.0e-4",
        "C 2 1 0 4.0e-5",
        "D 1 2 1 -5.0e-5",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def test_parity_mode_fails_when_gradient_file_absent(tmp_path: Path) -> None:
    missing = tmp_path / "coeff_SC72C_Skyra.grad"
    with pytest.raises(MODULE.GDCPolicyError, match="primary parity run is blocked"):
        MODULE.resolve_gdc_policy("parity", missing)


def test_parity_mode_accepts_basic_valid_configured_path(tmp_path: Path) -> None:
    fixture = plausible_dummy_gradient(tmp_path / "coeff_SC72C_Skyra.grad")
    policy = MODULE.resolve_gdc_policy("parity", fixture)
    assert policy.gdc_enabled is True
    assert policy.hcp_parity is True
    assert policy.gradient_distortion_coeffs == str(fixture)
    assert policy.gradient_coefficient_sha256
    assert policy.scientific_label == "HCP-PARITY / GDC-ENABLED"


def test_obvious_html_is_rejected(tmp_path: Path) -> None:
    fixture = tmp_path / "coeff_SC72C_Skyra.grad"
    fixture.write_text("<html><title>Login</title>Please sign in</html>", encoding="utf-8")
    status = MODULE.validate_gradient_file(fixture)
    assert status.valid_for_configuration is False
    assert "HTML" in status.validation_detail


def test_no_gdc_mode_is_explicitly_nonparity() -> None:
    policy = MODULE.resolve_gdc_policy(
        "no-gdc-sensitivity",
        Path("/does/not/matter/coeff_SC72C_Skyra.grad"),
    )
    assert policy.gradient_distortion_coeffs == "NONE"
    assert policy.gdc_enabled is False
    assert policy.hcp_parity is False
    assert policy.analysis_class == "sensitivity"
    assert policy.scientific_label == "NO-GDC SENSITIVITY / NON-PARITY"
    assert "no_gdc" in policy.output_directory_component
    assert "nonparity" in policy.output_directory_component
    assert MODULE.NO_GDC_WARNING in policy.warning

    config = MODULE.load_policy_config(MODULE.NO_GDC_CONFIG)
    assert config["GradientDistortionCoeffs"] == "NONE"
    assert config["hcp_parity"] is False


def test_unknown_mode_fails() -> None:
    with pytest.raises(MODULE.GDCPolicyError, match="Unknown GDC mode"):
        MODULE.resolve_gdc_policy("automatic")


def test_no_implicit_fallback_from_parity(tmp_path: Path) -> None:
    missing = tmp_path / "coeff_SC72C_Skyra.grad"
    with pytest.raises(MODULE.GDCPolicyError):
        MODULE.resolve_gdc_policy("parity", missing)
    explicit = MODULE.resolve_gdc_policy("no-gdc-sensitivity", missing)
    assert explicit.gradient_distortion_coeffs == "NONE"


def test_metadata_distinguishes_parity_and_no_gdc(tmp_path: Path) -> None:
    fixture = plausible_dummy_gradient(tmp_path / "coeff_SC72C_Skyra.grad")
    common = {
        "subject_id": "151526",
        "motion_group": "high",
        "pipeline_name": "HCP fMRIVolume",
        "pipeline_version": "v5.0.0",
        "runtime_name": "test",
        "runtime_version": "test",
        "interpolation": "spline",
        "reference_image": "SBRef",
        "motion_initializer": "frozen-test",
        "mcica_method": "adaptive_dynamic_mcica_B_confidence_adaptive",
        "project_root": tmp_path,
    }
    parity = MODULE.build_run_metadata(
        MODULE.resolve_gdc_policy("parity", fixture),
        **common,
    )
    sensitivity = MODULE.build_run_metadata(
        MODULE.resolve_gdc_policy("no-gdc-sensitivity", fixture),
        **common,
    )
    assert parity["hcp_gdc_mode"] == "parity"
    assert parity["gradient_coefficient_path"] == str(fixture)
    assert parity["gradient_coefficient_sha256"]
    assert parity["figure_caption_warning"] is None
    assert sensitivity["hcp_gdc_mode"] == "no-gdc-sensitivity"
    assert sensitivity["gradient_coefficient_path"] is None
    assert sensitivity["gradient_coefficient_sha256"] is None
    assert sensitivity["hcp_parity"] is False
    assert "NON-PARITY" in sensitivity["report_title"]
    assert MODULE.NO_GDC_WARNING == sensitivity["figure_caption_warning"]

    config = MODULE.load_policy_config(MODULE.PARITY_CONFIG)
    assert config["GradientDistortionCoeffs"] == str(MODULE.CANONICAL_GRADIENT_FILE)


def test_cli_requires_explicit_mode() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "--gdc-mode" in result.stderr


def test_status_record_does_not_contain_file_contents(tmp_path: Path) -> None:
    fixture = plausible_dummy_gradient(tmp_path / "coeff_SC72C_Skyra.grad")
    payload = MODULE.gradient_status_record(fixture)
    rendered = json.dumps(payload)
    assert "Synthetic coefficient-like fixture" not in rendered
    assert payload["gradient_distortion"]["valid_for_configuration"] is True
