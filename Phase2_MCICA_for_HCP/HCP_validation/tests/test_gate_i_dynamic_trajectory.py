from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_i_dynamic_trajectory.py"
SPEC = importlib.util.spec_from_file_location("gate_i_dynamic_trajectory", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def make_inputs(tmp_path: Path, frames: int = 2) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    shape = (9, 9, 9)
    grid = np.indices(shape, dtype=np.float32)
    reference = np.exp(
        -(
            (grid[0] - 3.0) ** 2
            + (grid[1] - 4.0) ** 2
            + (grid[2] - 5.0) ** 2
        )
        / 5.0
    ).astype(np.float32)
    data = np.stack([reference] * frames, axis=-1)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    raw_path = tmp_path / "raw.nii.gz"
    sbref_path = tmp_path / "sbref.nii.gz"
    initial_path = tmp_path / "initial.npy"
    raw = nib.Nifti1Image(data, affine)
    raw.header.set_zooms((2.0, 2.0, 2.0, 0.72))
    raw.set_qform(affine, code=1)
    raw.set_sform(affine, code=1)
    sbref = nib.Nifti1Image(reference, affine)
    sbref.set_qform(affine, code=1)
    sbref.set_sform(affine, code=1)
    nib.save(raw, raw_path)
    nib.save(sbref, sbref_path)
    np.save(initial_path, np.zeros((frames, 6), dtype=np.float32))
    return raw_path, sbref_path, initial_path


def test_frozen_production_settings_match_phase1_method_b() -> None:
    config = WORKFLOW.load_configuration()
    settings = config["production_settings"]
    assert settings["direct_refine"]["maxiter"] == 40
    assert settings["local_quadratic"]["maximum_voxels"] == 3000
    assert settings["local_quadratic"]["random_seed"] == 42
    assert settings["temporal_smoother"]["irls_iterations"] == 5
    assert settings["temporal_smoother"]["use_temporal_terms"] is True
    assert config["resampling"]["performed"] is False


def test_reference_and_transform_contract_are_explicit() -> None:
    config = WORKFLOW.load_configuration()
    assert config["reference"]["cross_run_reference_used"] is False
    assert config["reference"]["fMRIReferenceReg_effective_role"] == "NOT_APPLICABLE"
    assert (
        config["transform"]["gate_g_output"]["flirt_equation"]
        == "x_sbref_FSL = MAT_t × x_frame_FSL"
    )
    assert "fixed-handedness" in config["transform"]["gate_g_output"]["flirt_coordinates"]


def test_exact_eight_run_dry_run_passes_without_processing() -> None:
    result = WORKFLOW.dry_run_all()
    assert result["status"] == "PASS", result["errors"]
    assert result["run_count"] == 8
    assert all(not row["processing_started"] for row in result["records"])
    assert result["real_data_smoke"] == "NOT YET AUTHORIZED"


def test_input_validation_requires_initializer_when_requested(tmp_path: Path) -> None:
    raw, sbref, initial = make_inputs(tmp_path)
    initial.unlink()
    result = WORKFLOW.validate_inputs(
        raw,
        sbref,
        initial,
        expected_frames=2,
        require_initializer=True,
    )
    assert result["status"] == "FAIL"
    assert any("missing Gate H initializer" in error for error in result["errors"])


def test_real_execution_is_authorization_guarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, sbref, initial = make_inputs(tmp_path)
    monkeypatch.delenv(WORKFLOW.AUTHORIZATION_VARIABLE, raising=False)
    with pytest.raises(WORKFLOW.GateIDynamicError, match="not authorized"):
        WORKFLOW.execute(
            raw,
            sbref,
            initial,
            tmp_path / "output",
            expected_frames=2,
            synthetic=False,
        )


def test_synthetic_smoke_is_persistent_and_safe_resume(tmp_path: Path) -> None:
    output = tmp_path / "smoke"
    report = WORKFLOW.synthetic_smoke(output)
    assert report["status"] == "PASS", report["validation"]["errors"]
    assert report["safe_resume"] == "SKIPPED_VALID_IDENTICAL_OUTPUT"
    assert report["production_settings_unchanged"] is True
    assert report["scientific_resampling_performed"] is False
    assert (output / "trajectory/final_params.npy").is_file()
    assert (output / "gate_g/flirt_matrices/MAT_0005").is_file()
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["scientific_resampling_performed"] is False
    assert provenance["settings_used"]["profile"] == "synthetic_validation"
    assert len(provenance["contract_sha256"]) == 64


def test_output_collision_with_changed_contract_is_refused(tmp_path: Path) -> None:
    output = tmp_path / "smoke"
    WORKFLOW.synthetic_smoke(output)
    provenance_path = output / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["contract_sha256"] = "0" * 64
    provenance_path.write_text(json.dumps(provenance))
    raw, sbref, initial = make_inputs(tmp_path / "other", frames=6)
    with pytest.raises(WORKFLOW.GateIDynamicError, match="contract differs"):
        WORKFLOW.execute(
            raw,
            sbref,
            initial,
            output,
            expected_frames=6,
            synthetic=True,
        )


def test_validator_rejects_missing_matrix(tmp_path: Path) -> None:
    output = tmp_path / "smoke"
    WORKFLOW.synthetic_smoke(output)
    (output / "gate_g/flirt_matrices/MAT_0000").unlink()
    validation = WORKFLOW.validate_outputs(output, expected_frames=6)
    assert validation["status"] == "FAIL"
    assert any("matrix count" in error for error in validation["errors"])
