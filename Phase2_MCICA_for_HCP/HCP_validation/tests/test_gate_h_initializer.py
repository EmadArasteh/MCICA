from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dynamic_adaptive_mcica.initializer import (  # noqa: E402
    InitializerError,
    PrincipalAxesInitializerConfig,
    build_pair_mask,
    estimate_principal_axes_initializer,
    initialize_trajectory,
)
from dynamic_adaptive_mcica.transforms import (  # noqa: E402
    apply_transform_from_array,
    invert_params_exact,
)


SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_h_initializer.py"
SPEC = importlib.util.spec_from_file_location("gate_h_initializer", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def asymmetric_phantom(shape: tuple[int, int, int] = (25, 27, 29)) -> np.ndarray:
    grid = np.indices(shape, dtype=np.float64)
    first = np.exp(
        -0.5
        * (
            ((grid[0] - 8.0) / 2.7) ** 2
            + ((grid[1] - 14.0) / 4.2) ** 2
            + ((grid[2] - 18.0) / 5.5) ** 2
        )
    )
    second = 0.55 * np.exp(
        -0.5
        * (
            ((grid[0] - 18.0) / 1.9) ** 2
            + ((grid[1] - 8.0) / 2.5) ** 2
            + ((grid[2] - 10.0) / 2.2) ** 2
        )
    )
    return (first + second).astype(np.float32)


def test_identity_initializer_is_identity() -> None:
    reference = asymmetric_phantom()
    params, record = estimate_principal_axes_initializer(reference, reference)
    np.testing.assert_allclose(params, np.zeros(6), atol=1e-5)
    assert record["success"] is True
    assert record["fallback_used"] is False


def test_translation_initializer_recovers_inverse_coarsely() -> None:
    reference = asymmetric_phantom()
    imposed = np.array([0.8, -0.5, 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
    moving = apply_transform_from_array(reference, imposed, order=3)
    estimated, _ = estimate_principal_axes_initializer(moving, reference)
    expected = invert_params_exact(imposed, reference.shape)
    np.testing.assert_allclose(estimated[:3], expected[:3], atol=0.15)
    assert np.max(np.abs(estimated[3:])) < 1.0


def test_rotation_initializer_is_physical_and_improves_alignment() -> None:
    reference = asymmetric_phantom()
    imposed = np.array([0.0, 0.0, 0.0, 1.5, -0.75, 1.0], dtype=np.float32)
    moving = apply_transform_from_array(reference, imposed, order=3)
    estimated, _ = estimate_principal_axes_initializer(moving, reference)
    corrected = apply_transform_from_array(moving, estimated, order=3)
    initial_mse = float(np.mean((moving - reference) ** 2))
    corrected_mse = float(np.mean((corrected - reference) ** 2))
    assert corrected_mse < initial_mse
    assert np.all(np.isfinite(estimated))


def test_initializer_is_deterministic() -> None:
    reference = asymmetric_phantom()
    moving = apply_transform_from_array(
        reference,
        np.array([0.3, -0.2, 0.1, 0.5, -0.4, 0.2]),
        order=3,
    )
    first, first_record = estimate_principal_axes_initializer(moving, reference)
    second, second_record = estimate_principal_axes_initializer(moving, reference)
    np.testing.assert_array_equal(first, second)
    assert first_record == second_record


def test_trajectory_preserves_frame_count_and_order() -> None:
    reference = asymmetric_phantom()
    frames = np.stack(
        [
            reference,
            apply_transform_from_array(
                reference,
                np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
                order=3,
            ),
        ],
        axis=0,
    )
    params, records = initialize_trajectory(frames, reference)
    assert params.shape == (2, 6)
    assert [record["timepoint"] for record in records] == [0, 1]


def test_mask_policy_is_fixed_and_visible() -> None:
    reference = asymmetric_phantom((9, 9, 9))
    config = PrincipalAxesInitializerConfig(min_mask_voxels=10)
    mask, record = build_pair_mask(reference, reference, config)
    assert mask.shape == reference.shape
    assert record["mask_policy"] in {
        "primary_percentile",
        "fallback_percentile",
        "all_finite",
    }
    assert record["mask_voxel_count"] >= 10


def test_nonfinite_and_shape_mismatch_fail() -> None:
    reference = asymmetric_phantom()
    bad = reference.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(InitializerError, match="NaN or infinity"):
        estimate_principal_axes_initializer(bad, reference)
    with pytest.raises(InitializerError, match="shapes differ"):
        estimate_principal_axes_initializer(reference[:-1], reference)


def test_bound_exceedance_fails_without_fallback() -> None:
    reference = asymmetric_phantom()
    moving = apply_transform_from_array(
        reference,
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        order=3,
    )
    config = PrincipalAxesInitializerConfig(max_abs_translation_vox=0.1)
    with pytest.raises(InitializerError, match="translation exceeds"):
        estimate_principal_axes_initializer(moving, reference, config)


def test_frozen_configuration_rejects_identity_fallback() -> None:
    payload = WORKFLOW.load_configuration()
    assert payload["failure_policy"]["identity_fallback"] is False
    assert payload["method"]["pca_weights_used_as_motion_parameters"] is False
    assert payload["reference"]["cross_run_reference_used"] is False


def test_exact_eight_run_dry_run_passes_without_processing() -> None:
    result = WORKFLOW.dry_run_all()
    assert result["status"] == "PASS", result["errors"]
    assert result["run_count"] == 8
    assert all(record["processing_started"] is False for record in result["records"])
    assert result["real_data_smoke"] == "NOT YET AUTHORIZED"


def make_fixture_niftis(tmp_path: Path) -> tuple[Path, Path]:
    reference = asymmetric_phantom()
    frames = np.stack([reference, reference], axis=-1)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    raw_path = tmp_path / "raw.nii.gz"
    sbref_path = tmp_path / "sbref.nii.gz"
    raw = nib.Nifti1Image(frames, affine)
    raw.header.set_zooms((2.0, 2.0, 2.0, 0.72))
    raw.set_qform(affine, code=1)
    raw.set_sform(affine, code=1)
    sbref = nib.Nifti1Image(reference, affine)
    sbref.set_qform(affine, code=1)
    sbref.set_sform(affine, code=1)
    nib.save(raw, raw_path)
    nib.save(sbref, sbref_path)
    return raw_path, sbref_path


def test_real_execution_fails_closed_without_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, sbref = make_fixture_niftis(tmp_path)
    monkeypatch.delenv(WORKFLOW.AUTHORIZATION_VARIABLE, raising=False)
    with pytest.raises(WORKFLOW.GateHError, match="not authorized"):
        WORKFLOW.execute(
            raw,
            sbref,
            tmp_path / "output",
            expected_frames=2,
            synthetic=False,
        )


def test_synthetic_smoke_writes_valid_persistent_outputs(tmp_path: Path) -> None:
    output = tmp_path / "gate_h_smoke"
    result = WORKFLOW.synthetic_smoke(output)
    assert result["status"] == "PASS", result["validation"]["errors"]
    assert result["real_data_processing_started"] is False
    assert (output / "initial_params.npy").is_file()
    assert (output / "initial_params.tsv").is_file()
    assert (output / "frame_diagnostics.tsv").is_file()
    assert (output / "world_matrices/MAT_0004").is_file()
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["pca_weights_used_as_motion_parameters"] is False
    assert provenance["scientific_resampling_performed"] is False
    for field in (
        "configuration_sha256",
        "initializer_module_sha256",
        "gate_g_module_sha256",
        "workflow_sha256",
        "phase1_principal_axes_source_sha256",
        "phase1_liao_source_sha256",
    ):
        assert len(provenance[field]) == 64


def test_synthetic_smoke_collision_is_refused(tmp_path: Path) -> None:
    output = tmp_path / "gate_h_smoke"
    WORKFLOW.synthetic_smoke(output)
    with pytest.raises(WORKFLOW.GateHError, match="already exists"):
        WORKFLOW.synthetic_smoke(output)


def test_authorization_variable_alone_does_not_affect_synthetic_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(WORKFLOW.AUTHORIZATION_VARIABLE, "NO")
    result = WORKFLOW.synthetic_smoke(tmp_path / "smoke")
    assert result["status"] == "PASS"
    assert os.environ[WORKFLOW.AUTHORIZATION_VARIABLE] == "NO"

