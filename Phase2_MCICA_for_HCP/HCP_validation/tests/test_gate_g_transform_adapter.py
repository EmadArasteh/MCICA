from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dynamic_adaptive_mcica.nifti_adapter import (  # noqa: E402
    TransformAdapterError,
    dynamic_params_to_matrices,
    flirt_to_world_matrix,
    fsl_scaled_mm_matrix,
    load_nifti_geometry,
    matrix_series_roundtrip_error,
    validate_dynamic_geometry,
    validate_rigid_world_matrix,
    voxel_to_world_matrix,
    world_parameter_diagnostics,
    world_to_flirt_matrix,
    world_to_voxel_matrix,
)
from dynamic_adaptive_mcica.transforms import (  # noqa: E402
    params_to_homogeneous,
    rotation_matrix_from_euler_deg,
)


SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_g_transform_adapter.py"
SPEC = importlib.util.spec_from_file_location("gate_g_transform_adapter", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def make_nifti(
    path: Path,
    *,
    shape: tuple[int, ...] = (9, 10, 11),
    affine: np.ndarray | None = None,
    qform: np.ndarray | None = None,
    sform: np.ndarray | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = np.eye(4) if affine is None else np.asarray(affine, dtype=np.float64)
    image = nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), selected)
    if qform is not None:
        image.set_qform(qform, code=1)
    if sform is not None:
        image.set_sform(sform, code=1)
    nib.save(image, path)
    return path


def geometry_pair(
    tmp_path: Path,
    *,
    affine: np.ndarray | None = None,
    reference_affine: np.ndarray | None = None,
    shape: tuple[int, int, int] = (9, 10, 11),
) -> tuple[object, object]:
    selected = np.eye(4) if affine is None else affine
    reference_selected = selected if reference_affine is None else reference_affine
    source_path = make_nifti(tmp_path / "source.nii.gz", shape=shape, affine=selected)
    reference_path = make_nifti(
        tmp_path / "reference.nii.gz",
        shape=shape,
        affine=reference_selected,
    )
    return load_nifti_geometry(source_path), load_nifti_geometry(reference_path)


def test_identity_dynamic_transform_is_identity_world_and_flirt(tmp_path: Path) -> None:
    source, reference = geometry_pair(tmp_path)
    voxel, world, flirt = dynamic_params_to_matrices(np.zeros((1, 6)), source, reference)
    np.testing.assert_allclose(voxel[0], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(world[0], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(flirt[0], np.eye(4), atol=1e-12)


@pytest.mark.parametrize(
    "translation",
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
    ],
)
def test_one_mm_translation_on_one_mm_grid(
    tmp_path: Path,
    translation: list[float],
) -> None:
    source, reference = geometry_pair(tmp_path)
    _, world, _ = dynamic_params_to_matrices(np.array([translation]), source, reference)
    np.testing.assert_allclose(world[0, :3, 3], translation[:3], atol=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_small_axis_rotations_preserve_center(tmp_path: Path, axis: int) -> None:
    source, reference = geometry_pair(tmp_path, shape=(11, 13, 15))
    params = np.zeros((1, 6), dtype=np.float64)
    params[0, 3 + axis] = 3.0
    voxel, world, _ = dynamic_params_to_matrices(params, source, reference)
    center = np.array([5.0, 6.0, 7.0, 1.0])
    np.testing.assert_allclose(voxel[0] @ center, center, atol=1e-12)
    validate_rigid_world_matrix(world[0])


def test_dynamic_euler_order_is_preserved(tmp_path: Path) -> None:
    source, reference = geometry_pair(tmp_path)
    params = np.array([[0.0, 0.0, 0.0, 2.0, -3.0, 4.0]])
    voxel, _, _ = dynamic_params_to_matrices(params, source, reference)
    expected = rotation_matrix_from_euler_deg(2.0, -3.0, 4.0)
    np.testing.assert_allclose(voxel[0, :3, :3], expected, atol=1e-12)


def test_voxel_world_inverse_roundtrip_with_oblique_left_handed_grid() -> None:
    angle = np.deg2rad(17.0)
    orientation = np.array(
        [
            [-np.cos(angle), -np.sin(angle), 0.0],
            [-np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = orientation * 2.0
    affine[:3, 3] = [91.0, -126.0, -72.0]
    voxel = params_to_homogeneous(np.array([0.4, -0.2, 0.1, 1.0, 2.0, -1.0]), (90, 104, 72))
    world = voxel_to_world_matrix(voxel, affine, affine)
    recovered = world_to_voxel_matrix(world, affine, affine)
    np.testing.assert_allclose(recovered, voxel, atol=1e-12)


def test_world_flirt_roundtrip_handles_opposite_nifti_handedness() -> None:
    source_affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    reference_affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference_affine[:3, 3] = [-20.0, 5.0, 8.0]
    world = np.eye(4)
    world[:3, :3] = rotation_matrix_from_euler_deg(1.0, -2.0, 3.0)
    world[:3, 3] = [4.0, -5.0, 6.0]
    flirt = world_to_flirt_matrix(
        world,
        (9, 10, 11),
        source_affine,
        (12, 13, 14),
        reference_affine,
    )
    recovered = flirt_to_world_matrix(
        flirt,
        (9, 10, 11),
        source_affine,
        (12, 13, 14),
        reference_affine,
    )
    np.testing.assert_allclose(recovered, world, atol=1e-12)


def test_fsl_scaled_mm_reflects_x_only_for_positive_determinant() -> None:
    positive = np.diag([2.0, 3.0, 4.0, 1.0])
    negative = np.diag([-2.0, 3.0, 4.0, 1.0])
    positive_fsl = fsl_scaled_mm_matrix((9, 10, 11), positive)
    negative_fsl = fsl_scaled_mm_matrix((9, 10, 11), negative)
    np.testing.assert_allclose(
        positive_fsl,
        np.array(
            [
                [-2.0, 0.0, 0.0, 16.0],
                [0.0, 3.0, 0.0, 0.0],
                [0.0, 0.0, 4.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    np.testing.assert_allclose(negative_fsl, np.diag([2.0, 3.0, 4.0, 1.0]))


def test_world_parameter_diagnostics_preserve_original_and_convert_units(
    tmp_path: Path,
) -> None:
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    source, reference = geometry_pair(tmp_path, affine=affine)
    params = np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]])
    _, world, _ = dynamic_params_to_matrices(params, source, reference)
    diagnostics = world_parameter_diagnostics(params, world, source)
    np.testing.assert_allclose(diagnostics[0, :3], [-2.0, 4.0, 6.0])
    np.testing.assert_allclose(params, [[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]])


def test_qform_sform_disagreement_fails_closed(tmp_path: Path) -> None:
    qform = np.eye(4)
    sform = np.eye(4)
    sform[0, 3] = 1.0
    path = make_nifti(tmp_path / "mismatch.nii.gz", qform=qform, sform=sform)
    with pytest.raises(TransformAdapterError, match="qform and sform disagree"):
        load_nifti_geometry(path)


def test_nonrigid_nan_and_singular_inputs_fail() -> None:
    scale = np.diag([1.1, 1.0, 1.0, 1.0])
    with pytest.raises(TransformAdapterError, match="scale or shear"):
        validate_rigid_world_matrix(scale)
    invalid = np.eye(4)
    invalid[0, 0] = np.nan
    with pytest.raises(TransformAdapterError, match="NaN or infinity"):
        validate_rigid_world_matrix(invalid)
    singular = np.eye(4)
    singular[2, 2] = 0.0
    with pytest.raises(TransformAdapterError, match="singular"):
        validate_rigid_world_matrix(singular)


def test_dynamic_anisotropy_grid_mismatch_and_shear_fail(tmp_path: Path) -> None:
    anisotropic = np.diag([-2.0, 2.0, 3.0, 1.0])
    source, reference = geometry_pair(tmp_path / "anisotropic", affine=anisotropic)
    with pytest.raises(TransformAdapterError, match="anisotropic"):
        validate_dynamic_geometry(source, reference)

    source, reference = geometry_pair(
        tmp_path / "mismatch",
        affine=np.diag([-2.0, 2.0, 2.0, 1.0]),
        reference_affine=np.diag([-2.0, 2.0, 2.0, 1.0]),
    )
    shifted_path = make_nifti(
        tmp_path / "mismatch/shifted.nii.gz",
        affine=np.array(
            [
                [-2.0, 0.0, 0.0, 1.0],
                [0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    shifted = load_nifti_geometry(shifted_path)
    with pytest.raises(TransformAdapterError, match="affines differ"):
        validate_dynamic_geometry(source, shifted)

    shear = np.array(
        [
            [-2.0, 0.2, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    source, reference = geometry_pair(tmp_path / "shear", affine=shear)
    with pytest.raises(TransformAdapterError, match="shear or non-orthogonal"):
        validate_dynamic_geometry(source, reference)


def test_actual_hcp_raw_sbref_geometry_passes_all_eight_units() -> None:
    audit = WORKFLOW.audit_hcp_manifest()
    assert audit["status"] == "PASS", audit["errors"]
    assert audit["run_count"] == 8
    assert len(audit["records"]) == 8
    assert all(record["source_affine_determinant"] < 0 for record in audit["records"])


def test_hcp_geometry_known_motion_roundtrip() -> None:
    with WORKFLOW.MANIFEST_PATH.open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle, delimiter="\t"))
    source = load_nifti_geometry(row["raw_fmri"])
    reference = load_nifti_geometry(row["sbref"])
    params = np.array([[0.25, -0.5, 0.75, 0.5, -1.0, 1.5]])
    voxel, world, flirt = dynamic_params_to_matrices(params, source, reference)
    recovered = flirt_to_world_matrix(
        flirt[0],
        source.shape,
        source.affine,
        reference.shape,
        reference.affine,
    )
    np.testing.assert_allclose(recovered, world[0], atol=1e-10)
    np.testing.assert_allclose(
        world_to_voxel_matrix(recovered, source.affine, reference.affine),
        voxel[0],
        atol=1e-10,
    )
    assert matrix_series_roundtrip_error(world, source, reference) < 1e-10


def test_dynamic_export_writes_canonical_series_and_provenance(tmp_path: Path) -> None:
    source_path = make_nifti(tmp_path / "source.nii.gz")
    reference_path = make_nifti(tmp_path / "reference.nii.gz")
    params_path = tmp_path / "params.npy"
    np.save(
        params_path,
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.5, -0.25, 0.1, 1.0, 2.0, -1.0],
            ]
        ),
    )
    output = tmp_path / "output"
    provenance = WORKFLOW.convert_dynamic(
        params_path,
        source_path,
        reference_path,
        output,
    )
    assert provenance["frame_count"] == 2
    assert (output / "world_matrices/MAT_0000").is_file()
    assert (output / "world_matrices/MAT_0001").is_file()
    assert (output / "flirt_matrices/MAT_0001").is_file()
    assert (output / "voxel_matrices/MAT_0001").is_file()
    assert (output / "motion_parameters.tsv").read_text().splitlines()[0].split("\t") == [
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
    ]
    validation = WORKFLOW.validate_output_directory(output)
    assert validation["status"] == "PASS", validation["errors"]
    saved = json.loads((output / "provenance.json").read_text())
    assert saved["resampling_performed"] is False
    assert saved["processing_started"] is False


def test_output_collision_is_refused(tmp_path: Path) -> None:
    source_path = make_nifti(tmp_path / "source.nii.gz")
    reference_path = make_nifti(tmp_path / "reference.nii.gz")
    params_path = tmp_path / "params.txt"
    np.savetxt(params_path, np.zeros((1, 6)))
    output = tmp_path / "output"
    WORKFLOW.convert_dynamic(params_path, source_path, reference_path, output)
    with pytest.raises(WORKFLOW.GateGError, match="refusing collision"):
        WORKFLOW.convert_dynamic(params_path, source_path, reference_path, output)


def test_flirt_export_converts_contiguous_gate_e_matrix_series(tmp_path: Path) -> None:
    source_path = make_nifti(
        tmp_path / "source.nii.gz",
        affine=np.diag([-2.0, 2.0, 2.0, 1.0]),
    )
    reference_affine = np.diag([2.0, 2.0, 2.0, 1.0])
    reference_affine[:3, 3] = [-20.0, 5.0, 8.0]
    reference_path = make_nifti(
        tmp_path / "reference.nii.gz",
        affine=reference_affine,
    )
    source = load_nifti_geometry(source_path)
    reference = load_nifti_geometry(reference_path)
    matrix_dir = tmp_path / "gate_e_matrices"
    matrix_dir.mkdir()
    expected_world = []
    for index, translation in enumerate(([0.0, 0.0, 0.0], [1.5, -2.0, 0.5])):
        world = np.eye(4)
        world[:3, :3] = rotation_matrix_from_euler_deg(index, -index, 0.5 * index)
        world[:3, 3] = translation
        expected_world.append(world)
        flirt = world_to_flirt_matrix(
            world,
            source.shape,
            source.affine,
            reference.shape,
            reference.affine,
        )
        np.savetxt(matrix_dir / f"MAT_{index:04d}", flirt)

    output = tmp_path / "converted"
    provenance = WORKFLOW.convert_flirt(
        matrix_dir,
        source_path,
        reference_path,
        output,
        expected_count=2,
    )
    assert provenance["mode"] == "flirt"
    for index, expected in enumerate(expected_world):
        actual = np.loadtxt(output / "world_matrices" / f"MAT_{index:04d}")
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert WORKFLOW.validate_output_directory(output)["status"] == "PASS"


def test_flirt_discovery_rejects_gaps_and_wrong_count(tmp_path: Path) -> None:
    matrix_dir = tmp_path / "matrices"
    matrix_dir.mkdir()
    np.savetxt(matrix_dir / "MAT_0000", np.eye(4))
    np.savetxt(matrix_dir / "MAT_0002", np.eye(4))
    with pytest.raises(WORKFLOW.GateGError, match="not contiguous"):
        WORKFLOW.discover_flirt_matrices(matrix_dir)
    (matrix_dir / "MAT_0002").rename(matrix_dir / "MAT_0001")
    with pytest.raises(WORKFLOW.GateGError, match="Expected 3"):
        WORKFLOW.discover_flirt_matrices(matrix_dir, expected_count=3)
