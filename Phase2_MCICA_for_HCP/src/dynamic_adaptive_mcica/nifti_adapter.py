"""Affine-aware rigid-transform conversion for the Phase 2 HCP interface.

The common convention is an active source-to-reference transform in NIfTI
RAS+ world coordinates:

    x_reference_world = W @ x_source_world

FSL FLIRT matrices use FSL scaled-mm, fixed-handedness coordinates instead:

    x_reference_FSL = M_flirt @ x_source_FSL

Dynamic Method B matrices are active source-voxel to reference-voxel
transforms.  This module converts both representations without resampling
image data or altering either estimator.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import nibabel as nib
import numpy as np

from .transforms import (
    euler_deg_from_rotation_matrix,
    params_to_homogeneous,
)


AFFINE_ATOL = 1e-4
GEOMETRY_ATOL = 1e-5
RIGID_ATOL = 1e-5
ISOTROPY_RTOL = 1e-5


class TransformAdapterError(ValueError):
    """Fail-closed transform or image-geometry validation error."""


@dataclass(frozen=True)
class NiftiGeometry:
    """Spatial geometry used by the transform adapter."""

    path: str
    shape: tuple[int, int, int]
    affine: np.ndarray
    affine_source: str
    qform_code: int
    sform_code: int
    qform_sform_max_abs_difference: float | None
    voxel_sizes_mm: tuple[float, float, float]
    affine_determinant: float

    def manifest_record(self) -> dict[str, object]:
        record = asdict(self)
        record["shape"] = list(self.shape)
        record["affine"] = self.affine.tolist()
        record["voxel_sizes_mm"] = list(self.voxel_sizes_mm)
        return record


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_affine(matrix: np.ndarray, *, label: str) -> np.ndarray:
    affine = np.asarray(matrix, dtype=np.float64)
    if affine.shape != (4, 4):
        raise TransformAdapterError(f"{label} must be 4x4, got {affine.shape}")
    if not np.all(np.isfinite(affine)):
        raise TransformAdapterError(f"{label} contains NaN or infinity")
    if not np.allclose(affine[3], [0.0, 0.0, 0.0, 1.0], atol=1e-10, rtol=0.0):
        raise TransformAdapterError(f"{label} has an invalid homogeneous final row")
    determinant = float(np.linalg.det(affine[:3, :3]))
    if not np.isfinite(determinant) or abs(determinant) <= 1e-10:
        raise TransformAdapterError(f"{label} is singular")
    return affine


def _valid_coded_affine(
    affine: np.ndarray | None,
    code: int,
    *,
    label: str,
) -> np.ndarray | None:
    if int(code) <= 0 or affine is None:
        return None
    return _as_affine(affine, label=label)


def load_nifti_geometry(
    path: str | Path,
    *,
    affine_atol: float = AFFINE_ATOL,
) -> NiftiGeometry:
    """Load a NIfTI geometry with a strict qform/sform selection policy.

    A valid sform is preferred.  If valid qform and sform matrices coexist,
    they must agree within ``affine_atol``.  The adapter fails when neither
    coded affine is valid or when both coded affines disagree.
    """

    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise TransformAdapterError(f"NIfTI image does not exist: {resolved}")
    image = nib.load(str(resolved))
    if len(image.shape) < 3:
        raise TransformAdapterError(f"NIfTI image must have at least 3 dimensions: {resolved}")
    shape = tuple(int(value) for value in image.shape[:3])
    if any(value <= 0 for value in shape):
        raise TransformAdapterError(f"NIfTI image has invalid spatial shape {shape}: {resolved}")

    sform_raw, sform_code = image.get_sform(coded=True)
    qform_raw, qform_code = image.get_qform(coded=True)
    sform = _valid_coded_affine(sform_raw, int(sform_code), label=f"sform for {resolved}")
    qform = _valid_coded_affine(qform_raw, int(qform_code), label=f"qform for {resolved}")
    if sform is None and qform is None:
        raise TransformAdapterError(
            f"NIfTI image has neither a valid coded sform nor qform: {resolved}"
        )

    difference: float | None = None
    if sform is not None and qform is not None:
        difference = float(np.max(np.abs(sform - qform)))
        if not np.allclose(sform, qform, atol=float(affine_atol), rtol=0.0):
            raise TransformAdapterError(
                "Coded qform and sform disagree beyond tolerance "
                f"({difference:.9g} > {affine_atol:.9g}): {resolved}"
            )
        affine = sform
        source = "sform_agrees_with_qform"
    elif sform is not None:
        affine = sform
        source = "sform"
    else:
        assert qform is not None
        affine = qform
        source = "qform"

    voxel_sizes = tuple(float(value) for value in np.linalg.norm(affine[:3, :3], axis=0))
    return NiftiGeometry(
        path=str(resolved),
        shape=shape,
        affine=affine,
        affine_source=source,
        qform_code=int(qform_code),
        sform_code=int(sform_code),
        qform_sform_max_abs_difference=difference,
        voxel_sizes_mm=voxel_sizes,
        affine_determinant=float(np.linalg.det(affine[:3, :3])),
    )


def fsl_scaled_mm_matrix(
    shape: Iterable[int],
    affine: np.ndarray,
) -> np.ndarray:
    """Return FSL's voxel-index to scaled-mm, fixed-handedness matrix.

    FSL uses voxel sizes on the diagonal and enforces a fixed handedness.  If
    the NIfTI voxel-to-world 3x3 determinant is positive, FSL reflects the
    voxel X coordinate using ``x -> nx - 1 - x``.
    """

    spatial_shape = np.asarray(tuple(shape), dtype=np.int64).reshape(-1)
    if spatial_shape.size != 3 or np.any(spatial_shape <= 0):
        raise TransformAdapterError(f"shape must contain three positive values: {tuple(shape)}")
    world = _as_affine(affine, label="NIfTI voxel-to-world affine")
    voxel_sizes = np.linalg.norm(world[:3, :3], axis=0)
    if not np.all(np.isfinite(voxel_sizes)) or np.any(voxel_sizes <= 0):
        raise TransformAdapterError("NIfTI affine has invalid voxel sizes")

    scaled = np.eye(4, dtype=np.float64)
    scaled[0, 0], scaled[1, 1], scaled[2, 2] = voxel_sizes
    if np.linalg.det(world[:3, :3]) > 0:
        scaled[0, 0] = -voxel_sizes[0]
        scaled[0, 3] = float(spatial_shape[0] - 1) * voxel_sizes[0]
    return scaled


def validate_rigid_world_matrix(
    matrix: np.ndarray,
    *,
    atol: float = RIGID_ATOL,
    label: str = "NIfTI/world transform",
) -> np.ndarray:
    """Validate a proper rigid transform in NIfTI RAS+ world coordinates."""

    rigid = _as_affine(matrix, label=label)
    rotation = rigid[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=atol, rtol=0.0):
        raise TransformAdapterError(f"{label} contains scale or shear")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=atol, rtol=0.0):
        raise TransformAdapterError(
            f"{label} is not a proper rotation (determinant={determinant:.9g})"
        )
    return rigid


def voxel_to_world_matrix(
    voxel_matrix: np.ndarray,
    source_affine: np.ndarray,
    reference_affine: np.ndarray,
    *,
    validate_rigid: bool = True,
) -> np.ndarray:
    """Convert an active source-voxel -> reference-voxel matrix to world."""

    source = _as_affine(source_affine, label="source NIfTI affine")
    reference = _as_affine(reference_affine, label="reference NIfTI affine")
    voxel = _as_affine(voxel_matrix, label="voxel transform")
    world = reference @ voxel @ np.linalg.inv(source)
    if validate_rigid:
        validate_rigid_world_matrix(world)
    return world


def world_to_voxel_matrix(
    world_matrix: np.ndarray,
    source_affine: np.ndarray,
    reference_affine: np.ndarray,
    *,
    validate_rigid: bool = True,
) -> np.ndarray:
    """Convert an active source-world -> reference-world matrix to voxels."""

    source = _as_affine(source_affine, label="source NIfTI affine")
    reference = _as_affine(reference_affine, label="reference NIfTI affine")
    world = _as_affine(world_matrix, label="NIfTI/world transform")
    if validate_rigid:
        validate_rigid_world_matrix(world)
    return np.linalg.inv(reference) @ world @ source


def flirt_to_world_matrix(
    flirt_matrix: np.ndarray,
    source_shape: Iterable[int],
    source_affine: np.ndarray,
    reference_shape: Iterable[int],
    reference_affine: np.ndarray,
    *,
    validate_rigid: bool = True,
) -> np.ndarray:
    """Convert a source-to-reference FLIRT matrix to NIfTI/world coordinates."""

    source = _as_affine(source_affine, label="source NIfTI affine")
    reference = _as_affine(reference_affine, label="reference NIfTI affine")
    flirt = _as_affine(flirt_matrix, label="FLIRT matrix")
    source_fsl = fsl_scaled_mm_matrix(source_shape, source)
    reference_fsl = fsl_scaled_mm_matrix(reference_shape, reference)
    world = reference @ np.linalg.inv(reference_fsl) @ flirt @ source_fsl @ np.linalg.inv(source)
    if validate_rigid:
        validate_rigid_world_matrix(world)
    return world


def world_to_flirt_matrix(
    world_matrix: np.ndarray,
    source_shape: Iterable[int],
    source_affine: np.ndarray,
    reference_shape: Iterable[int],
    reference_affine: np.ndarray,
    *,
    validate_rigid: bool = True,
) -> np.ndarray:
    """Convert a source-to-reference NIfTI/world matrix to FLIRT coordinates."""

    source = _as_affine(source_affine, label="source NIfTI affine")
    reference = _as_affine(reference_affine, label="reference NIfTI affine")
    world = _as_affine(world_matrix, label="NIfTI/world transform")
    if validate_rigid:
        validate_rigid_world_matrix(world)
    source_fsl = fsl_scaled_mm_matrix(source_shape, source)
    reference_fsl = fsl_scaled_mm_matrix(reference_shape, reference)
    return reference_fsl @ np.linalg.inv(reference) @ world @ source @ np.linalg.inv(source_fsl)


def voxel_to_flirt_matrix(
    voxel_matrix: np.ndarray,
    source_shape: Iterable[int],
    source_affine: np.ndarray,
    reference_shape: Iterable[int],
    reference_affine: np.ndarray,
    *,
    validate_rigid: bool = True,
) -> np.ndarray:
    """Convert an active source-voxel -> reference-voxel matrix to FLIRT."""

    world = voxel_to_world_matrix(
        voxel_matrix,
        source_affine,
        reference_affine,
        validate_rigid=validate_rigid,
    )
    return world_to_flirt_matrix(
        world,
        source_shape,
        source_affine,
        reference_shape,
        reference_affine,
        validate_rigid=validate_rigid,
    )


def validate_dynamic_geometry(
    source: NiftiGeometry,
    reference: NiftiGeometry,
    *,
    geometry_atol: float = GEOMETRY_ATOL,
    isotropy_rtol: float = ISOTROPY_RTOL,
) -> None:
    """Validate the frozen Method B voxel-coordinate assumptions.

    Method B estimates one transform on a single array grid.  Gate G therefore
    requires source and reference to have the same spatial shape and affine.
    The grid basis must be orthogonal and isotropic so a voxel-axis rotation
    remains a physical rigid rotation after conversion to millimetres.
    """

    if source.shape != reference.shape:
        raise TransformAdapterError(
            f"Dynamic source/reference shapes differ: {source.shape} != {reference.shape}"
        )
    if not np.allclose(source.affine, reference.affine, atol=geometry_atol, rtol=0.0):
        difference = float(np.max(np.abs(source.affine - reference.affine)))
        raise TransformAdapterError(
            "Dynamic source/reference affines differ "
            f"(max absolute difference {difference:.9g})"
        )

    linear = source.affine[:3, :3]
    sizes = np.linalg.norm(linear, axis=0)
    orientation = linear / sizes
    if not np.allclose(orientation.T @ orientation, np.eye(3), atol=geometry_atol, rtol=0.0):
        raise TransformAdapterError("Dynamic grid affine contains shear or non-orthogonal axes")
    if not np.allclose(sizes, np.repeat(np.mean(sizes), 3), rtol=isotropy_rtol, atol=geometry_atol):
        raise TransformAdapterError(
            f"Dynamic grid is anisotropic (voxel sizes {sizes.tolist()})"
        )


def dynamic_params_to_matrices(
    params: np.ndarray,
    source: NiftiGeometry,
    reference: NiftiGeometry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a frozen Method B ``[T,6]`` trajectory to three conventions.

    Returns ``(voxel_matrices, world_matrices, flirt_matrices)``.  The input
    translations remain voxels, rotations remain degrees, Euler composition
    remains ``Rz @ Ry @ Rx``, and rotations remain about the array center.
    """

    validate_dynamic_geometry(source, reference)
    trajectory = np.asarray(params, dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1] != 6 or trajectory.shape[0] < 1:
        raise TransformAdapterError(
            f"Dynamic parameters must have shape [T,6], got {trajectory.shape}"
        )
    if not np.all(np.isfinite(trajectory)):
        raise TransformAdapterError("Dynamic parameters contain NaN or infinity")

    voxel_matrices = np.stack(
        [params_to_homogeneous(row, source.shape) for row in trajectory],
        axis=0,
    )
    world_matrices = np.stack(
        [
            voxel_to_world_matrix(matrix, source.affine, reference.affine)
            for matrix in voxel_matrices
        ],
        axis=0,
    )
    flirt_matrices = np.stack(
        [
            world_to_flirt_matrix(
                matrix,
                source.shape,
                source.affine,
                reference.shape,
                reference.affine,
            )
            for matrix in world_matrices
        ],
        axis=0,
    )
    return voxel_matrices, world_matrices, flirt_matrices


def world_parameter_diagnostics(
    params: np.ndarray,
    world_matrices: np.ndarray,
    source: NiftiGeometry,
) -> np.ndarray:
    """Return converted translation and rotation diagnostics.

    Columns are ``tx_mm_ras, ty_mm_ras, tz_mm_ras, rx_rad_ras,
    ry_rad_ras, rz_rad_ras``.  The Euler diagnostics use ``Rz @ Ry @ Rx`` in
    NIfTI RAS+ world axes.  The matrices, not these Euler values, are the
    authoritative transform representation.
    """

    trajectory = np.asarray(params, dtype=np.float64).reshape(-1, 6)
    matrices = np.asarray(world_matrices, dtype=np.float64)
    if matrices.shape != (trajectory.shape[0], 4, 4):
        raise TransformAdapterError("world matrix count does not match parameter count")
    diagnostics = np.zeros_like(trajectory, dtype=np.float64)
    diagnostics[:, :3] = (source.affine[:3, :3] @ trajectory[:, :3].T).T
    for index, matrix in enumerate(matrices):
        diagnostics[index, 3:] = np.deg2rad(
            euler_deg_from_rotation_matrix(matrix[:3, :3])
        )
    return diagnostics


def load_matrix_series(
    paths: Sequence[str | Path],
    *,
    label: str,
) -> np.ndarray:
    matrices: list[np.ndarray] = []
    for path_value in paths:
        path = Path(path_value)
        try:
            matrix = np.loadtxt(path, dtype=np.float64)
        except Exception as exc:
            raise TransformAdapterError(f"Cannot read {label} matrix {path}: {exc}") from exc
        matrices.append(_as_affine(matrix, label=f"{label} matrix {path}"))
    if not matrices:
        raise TransformAdapterError(f"No {label} matrices were supplied")
    return np.stack(matrices, axis=0)


def convert_flirt_series_to_world(
    flirt_matrices: np.ndarray,
    source: NiftiGeometry,
    reference: NiftiGeometry,
) -> np.ndarray:
    matrices = np.asarray(flirt_matrices, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4) or matrices.shape[0] < 1:
        raise TransformAdapterError(
            f"FLIRT matrix series must have shape [T,4,4], got {matrices.shape}"
        )
    return np.stack(
        [
            flirt_to_world_matrix(
                matrix,
                source.shape,
                source.affine,
                reference.shape,
                reference.affine,
            )
            for matrix in matrices
        ],
        axis=0,
    )


def matrix_series_roundtrip_error(
    world_matrices: np.ndarray,
    source: NiftiGeometry,
    reference: NiftiGeometry,
) -> float:
    """Measure world -> FLIRT -> world maximum absolute round-trip error."""

    maximum = 0.0
    for world in np.asarray(world_matrices, dtype=np.float64):
        flirt = world_to_flirt_matrix(
            world,
            source.shape,
            source.affine,
            reference.shape,
            reference.affine,
        )
        recovered = flirt_to_world_matrix(
            flirt,
            source.shape,
            source.affine,
            reference.shape,
            reference.affine,
        )
        maximum = max(maximum, float(np.max(np.abs(recovered - world))))
    return maximum


def write_matrix_series(directory: Path, matrices: np.ndarray) -> list[dict[str, object]]:
    directory.mkdir(parents=True, exist_ok=False)
    records: list[dict[str, object]] = []
    for index, matrix in enumerate(np.asarray(matrices, dtype=np.float64)):
        path = directory / f"MAT_{index:04d}"
        np.savetxt(path, matrix, fmt="%.17g")
        records.append(
            {
                "index": index,
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
            }
        )
    return records


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

