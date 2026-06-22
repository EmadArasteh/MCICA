from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.ndimage import affine_transform


@dataclass
class RigidParams:
    tx: float
    ty: float
    tz: float
    rx_deg: float
    ry_deg: float
    rz_deg: float

    def as_array(self) -> np.ndarray:
        return np.array([self.tx, self.ty, self.tz, self.rx_deg, self.ry_deg, self.rz_deg], dtype=np.float32)


def _rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])

    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)

    return rz_m @ ry_m @ rx_m


def rotation_matrix_from_euler_deg(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Public wrapper around the internal Euler->R convention."""
    return _rotation_matrix(rx_deg, ry_deg, rz_deg)


def euler_deg_from_rotation_matrix(r: np.ndarray) -> np.ndarray:
    """Recover [rx_deg, ry_deg, rz_deg] for R = Rz * Ry * Rx."""
    rr = np.asarray(r, dtype=np.float64)
    if rr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got {rr.shape}")

    sy = -rr[2, 0]
    sy = float(np.clip(sy, -1.0, 1.0))
    ry = np.arcsin(sy)
    cy = np.cos(ry)

    if abs(cy) > 1e-8:
        rx = np.arctan2(rr[2, 1], rr[2, 2])
        rz = np.arctan2(rr[1, 0], rr[0, 0])
    else:
        # Gimbal-lock fallback.
        rx = np.arctan2(-rr[1, 2], rr[1, 1])
        rz = 0.0

    return np.rad2deg(np.array([rx, ry, rz], dtype=np.float64))


def params_to_homogeneous(arr: np.ndarray, volume_shape: Iterable[int]) -> np.ndarray:
    """Build 4x4 homogeneous transform matrix in voxel coordinates."""
    p = np.asarray(arr, dtype=np.float64).reshape(-1)
    if p.size < 6:
        raise ValueError("Transform parameter array must have 6 elements")
    shape = np.asarray(tuple(volume_shape), dtype=np.float64).reshape(-1)
    if shape.size != 3:
        raise ValueError("volume_shape must have 3 dimensions")

    c = (shape - 1.0) / 2.0
    r = _rotation_matrix(float(p[3]), float(p[4]), float(p[5]))
    t = np.array([float(p[0]), float(p[1]), float(p[2])], dtype=np.float64)

    # x_out = R x_in + b, with rotation about center and translation t.
    # b = c + t - R c
    b = c + t - (r @ c)

    h = np.eye(4, dtype=np.float64)
    h[:3, :3] = r
    h[:3, 3] = b
    return h


def homogeneous_to_params(h: np.ndarray, volume_shape: Iterable[int]) -> np.ndarray:
    """Recover [tx,ty,tz,rx,ry,rz] from homogeneous matrix and center convention."""
    hh = np.asarray(h, dtype=np.float64)
    if hh.shape != (4, 4):
        raise ValueError(f"Expected 4x4 homogeneous matrix, got {hh.shape}")
    shape = np.asarray(tuple(volume_shape), dtype=np.float64).reshape(-1)
    if shape.size != 3:
        raise ValueError("volume_shape must have 3 dimensions")

    c = (shape - 1.0) / 2.0
    r = hh[:3, :3]
    b = hh[:3, 3]
    t = b - c + (r @ c)
    e = euler_deg_from_rotation_matrix(r)
    return np.array([t[0], t[1], t[2], e[0], e[1], e[2]], dtype=np.float32)


def compose_params(base: np.ndarray, delta: np.ndarray, volume_shape: Iterable[int]) -> np.ndarray:
    """Compose two transforms (apply `base`, then `delta`) in one step."""
    h_base = params_to_homogeneous(base, volume_shape)
    h_delta = params_to_homogeneous(delta, volume_shape)
    h_total = h_delta @ h_base
    return homogeneous_to_params(h_total, volume_shape)


def invert_params_exact(arr: np.ndarray, volume_shape: Iterable[int]) -> np.ndarray:
    """Exact inverse of a rigid transform under the same center convention."""
    h = params_to_homogeneous(arr, volume_shape)
    h_inv = np.linalg.inv(h)
    return homogeneous_to_params(h_inv, volume_shape)


def apply_rigid_transform(volume: np.ndarray, params: RigidParams, order: int = 1) -> np.ndarray:
    """Apply 3D rigid transform to a volume in voxel coordinates.

    We treat (tx,ty,tz) as output-space translations in voxels and rotate around volume center.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")

    r = _rotation_matrix(params.rx_deg, params.ry_deg, params.rz_deg)
    r_inv = np.linalg.inv(r)

    c = (np.array(volume.shape, dtype=np.float64) - 1.0) / 2.0
    t = np.array([params.tx, params.ty, params.tz], dtype=np.float64)

    # affine_transform maps output coords to input coords: x_in = A x_out + b
    # For rigid motion x_out = R (x_in - c) + c + t => x_in = R^-1 (x_out - c - t) + c
    a = r_inv
    b = c - r_inv @ (c + t)

    transformed = affine_transform(
        volume,
        matrix=a,
        offset=b,
        order=order,
        # MATLAB baseline uses FillValue=0 during imwarp; keep behavior consistent.
        mode="constant",
        cval=0.0,
        prefilter=(order > 1),
    )
    return transformed.astype(np.float32)


def sample_rigid_params(
    rng: np.random.Generator,
    t_range: tuple[float, float] = (-2.5, 2.5),
    r_range_deg: tuple[float, float] = (-2.5, 2.5),
) -> RigidParams:
    tx, ty, tz = rng.uniform(t_range[0], t_range[1], size=3)
    rx, ry, rz = rng.uniform(r_range_deg[0], r_range_deg[1], size=3)
    return RigidParams(float(tx), float(ty), float(tz), float(rx), float(ry), float(rz))


def invert_small_angle_params(params: RigidParams) -> RigidParams:
    """Approximate inverse for small motion regimes used in synthetic experiments."""
    return RigidParams(-params.tx, -params.ty, -params.tz, -params.rx_deg, -params.ry_deg, -params.rz_deg)


def random_basis_params(
    rng: np.random.Generator,
    n_basis: int,
    t_range: tuple[float, float],
    r_range_deg: tuple[float, float],
    include_identity: bool = True,
) -> np.ndarray:
    params = []
    if include_identity:
        params.append(np.zeros(6, dtype=np.float32))
    n_rand = n_basis - len(params)
    if n_rand > 0:
        ts = rng.uniform(t_range[0], t_range[1], size=(n_rand, 3))
        rs = rng.uniform(r_range_deg[0], r_range_deg[1], size=(n_rand, 3))
        params.extend(np.concatenate([ts, rs], axis=1).astype(np.float32))
    return np.stack(params, axis=0)


def params_array_to_obj(arr: np.ndarray) -> RigidParams:
    arr = np.asarray(arr).reshape(-1)
    return RigidParams(float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]), float(arr[4]), float(arr[5]))


def apply_transform_from_array(volume: np.ndarray, arr: np.ndarray, order: int = 1) -> np.ndarray:
    return apply_rigid_transform(volume, params_array_to_obj(arr), order=order)
