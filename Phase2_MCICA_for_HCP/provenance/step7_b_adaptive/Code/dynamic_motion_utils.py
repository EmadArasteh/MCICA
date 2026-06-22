from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

PARAM_COLUMNS = ("tx", "ty", "tz", "rx", "ry", "rz")


@dataclass
class QuadraticTerms:
    seed_params: np.ndarray
    seed_pose: np.ndarray
    hessian: np.ndarray
    gradient: np.ndarray
    seed_ref_loss: np.ndarray
    curvature: np.ndarray
    n_voxels: int
    finite_difference_steps: np.ndarray
    interpolation_order: int


@dataclass
class DynamicSmootherConfig:
    lambda_seed: float = 0.1
    lambda_velocity: float = 0.05
    lambda_acceleration: float = 0.02
    huber_delta: float = 1.0
    irls_iterations: int = 5
    translation_bound_vox: float = 1.0
    rotation_bound_deg: float = 2.0
    ridge: float = 1e-5
    use_temporal_terms: bool = True


def _rotation_matrix_from_step5(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def _euler_deg_from_step5_rotation(r: np.ndarray) -> np.ndarray:
    rr = np.asarray(r, dtype=np.float64)
    sy = float(np.clip(-rr[2, 0], -1.0, 1.0))
    ry = np.arcsin(sy)
    cy = np.cos(ry)
    if abs(cy) > 1e-8:
        rx = np.arctan2(rr[2, 1], rr[2, 2])
        rz = np.arctan2(rr[1, 0], rr[0, 0])
    else:
        rx = np.arctan2(-rr[1, 2], rr[1, 1])
        rz = 0.0
    return np.rad2deg(np.array([rx, ry, rz], dtype=np.float64))


def params_to_pose6(params: np.ndarray) -> np.ndarray:
    """Convert Step5 Euler params to [translation, absolute rotation-vector-deg]."""
    p = np.asarray(params, dtype=np.float64).reshape(-1, 6)
    out = np.zeros_like(p, dtype=np.float64)
    out[:, :3] = p[:, :3]
    for i, row in enumerate(p):
        r = _rotation_matrix_from_step5(float(row[3]), float(row[4]), float(row[5]))
        out[i, 3:] = Rotation.from_matrix(r).as_rotvec() * (180.0 / np.pi)
    return out.reshape(np.asarray(params).shape)


def pose6_to_params(pose: np.ndarray) -> np.ndarray:
    """Convert [translation, rotation-vector-deg] back to Step5 Euler params."""
    z = np.asarray(pose, dtype=np.float64).reshape(-1, 6)
    out = np.zeros_like(z, dtype=np.float64)
    out[:, :3] = z[:, :3]
    for i, row in enumerate(z):
        r = Rotation.from_rotvec(row[3:] * (np.pi / 180.0)).as_matrix()
        out[i, 3:] = _euler_deg_from_step5_rotation(r)
    return out.astype(np.float32).reshape(np.asarray(pose).shape)


def se3_first_differences(params: np.ndarray) -> np.ndarray:
    """First differences using translation deltas and log relative rotations."""
    p = np.asarray(params, dtype=np.float64).reshape(-1, 6)
    if p.shape[0] < 2:
        return np.zeros((0, 6), dtype=np.float64)
    out = np.zeros((p.shape[0] - 1, 6), dtype=np.float64)
    out[:, :3] = p[1:, :3] - p[:-1, :3]
    for i in range(1, p.shape[0]):
        r0 = Rotation.from_matrix(_rotation_matrix_from_step5(*p[i - 1, 3:]))
        r1 = Rotation.from_matrix(_rotation_matrix_from_step5(*p[i, 3:]))
        out[i - 1, 3:] = (r0.inv() * r1).as_rotvec() * (180.0 / np.pi)
    return out


def se3_second_differences(params: np.ndarray) -> np.ndarray:
    first = se3_first_differences(params)
    if first.shape[0] < 2:
        return np.zeros((0, 6), dtype=np.float64)
    return first[1:] - first[:-1]


def infer_rotation_voxel_scale(mask: np.ndarray) -> tuple[float, float]:
    coords = np.argwhere(np.asarray(mask, dtype=bool)).astype(np.float64)
    if coords.shape[0] < 8:
        radius = max(np.asarray(mask).shape) / 2.0
    else:
        center = np.mean(coords, axis=0)
        radius = float(np.percentile(np.linalg.norm(coords - center[None, :], axis=1), 95.0))
    scale = max(radius * np.pi / 180.0, 1e-6)
    return float(scale), float(radius)


def scale_vector(rotation_voxel_scale: float) -> np.ndarray:
    return np.array([1.0, 1.0, 1.0, rotation_voxel_scale, rotation_voxel_scale, rotation_voxel_scale], dtype=np.float64)


def sample_mask_indices(mask: np.ndarray, max_voxels: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    if idx.size == 0:
        raise ValueError("Mask contains no voxels.")
    if int(max_voxels) > 0 and idx.size > int(max_voxels):
        idx = np.sort(rng.choice(idx, size=int(max_voxels), replace=False)).astype(np.int64)
    return idx.astype(np.int64)


def reference_loss(
    volume: np.ndarray,
    reference_mean: np.ndarray,
    mask: np.ndarray,
    *,
    params: np.ndarray | None = None,
    variance: float | None = None,
    interpolation_order: int = 3,
) -> float:
    from mcica.transforms import apply_transform_from_array

    vol = np.asarray(volume, dtype=np.float32)
    if params is not None:
        vol = apply_transform_from_array(vol, np.asarray(params, dtype=np.float32), order=int(interpolation_order))
    mm = np.asarray(mask, dtype=bool)
    ref = np.asarray(reference_mean, dtype=np.float32)
    var = float(np.var(ref[mm])) if variance is None else float(variance)
    var = max(var, 1e-8)
    d = vol[mm].astype(np.float64) - ref[mm].astype(np.float64)
    return float(np.mean(d * d) / var)


def fit_local_quadratic(
    corrupted_volume: np.ndarray,
    reference_mean: np.ndarray,
    mask_flat_indices: np.ndarray,
    seed_params: np.ndarray,
    *,
    reference_variance: float,
    finite_difference_steps: Iterable[float] = (0.05, 0.05, 0.05, 0.10, 0.10, 0.10),
    interpolation_order: int = 1,
    ridge: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    from mcica.transforms import apply_transform_from_array

    steps = np.asarray(tuple(finite_difference_steps), dtype=np.float64).reshape(6)
    idx = np.asarray(mask_flat_indices, dtype=np.int64).reshape(-1)
    ref_flat = np.asarray(reference_mean, dtype=np.float32).reshape(-1)
    inv_sigma = 1.0 / np.sqrt(max(float(reference_variance), 1e-8))
    seed_pose = params_to_pose6(np.asarray(seed_params, dtype=np.float64).reshape(1, 6))[0]

    def residual_for_pose(pose: np.ndarray) -> np.ndarray:
        theta = pose6_to_params(np.asarray(pose, dtype=np.float64).reshape(1, 6))[0]
        vol = apply_transform_from_array(np.asarray(corrupted_volume, dtype=np.float32), theta, order=int(interpolation_order))
        return (vol.reshape(-1)[idx].astype(np.float64) - ref_flat[idx].astype(np.float64)) * inv_sigma

    r0 = residual_for_pose(seed_pose)
    n = max(int(r0.size), 1)
    j = np.zeros((n, 6), dtype=np.float64)
    for k in range(6):
        plus = seed_pose.copy()
        minus = seed_pose.copy()
        plus[k] += steps[k]
        minus[k] -= steps[k]
        j[:, k] = (residual_for_pose(plus) - residual_for_pose(minus)) / (2.0 * steps[k])
    h = (2.0 / float(n)) * (j.T @ j)
    h += float(ridge) * np.eye(6, dtype=np.float64)
    g = (2.0 / float(n)) * (j.T @ r0)
    loss = float(np.mean(r0 * r0))
    curvature = float(np.mean(np.diag(h)))
    return h.astype(np.float64), g.astype(np.float64), loss, curvature


def build_quadratic_terms(
    corrupted_4d: np.ndarray,
    reference_mean: np.ndarray,
    mask: np.ndarray,
    seed_params: np.ndarray,
    *,
    max_voxels: int,
    rng: np.random.Generator,
    finite_difference_steps: Iterable[float] = (0.05, 0.05, 0.05, 0.10, 0.10, 0.10),
    interpolation_order: int = 1,
    ridge: float = 1e-5,
) -> QuadraticTerms:
    corr = np.asarray(corrupted_4d, dtype=np.float32)
    seeds = np.asarray(seed_params, dtype=np.float32).reshape(corr.shape[0], 6)
    idx = sample_mask_indices(mask, int(max_voxels), rng)
    ref_var = float(np.var(np.asarray(reference_mean, dtype=np.float32)[np.asarray(mask, dtype=bool)]))
    hs, gs, losses, curv = [], [], [], []
    for t in range(corr.shape[0]):
        h, g, loss, c = fit_local_quadratic(
            corr[t],
            reference_mean,
            idx,
            seeds[t],
            reference_variance=ref_var,
            finite_difference_steps=finite_difference_steps,
            interpolation_order=interpolation_order,
            ridge=ridge,
        )
        hs.append(h)
        gs.append(g)
        losses.append(loss)
        curv.append(c)
    return QuadraticTerms(
        seed_params=seeds.astype(np.float32),
        seed_pose=params_to_pose6(seeds).astype(np.float64),
        hessian=np.stack(hs, axis=0),
        gradient=np.stack(gs, axis=0),
        seed_ref_loss=np.asarray(losses, dtype=np.float64),
        curvature=np.asarray(curv, dtype=np.float64),
        n_voxels=int(idx.size),
        finite_difference_steps=np.asarray(tuple(finite_difference_steps), dtype=np.float64),
        interpolation_order=int(interpolation_order),
    )


def huber_weights(z: np.ndarray, delta: float) -> np.ndarray:
    zz = np.abs(np.asarray(z, dtype=np.float64))
    d = max(float(delta), 1e-8)
    return np.where(zz <= d, 1.0, d / np.maximum(zz, 1e-8))


def _as_time_array(value: float | np.ndarray, length: int, default: float) -> np.ndarray:
    arr = np.asarray(value if value is not None else default, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(int(length), float(arr), dtype=np.float64)
    arr = arr.reshape(-1)
    if arr.size == int(length):
        return arr.astype(np.float64)
    if arr.size == 1:
        return np.full(int(length), float(arr[0]), dtype=np.float64)
    raise ValueError(f"Expected scalar or length {length}, got length {arr.size}.")


def _add_block(a: lil_matrix, row_t: int, col_t: int, block: np.ndarray) -> None:
    for i in range(6):
        rr = row_t * 6 + i
        for j in range(6):
            val = float(block[i, j])
            if val != 0.0:
                a[rr, col_t * 6 + j] += val


def _add_temporal_penalty(
    a: lil_matrix,
    coeffs: list[tuple[int, float]],
    lam: float,
    weights: np.ndarray,
    d_scale: np.ndarray,
) -> None:
    if float(lam) == 0.0:
        return
    w = np.asarray(weights, dtype=np.float64).reshape(6)
    dsq = np.asarray(d_scale, dtype=np.float64).reshape(6) ** 2
    diag = float(lam) * w * dsq
    for ti, ci in coeffs:
        for tj, cj in coeffs:
            for k in range(6):
                a[ti * 6 + k, tj * 6 + k] += float(diag[k] * ci * cj)


def _clip_to_seed_bounds(x: np.ndarray, seed_pose: np.ndarray, translation_bound: float, rotation_bound: float) -> np.ndarray:
    lo = seed_pose - np.array([translation_bound, translation_bound, translation_bound, rotation_bound, rotation_bound, rotation_bound], dtype=np.float64)
    hi = seed_pose + np.array([translation_bound, translation_bound, translation_bound, rotation_bound, rotation_bound, rotation_bound], dtype=np.float64)
    return np.minimum(np.maximum(x, lo), hi)


def smooth_trajectory(
    quadratic_terms: QuadraticTerms,
    rotation_voxel_scale: float,
    cfg: DynamicSmootherConfig | None = None,
    *,
    lambda_velocity: float | np.ndarray | None = None,
    lambda_acceleration: float | np.ndarray | None = None,
) -> dict[str, np.ndarray | float | int]:
    cfg = cfg or DynamicSmootherConfig()
    seed = np.asarray(quadratic_terms.seed_pose, dtype=np.float64).reshape(-1, 6)
    t_count = seed.shape[0]
    n = t_count * 6
    d = scale_vector(float(rotation_voxel_scale))
    d2 = d * d
    lam_v = _as_time_array(lambda_velocity, t_count, cfg.lambda_velocity)
    lam_a = _as_time_array(lambda_acceleration, t_count, cfg.lambda_acceleration)
    if not bool(cfg.use_temporal_terms):
        lam_v[:] = 0.0
        lam_a[:] = 0.0

    x = seed.copy()
    last_first_weights = np.ones((max(t_count - 1, 0), 6), dtype=np.float64)
    last_second_weights = np.ones((max(t_count - 2, 0), 6), dtype=np.float64)

    for _ in range(max(1, int(cfg.irls_iterations))):
        current_params = pose6_to_params(x)
        first = se3_first_differences(current_params) * d[None, :] if t_count >= 2 else np.zeros((0, 6), dtype=np.float64)
        second = se3_second_differences(current_params) * d[None, :] if t_count >= 3 else np.zeros((0, 6), dtype=np.float64)
        last_first_weights = huber_weights(first, cfg.huber_delta)
        last_second_weights = huber_weights(second, cfg.huber_delta)

        a = lil_matrix((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        anchor = 2.0 * float(cfg.lambda_seed) * np.diag(d2)
        ridge = float(cfg.ridge) * np.eye(6, dtype=np.float64)
        for t in range(t_count):
            h = np.asarray(quadratic_terms.hessian[t], dtype=np.float64)
            g = np.asarray(quadratic_terms.gradient[t], dtype=np.float64)
            block = h + anchor + ridge
            rhs = h @ seed[t] - g + anchor @ seed[t]
            _add_block(a, t, t, block)
            b[t * 6 : (t + 1) * 6] += rhs

        for t in range(1, t_count):
            _add_temporal_penalty(
                a,
                [(t - 1, -1.0), (t, 1.0)],
                float(lam_v[t]),
                last_first_weights[t - 1],
                d,
            )
        for t in range(2, t_count):
            _add_temporal_penalty(
                a,
                [(t - 2, 1.0), (t - 1, -2.0), (t, 1.0)],
                float(lam_a[t - 1]),
                last_second_weights[t - 2],
                d,
            )

        solved = np.asarray(spsolve(a.tocsr(), b), dtype=np.float64).reshape(t_count, 6)
        x = _clip_to_seed_bounds(solved, seed, cfg.translation_bound_vox, cfg.rotation_bound_deg)

    final_params = pose6_to_params(x)
    first_final = se3_first_differences(final_params)
    second_final = se3_second_differences(final_params)
    return {
        "params": final_params.astype(np.float32),
        "pose": x.astype(np.float64),
        "lambda_velocity": lam_v.astype(np.float64),
        "lambda_acceleration": lam_a.astype(np.float64),
        "first_weights": last_first_weights.astype(np.float64),
        "second_weights": last_second_weights.astype(np.float64),
        "first_difference_scaled": (first_final * d[None, :]).astype(np.float64) if first_final.size else first_final,
        "second_difference_scaled": (second_final * d[None, :]).astype(np.float64) if second_final.size else second_final,
        "rotation_voxel_scale": float(rotation_voxel_scale),
        "iterations": int(max(1, int(cfg.irls_iterations))),
    }


def motion_magnitude(params: np.ndarray, rotation_voxel_scale: float) -> np.ndarray:
    p = np.asarray(params, dtype=np.float64).reshape(-1, 6)
    pose = params_to_pose6(p)
    d = scale_vector(float(rotation_voxel_scale))
    return np.sqrt(np.sum((pose * d[None, :]) ** 2, axis=1)).astype(np.float64)


def lag1_autocorrelation(params: np.ndarray) -> dict[str, float]:
    p = np.asarray(params, dtype=np.float64).reshape(-1, 6)
    out: dict[str, float] = {}
    for i, name in enumerate(PARAM_COLUMNS):
        x = p[:, i]
        if x.size < 3 or float(np.std(x[:-1])) <= 1e-12 or float(np.std(x[1:])) <= 1e-12:
            out[name] = float("nan")
        else:
            out[name] = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    vals = [abs(v) for v in out.values() if np.isfinite(v)]
    out["mean_abs"] = float(np.mean(vals)) if vals else float("nan")
    return out
