from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, List

import numpy as np
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
import warnings

from .transforms import (
    apply_transform_from_array,
    compose_params,
    homogeneous_to_params,
    invert_params_exact,
)


@dataclass
class SyntheticCase:
    case_id: str
    target_idx: int
    clean_volume: np.ndarray
    corrupted_volume: np.ndarray
    reference_volumes: np.ndarray
    reference_indices: np.ndarray | None
    true_params: np.ndarray
    true_inverse_params: np.ndarray


def _mahal_distance(points: np.ndarray, data: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    x = np.asarray(points, dtype=np.float64)
    d = np.asarray(data, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] < 2:
        return np.linalg.norm(x, axis=1)
    mu = d.mean(axis=0, keepdims=True)
    xc = x - mu
    cov = np.cov(d, rowvar=False)
    if np.ndim(cov) == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = cov + eps * np.eye(cov.shape[0], dtype=np.float64)
    inv = np.linalg.pinv(cov)
    q = np.einsum("ni,ij,nj->n", xc, inv, xc)
    q = np.clip(q, 0.0, None)
    return np.sqrt(q)


def _movement_transform_pool(
    t_range: tuple[float, float],
    r_range_deg: tuple[float, float],
    nesting: int = 4,
) -> np.ndarray:
    n = int(max(2, nesting))
    axes = [
        np.linspace(t_range[0], t_range[1], n, dtype=np.float32),
        np.linspace(t_range[0], t_range[1], n, dtype=np.float32),
        np.linspace(t_range[0], t_range[1], n, dtype=np.float32),
        np.linspace(r_range_deg[0], r_range_deg[1], n, dtype=np.float32),
        np.linspace(r_range_deg[0], r_range_deg[1], n, dtype=np.float32),
        np.linspace(r_range_deg[0], r_range_deg[1], n, dtype=np.float32),
    ]
    g = np.meshgrid(*axes, indexing="ij")
    pool = np.stack([x.reshape(-1) for x in g], axis=1).astype(np.float32)
    pool = np.concatenate([np.zeros((1, 6), dtype=np.float32), pool], axis=0)
    pool = np.unique(np.round(pool, 5), axis=0).astype(np.float32)
    return pool


def _brain_mask_from_mean(mean_vol: np.ndarray, min_voxels: int = 256) -> np.ndarray:
    m = np.asarray(mean_vol, dtype=np.float64)
    finite = np.isfinite(m)
    if not np.any(finite):
        return np.ones_like(m, dtype=bool)

    vals = m[finite]
    q = 35.0
    thr = float(np.percentile(vals, q))
    mask = finite & (m > thr)
    if int(np.count_nonzero(mask)) < int(min_voxels):
        q2 = 20.0
        thr2 = float(np.percentile(vals, q2))
        mask = finite & (m > thr2)
    if int(np.count_nonzero(mask)) < int(min_voxels):
        mask = finite
    return mask


def _sample_mask_coords(mask: np.ndarray, max_voxels: int, seed: int = 0) -> np.ndarray:
    coords = np.argwhere(mask).astype(np.float64)
    if coords.shape[0] <= int(max_voxels):
        return coords
    rng = np.random.default_rng(int(seed))
    keep = np.sort(rng.choice(np.arange(coords.shape[0]), size=int(max_voxels), replace=False))
    return coords[keep]


def _principal_axes_features(volume: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(volume, dtype=np.float64)
    mm = np.asarray(mask, dtype=bool)
    coords = np.argwhere(mm).astype(np.float64)
    if coords.shape[0] < 8:
        c = (np.asarray(v.shape, dtype=np.float64) - 1.0) / 2.0
        u = np.eye(3, dtype=np.float64)
        return c, u

    w = np.abs(v[mm]).reshape(-1)
    w = np.where(np.isfinite(w), w, 0.0)
    if not np.any(w > 0):
        w = np.ones_like(w, dtype=np.float64)
    wsum = float(np.sum(w) + 1e-12)

    c = np.sum(coords * w[:, None], axis=0) / wsum
    xc = coords - c[None, :]
    cov = (xc * w[:, None]).T @ xc / wsum
    cov = cov + 1e-6 * np.eye(3, dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    u = evecs[:, order]
    if np.linalg.det(u) < 0:
        u[:, 2] *= -1.0
    return c.astype(np.float64), u.astype(np.float64)


def _rigid_from_pa_features(
    c_from: np.ndarray,
    u_from: np.ndarray,
    c_to: np.ndarray,
    u_to: np.ndarray,
    coords_sample: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate rigid alignment from principal axes (with axis-sign ambiguity search)."""
    best_r = np.eye(3, dtype=np.float64)
    best_t = np.zeros(3, dtype=np.float64)
    best_score = np.inf
    eye = np.eye(3, dtype=np.float64)

    sign_options = [
        np.array([sx, sy, sz], dtype=np.float64)
        for sx, sy, sz in product([-1.0, 1.0], repeat=3)
        if (sx * sy * sz) > 0  # preserve right-handed orientation
    ]

    x = np.asarray(coords_sample, dtype=np.float64)
    for sgn in sign_options:
        ua = u_from * sgn[None, :]
        r = u_to @ ua.T
        if np.linalg.det(r) < 0:
            continue
        t = c_to - r @ c_from
        d = (x @ (r.T - eye)) + t[None, :]
        score = float(np.mean(np.linalg.norm(d, axis=1)))
        if score < best_score:
            best_score = score
            best_r = r
            best_t = t

    return best_r, best_t, float(best_score)


def _rt_to_params(r: np.ndarray, t: np.ndarray, volume_shape: tuple[int, int, int]) -> np.ndarray:
    h = np.eye(4, dtype=np.float64)
    h[:3, :3] = np.asarray(r, dtype=np.float64)
    h[:3, 3] = np.asarray(t, dtype=np.float64)
    return homogeneous_to_params(h, volume_shape).astype(np.float32)


def _estimate_principal_axes_rigid(
    moving: np.ndarray,
    fixed: np.ndarray,
    max_voxels: int = 6000,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    mean_for_mask = 0.5 * (np.asarray(moving, dtype=np.float64) + np.asarray(fixed, dtype=np.float64))
    mask = _brain_mask_from_mean(mean_for_mask, min_voxels=256)
    coords = _sample_mask_coords(mask, max_voxels=max_voxels, seed=seed)
    c_m, u_m = _principal_axes_features(moving, mask)
    c_f, u_f = _principal_axes_features(fixed, mask)
    r, t, d = _rigid_from_pa_features(c_m, u_m, c_f, u_f, coords)
    p = _rt_to_params(r, t, moving.shape)
    return p.astype(np.float32), float(d)


def _paper_rotation_grid(mean_discrepancy: float) -> tuple[np.ndarray, int, float]:
    # Section VI notes a reduced transform set for very small motion (<0.1 voxel mean discrepancy).
    if float(mean_discrepancy) < 0.1:
        return np.array([-0.5, 0.0, 0.5], dtype=np.float32), 1, 0.1
    return np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32), 2, 0.25


def _paper_delta_pool(
    rng: np.random.Generator,
    rotation_grid: np.ndarray,
    n_shift_per_rotation: int,
    shift_abs_max: float,
) -> np.ndarray:
    deltas: list[np.ndarray] = []
    for rx in rotation_grid:
        for ry in rotation_grid:
            for rz in rotation_grid:
                base = np.array([0.0, 0.0, 0.0, float(rx), float(ry), float(rz)], dtype=np.float32)
                deltas.append(base.copy())
                for _ in range(int(max(0, n_shift_per_rotation))):
                    t = rng.uniform(-shift_abs_max, shift_abs_max, size=3).astype(np.float32)
                    p = base.copy()
                    p[:3] = t
                    deltas.append(p)
    out = np.asarray(deltas, dtype=np.float32)
    out = np.unique(np.round(out, 5), axis=0).astype(np.float32)
    return out


def _sample_paper_motion_params(
    rng: np.random.Generator,
    t_range: tuple[float, float],
    r_range_deg: tuple[float, float],
) -> np.ndarray:
    rot_grid = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    rx, ry, rz = rng.choice(rot_grid, size=3, replace=True).astype(np.float32)
    tx_lim = float(min(abs(t_range[0]), abs(t_range[1]), 0.25))
    tx_lim = max(tx_lim, 0.05)
    t = rng.uniform(-tx_lim, tx_lim, size=3).astype(np.float32)
    p = np.array([t[0], t[1], t[2], rx, ry, rz], dtype=np.float32)
    p[:3] = np.clip(p[:3], float(t_range[0]), float(t_range[1]))
    p[3:] = np.clip(p[3:], float(r_range_deg[0]), float(r_range_deg[1]))
    return p


def select_reference_timepoints_paper(
    bold_4d: np.ndarray,
    k_ref: int,
    downsample_stride: int = 4,
    max_voxels: int = 6000,
) -> tuple[np.ndarray, Dict[str, np.ndarray | str | bool]]:
    """Paper-style reference selection via principal-axes discrepancy.

    Appendix-B style:
    1) For each pair of volumes, estimate principal-axes rigid alignment.
    2) Compute mean coordinate displacement across brain voxels.
    3) Pick medoid (lowest total discrepancy) and its nearest neighbors.
    """
    n_t = int(bold_4d.shape[-1])
    if n_t <= 0:
        return np.asarray([], dtype=int), {
            "scores": np.asarray([], dtype=np.float64),
            "ranked_indices": np.asarray([], dtype=int),
            "selected_indices": np.asarray([], dtype=int),
            "metric_name": "principal_axes_mean_discrepancy",
            "medoid_index": np.asarray([-1], dtype=int),
            "downsample_stride": np.asarray([int(downsample_stride)], dtype=int),
        }

    ds = bold_4d[::downsample_stride, ::downsample_stride, ::downsample_stride, :]
    mean_ds = np.mean(ds, axis=3)
    brain_mask = _brain_mask_from_mean(mean_ds, min_voxels=256)
    coords = _sample_mask_coords(brain_mask, max_voxels=max_voxels, seed=0)
    if coords.shape[0] == 0:
        coords = np.argwhere(np.isfinite(mean_ds)).astype(np.float64)

    features: list[tuple[np.ndarray, np.ndarray]] = []
    for t in range(n_t):
        c_t, u_t = _principal_axes_features(ds[..., t], brain_mask)
        features.append((c_t, u_t))

    d = np.zeros((n_t, n_t), dtype=np.float64)
    for i in range(n_t):
        ci, ui = features[i]
        for j in range(i + 1, n_t):
            cj, uj = features[j]
            _, _, dij = _rigid_from_pa_features(ci, ui, cj, uj, coords)
            d[i, j] = dij
            d[j, i] = dij

    # Medoid: minimum aggregate discrepancy.
    overall = np.sum(d, axis=1)
    medoid_idx = int(np.argmin(overall))

    # Nearest neighbors to medoid define reference ensemble.
    d_med = d[medoid_idx]
    ranked = np.argsort(d_med).astype(int)
    keep = ranked[: min(int(k_ref), n_t)].astype(int)

    details: Dict[str, np.ndarray | str | bool] = {
        "scores": d_med.astype(np.float64),
        "ranked_indices": ranked.astype(int),
        "selected_indices": keep.astype(int),
        "metric_name": "principal_axes_mean_discrepancy",
        "medoid_index": np.asarray([medoid_idx], dtype=int),
        "overall_discrepancy": overall.astype(np.float64),
        "overall_ranked_indices": np.argsort(overall).astype(int),
        "downsample_stride": np.asarray([int(downsample_stride)], dtype=int),
    }
    return keep.astype(int), details


def select_reference_timepoints_mciva(
    bold_4d: np.ndarray,
    k_ref: int,
    t_range: tuple[float, float] = (-2.5, 2.5),
    r_range_deg: tuple[float, float] = (-2.5, 2.5),
    nesting: int = 4,
    n_components: int = 35,
    use_mahal: bool = True,
    max_voxels: int = 6000,
    downsample_stride: int = 4,
) -> tuple[np.ndarray, Dict[str, np.ndarray | str | bool]]:
    """MATLAB-style reference selection using movement-IC projection.

    This mirrors mciva3 reference selection:
    1) Build transformed-mean motion subspace
    2) Compute movement ICs (FastICA + pseudo-inverse projection)
    3) Project each time point onto movement ICs
    4) Choose lowest-distance points (Mahalanobis by default)
    """
    n_t = bold_4d.shape[-1]
    ds = bold_4d[::downsample_stride, ::downsample_stride, ::downsample_stride, :]
    flat = ds.reshape(-1, n_t).T.astype(np.float64)  # [time, vox]
    mean_vol = flat.mean(axis=0)  # [vox]

    valid = np.where(np.isfinite(mean_vol))[0]
    if valid.size == 0:
        valid = np.arange(mean_vol.size)
    n_keep = int(min(max_voxels, valid.size))
    if valid.size <= n_keep:
        keep_vox = valid
    else:
        # Prefer informative voxels by temporal variance (reduces background bias).
        v = np.var(flat[:, valid], axis=0)
        top = np.argsort(v)[-n_keep:]
        keep_vox = np.sort(valid[top])

    transform_pool = _movement_transform_pool(
        t_range=t_range,
        r_range_deg=r_range_deg,
        nesting=nesting,
    )
    # Build transformed-mean motion matrix.
    mean_3d = np.mean(ds, axis=3).astype(np.float32)
    transformed = []
    for p in transform_pool:
        tv = apply_transform_from_array(mean_3d, p, order=1)
        transformed.append(tv.reshape(-1)[keep_vox])
    transformed = np.asarray(transformed, dtype=np.float64)
    motions = transformed - mean_vol[keep_vox][None, :]

    n_comp = int(max(2, min(n_components, motions.shape[0] - 1, motions.shape[1] - 1)))
    try:
        ica = FastICA(
            n_components=n_comp,
            whiten="unit-variance",
            max_iter=300,
            tol=1e-4,
            random_state=0,
        )
        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always", ConvergenceWarning)
            _ = ica.fit_transform(motions)
        if any(issubclass(w.category, ConvergenceWarning) for w in wlog):
            raise RuntimeError("FastICA did not converge")
        c = np.asarray(ica.components_, dtype=np.float64)
    except Exception:
        x = motions - motions.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(x, full_matrices=False)
        c = vh[:n_comp, :]

    p_c = np.linalg.pinv(c)  # [vox, n_comp]
    proj_mn_on_ic = motions @ p_c  # [n_trans, n_comp]
    vol_diffs = flat[:, keep_vox] - mean_vol[keep_vox][None, :]  # [time, vox]
    proj_vols_on_ics = vol_diffs @ p_c  # [time, n_comp]

    if bool(use_mahal):
        d = _mahal_distance(proj_vols_on_ics, proj_mn_on_ic)
        metric_name = "mahalanobis"
    else:
        d = np.sum(np.abs(proj_vols_on_ics), axis=1)
        metric_name = "l1_abs_projection"
    order = np.argsort(d)
    keep = order[: min(k_ref, n_t)].astype(int)

    details: Dict[str, np.ndarray | str | bool] = {
        "scores": d.astype(np.float64),
        "ranked_indices": order.astype(int),
        "selected_indices": keep.astype(int),
        "use_mahal": bool(use_mahal),
        "metric_name": metric_name,
        "downsample_stride": np.array([int(downsample_stride)], dtype=int),
    }
    return keep.astype(int), details


def generate_synthetic_cases(
    bold_4d: np.ndarray,
    n_cases: int,
    rng: np.random.Generator,
    t_range: tuple[float, float],
    r_range_deg: tuple[float, float],
    k_ref: int,
    preselected_reference_ensemble: np.ndarray | None = None,
    preselected_reference_info: Dict[str, np.ndarray | str | bool] | None = None,
) -> List[SyntheticCase]:
    n_t = bold_4d.shape[-1]
    # Baseline reference selection follows Appendix-B principal-axes discrepancy.
    if preselected_reference_ensemble is not None and preselected_reference_info is not None:
        reference_ensemble = np.asarray(preselected_reference_ensemble, dtype=int).reshape(-1)
        ref_sel_info = dict(preselected_reference_info)
    else:
        reference_ensemble, ref_sel_info = select_reference_timepoints_paper(
            bold_4d=bold_4d,
            k_ref=k_ref,
            downsample_stride=4,
            max_voxels=6000,
        )
    ranked = ref_sel_info.get("overall_ranked_indices")
    if isinstance(ranked, np.ndarray) and ranked.size > 0:
        fallback_order = ranked.astype(int)
    else:
        fallback_order = np.argsort(
            np.linalg.norm(
                bold_4d[::4, ::4, ::4, :].reshape(-1, n_t).T
                - bold_4d[::4, ::4, ::4, :].reshape(-1, n_t).T.mean(axis=0, keepdims=True),
                axis=1,
            )
        ).astype(int)

    # Paper-style synthetic protocol: choose "clean" source frames from lowest-discrepancy ranks.
    if fallback_order.size >= n_cases:
        target_indices = fallback_order[:n_cases]
    else:
        target_indices = np.asarray(
            list(fallback_order.tolist()) + rng.choice(np.arange(n_t), size=max(0, n_cases - fallback_order.size), replace=True).tolist(),
            dtype=int,
        )

    cases: List[SyntheticCase] = []
    for i, idx in enumerate(target_indices):
        clean = bold_4d[..., int(idx)].astype(np.float32)
        # Corruption motion sampled in the paper-like regime:
        # Euler rotations from {-2,-1,0,1,2} deg and small translations.
        p_arr = _sample_paper_motion_params(rng, t_range=t_range, r_range_deg=r_range_deg)
        corrupted = apply_transform_from_array(clean, p_arr, order=3)
        inv_p = invert_params_exact(p_arr, clean.shape)

        # Use a global low-motion reference ensemble, replacing target if present.
        ref_idx = [int(t) for t in reference_ensemble if int(t) != int(idx)]
        if len(ref_idx) < k_ref:
            for t in fallback_order:
                tt = int(t)
                if tt == int(idx) or tt in ref_idx:
                    continue
                ref_idx.append(tt)
                if len(ref_idx) >= k_ref:
                    break
        if len(ref_idx) < k_ref:
            for tt in range(n_t):
                if tt == int(idx) or tt in ref_idx:
                    continue
                ref_idx.append(tt)
                if len(ref_idx) >= k_ref:
                    break
        ref_idx = np.asarray(ref_idx[:k_ref], dtype=int)
        refs = bold_4d[..., ref_idx].transpose(3, 0, 1, 2).astype(np.float32)

        cases.append(
            SyntheticCase(
                case_id=f"case_{i:03d}",
                target_idx=int(idx),
                clean_volume=clean,
                corrupted_volume=corrupted,
                reference_volumes=refs,
                reference_indices=ref_idx.astype(np.int32),
                true_params=p_arr.astype(np.float32),
                true_inverse_params=inv_p.astype(np.float32),
            )
        )

    return cases


def build_basis_from_corrupted(
    corrupted_volume: np.ndarray,
    rng: np.random.Generator,
    n_basis: int,
    t_range: tuple[float, float],
    r_range_deg: tuple[float, float],
    reference_volumes: np.ndarray | None = None,
    include_identity: bool = True,
    interpolation_order: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Paper-style basis construction with principal-axes prealignment.

    Steps:
    1) Grossly prealign corrupted volume to mean reference (principal axes).
    2) Generate rotated images from Euler-angle grid.
    3) For each rotated image, add translated versions with small random shifts.
    4) Concatenate transforms so each basis image is produced in one interpolation step.
    """
    if reference_volumes is not None and reference_volumes.size > 0:
        ref_mean = np.mean(reference_volumes, axis=0).astype(np.float32)
    else:
        ref_mean = np.asarray(corrupted_volume, dtype=np.float32)

    coarse_params, coarse_disp = _estimate_principal_axes_rigid(
        moving=corrupted_volume,
        fixed=ref_mean,
        max_voxels=4000,
        seed=17,
    )

    rot_grid, n_shift, shift_abs = _paper_rotation_grid(coarse_disp)
    shift_abs = float(min(shift_abs, max(abs(float(t_range[0])), abs(float(t_range[1])))))
    if shift_abs <= 0:
        shift_abs = 0.05

    deltas = _paper_delta_pool(
        rng=rng,
        rotation_grid=rot_grid,
        n_shift_per_rotation=n_shift,
        shift_abs_max=shift_abs,
    )

    composed: list[np.ndarray] = []
    if include_identity:
        composed.append(np.zeros(6, dtype=np.float32))

    for d in deltas:
        p = compose_params(base=coarse_params, delta=d, volume_shape=corrupted_volume.shape).astype(np.float32)
        p[:3] = np.clip(p[:3], float(t_range[0]), float(t_range[1]))
        p[3:] = np.clip(p[3:], float(r_range_deg[0]), float(r_range_deg[1]))
        composed.append(p)

    p_arr = np.asarray(composed, dtype=np.float32)
    p_arr = np.unique(np.round(p_arr, 5), axis=0).astype(np.float32)

    # Ensure fixed basis count for downstream models (amortized model expects stable n_basis).
    target_n = int(max(1, n_basis))
    if p_arr.shape[0] < target_n:
        extras = []
        while p_arr.shape[0] + len(extras) < target_n:
            dt = rng.uniform(-shift_abs, shift_abs, size=3).astype(np.float32)
            dr = rng.choice(np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0], dtype=np.float32), size=3, replace=True)
            d = np.concatenate([dt, dr], axis=0).astype(np.float32)
            p = compose_params(base=coarse_params, delta=d, volume_shape=corrupted_volume.shape).astype(np.float32)
            p[:3] = np.clip(p[:3], float(t_range[0]), float(t_range[1]))
            p[3:] = np.clip(p[3:], float(r_range_deg[0]), float(r_range_deg[1]))
            extras.append(p)
        if extras:
            p_arr = np.concatenate([p_arr, np.asarray(extras, dtype=np.float32)], axis=0)
            p_arr = np.unique(np.round(p_arr, 5), axis=0).astype(np.float32)
            if p_arr.shape[0] > target_n:
                p_arr = p_arr[:target_n]

    if p_arr.shape[0] > target_n:
        # Keep identity then spread samples over transform-magnitude ranking.
        mag = np.linalg.norm(p_arr, axis=1)
        order = np.argsort(mag)
        if include_identity:
            id_idx = int(np.argmin(mag))
            order = np.array([id_idx] + [int(i) for i in order.tolist() if int(i) != id_idx], dtype=int)
        pick = np.linspace(0, len(order) - 1, num=target_n, dtype=int)
        p_arr = p_arr[order[pick]]
        p_arr = np.unique(np.round(p_arr, 5), axis=0).astype(np.float32)

    if p_arr.shape[0] < target_n:
        pad = np.tile(p_arr[-1:], (target_n - p_arr.shape[0], 1)).astype(np.float32)
        p_arr = np.concatenate([p_arr, pad], axis=0).astype(np.float32)

    basis = [apply_transform_from_array(corrupted_volume, x, order=int(interpolation_order)).reshape(-1) for x in p_arr]
    b_mat = np.stack(basis, axis=0).astype(np.float32)
    return p_arr.astype(np.float32), b_mat


def build_adaptive_basis(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    rng: np.random.Generator,
    n_coarse: int,
    top_k: int,
    local_per_center: int,
    coarse_t_range: tuple[float, float],
    coarse_r_range: tuple[float, float],
    local_t_sigma: float,
    local_r_sigma: float,
    interpolation_order: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive basis sampling: coarse proposal + local refinement around best candidates."""
    all_params, b_mat, _ = build_adaptive_basis_with_meta(
        corrupted_volume=corrupted_volume,
        reference_volumes=reference_volumes,
        rng=rng,
        n_coarse=n_coarse,
        top_k=top_k,
        local_per_center=local_per_center,
        coarse_t_range=coarse_t_range,
        coarse_r_range=coarse_r_range,
        local_t_sigma=local_t_sigma,
        local_r_sigma=local_r_sigma,
        interpolation_order=interpolation_order,
    )
    return all_params, b_mat


def build_adaptive_basis_with_meta(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    rng: np.random.Generator,
    n_coarse: int,
    top_k: int,
    local_per_center: int,
    coarse_t_range: tuple[float, float],
    coarse_r_range: tuple[float, float],
    local_t_sigma: float,
    local_r_sigma: float,
    interpolation_order: int = 3,
) -> tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray | float | int]]:
    """Adaptive basis sampling with metadata for reporting/debugging.

    The current implementation scores coarse candidates by normalized
    correlation against the mean reference volume, then keeps the highest
    scoring centers for local Gaussian refinement.
    """
    coarse_params, coarse_basis = build_basis_from_corrupted(
        corrupted_volume,
        rng,
        n_basis=n_coarse,
        t_range=coarse_t_range,
        r_range_deg=coarse_r_range,
        reference_volumes=reference_volumes,
        include_identity=True,
        interpolation_order=interpolation_order,
    )

    ref_mean = np.mean(reference_volumes, axis=0).reshape(-1)
    # Quick ranking by normalized correlation to reference mean.
    b = coarse_basis
    b0 = b - b.mean(axis=1, keepdims=True)
    r0 = ref_mean - ref_mean.mean()
    denom = np.linalg.norm(b0, axis=1) * (np.linalg.norm(r0) + 1e-8)
    corr = np.sum(b0 * r0[None, :], axis=1) / (denom + 1e-8)

    keep_idx = np.argsort(corr)[-max(1, top_k) :]
    keep_idx = keep_idx[np.argsort(corr[keep_idx])[::-1]]
    centers = coarse_params[keep_idx]

    local_params = []
    for c in centers:
        for _ in range(local_per_center):
            t_noise = rng.normal(0.0, local_t_sigma, size=3)
            r_noise = rng.normal(0.0, local_r_sigma, size=3)
            local_params.append(np.concatenate([c[:3] + t_noise, c[3:] + r_noise], axis=0))

    if local_params:
        local_params_arr = np.stack(local_params, axis=0).astype(np.float32)
        all_params = np.concatenate([coarse_params[keep_idx], local_params_arr], axis=0)
    else:
        all_params = coarse_params[keep_idx]

    # Add identity and unique rows
    all_params = np.concatenate([np.zeros((1, 6), dtype=np.float32), all_params], axis=0)
    all_params = np.unique(np.round(all_params, 4), axis=0).astype(np.float32)

    basis = [apply_transform_from_array(corrupted_volume, x, order=int(interpolation_order)).reshape(-1) for x in all_params]
    b_mat = np.stack(basis, axis=0).astype(np.float32)
    meta: Dict[str, np.ndarray | float | int] = {
        "coarse_params": coarse_params.astype(np.float32),
        "coarse_scores": corr.astype(np.float32),
        "top_indices": keep_idx.astype(np.int32),
        "top_params": coarse_params[keep_idx].astype(np.float32),
        "top_scores": corr[keep_idx].astype(np.float32),
        "refined_params": all_params.astype(np.float32),
        "ref_mean": ref_mean.astype(np.float32),
        "top_k": int(max(1, top_k)),
        "local_per_center": int(max(0, local_per_center)),
        "local_t_sigma": float(local_t_sigma),
        "local_r_sigma": float(local_r_sigma),
    }
    return all_params, b_mat, meta
