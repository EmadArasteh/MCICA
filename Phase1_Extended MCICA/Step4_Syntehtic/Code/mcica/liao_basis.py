from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import mse, ssim_3d
from .transforms import apply_transform_from_array, compose_params, invert_params_exact


@dataclass(frozen=True)
class LiaoBasisConfig:
    name: str
    rotation_grid_deg: tuple[float, ...]
    n_translated_versions_per_rotation: int
    translation_abs_max_vox: float
    variance_threshold: float
    max_components: int
    min_components: int
    interpolation_order: int = 3


LIAO_BASIS_CONFIGS: dict[str, LiaoBasisConfig] = {
    "liao_full_375_pca100": LiaoBasisConfig(
        name="liao_full_375_pca100",
        rotation_grid_deg=(-2.0, -1.0, 0.0, 1.0, 2.0),
        n_translated_versions_per_rotation=2,
        translation_abs_max_vox=0.25,
        variance_threshold=0.999,
        max_components=100,
        min_components=20,
        interpolation_order=3,
    ),
    "liao_small_54_pca20": LiaoBasisConfig(
        name="liao_small_54_pca20",
        rotation_grid_deg=(-0.5, 0.0, 0.5),
        n_translated_versions_per_rotation=1,
        translation_abs_max_vox=0.1,
        variance_threshold=0.999,
        max_components=20,
        min_components=20,
        interpolation_order=3,
    ),
}


def get_liao_basis_config(name: str) -> LiaoBasisConfig:
    key = str(name).strip()
    if key not in LIAO_BASIS_CONFIGS:
        known = ", ".join(sorted(LIAO_BASIS_CONFIGS))
        raise ValueError(f"Unknown Liao basis config {name!r}. Known configs: {known}")
    return LIAO_BASIS_CONFIGS[key]


def build_liao_dense_transform_pool(
    rotation_grid_deg: tuple[float, ...] = (-2, -1, 0, 1, 2),
    n_translated_versions_per_rotation: int = 2,
    translation_abs_max_vox: float = 0.25,
    rng_seed: int = 0,
    include_identity: bool = True,
) -> np.ndarray:
    """Return Liao's dense local transform pool as [tx, ty, tz, rx, ry, rz].

    The full paper setting has 125 pure rotations plus two translated versions
    of each rotation, for 375 rows. The identity is already part of the pure
    rotation grid; include_identity is kept so callers can enforce it after
    custom grids without changing the paper default.
    """
    rng = np.random.default_rng(int(rng_seed))
    grid = tuple(float(x) for x in rotation_grid_deg)
    rows: list[np.ndarray] = []
    for rx, ry, rz in product(grid, grid, grid):
        base = np.array([0.0, 0.0, 0.0, rx, ry, rz], dtype=np.float32)
        rows.append(base)
        for _ in range(int(max(0, n_translated_versions_per_rotation))):
            shifted = base.copy()
            shifted[:3] = rng.uniform(
                -float(translation_abs_max_vox),
                float(translation_abs_max_vox),
                size=3,
            ).astype(np.float32)
            rows.append(shifted)
    if include_identity:
        rows.append(np.zeros(6, dtype=np.float32))
    return np.unique(np.round(np.asarray(rows, dtype=np.float32), 6), axis=0).astype(np.float32)


def build_liao_small_transform_pool(
    rotation_grid_deg: tuple[float, ...] = (-0.5, 0.0, 0.5),
    n_translated_versions_per_rotation: int = 1,
    translation_abs_max_vox: float = 0.1,
    rng_seed: int = 0,
    include_identity: bool = True,
) -> np.ndarray:
    return build_liao_dense_transform_pool(
        rotation_grid_deg=rotation_grid_deg,
        n_translated_versions_per_rotation=n_translated_versions_per_rotation,
        translation_abs_max_vox=translation_abs_max_vox,
        rng_seed=rng_seed,
        include_identity=include_identity,
    )


def build_liao_transform_pool_from_config(
    basis_config: str | LiaoBasisConfig,
    rng_seed: int = 0,
    include_identity: bool = True,
) -> np.ndarray:
    cfg = get_liao_basis_config(basis_config) if isinstance(basis_config, str) else basis_config
    return build_liao_dense_transform_pool(
        rotation_grid_deg=cfg.rotation_grid_deg,
        n_translated_versions_per_rotation=cfg.n_translated_versions_per_rotation,
        translation_abs_max_vox=cfg.translation_abs_max_vox,
        rng_seed=int(rng_seed),
        include_identity=include_identity,
    )


def compose_liao_transform_pool(
    gross_params: np.ndarray | None,
    local_transform_pool: np.ndarray,
    volume_shape: tuple[int, int, int],
    transform_direction: str = "correction",
) -> np.ndarray:
    """Compose gross alignment and local Liao transforms for one resampling.

    The returned rows are complete transforms to apply directly to the original
    source volume. This is the paper-relevant "concatenate then resample once"
    behavior.
    """
    gross = np.zeros(6, dtype=np.float32) if gross_params is None else np.asarray(gross_params, dtype=np.float32).reshape(6)
    direction = str(transform_direction).strip().lower()
    rows: list[np.ndarray] = []
    for local in np.asarray(local_transform_pool, dtype=np.float32).reshape(-1, 6):
        p = compose_params(gross, local, volume_shape=volume_shape).astype(np.float32)
        if direction == "inverse":
            p = invert_params_exact(p, volume_shape).astype(np.float32)
        elif direction == "forward":
            p = (-p).astype(np.float32)
        rows.append(p)
    return np.unique(np.round(np.asarray(rows, dtype=np.float32), 6), axis=0).astype(np.float32)


def _mask_indices(brain_mask: np.ndarray | None, n_voxels: int) -> np.ndarray:
    if brain_mask is None:
        return np.arange(n_voxels, dtype=np.int64)
    arr = np.asarray(brain_mask)
    if arr.dtype == bool and arr.size == n_voxels:
        idx = np.flatnonzero(arr.reshape(-1))
    else:
        idx = arr.reshape(-1).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < n_voxels)]
    return idx.astype(np.int64) if idx.size else np.arange(n_voxels, dtype=np.int64)


def _limited_indices(idx: np.ndarray, max_voxels: int, rng_seed: int) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    if int(max_voxels) <= 0 or idx.size <= int(max_voxels):
        return np.sort(idx)
    rng = np.random.default_rng(int(rng_seed))
    return np.sort(rng.choice(idx, size=int(max_voxels), replace=False).astype(np.int64))


def _as_flat_basis(basis_eigenimages: np.ndarray) -> np.ndarray:
    arr = np.asarray(basis_eigenimages, dtype=np.float32)
    if arr.ndim < 2:
        raise ValueError("basis_eigenimages must have at least two dimensions")
    return arr.reshape(arr.shape[0], -1).astype(np.float32)


def _project_unit_l2(p: np.ndarray) -> np.ndarray:
    pp = np.asarray(p, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(pp))
    if not np.isfinite(n) or n <= 1e-12:
        out = np.zeros_like(pp)
        if out.size:
            out[0] = 1.0
        return out.astype(np.float32)
    return (pp / n).astype(np.float32)


def _project_simplex(v: np.ndarray) -> np.ndarray:
    vv = np.asarray(v, dtype=np.float64).reshape(-1)
    if vv.size == 0:
        return vv.astype(np.float32)
    if vv.size == 1:
        return np.ones_like(vv, dtype=np.float32)
    u = np.sort(vv)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, vv.size + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return (np.ones_like(vv) / float(vv.size)).astype(np.float32)
    rho = int(np.where(cond)[0][-1])
    theta = float(cssv[rho] / float(rho + 1))
    w = np.maximum(vv - theta, 0.0)
    return (w / (float(np.sum(w)) + 1e-12)).astype(np.float32)


def project_liao_weights(p: np.ndarray, constraint: str = "unit_l2") -> np.ndarray:
    mode = str(constraint).strip().lower()
    pp = np.asarray(p, dtype=np.float64).reshape(-1)
    if mode == "unconstrained_lstsq" or mode == "unconstrained":
        return pp.astype(np.float32)
    if mode == "simplex":
        return _project_simplex(pp)
    if mode == "softmax":
        zz = pp - float(np.max(pp)) if pp.size else pp
        ee = np.exp(np.clip(zz, -50.0, 50.0))
        return (ee / (float(np.sum(ee)) + 1e-12)).astype(np.float32)
    if mode == "unit_l2_nonnegative":
        return _project_unit_l2(np.maximum(pp, 0.0))
    return _project_unit_l2(pp)


def build_liao_pca_eigenbasis(
    source_volume: np.ndarray,
    transform_pool: np.ndarray,
    brain_mask: np.ndarray,
    interpolation_order: int = 3,
    variance_threshold: float = 0.999,
    max_components: int = 100,
    min_components: int = 20,
    return_pool: bool = False,
    *,
    pca_max_voxels: int = 25000,
    rng_seed: int = 0,
    source_volume_type: str = "target_volume",
    transform_direction: str = "correction",
    component_scaling: str = "singular_std",
    config_name: str = "",
) -> dict[str, Any]:
    """Build PCA/eigenimages from a dense Liao transform pool."""
    vol = np.asarray(source_volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"source_volume must be 3D, got shape {vol.shape}")
    params = np.asarray(transform_pool, dtype=np.float32).reshape(-1, 6)
    n_vox = int(vol.size)
    mask_idx = _mask_indices(brain_mask, n_vox)
    pca_idx = _limited_indices(mask_idx, int(pca_max_voxels), int(rng_seed))

    pool_rows: list[np.ndarray] = []
    for p in params:
        pool_rows.append(apply_transform_from_array(vol, p, order=int(interpolation_order)).reshape(-1))
    pool_matrix = np.stack(pool_rows, axis=0).astype(np.float32)
    n_pool = int(pool_matrix.shape[0])
    mean_full = np.mean(pool_matrix, axis=0).astype(np.float32)
    centered_full = pool_matrix.astype(np.float64) - mean_full.astype(np.float64)[None, :]
    centered_sub = centered_full[:, pca_idx]

    u, s, _ = np.linalg.svd(centered_sub, full_matrices=False)
    eigvals = np.maximum(s * s, 0.0)
    total = float(np.sum(eigvals))
    explained = eigvals / total if total > 1e-12 else np.zeros_like(eigvals)
    cumulative = np.cumsum(explained)
    k_auto = int(np.searchsorted(cumulative, float(variance_threshold), side="left") + 1) if cumulative.size else 1
    k = int(max(int(min_components), min(int(max_components), k_auto, u.shape[1])))
    k = int(max(1, min(k, u.shape[1], n_pool)))

    denom = np.maximum(s[:k], 1e-8)
    components_unit = (u[:, :k].T @ centered_full) / denom[:, None]
    if str(component_scaling).strip().lower() == "singular_std":
        scale = s[:k] / math.sqrt(max(n_pool - 1, 1))
        components = components_unit * scale[:, None]
    else:
        scale = np.ones(k, dtype=np.float64)
        components = components_unit
    components = components.astype(np.float32)

    metadata = {
        "config_name": str(config_name),
        "n_pool": int(n_pool),
        "n_pca_components_retained": int(k),
        "variance_threshold": float(variance_threshold),
        "pca_variance_captured": float(cumulative[k - 1]) if cumulative.size else 0.0,
        "interpolation_order": int(interpolation_order),
        "source_volume_type": str(source_volume_type),
        "transform_direction": str(transform_direction),
        "brain_mask_voxel_count": int(mask_idx.size),
        "pca_voxel_count": int(pca_idx.size),
        "component_scaling": str(component_scaling),
        "transform_parameter_order": "[tx_vox, ty_vox, tz_vox, rx_deg, ry_deg, rz_deg]",
    }
    out: dict[str, Any] = {
        "basis_eigenimages": components.reshape((k,) + vol.shape).astype(np.float32),
        "basis_flat": components.astype(np.float32),
        "pool_mean": mean_full.reshape(vol.shape).astype(np.float32),
        "pool_mean_flat": mean_full.astype(np.float32),
        "singular_values": s.astype(np.float32),
        "component_scale": scale.astype(np.float32),
        "explained_variance_ratio": explained.astype(np.float32),
        "cumulative_variance": cumulative.astype(np.float32),
        "n_components_retained": int(k),
        "n_pool": int(n_pool),
        "transform_pool": params.astype(np.float32),
        "brain_mask_indices": mask_idx.astype(np.int64),
        "pca_indices": pca_idx.astype(np.int64),
        "metadata": metadata,
    }
    if bool(return_pool):
        out["raw_pool"] = pool_matrix.reshape((n_pool,) + vol.shape).astype(np.float32)
        out["raw_pool_flat"] = pool_matrix.astype(np.float32)
    return out


def fit_lms_weights_to_truth(
    basis_eigenimages: np.ndarray,
    pool_mean: np.ndarray,
    target_truth: np.ndarray,
    brain_mask: np.ndarray,
    constraint: str = "unconstrained_lstsq",
) -> dict[str, Any]:
    """LMS/PCA oracle diagnostic: uses known truth, not deployable."""
    basis = _as_flat_basis(basis_eigenimages)
    mean_flat = np.asarray(pool_mean, dtype=np.float32).reshape(-1)
    truth = np.asarray(target_truth, dtype=np.float32)
    truth_flat = truth.reshape(-1)
    idx = _mask_indices(brain_mask, truth_flat.size)
    metric_mask = np.zeros(truth_flat.size, dtype=bool)
    metric_mask[idx] = True
    metric_mask = metric_mask.reshape(truth.shape)
    b = basis[:, idx].astype(np.float64)
    y = (truth_flat[idx] - mean_flat[idx]).astype(np.float64)
    try:
        weights, *_ = np.linalg.lstsq(b.T, y, rcond=1e-5)
    except Exception:
        weights = np.zeros(basis.shape[0], dtype=np.float64)
    weights = project_liao_weights(weights, constraint)
    recon_flat = mean_flat + np.asarray(weights, dtype=np.float32) @ basis
    recon = recon_flat.reshape(truth.shape).astype(np.float32)
    return {
        "diagnostic_label": "LMS/PCA diagnostic: uses known truth, not deployable",
        "corrected_volume": recon,
        "reconstruction": recon,
        "weights": np.asarray(weights, dtype=np.float32),
        "mae": float(np.mean(np.abs(recon_flat[idx] - truth_flat[idx]))),
        "mse": mse(truth, recon, mask=metric_mask, strict=True),
        "ssim": ssim_3d(truth, recon, mask=metric_mask, strict=True),
        "constraint": str(constraint),
    }


def _joint_objective(w: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    ww = np.asarray(w, dtype=np.float64)
    xx = np.asarray(x, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(ww)
    if sign <= 0 or not np.isfinite(logdet):
        logdet = -1e6
    u = np.clip(ww @ xx, -40.0, 40.0)
    y = 1.0 / (1.0 + np.exp(-u))
    ll = np.mean(np.sum(np.log(y * (1.0 - y) + 1e-8), axis=0))
    return float(logdet + ll), y, u


def _stabilize_square_matrix(w: np.ndarray, s_min: float = 1e-3, s_max: float = 1e3) -> np.ndarray:
    try:
        u, s, vt = np.linalg.svd(np.asarray(w, dtype=np.float64), full_matrices=False)
        return (u @ np.diag(np.clip(s, float(s_min), float(s_max))) @ vt).astype(np.float64)
    except Exception:
        return np.eye(int(w.shape[0]), dtype=np.float64)


def fit_mcica_infomax_weights(
    basis_eigenimages: np.ndarray,
    pool_mean: np.ndarray,
    reference_volumes: np.ndarray,
    brain_mask: np.ndarray,
    *,
    constraint: str = "unit_l2",
    joint_steps: int = 600,
    lr_w: float = 1e-3,
    lr_p: float = 5e-3,
    lr_lambda: float = 1e-2,
    batch_voxels: int = 12000,
    objective_voxels: int = 0,
    rng_seed: int = 0,
    eval_every: int = 5,
) -> dict[str, Any]:
    """Deployable MCICA/Infomax weighting on the same PCA/eigenimage basis."""
    basis = _as_flat_basis(basis_eigenimages).astype(np.float32)
    mean_flat = np.asarray(pool_mean, dtype=np.float32).reshape(-1)
    refs = np.asarray(reference_volumes, dtype=np.float32)
    refs_flat = refs.reshape(refs.shape[0], -1)
    all_idx = _mask_indices(brain_mask, mean_flat.size)
    idx = _limited_indices(all_idx, int(objective_voxels), int(rng_seed) + 11)
    b = basis[:, idx].astype(np.float64)
    r = refs_flat[:, idx].astype(np.float64)
    mean_sub = mean_flat[idx].astype(np.float64)
    scale = float(np.std(r))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    b_scaled = b / scale
    r_scaled = (r - mean_sub[None, :]) / scale
    target_delta = (np.mean(r, axis=0) - mean_sub) / scale
    try:
        p0, *_ = np.linalg.lstsq(b_scaled.T, target_delta, rcond=1e-5)
    except Exception:
        p0 = np.zeros(basis.shape[0], dtype=np.float64)
        if p0.size:
            p0[0] = 1.0
    p = project_liao_weights(p0, constraint).astype(np.float64)
    n_obs = int(refs.shape[0] + 1)
    w = np.eye(n_obs, dtype=np.float64)
    lam = 0.0
    x_full = np.vstack([p @ b_scaled, r_scaled])
    best_score, _, _ = _joint_objective(w, x_full)
    best_p = p.copy()
    best_w = w.copy()
    trace = [{"step": 0, "objective": float(best_score), "lambda": float(lam), "p_l2_norm": float(np.linalg.norm(p))}]
    rng = np.random.default_rng(int(rng_seed))
    n_vox = int(b_scaled.shape[1])
    bsz = int(max(16, min(int(batch_voxels), n_vox)))
    unit_constraint = str(constraint).strip().lower().startswith("unit_l2")

    for step in range(1, int(max(1, joint_steps)) + 1):
        batch = np.arange(n_vox, dtype=np.int64) if bsz >= n_vox else np.sort(rng.choice(np.arange(n_vox), size=bsz, replace=False))
        bb = b_scaled[:, batch]
        rr = r_scaled[:, batch]
        x = np.vstack([p @ bb, rr])
        _, y, u = _joint_objective(w, x)
        xi = 1.0 - 2.0 * y
        g_w = (np.eye(n_obs, dtype=np.float64) + (xi @ u.T) / float(x.shape[1])) @ w
        w = _stabilize_square_matrix(w + float(lr_w) * g_w)
        grad_x1 = w[:, 0] @ xi
        grad_p = (bb @ grad_x1) / float(x.shape[1])
        if unit_constraint:
            grad_p = grad_p - 2.0 * float(lam) * p
        p = project_liao_weights(p + float(lr_p) * grad_p, constraint).astype(np.float64)
        if unit_constraint:
            lam = float(lam + float(lr_lambda) * (float(np.dot(p, p)) - 1.0))
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(w)) and np.isfinite(lam)):
            p = best_p.copy()
            w = best_w.copy()
            lam = 0.0
        if step % int(max(1, eval_every)) == 0 or step == int(max(1, joint_steps)):
            cur_score, _, _ = _joint_objective(w, x_full)
            trace.append({"step": int(step), "objective": float(cur_score), "lambda": float(lam), "p_l2_norm": float(np.linalg.norm(p))})
            if float(cur_score) > float(best_score):
                best_score = float(cur_score)
                best_p = p.copy()
                best_w = w.copy()

    best_p = project_liao_weights(best_p, constraint).astype(np.float32)
    recon_flat = mean_flat + best_p @ basis
    recon = recon_flat.reshape(np.asarray(pool_mean).shape).astype(np.float32)
    return {
        "corrected_volume": recon,
        "reconstruction": recon,
        "weights": best_p.astype(np.float32),
        "objective": float(best_score),
        "w": best_w.astype(np.float32),
        "lambda": float(lam),
        "objective_trace": trace,
        "constraint": str(constraint),
        "objective_voxels_used": int(idx.size),
    }


def write_objective_trace_csv(trace: list[dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = ["step", "objective", "lambda", "p_l2_norm"]
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in trace:
            writer.writerow({k: row.get(k, "") for k in keys})
