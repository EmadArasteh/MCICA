from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning

from ..objective import CEMConfig, mcica_entropy_score, optimize_weights_cem
from ..transforms import apply_transform_from_array, invert_small_angle_params, params_array_to_obj


@dataclass
class BaselineMCICAConfig:
    """MCICA-faithful baseline options.

    This mirrors the key structure in the MATLAB mciva3 baseline:
    1) construct movement ICs from transformed mean volume,
    2) project observations on movement IC space,
    3) pick best transform candidates by Mahalanobis ranking,
    4) optimize basis weights using an Infomax-style MCICA objective.
    """

    # MATLAB-like basis-space controls.
    nesting: int = 4
    extra_range: float = 0.1
    min_range: float = 0.05
    no_comps: int = 10
    no_basis: int = 50
    use_mahal: bool = True

    # Coarse LS proxy done on downsampled volume.
    coarse_grid_points: int = 3
    downsample_stride: int = 4
    movement_voxels: int = 2500

    # Post-correction linear scaling (robustfit proxy).
    apply_post_linear_rescale: bool = True
    # Paper aligns corrected volume to original image mean/std.
    rescale_mode: str = "global_mean_std"
    rescale_gain_min: float = 0.5
    rescale_gain_max: float = 2.0

    # Baseline optimizer:
    #   - "joint_eq1113": strict joint optimization over W, p, lambda (paper-style)
    #   - "cem": legacy weight-only optimizer
    optimizer: str = "joint_eq1113"

    # Eq.11-13 style optimizer controls.
    joint_steps: int = 220
    joint_lr_w: float = 1e-3
    joint_lr_p: float = 1e-2
    joint_lr_lambda: float = 1e-2
    joint_batch_voxels: int = 2200
    joint_eval_every: int = 4
    joint_project_p_each_step: bool = True
    joint_project_p_nonnegative: bool = True
    joint_w_singular_min: float = 1e-3
    joint_w_singular_max: float = 1e3

    # Fallback for extremely small transform pools.
    min_transform_pool: int = 32
    # Transform conventions:
    # In this codebase, basis transforms are directly applied to the
    # corrupted volume to produce candidate corrected volumes.
    use_inverse_basis_params: bool = False
    interpolation_order: int = 3


def _downsample(vol: np.ndarray, stride: int) -> np.ndarray:
    s = max(1, int(stride))
    if vol.ndim == 3:
        return vol[::s, ::s, ::s]
    if vol.ndim == 4:
        return vol[:, ::s, ::s, ::s]
    raise ValueError(f"Unsupported volume ndim for downsample: {vol.ndim}")


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.reshape(-1).astype(np.float64)
    bb = b.reshape(-1).astype(np.float64)
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    den = (np.linalg.norm(aa) * np.linalg.norm(bb)) + 1e-8
    return float(np.dot(aa, bb) / den)


def _mahal_distance(points: np.ndarray, data: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Distance of each row in `points` to distribution of rows in `data`."""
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


def _coarse_rigid_estimate(
    moving_ds: np.ndarray,
    fixed_ds: np.ndarray,
    t_range: Tuple[float, float],
    r_range_deg: Tuple[float, float],
    grid_points: int,
) -> np.ndarray:
    """Crude LS-like estimate via coarse grid search on downsampled volumes."""
    gp = int(max(2, grid_points))
    tx_vals = np.linspace(t_range[0], t_range[1], gp)
    ty_vals = np.linspace(t_range[0], t_range[1], gp)
    tz_vals = np.linspace(t_range[0], t_range[1], gp)
    rx_vals = np.linspace(r_range_deg[0], r_range_deg[1], gp)
    ry_vals = np.linspace(r_range_deg[0], r_range_deg[1], gp)
    rz_vals = np.linspace(r_range_deg[0], r_range_deg[1], gp)

    best_p = np.zeros(6, dtype=np.float32)
    best_score = -np.inf
    for tx in tx_vals:
        for ty in ty_vals:
            for tz in tz_vals:
                for rx in rx_vals:
                    for ry in ry_vals:
                        for rz in rz_vals:
                            p = np.array([tx, ty, tz, rx, ry, rz], dtype=np.float32)
                            mv = apply_transform_from_array(moving_ds, p, order=1)
                            s = _zncc(mv, fixed_ds)
                            if s > best_score:
                                best_score = s
                                best_p = p
    return best_p


def _build_transform_pool(
    coarse_params: np.ndarray,
    cfg: BaselineMCICAConfig,
) -> np.ndarray:
    # MATLAB get_transParms analogue for single-case adaptation.
    widths = np.maximum(np.abs(coarse_params) * float(cfg.extra_range), float(cfg.min_range))
    axes = [
        np.linspace(coarse_params[i] - widths[i], coarse_params[i] + widths[i], int(cfg.nesting), dtype=np.float32)
        for i in range(6)
    ]
    g = np.meshgrid(*axes, indexing="ij")
    pool = np.stack([x.reshape(-1) for x in g], axis=1).astype(np.float32)

    # Ensure identity is available.
    pool = np.concatenate([np.zeros((1, 6), dtype=np.float32), pool], axis=0)
    pool = np.unique(np.round(pool, 5), axis=0).astype(np.float32)

    if pool.shape[0] < int(cfg.min_transform_pool):
        # Add a small symmetric jittered shell when pool is tiny.
        extra = []
        for i in range(6):
            d = max(float(widths[i]), float(cfg.min_range))
            e = np.zeros(6, dtype=np.float32)
            e[i] = d
            extra.append(e.copy())
            e[i] = -d
            extra.append(e.copy())
        pool = np.concatenate([pool, np.asarray(extra, dtype=np.float32)], axis=0)
        pool = np.unique(np.round(pool, 5), axis=0).astype(np.float32)
    return pool


def _movement_ic_projection(
    mean_volume_ds: np.ndarray,
    transform_pool: np.ndarray,
    no_comps: int,
    max_voxels: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute transformed-mean subspace and movement IC projection matrix."""
    mean_flat_all = mean_volume_ds.reshape(-1).astype(np.float64)
    valid = np.where(np.isfinite(mean_flat_all))[0]
    if valid.size == 0:
        valid = np.arange(mean_flat_all.size)
    n_keep = int(min(max_voxels, valid.size))
    if n_keep < valid.size:
        keep = np.sort(rng.choice(valid, size=n_keep, replace=False))
    else:
        keep = valid

    transformed = []
    mean_flat = mean_flat_all[keep]
    for p in transform_pool:
        tv = apply_transform_from_array(mean_volume_ds, p, order=1)
        transformed.append(tv.reshape(-1)[keep])
    transformed = np.asarray(transformed, dtype=np.float64)  # [n_trans, n_vox_subset]
    motions = transformed - mean_flat[None, :]

    n_comp = int(max(2, min(no_comps, motions.shape[0] - 1, motions.shape[1] - 1)))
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
        c = np.asarray(ica.components_, dtype=np.float64)  # [n_comp, n_vox]
    except Exception:
        # Fallback to PCA-like components.
        x = motions - motions.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(x, full_matrices=False)
        c = vh[:n_comp, :]

    p_c = np.linalg.pinv(c)  # [n_vox_subset, n_comp]
    proj_mn_on_ic = motions @ p_c  # [n_trans, n_comp]
    return proj_mn_on_ic, p_c, keep


def _estimate_linear_rescale(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Robustfit proxy: y ~ a + b*x using ordinary least squares."""
    xx = x.reshape(-1).astype(np.float64)
    yy = y.reshape(-1).astype(np.float64)
    a = np.column_stack([np.ones_like(xx), xx])
    beta, *_ = np.linalg.lstsq(a, yy, rcond=None)
    return float(beta[0]), float(beta[1])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _safe_logabsdet(m: np.ndarray, eps: float = 1e-8) -> float:
    a = np.asarray(m, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        return -1e9
    sign, logdet = np.linalg.slogdet(a + eps * np.eye(a.shape[0], dtype=np.float64))
    if sign == 0:
        return -1e9
    return float(logdet)


def _joint_objective_eq7(w: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Eq.(7)-style Infomax objective surrogate used in paper and MATLAB metric."""
    u = w @ x
    y = _sigmoid(u)
    jac = np.clip(y * (1.0 - y), 1e-8, None)
    nonlin = float(np.mean(np.sum(np.log(jac), axis=0)))
    linear = _safe_logabsdet(w)
    return float(linear + nonlin), y, u


def _stabilize_square_matrix(m: np.ndarray, s_min: float, s_max: float) -> np.ndarray:
    a = np.asarray(m, dtype=np.float64)
    try:
        u, s, vh = np.linalg.svd(a, full_matrices=False)
    except Exception:
        return a
    s = np.clip(s, s_min, s_max)
    out = (u * s[None, :]) @ vh
    return out


def _normalize_l2(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < eps:
        out = np.zeros_like(v)
        out[0] = 1.0
        return out
    return v / n


def _init_p_from_reference(b_sub: np.ndarray, r_sub: np.ndarray) -> np.ndarray:
    # pick basis row most correlated with average reference profile.
    r_mean = np.mean(r_sub, axis=0).astype(np.float64)
    den_r = np.linalg.norm(r_mean) + 1e-8
    b0 = b_sub.astype(np.float64)
    den_b = np.linalg.norm(b0, axis=1) + 1e-8
    corr = (b0 @ r_mean) / (den_b * den_r)
    p = np.zeros(b_sub.shape[0], dtype=np.float64)
    p[int(np.argmax(corr))] = 1.0
    return p


def _optimize_joint_eq1113(
    b_sub: np.ndarray,
    r_sub: np.ndarray,
    rng: np.random.Generator,
    cfg: BaselineMCICAConfig,
) -> tuple[np.ndarray, float, np.ndarray, float, list[float]]:
    """Joint optimization over W, p, lambda in Eq.(11)-(13) spirit."""
    b = np.asarray(b_sub, dtype=np.float64)
    r = np.asarray(r_sub, dtype=np.float64)

    # Center rows and apply shared scaling for numerical stability.
    b = b - b.mean(axis=1, keepdims=True)
    r = r - r.mean(axis=1, keepdims=True)
    scl = float(np.std(r))
    if (not np.isfinite(scl)) or scl < 1e-6:
        scl = 1.0
    b = b / scl
    r = r / scl

    n_basis, n_vox = b.shape
    n_ref = r.shape[0]
    n_obs = n_ref + 1

    p = _normalize_l2(_init_p_from_reference(b, r))
    lam = 0.0
    w = np.eye(n_obs, dtype=np.float64)

    # Evaluate full objective.
    x_full = np.vstack([p @ b, r])  # [n_obs, n_vox]
    best_score, _, _ = _joint_objective_eq7(w, x_full)
    best_p = p.copy()
    best_w = w.copy()
    trace = [float(best_score)]

    all_idx = np.arange(n_vox, dtype=np.int64)
    bsz = int(max(16, min(cfg.joint_batch_voxels, n_vox)))

    for step in range(int(max(1, cfg.joint_steps))):
        if bsz < n_vox:
            batch_idx = np.sort(rng.choice(all_idx, size=bsz, replace=False))
        else:
            batch_idx = all_idx

        bb = b[:, batch_idx]
        rr = r[:, batch_idx]
        x = np.vstack([p @ bb, rr])  # [n_obs, batch]

        # Eq.(11): natural-gradient style update for W.
        _, y, u = _joint_objective_eq7(w, x)
        xi = 1.0 - 2.0 * y
        g_w = (np.eye(n_obs, dtype=np.float64) + (xi @ u.T) / float(x.shape[1])) @ w
        w = w + float(cfg.joint_lr_w) * g_w
        w = _stabilize_square_matrix(
            w,
            s_min=float(cfg.joint_w_singular_min),
            s_max=float(cfg.joint_w_singular_max),
        )

        # Eq.(12): update p with Lagrange penalty.
        w1 = w[:, 0]  # first column corresponds to x_hat = p^T B
        grad_x1 = w1 @ xi  # [batch]
        grad_p = (bb @ grad_x1) / float(x.shape[1]) - 2.0 * float(lam) * p
        p = p + float(cfg.joint_lr_p) * grad_p
        if cfg.joint_project_p_nonnegative:
            p = np.maximum(p, 0.0)
        if cfg.joint_project_p_each_step:
            p = _normalize_l2(p)

        # Eq.(13): descent on lambda.
        lam = float(lam + float(cfg.joint_lr_lambda) * (float(np.dot(p, p)) - 1.0))

        # Guard against numerical explosions.
        if (not np.all(np.isfinite(p))) or (not np.all(np.isfinite(w))) or (not np.isfinite(lam)):
            p = _normalize_l2(best_p.copy())
            w = best_w.copy()
            lam = 0.0
            continue

        if (step % int(max(1, cfg.joint_eval_every)) == 0) or (step == cfg.joint_steps - 1):
            x_full = np.vstack([p @ b, r])
            cur_score, _, _ = _joint_objective_eq7(w, x_full)
            trace.append(float(cur_score))
            if cur_score > best_score:
                best_score = float(cur_score)
                best_p = p.copy()
                best_w = w.copy()

    if cfg.joint_project_p_nonnegative:
        best_p = np.maximum(best_p, 0.0)
    best_p = _normalize_l2(best_p)
    x_full = np.vstack([best_p @ b, r])
    best_score, _, _ = _joint_objective_eq7(best_w, x_full)
    return best_p.astype(np.float32), float(best_score), best_w.astype(np.float32), float(lam), trace


def run_baseline_mcica(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    basis_params: np.ndarray,
    basis_matrix: np.ndarray,
    voxel_idx: np.ndarray,
    rng: np.random.Generator,
    cem_config: CEMConfig | None = None,
    t_range: Tuple[float, float] | None = None,
    r_range_deg: Tuple[float, float] | None = None,
    baseline_config: BaselineMCICAConfig | None = None,
) -> Dict:
    del basis_matrix

    cfg = baseline_config or BaselineMCICAConfig()
    n_basis_target = int(max(8, cfg.no_basis))

    if t_range is None or r_range_deg is None:
        # Fallback to extents from provided basis candidates.
        bp = np.asarray(basis_params, dtype=np.float32) if basis_params is not None else np.zeros((1, 6), dtype=np.float32)
        t_min = float(np.min(bp[:, :3])) if bp.size else -2.5
        t_max = float(np.max(bp[:, :3])) if bp.size else 2.5
        r_min = float(np.min(bp[:, 3:])) if bp.size else -2.5
        r_max = float(np.max(bp[:, 3:])) if bp.size else 2.5
        t_range = (t_min, t_max)
        r_range_deg = (r_min, r_max)

    # 1) Build coarse estimate and movement transform pool around it.
    ref_mean = np.mean(reference_volumes, axis=0).astype(np.float32)
    moving_ds = _downsample(corrupted_volume, cfg.downsample_stride)
    fixed_ds = _downsample(ref_mean, cfg.downsample_stride)
    coarse = _coarse_rigid_estimate(
        moving_ds=moving_ds,
        fixed_ds=fixed_ds,
        t_range=t_range,
        r_range_deg=r_range_deg,
        grid_points=cfg.coarse_grid_points,
    )
    transform_pool = _build_transform_pool(coarse, cfg)

    # 2) Learn movement IC projection from transformed mean.
    mean_ds = _downsample(np.mean(np.concatenate([corrupted_volume[None, ...], reference_volumes], axis=0), axis=0), cfg.downsample_stride)
    proj_mn_on_ic, p_c, move_keep = _movement_ic_projection(
        mean_ds,
        transform_pool,
        no_comps=cfg.no_comps,
        max_voxels=cfg.movement_voxels,
        rng=rng,
    )

    # 3) Score each volume in movement-IC space (reference ranking + basis ranking).
    vols = np.concatenate([corrupted_volume[None, ...], reference_volumes], axis=0)
    vols_ds = _downsample(vols, cfg.downsample_stride)  # supports leading axis
    if vols_ds.ndim == 3:
        vols_ds = vols_ds[None, ...]
    mean_flat = mean_ds.reshape(-1).astype(np.float64)
    vol_proj = []
    for i in range(vols_ds.shape[0]):
        diff = vols_ds[i].reshape(-1).astype(np.float64)[move_keep] - mean_flat[move_keep]
        vol_proj.append(diff @ p_c)
    vol_proj = np.asarray(vol_proj, dtype=np.float64)  # [n_vol, n_comp]

    # For this case-level benchmark, keep all provided references after ranking.
    if cfg.use_mahal:
        d_ref = _mahal_distance(vol_proj[1:], proj_mn_on_ic)
    else:
        d_ref = np.linalg.norm(vol_proj[1:], axis=1)
    ref_order = np.argsort(d_ref)
    rf = reference_volumes[ref_order]

    # 4) Select best basis indices for this corrupted volume.
    if cfg.use_mahal:
        delta = vol_proj[0][None, :] - proj_mn_on_ic
        d_basis = _mahal_distance(delta, proj_mn_on_ic)
    else:
        d_basis = np.linalg.norm(vol_proj[0][None, :] - proj_mn_on_ic, axis=1)
    keep = np.argsort(d_basis)[: min(n_basis_target, transform_pool.shape[0])]
    chosen_forward = transform_pool[keep]

    # MATLAB uses inverse transforms for basis correction.
    if cfg.use_inverse_basis_params:
        chosen_basis_params = np.stack(
            [invert_small_angle_params(params_array_to_obj(p)).as_array() for p in chosen_forward],
            axis=0,
        ).astype(np.float32)
    else:
        chosen_basis_params = chosen_forward.astype(np.float32)

    basis = [apply_transform_from_array(corrupted_volume, p, order=int(cfg.interpolation_order)).reshape(-1) for p in chosen_basis_params]
    basis_mat = np.stack(basis, axis=0).astype(np.float32)

    # 5) Baseline optimization over basis weights:
    #    default is strict Eq.(11)-(13)-style joint updates over (W, p, lambda).
    rf_flat = rf.reshape(rf.shape[0], -1).astype(np.float32)
    b_flat = basis_mat.astype(np.float32)
    if voxel_idx is not None and len(voxel_idx) > 0:
        obj_idx = np.asarray(voxel_idx, dtype=np.int64).reshape(-1)
        obj_idx = obj_idx[(obj_idx >= 0) & (obj_idx < rf_flat.shape[1])]
        if obj_idx.size < 32:
            obj_idx = np.arange(rf_flat.shape[1], dtype=np.int64)
    else:
        obj_idx = np.arange(rf_flat.shape[1], dtype=np.int64)

    rf_sub = rf_flat[:, obj_idx]
    b_sub = b_flat[:, obj_idx]

    n_comp = int(max(2, min(cfg.no_comps, rf_sub.shape[0] + 1, rf_sub.shape[1] - 1)))
    opt_mode = str(cfg.optimizer).strip().lower()
    joint_meta: Dict[str, float | int | list[float] | str] = {"mode": opt_mode}

    if opt_mode == "joint_eq1113":
        p_hat, best_score, w_hat, lam_hat, trace = _optimize_joint_eq1113(
            b_sub=b_sub,
            r_sub=rf_sub,
            rng=rng,
            cfg=cfg,
        )
        joint_meta.update(
            {
                "lambda_final": float(lam_hat),
                "trace_len": int(len(trace)),
                "objective_trace": trace,
                "n_obs_joint": int(rf_sub.shape[0] + 1),
                "w_shape_0": int(w_hat.shape[0]),
                "w_shape_1": int(w_hat.shape[1]),
            }
        )
    else:
        # Legacy fallback optimizer over p only.
        def score_fn(p: np.ndarray) -> float:
            x = p @ b_sub
            return mcica_entropy_score(x, rf_sub, n_components=n_comp)

        p_hat, best_score = optimize_weights_cem(
            score_fn=score_fn,
            n_basis=basis_mat.shape[0],
            rng=rng,
            config=cem_config,
        )
        joint_meta.update(
            {
                "n_obs_joint": int(rf_sub.shape[0] + 1),
                "lambda_final": 0.0,
                "trace_len": 0,
            }
        )

    corrected = (p_hat @ basis_mat).reshape(corrupted_volume.shape).astype(np.float32)

    # Optional final intensity remap (paper notes rescaling/offset after combination).
    if cfg.apply_post_linear_rescale:
        mode = str(cfg.rescale_mode).strip().lower()
        if mode == "global_mean_std":
            cm = float(np.mean(corrected))
            cs = float(np.std(corrected) + 1e-8)
            tm = float(np.mean(corrupted_volume))
            ts = float(np.std(corrupted_volume) + 1e-8)
            gain = float(ts / cs)
            gain = float(np.clip(gain, float(cfg.rescale_gain_min), float(cfg.rescale_gain_max)))
            corrected = (((corrected - cm) * gain) + tm).astype(np.float32)
        else:
            mref = np.mean(reference_volumes, axis=0)
            mask = np.isfinite(mref) & (mref > np.percentile(mref, 20.0))
            if np.count_nonzero(mask) > 64:
                a, b = _estimate_linear_rescale(corrected[mask], corrupted_volume[mask])
                corrected2 = corrected.copy()
                corrected2[mask] = (a + b * corrected[mask]).astype(np.float32)
                corrected = corrected2

    est_params = (p_hat @ chosen_basis_params).astype(np.float32)

    return {
        "method": "baseline_mcica",
        "corrected_volume": corrected,
        "p_hat": p_hat,
        "estimated_params": est_params,
        "objective": float(best_score),
        "n_basis": int(basis_mat.shape[0]),
        "optimization_meta": joint_meta,
    }
