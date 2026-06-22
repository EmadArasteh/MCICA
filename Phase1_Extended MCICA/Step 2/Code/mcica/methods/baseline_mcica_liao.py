from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Dict

import numpy as np

from ..synthetic import _estimate_principal_axes_rigid
from ..transforms import apply_transform_from_array, compose_params, invert_params_exact


@dataclass
class BaselineMCICALiaoConfig:
    """Liao-faithful diagnostic baseline with dense transformed-copy PCA basis.

    This is intentionally a new method beside the historical baseline.  The
    default path uses a dense gross-aligned target-volume transform pool, PCA
    eigenimages, a unit-L2 motion-compensation vector constraint, and no final
    global intensity rescaling.  Simpler constraints/sources are diagnostic
    ablations and should not be labelled paper-faithful in reports.
    """

    rotation_grid_deg: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
    translations_per_rotation: int = 2
    translation_abs_max: float = 0.25
    include_identity: bool = True
    interpolation_order: int = 3
    pca_variance_threshold: float = 0.999
    pca_max_components: int = 100
    pca_min_components: int = 20
    pca_fixed_components: int = 0
    pca_max_voxels: int = 25000
    pca_seed: int = 20260521
    basis_source: str = "gross_aligned_target"  # gross_aligned_target | corrupted_target | reference_mean
    basis_transform_direction: str = "correction"  # correction | forward | inverse
    p_constraint: str = "unit_l2"  # unit_l2 | unit_l2_nonnegative | simplex | softmax | unconstrained_then_normalized
    objective_voxels: int = 0
    joint_steps: int = 220
    joint_lr_w: float = 1e-3
    joint_lr_p: float = 5e-3
    joint_lr_lambda: float = 1e-2
    joint_batch_voxels: int = 12000
    joint_eval_every: int = 4
    joint_w_singular_min: float = 1e-3
    joint_w_singular_max: float = 1e3
    rescale_mode: str = "off"  # off | global_mean_std | reference_mean_std | robust_linear
    rescale_gain_min: float = 0.5
    rescale_gain_max: float = 2.0
    include_oracle_candidate: bool = False
    method_name: str = "baseline_mcica_liao"
    basis_mode: str = "liao_dense_pca"
    pca_component_scaling: str = "singular_std"  # singular_std | unit
    use_reference_lms_init: bool = True
    keep_objective_trace: bool = True
    diagnostic_notes: tuple[str, ...] = field(default_factory=tuple)


def _safe_norm(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.linalg.norm(np.asarray(x, dtype=np.float64).reshape(-1)) + eps)


def _unit_l2(p: np.ndarray) -> np.ndarray:
    pp = np.asarray(p, dtype=np.float64).reshape(-1)
    n = _safe_norm(pp)
    if not np.isfinite(n) or n <= 1e-10:
        out = np.zeros_like(pp)
        out[0] = 1.0
        return out
    return pp / n


def _project_simplex(v: np.ndarray) -> np.ndarray:
    vv = np.asarray(v, dtype=np.float64).reshape(-1)
    if vv.size == 0:
        return vv
    if vv.size == 1:
        return np.ones_like(vv)
    u = np.sort(vv)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, vv.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.ones_like(vv) / float(vv.size)
    rho = int(np.where(cond)[0][-1])
    theta = float(cssv[rho] / float(rho + 1))
    w = np.maximum(vv - theta, 0.0)
    return w / (float(np.sum(w)) + 1e-12)


def _softmax(v: np.ndarray) -> np.ndarray:
    vv = np.asarray(v, dtype=np.float64).reshape(-1)
    vv = vv - float(np.max(vv)) if vv.size else vv
    e = np.exp(np.clip(vv, -50.0, 50.0))
    return e / (float(np.sum(e)) + 1e-12)


def project_liao_weights(p: np.ndarray, constraint: str) -> np.ndarray:
    mode = str(constraint).strip().lower()
    pp = np.asarray(p, dtype=np.float64).reshape(-1)
    if pp.size == 0:
        return pp.astype(np.float32)
    if mode == "unit_l2_nonnegative":
        return _unit_l2(np.maximum(pp, 0.0)).astype(np.float32)
    if mode == "simplex":
        return _project_simplex(pp).astype(np.float32)
    if mode == "softmax":
        return _softmax(pp).astype(np.float32)
    if mode == "unconstrained_then_normalized":
        return _unit_l2(pp).astype(np.float32)
    return _unit_l2(pp).astype(np.float32)


def _weight_entropy(p: np.ndarray) -> float:
    pp = np.abs(np.asarray(p, dtype=np.float64).reshape(-1))
    s = float(np.sum(pp))
    if s <= 1e-12:
        return 0.0
    q = pp / s
    q = np.clip(q, 1e-12, 1.0)
    return float(-np.sum(q * np.log(q)))


def _select_voxels(mask_or_idx: np.ndarray | None, n_vox: int, requested: int, rng: np.random.Generator, seed: int) -> np.ndarray:
    if mask_or_idx is None:
        idx = np.arange(n_vox, dtype=np.int64)
    else:
        arr = np.asarray(mask_or_idx)
        if arr.dtype == bool and arr.size == n_vox:
            idx = np.flatnonzero(arr.reshape(-1))
        else:
            idx = arr.reshape(-1).astype(np.int64)
            idx = idx[(idx >= 0) & (idx < n_vox)]
            if idx.size == 0:
                idx = np.arange(n_vox, dtype=np.int64)
    req = int(requested)
    if req <= 0 or idx.size <= req:
        return np.sort(idx.astype(np.int64))
    rr = np.random.default_rng(int(seed))
    return np.sort(rr.choice(idx, size=req, replace=False).astype(np.int64))


def _safe_ncc(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[ok]
    bb = bb[ok]
    if aa.size < 3:
        return 0.0
    aa = aa - float(np.mean(aa))
    bb = bb - float(np.mean(bb))
    den = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if den <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(aa, bb) / den, -1.0, 1.0))


def _linear_rescale(source: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None, robust: bool = False) -> tuple[np.ndarray, float, float]:
    ss = np.asarray(source, dtype=np.float32)
    tt = np.asarray(target, dtype=np.float32)
    if mask is None:
        vals_s = ss.reshape(-1)
        vals_t = tt.reshape(-1)
    else:
        mm = np.asarray(mask, dtype=bool)
        vals_s = ss[mm]
        vals_t = tt[mm]
    ok = np.isfinite(vals_s) & np.isfinite(vals_t)
    vals_s = vals_s[ok]
    vals_t = vals_t[ok]
    if vals_s.size < 16:
        return ss, 1.0, 0.0
    if robust:
        s_lo, s_hi = np.percentile(vals_s, [5.0, 95.0])
        t_lo, t_hi = np.percentile(vals_t, [5.0, 95.0])
        gain = float((t_hi - t_lo) / (s_hi - s_lo + 1e-8))
        offset = float(t_lo - gain * s_lo)
    else:
        gain = float(np.std(vals_t) / (np.std(vals_s) + 1e-8))
        offset = float(np.mean(vals_t) - gain * np.mean(vals_s))
    return (gain * ss + offset).astype(np.float32), gain, offset


def _stabilize_square_matrix(w: np.ndarray, s_min: float, s_max: float) -> np.ndarray:
    ww = np.asarray(w, dtype=np.float64)
    try:
        u, s, vt = np.linalg.svd(ww, full_matrices=False)
        s = np.clip(s, float(s_min), float(s_max))
        return (u @ np.diag(s) @ vt).astype(np.float64)
    except Exception:
        return np.eye(ww.shape[0], dtype=np.float64)


def _joint_objective(w: np.ndarray, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    ww = np.asarray(w, dtype=np.float64)
    xx = np.asarray(x, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(ww)
    if sign <= 0 or not np.isfinite(logdet):
        logdet = -1e6
    u = ww @ xx
    u = np.clip(u, -40.0, 40.0)
    y = 1.0 / (1.0 + np.exp(-u))
    ll = np.mean(np.sum(np.log(y * (1.0 - y) + 1e-8), axis=0))
    return float(logdet + ll), y, u


def _rotation_translation_deltas(cfg: BaselineMCICALiaoConfig, rng: np.random.Generator) -> np.ndarray:
    rows: list[np.ndarray] = []
    grid = tuple(float(x) for x in cfg.rotation_grid_deg)
    for rx, ry, rz in product(grid, grid, grid):
        base = np.array([0.0, 0.0, 0.0, rx, ry, rz], dtype=np.float32)
        rows.append(base)
        for _ in range(int(max(0, cfg.translations_per_rotation))):
            t = rng.uniform(-float(cfg.translation_abs_max), float(cfg.translation_abs_max), size=3).astype(np.float32)
            rows.append(np.concatenate([t, base[3:]], axis=0).astype(np.float32))
    if cfg.include_identity:
        rows.append(np.zeros(6, dtype=np.float32))
    arr = np.unique(np.round(np.asarray(rows, dtype=np.float32), 6), axis=0).astype(np.float32)
    return arr


def _source_and_coarse(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    cfg: BaselineMCICALiaoConfig,
) -> tuple[np.ndarray, np.ndarray, str, Dict]:
    mode = str(cfg.basis_source).strip().lower()
    ref_mean = np.mean(reference_volumes, axis=0).astype(np.float32)
    if mode == "reference_mean":
        return ref_mean, np.zeros(6, dtype=np.float32), "reference_mean", {"coarse_displacement": 0.0}
    if mode == "corrupted_target":
        return np.asarray(corrupted_volume, dtype=np.float32), np.zeros(6, dtype=np.float32), "corrupted_target", {"coarse_displacement": 0.0}
    coarse, coarse_disp = _estimate_principal_axes_rigid(
        moving=np.asarray(corrupted_volume, dtype=np.float32),
        fixed=ref_mean,
        max_voxels=6000,
        seed=17,
    )
    return np.asarray(corrupted_volume, dtype=np.float32), coarse.astype(np.float32), "gross_aligned_target", {"coarse_displacement": float(coarse_disp)}


def build_liao_dense_pca_basis(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    rng: np.random.Generator,
    cfg: BaselineMCICALiaoConfig | None = None,
    mask_or_idx: np.ndarray | None = None,
    true_inverse_params: np.ndarray | None = None,
) -> Dict:
    cfg = cfg or BaselineMCICALiaoConfig()
    source, coarse, source_name, source_meta = _source_and_coarse(corrupted_volume, reference_volumes, cfg)
    deltas = _rotation_translation_deltas(cfg, rng)
    params: list[np.ndarray] = []
    direction = str(cfg.basis_transform_direction).strip().lower()
    for d in deltas:
        if source_name == "reference_mean":
            p = d.astype(np.float32)
        else:
            p = compose_params(base=coarse, delta=d, volume_shape=corrupted_volume.shape).astype(np.float32)
        if direction == "inverse":
            p = invert_params_exact(p, corrupted_volume.shape).astype(np.float32)
        elif direction == "forward":
            p = (-p).astype(np.float32)
        params.append(p)
    if bool(cfg.include_oracle_candidate) and true_inverse_params is not None:
        params.append(np.asarray(true_inverse_params, dtype=np.float32).reshape(6))
    p_arr = np.unique(np.round(np.asarray(params, dtype=np.float32), 6), axis=0).astype(np.float32)

    full_rows = []
    for p in p_arr:
        full_rows.append(apply_transform_from_array(source, p, order=int(cfg.interpolation_order)).reshape(-1))
    pool_matrix = np.stack(full_rows, axis=0).astype(np.float32)
    n_pool, n_vox = pool_matrix.shape
    pca_idx = _select_voxels(mask_or_idx, n_vox, int(cfg.pca_max_voxels), rng, int(cfg.pca_seed))
    pool_sub = pool_matrix[:, pca_idx].astype(np.float64)
    mean_full = np.mean(pool_matrix, axis=0).astype(np.float32)
    mean_sub = np.mean(pool_sub, axis=0)
    centered_sub = pool_sub - mean_sub[None, :]
    centered_full = pool_matrix.astype(np.float64) - mean_full.astype(np.float64)[None, :]

    u, s, vt = np.linalg.svd(centered_sub, full_matrices=False)
    eigvals = np.maximum(s * s, 0.0)
    total = float(np.sum(eigvals))
    if total <= 1e-12:
        variance_ratio = np.zeros_like(eigvals, dtype=np.float64)
    else:
        variance_ratio = eigvals / total
    cumulative = np.cumsum(variance_ratio)
    if int(cfg.pca_fixed_components) > 0:
        k = int(cfg.pca_fixed_components)
    else:
        k = int(np.searchsorted(cumulative, float(cfg.pca_variance_threshold), side="left") + 1)
    k = int(max(int(cfg.pca_min_components), min(int(cfg.pca_max_components), k, u.shape[1])))
    k = int(max(1, min(k, u.shape[1])))

    denom = np.maximum(s[:k], 1e-8)
    components_unit_full = ((u[:, :k].T @ centered_full) / denom[:, None]).astype(np.float64)
    components_unit_sub = components_unit_full[:, pca_idx]
    if str(cfg.pca_component_scaling).strip().lower() == "singular_std":
        scale = (s[:k] / np.sqrt(max(n_pool - 1, 1))).astype(np.float64)
        components_full = (components_unit_full * scale[:, None]).astype(np.float32)
        components_sub = (components_unit_sub * scale[:, None]).astype(np.float32)
    else:
        scale = np.ones(k, dtype=np.float64)
        components_full = components_unit_full.astype(np.float32)
        components_sub = components_unit_sub.astype(np.float32)

    basis_params_for_components = np.zeros((k, 6), dtype=np.float32)
    return {
        "pool_params": p_arr.astype(np.float32),
        "pool_matrix": pool_matrix.astype(np.float32),
        "mean_pool": mean_full.astype(np.float32),
        "components": components_full.astype(np.float32),
        "components_sub": components_sub.astype(np.float32),
        "pca_idx": pca_idx.astype(np.int64),
        "basis_params": basis_params_for_components,
        "singular_values": s.astype(np.float32),
        "component_scale": scale.astype(np.float32),
        "pca_variance_ratio": variance_ratio.astype(np.float32),
        "pca_variance_explained": float(cumulative[k - 1]) if cumulative.size else 0.0,
        "n_pool": int(n_pool),
        "n_pca_components": int(k),
        "basis_source": source_name,
        "basis_transform_direction": direction,
        **source_meta,
    }


def _prepare_scaled_objective(
    components_sub: np.ndarray,
    mean_sub: np.ndarray,
    refs_sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    b = np.asarray(components_sub, dtype=np.float64)
    mean = np.asarray(mean_sub, dtype=np.float64).reshape(-1)
    r = np.asarray(refs_sub, dtype=np.float64)
    ref_mean = np.mean(r, axis=0)
    target_delta = ref_mean - mean
    scale = float(np.std(r))
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    return b / scale, (r - mean[None, :]) / scale, target_delta / scale, scale


def _init_p_lms(b_scaled: np.ndarray, target_delta_scaled: np.ndarray, cfg: BaselineMCICALiaoConfig) -> np.ndarray:
    n_basis = int(b_scaled.shape[0])
    if not bool(cfg.use_reference_lms_init):
        out = np.zeros(n_basis, dtype=np.float64)
        out[0] = 1.0
        return project_liao_weights(out, cfg.p_constraint).astype(np.float64)
    try:
        p0, *_ = np.linalg.lstsq(b_scaled.T, np.asarray(target_delta_scaled, dtype=np.float64), rcond=1e-5)
    except Exception:
        p0 = np.zeros(n_basis, dtype=np.float64)
        p0[0] = 1.0
    if not np.all(np.isfinite(p0)) or _safe_norm(p0) <= 1e-10:
        p0 = np.zeros(n_basis, dtype=np.float64)
        p0[0] = 1.0
    return project_liao_weights(p0, cfg.p_constraint).astype(np.float64)


def _optimize_liao_joint(
    components_sub: np.ndarray,
    mean_sub: np.ndarray,
    refs_sub: np.ndarray,
    rng: np.random.Generator,
    cfg: BaselineMCICALiaoConfig,
) -> tuple[np.ndarray, float, np.ndarray, float, list[float]]:
    b_scaled, r_scaled, target_delta_scaled, _ = _prepare_scaled_objective(components_sub, mean_sub, refs_sub)
    n_basis, n_vox = b_scaled.shape
    n_ref = r_scaled.shape[0]
    n_obs = n_ref + 1
    p = _init_p_lms(b_scaled, target_delta_scaled, cfg)
    w = np.eye(n_obs, dtype=np.float64)
    lam = 0.0
    x_full = np.vstack([p @ b_scaled, r_scaled])
    best_score, _, _ = _joint_objective(w, x_full)
    best_p = p.copy()
    best_w = w.copy()
    trace: list[float] = [float(best_score)]
    all_idx = np.arange(n_vox, dtype=np.int64)
    bsz = int(max(16, min(int(cfg.joint_batch_voxels), n_vox)))
    steps = int(max(1, cfg.joint_steps))
    eval_every = int(max(1, cfg.joint_eval_every))
    unit_constraint = str(cfg.p_constraint).strip().lower().startswith("unit_l2")

    for step in range(steps):
        if bsz < n_vox:
            batch = np.sort(rng.choice(all_idx, size=bsz, replace=False))
        else:
            batch = all_idx
        bb = b_scaled[:, batch]
        rr = r_scaled[:, batch]
        x = np.vstack([p @ bb, rr])
        _, y, u = _joint_objective(w, x)
        xi = 1.0 - 2.0 * y
        g_w = (np.eye(n_obs, dtype=np.float64) + (xi @ u.T) / float(x.shape[1])) @ w
        w = w + float(cfg.joint_lr_w) * g_w
        w = _stabilize_square_matrix(w, float(cfg.joint_w_singular_min), float(cfg.joint_w_singular_max))
        w1 = w[:, 0]
        grad_x1 = w1 @ xi
        grad_p = (bb @ grad_x1) / float(x.shape[1])
        if unit_constraint:
            grad_p = grad_p - 2.0 * float(lam) * p
        p = p + float(cfg.joint_lr_p) * grad_p
        p = project_liao_weights(p, cfg.p_constraint).astype(np.float64)
        if unit_constraint:
            lam = float(lam + float(cfg.joint_lr_lambda) * (float(np.dot(p, p)) - 1.0))
        if (not np.all(np.isfinite(p))) or (not np.all(np.isfinite(w))) or (not np.isfinite(lam)):
            p = best_p.copy()
            w = best_w.copy()
            lam = 0.0
            continue
        if (step % eval_every == 0) or (step == steps - 1):
            x_full = np.vstack([p @ b_scaled, r_scaled])
            cur_score, _, _ = _joint_objective(w, x_full)
            trace.append(float(cur_score))
            if cur_score > best_score:
                best_score = float(cur_score)
                best_p = p.copy()
                best_w = w.copy()
    best_p = project_liao_weights(best_p, cfg.p_constraint).astype(np.float64)
    x_full = np.vstack([best_p @ b_scaled, r_scaled])
    best_score, _, _ = _joint_objective(best_w, x_full)
    if trace:
        trace[-1] = float(best_score)
    return best_p.astype(np.float32), float(best_score), best_w.astype(np.float32), float(lam), trace


def solve_liao_lms_to_target(
    pca_basis: Dict,
    target_volume: np.ndarray,
    mask_or_idx: np.ndarray | None = None,
    constraint: str = "unit_l2",
) -> Dict:
    mean_pool = np.asarray(pca_basis["mean_pool"], dtype=np.float32).reshape(-1)
    components = np.asarray(pca_basis["components"], dtype=np.float32)
    idx = _select_voxels(mask_or_idx, mean_pool.size, 0, np.random.default_rng(0), 0)
    target = np.asarray(target_volume, dtype=np.float32).reshape(-1)
    b = components[:, idx].astype(np.float64)
    y = (target[idx] - mean_pool[idx]).astype(np.float64)
    try:
        p, *_ = np.linalg.lstsq(b.T, y, rcond=1e-5)
    except Exception:
        p = np.zeros(components.shape[0], dtype=np.float64)
        p[0] = 1.0
    p = project_liao_weights(p, constraint)
    recon = (mean_pool + np.asarray(p, dtype=np.float32) @ components).reshape(target_volume.shape).astype(np.float32)
    return {"corrected_volume": recon, "p_hat": p.astype(np.float32), "objective": float(np.mean((recon.reshape(-1)[idx] - target[idx]) ** 2))}


def run_baseline_mcica_liao(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    mask_or_idx: np.ndarray | None,
    rng: np.random.Generator,
    cfg: BaselineMCICALiaoConfig | None = None,
    true_inverse_params: np.ndarray | None = None,
) -> Dict:
    cfg = cfg or BaselineMCICALiaoConfig()
    n_vox = int(np.prod(corrupted_volume.shape))
    pca = build_liao_dense_pca_basis(
        corrupted_volume=corrupted_volume,
        reference_volumes=reference_volumes,
        rng=rng,
        cfg=cfg,
        mask_or_idx=mask_or_idx,
        true_inverse_params=true_inverse_params,
    )
    obj_idx = _select_voxels(mask_or_idx, n_vox, int(cfg.objective_voxels), rng, int(cfg.pca_seed) + 101)
    refs_flat = reference_volumes.reshape(reference_volumes.shape[0], -1).astype(np.float32)
    mean_pool = np.asarray(pca["mean_pool"], dtype=np.float32)
    components = np.asarray(pca["components"], dtype=np.float32)
    mean_sub = mean_pool[obj_idx]
    comps_sub = components[:, obj_idx]
    refs_sub = refs_flat[:, obj_idx]
    p_hat, best_score, w_hat, lam_hat, trace = _optimize_liao_joint(
        components_sub=comps_sub,
        mean_sub=mean_sub,
        refs_sub=refs_sub,
        rng=rng,
        cfg=cfg,
    )
    corrected = (mean_pool + p_hat @ components).reshape(corrupted_volume.shape).astype(np.float32)
    rescale_gain = 1.0
    rescale_offset = 0.0
    mode = str(cfg.rescale_mode).strip().lower()
    if mode and mode != "off":
        if mode == "reference_mean_std":
            corrected, rescale_gain, rescale_offset = _linear_rescale(corrected, np.mean(reference_volumes, axis=0), None, robust=False)
        elif mode == "robust_linear":
            corrected, rescale_gain, rescale_offset = _linear_rescale(corrected, corrupted_volume, mask_or_idx if np.asarray(mask_or_idx).dtype == bool else None, robust=True)
        else:
            corrected, rescale_gain, rescale_offset = _linear_rescale(corrected, corrupted_volume, None, robust=False)
        rescale_gain = float(np.clip(rescale_gain, float(cfg.rescale_gain_min), float(cfg.rescale_gain_max)))

    abs_p = np.abs(np.asarray(p_hat, dtype=np.float64))
    effective_basis_count = int(np.count_nonzero(abs_p > 0.01 * (float(np.max(abs_p)) + 1e-12)))
    step_best = int(np.argmax(trace)) if trace else 0
    pool_matrix = np.asarray(pca["pool_matrix"], dtype=np.float32)
    pool_params = np.asarray(pca["pool_params"], dtype=np.float32)
    corr_flat = corrected.reshape(-1)
    pool_scores = np.asarray([_safe_ncc(row[obj_idx], corr_flat[obj_idx]) for row in pool_matrix], dtype=np.float64)
    best_pool_idx = int(np.nanargmax(pool_scores)) if pool_scores.size else 0
    est_params = pool_params[best_pool_idx].astype(np.float32) if pool_params.size else np.zeros(6, dtype=np.float32)
    meta: Dict[str, object] = {
        "basis_mode": str(cfg.basis_mode),
        "n_pool": int(pca["n_pool"]),
        "n_pca_components": int(pca["n_pca_components"]),
        "pca_variance_explained": float(pca["pca_variance_explained"]),
        "pca_variance_threshold": float(cfg.pca_variance_threshold),
        "pca_component_scaling": str(cfg.pca_component_scaling),
        "p_constraint": str(cfg.p_constraint),
        "basis_source": str(pca["basis_source"]),
        "basis_transform_direction": str(pca["basis_transform_direction"]),
        "objective_initial": float(trace[0]) if trace else float(best_score),
        "objective_final": float(trace[-1]) if trace else float(best_score),
        "objective_best": float(np.max(trace)) if trace else float(best_score),
        "objective_trace_len": int(len(trace)),
        "step_of_best": int(step_best),
        "lambda_final": float(lam_hat),
        "p_entropy": _weight_entropy(p_hat),
        "p_l2_norm": float(np.linalg.norm(p_hat)),
        "p_sum": float(np.sum(p_hat)),
        "p_min": float(np.min(p_hat)) if p_hat.size else 0.0,
        "p_max": float(np.max(p_hat)) if p_hat.size else 0.0,
        "effective_basis_count": int(effective_basis_count),
        "rescale_mode": str(cfg.rescale_mode),
        "rescale_gain": float(rescale_gain),
        "rescale_offset": float(rescale_offset),
        "include_oracle_candidate": bool(cfg.include_oracle_candidate),
        "estimated_params_source": "nearest_raw_pool_candidate_to_pca_reconstruction",
        "estimated_params_pool_ncc": float(pool_scores[best_pool_idx]) if pool_scores.size else None,
        "objective_voxels_used": int(obj_idx.size),
        "pca_voxels_used": int(np.asarray(pca["pca_idx"]).size),
        "coarse_displacement": float(pca.get("coarse_displacement", 0.0)),
        "objective_trace": [float(x) for x in trace] if bool(cfg.keep_objective_trace) else [],
        "w_shape_0": int(w_hat.shape[0]),
        "w_shape_1": int(w_hat.shape[1]),
        "diagnostic_notes": "; ".join(str(x) for x in cfg.diagnostic_notes),
    }
    return {
        "method": str(cfg.method_name),
        "corrected_volume": corrected.astype(np.float32),
        "p_hat": p_hat.astype(np.float32),
        "basis_params": np.asarray(pca["basis_params"], dtype=np.float32),
        "pool_params": pool_params,
        "estimated_params": est_params,
        "objective": float(best_score),
        "n_basis": int(pca["n_pca_components"]),
        "optimization_meta": meta,
        "reconstruction_meta": {
            "mode": "pca_eigenimage_reconstruction",
            "basis_source": str(pca["basis_source"]),
            "basis_transform_direction": str(pca["basis_transform_direction"]),
            "rescale_mode": str(cfg.rescale_mode),
        },
    }
