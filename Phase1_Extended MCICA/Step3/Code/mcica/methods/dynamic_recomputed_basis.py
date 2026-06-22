from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import numpy as np
from ..transforms import apply_transform_from_array


@dataclass
class DynamicRecomputedBasisConfig:
    basis_size: int = 64
    pass_count: int = 1
    local_translation_range: float = 0.35
    local_rotation_range: float = 0.7
    mse_weight: float = 1.0
    ncc_weight: float = 0.05
    entropy_weight: float = 0.0
    smooth_weight: float = 0.0
    activation_weight: float = 0.0
    mi_prefilter_keep: int = 0
    mi_bins: int = 48
    maxiter: int = 80
    reconstruction_order: int = 3
    active_weight_threshold: float = 0.01
    second_pass_improvement_tol: float = 1e-6
    method_name: str = "drb_mse_ncc"
    not_deployable: bool = False
    basis_mode: str = "legacy"  # legacy | liao_dense_pca_seed_diagnostic | oracle_included_diagnostic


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


def _mutual_information_fixed_bins(a: np.ndarray, b: np.ndarray, bins: int = 48) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    ok = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[ok]
    bb = bb[ok]
    if aa.size < 3:
        return 0.0
    hist, _, _ = np.histogram2d(aa, bb, bins=int(max(8, bins)))
    total = float(np.sum(hist))
    if total <= 0.0:
        return 0.0
    pxy = hist / total
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    nz = pxy > 0.0
    denom = px[:, None] * py[None, :]
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.maximum(denom[nz], 1e-12))))


def _entropy(p: np.ndarray) -> float:
    pp = np.asarray(p, dtype=np.float64).reshape(-1)
    pp = np.clip(pp, 1e-12, 1.0)
    pp = pp / (float(np.sum(pp)) + 1e-12)
    return float(-np.sum(pp * np.log(pp)))


def weight_entropy(p: np.ndarray) -> float:
    return _entropy(p)


def _rng_from_seed(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(0 if seed is None else int(seed))


def build_local_transform_cloud(
    seed_params: np.ndarray,
    cfg: DynamicRecomputedBasisConfig,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    rr = _rng_from_seed(rng)
    n = int(max(1, cfg.basis_size))
    seed = np.asarray(seed_params, dtype=np.float32).reshape(6)
    cloud = np.zeros((n, 6), dtype=np.float32)
    cloud[0] = seed
    if n == 1:
        return cloud

    half_t = float(max(1e-6, cfg.local_translation_range))
    half_r = float(max(1e-6, cfg.local_rotation_range))
    n_axis = min(n - 1, 12)
    axis = []
    for dim in range(6):
        for sign in (-1.0, 1.0):
            delta = np.zeros(6, dtype=np.float32)
            delta[dim] = sign * (half_t if dim < 3 else half_r)
            axis.append(seed + delta)
            if len(axis) >= n_axis:
                break
        if len(axis) >= n_axis:
            break
    if axis:
        cloud[1 : 1 + len(axis)] = np.asarray(axis, dtype=np.float32)

    start = 1 + len(axis)
    if start < n:
        noise = rr.normal(0.0, 1.0, size=(n - start, 6)).astype(np.float32)
        scale = np.array([half_t, half_t, half_t, half_r, half_r, half_r], dtype=np.float32)
        noise = np.clip(noise * scale[None, :] * 0.55, -scale[None, :], scale[None, :])
        cloud[start:] = seed[None, :] + noise
    return np.unique(np.round(cloud, 5), axis=0).astype(np.float32)


def _basis_masked(
    corrupted_volume: np.ndarray,
    params: np.ndarray,
    mask: np.ndarray,
    order: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    mm = np.asarray(mask, dtype=bool)
    masked_rows: list[np.ndarray] = []
    full_rows: list[np.ndarray] = []
    for theta in np.asarray(params, dtype=np.float32):
        vol = apply_transform_from_array(corrupted_volume, theta, order=int(order)).astype(np.float32)
        full_rows.append(vol)
        masked_rows.append(vol[mm].astype(np.float32))
    return np.stack(masked_rows, axis=0).astype(np.float32), full_rows


def _candidate_scores(
    basis_masked: np.ndarray,
    ref_mean_masked: np.ndarray,
    reference_masked: np.ndarray,
    bins: int,
) -> np.ndarray:
    scores = np.zeros(int(basis_masked.shape[0]), dtype=np.float64)
    for i in range(basis_masked.shape[0]):
        b = basis_masked[i]
        mi_mean = _mutual_information_fixed_bins(b, ref_mean_masked, bins=bins)
        ncc_mean = _safe_ncc(b, ref_mean_masked)
        if reference_masked.ndim == 2 and reference_masked.shape[0] > 0:
            ncc_refs = float(np.mean([_safe_ncc(b, reference_masked[k]) for k in range(reference_masked.shape[0])]))
        else:
            ncc_refs = 0.0
        scores[i] = mi_mean + ncc_mean + 0.25 * ncc_refs
    return scores


def _optimize_weights(
    basis_masked: np.ndarray,
    basis_params: np.ndarray,
    ref_mean_masked: np.ndarray,
    cfg: DynamicRecomputedBasisConfig,
    activation_basis_masked: np.ndarray | None,
    activation_anchor_masked: np.ndarray | None,
) -> tuple[np.ndarray, float, bool, str, int]:
    n_basis = int(basis_masked.shape[0])
    ref = np.asarray(ref_mean_masked, dtype=np.float64).reshape(-1)
    bmat = np.asarray(basis_masked, dtype=np.float64)
    ref_var = max(float(np.var(ref)), 1e-8)

    ncc_scores = np.array([_safe_ncc(bmat[i], ref) for i in range(n_basis)], dtype=np.float64)
    logits = np.nan_to_num(ncc_scores * 3.0, nan=0.0, posinf=0.0, neginf=0.0)
    logits = logits - float(np.max(logits))
    p0 = np.exp(logits)
    p0 = p0 / (float(np.sum(p0)) + 1e-12)
    if not np.all(np.isfinite(p0)) or float(np.sum(p0)) <= 0.0:
        p0 = np.ones(n_basis, dtype=np.float64) / float(n_basis)

    def objective(p: np.ndarray) -> float:
        pp = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
        pp = pp / (float(np.sum(pp)) + 1e-12)
        recon = pp @ bmat
        diff = recon - ref
        value = float(cfg.mse_weight) * float(np.mean(diff * diff)) / ref_var
        if float(cfg.ncc_weight) != 0.0:
            value -= float(cfg.ncc_weight) * _safe_ncc(recon, ref)
        if float(cfg.entropy_weight) != 0.0:
            value += float(cfg.entropy_weight) * _entropy(pp)
        if float(cfg.smooth_weight) != 0.0:
            theta_eff = pp @ np.asarray(basis_params, dtype=np.float64)
            d = np.asarray(basis_params, dtype=np.float64) - theta_eff[None, :]
            value += float(cfg.smooth_weight) * float(np.sum(pp * np.sum(d * d, axis=1)))
        if (
            float(cfg.activation_weight) != 0.0
            and activation_basis_masked is not None
            and activation_anchor_masked is not None
            and activation_basis_masked.size > 0
        ):
            act_recon = pp @ np.asarray(activation_basis_masked, dtype=np.float64)
            value -= float(cfg.activation_weight) * _safe_ncc(act_recon, activation_anchor_masked)
        return float(value)

    def project_simplex(v: np.ndarray) -> np.ndarray:
        vv = np.asarray(v, dtype=np.float64).reshape(-1)
        if vv.size == 1:
            return np.ones_like(vv)
        u = np.sort(vv)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, vv.size + 1)
        cond = u - cssv / ind > 0
        if not np.any(cond):
            return np.ones_like(vv) / float(vv.size)
        rho = int(ind[cond][-1])
        theta = float(cssv[cond][-1] / rho)
        w = np.maximum(vv - theta, 0.0)
        return w / (float(np.sum(w)) + 1e-12)

    p = project_simplex(p0)
    lr = 0.35
    nit = int(max(1, cfg.maxiter))
    ref_centered_norm = np.linalg.norm(ref - np.mean(ref)) + 1e-12
    for _ in range(nit):
        recon = p @ bmat
        diff = recon - ref
        grad = (2.0 * float(cfg.mse_weight) / (ref_var * max(1, ref.size))) * (bmat @ diff)
        if float(cfg.ncc_weight) != 0.0:
            rc = recon - float(np.mean(recon))
            bc = bmat - np.mean(bmat, axis=1, keepdims=True)
            denom = (np.linalg.norm(rc) * ref_centered_norm) + 1e-12
            grad -= float(cfg.ncc_weight) * (bc @ (ref - np.mean(ref))) / denom
        if float(cfg.entropy_weight) != 0.0:
            grad += float(cfg.entropy_weight) * (-(np.log(np.clip(p, 1e-12, 1.0)) + 1.0))
        if float(cfg.smooth_weight) != 0.0:
            theta_eff = p @ np.asarray(basis_params, dtype=np.float64)
            d = np.asarray(basis_params, dtype=np.float64) - theta_eff[None, :]
            grad += float(cfg.smooth_weight) * np.sum(d * d, axis=1)
        p_next = project_simplex(p - lr * grad)
        if np.linalg.norm(p_next - p) < 1e-5:
            p = p_next
            break
        p = p_next
        lr *= 0.92
    status = "projected_gradient_simplex"
    success = bool(np.all(np.isfinite(p)))
    p = p / (float(np.sum(p)) + 1e-12)
    return p.astype(np.float32), objective(p), success, status, nit


def _weighted_full_volume(full_rows: list[np.ndarray], p: np.ndarray) -> np.ndarray:
    out = np.zeros_like(full_rows[0], dtype=np.float32)
    pp = np.asarray(p, dtype=np.float32).reshape(-1)
    for w, vol in zip(pp, full_rows):
        if float(w) != 0.0:
            out += float(w) * np.asarray(vol, dtype=np.float32)
    return out.astype(np.float32)


def run_dynamic_recomputed_basis_mcica(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    seed_params: np.ndarray,
    mask: np.ndarray,
    cfg: DynamicRecomputedBasisConfig | None = None,
    rng: int | np.random.Generator | None = None,
    activation_mask: np.ndarray | None = None,
    activation_anchor_volume: np.ndarray | None = None,
) -> Dict:
    cfg = cfg or DynamicRecomputedBasisConfig()
    rr = _rng_from_seed(rng)
    t0 = time.time()
    mm = np.asarray(mask, dtype=bool)
    ref_mean = np.mean(np.asarray(reference_volumes, dtype=np.float32), axis=0).astype(np.float32)
    ref_mean_masked = ref_mean[mm].astype(np.float32)
    ref_masked = np.asarray(reference_volumes, dtype=np.float32).reshape(reference_volumes.shape[0], -1)[:, mm.reshape(-1)]
    current_seed = np.asarray(seed_params, dtype=np.float32).reshape(6)
    pass_meta: list[dict] = []
    best_payload: dict | None = None
    previous_ref_mse = float("inf")

    n_passes = int(max(1, min(2, cfg.pass_count)))
    for pass_idx in range(n_passes):
        pass_cfg = DynamicRecomputedBasisConfig(**cfg.__dict__)
        if pass_idx == 1:
            pass_cfg.local_translation_range *= 0.5
            pass_cfg.local_rotation_range *= 0.5
        params = build_local_transform_cloud(current_seed, pass_cfg, rr)
        basis_m, full_rows = _basis_masked(corrupted_volume, params, mm, int(cfg.reconstruction_order))
        candidate_scores = _candidate_scores(basis_m, ref_mean_masked, ref_masked, int(cfg.mi_bins))
        prefilter_keep = int(cfg.mi_prefilter_keep)
        prefilter_applied = prefilter_keep > 0 and prefilter_keep < basis_m.shape[0]
        if prefilter_applied:
            keep = np.argsort(candidate_scores)[-prefilter_keep:]
            keep = np.sort(keep)
            params = params[keep]
            basis_m = basis_m[keep]
            candidate_scores = candidate_scores[keep]
            full_rows = [full_rows[int(i)] for i in keep]
        act_basis = None
        act_anchor = None
        if activation_mask is not None and np.any(activation_mask):
            act_mm = np.asarray(activation_mask, dtype=bool) & mm
            if np.any(act_mm):
                act_basis = np.stack([vol[act_mm] for vol in full_rows], axis=0).astype(np.float32)
                anchor = np.asarray(activation_anchor_volume if activation_anchor_volume is not None else corrupted_volume, dtype=np.float32)
                act_anchor = anchor[act_mm].astype(np.float32)

        p, obj, success, status, nit = _optimize_weights(basis_m, params, ref_mean_masked, cfg, act_basis, act_anchor)
        corrected = _weighted_full_volume(full_rows, p)
        theta_eff = (p @ params).astype(np.float32)
        ref_mse = float(np.mean((corrected[mm] - ref_mean_masked) ** 2))
        active = int(np.count_nonzero(p >= float(cfg.active_weight_threshold)))
        meta = {
            "pass": int(pass_idx + 1),
            "basis_size": int(params.shape[0]),
            "prefilter_applied": bool(prefilter_applied),
            "prefilter_keep": int(prefilter_keep if prefilter_applied else params.shape[0]),
            "objective": float(obj),
            "reference_mse": ref_mse,
            "success": bool(success),
            "status": status,
            "nit": int(nit),
            "weight_entropy": float(_entropy(p)),
            "number_active_basis": active,
            "candidate_score_mean": float(np.mean(candidate_scores)) if candidate_scores.size else float("nan"),
            "candidate_score_sd": float(np.std(candidate_scores)) if candidate_scores.size else float("nan"),
            "basis_mode": str(getattr(cfg, "basis_mode", "legacy")),
        }
        pass_meta.append(meta)
        best_payload = {
            "p": p,
            "params": params,
            "corrected": corrected,
            "theta_eff": theta_eff,
            "objective": obj,
            "success": success,
            "status": status,
            "meta": meta,
        }
        if pass_idx == 0 and n_passes > 1 and ref_mse <= previous_ref_mse + float(cfg.second_pass_improvement_tol):
            current_seed = theta_eff
            previous_ref_mse = ref_mse
            continue
        if pass_idx == 0 and n_passes > 1:
            current_seed = theta_eff
            previous_ref_mse = ref_mse
            continue
        previous_ref_mse = ref_mse

    assert best_payload is not None
    p_final = np.asarray(best_payload["p"], dtype=np.float32)
    params_final = np.asarray(best_payload["params"], dtype=np.float32)
    top_idx = np.argsort(p_final)[::-1][: min(8, p_final.size)]
    return {
        "method": str(cfg.method_name),
        "corrected_volume": np.asarray(best_payload["corrected"], dtype=np.float32),
        "estimated_params": np.asarray(best_payload["theta_eff"], dtype=np.float32),
        "p_hat": p_final,
        "basis_params": params_final,
        "objective": -float(best_payload["objective"]),
        "runtime_sec": float(time.time() - t0),
        "n_basis": int(params_final.shape[0]),
        "number_active_basis": int(np.count_nonzero(p_final >= float(cfg.active_weight_threshold))),
        "weight_entropy": float(_entropy(p_final)),
        "top_weights": [
            {
                "rank": int(rank + 1),
                "index": int(i),
                "weight": float(p_final[int(i)]),
                "theta": np.asarray(params_final[int(i)], dtype=float).round(6).tolist(),
            }
            for rank, i in enumerate(top_idx)
        ],
        "optimization_meta": {
            "passes": pass_meta,
            "not_deployable": bool(cfg.not_deployable),
            "activation_aware_label": "activation-aware diagnostic, not deployable" if bool(cfg.not_deployable) else "",
            "config": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in cfg.__dict__.items()},
        },
    }
