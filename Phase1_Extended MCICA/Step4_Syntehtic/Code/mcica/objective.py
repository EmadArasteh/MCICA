from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning


@dataclass
class CEMConfig:
    n_steps: int = 6
    pop_size: int = 12
    n_elite: int = 4
    init_sigma: float = 1.0
    min_sigma: float = 0.04


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _logabsdet_or_gram(m: np.ndarray, eps: float = 1e-8) -> float:
    """Return log|det(M)| for square M, otherwise 0.5*logdet(M M^T)."""
    a = np.asarray(m, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        return -1e9
    if a.shape[0] == a.shape[1]:
        reg = a + eps * np.eye(a.shape[0], dtype=np.float64)
        sign, logdet = np.linalg.slogdet(reg)
        return float(logdet) if sign > 0 else -1e9
    gram = a @ a.T + eps * np.eye(a.shape[0], dtype=np.float64)
    sign, logdet = np.linalg.slogdet(gram)
    if sign <= 0:
        return -1e9
    return 0.5 * float(logdet)


def infomax_logistic_score(
    observations_by_voxel: np.ndarray,
    n_components: int | None = None,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int = 0,
) -> float:
    """Infomax-style score used in MCICA paper and MATLAB metric.

    observations_by_voxel: [n_observations, n_voxels], where rows are time points
    (candidate corrected volume + reference volumes) and columns are voxel samples.
    """
    d = np.asarray(observations_by_voxel, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] < 2 or d.shape[1] < 4:
        return -1e9

    d = d - d.mean(axis=1, keepdims=True)
    n_obs, n_vox = d.shape

    if n_components is None:
        n_comp = min(n_obs, n_vox - 1)
    else:
        n_comp = int(n_components)
    n_comp = int(max(2, min(n_comp, n_obs, n_vox - 1)))

    # sklearn convention: samples x features.
    samples = d.T

    try:
        ica = FastICA(
            n_components=n_comp,
            whiten="unit-variance",
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )
        with warnings.catch_warnings(record=True) as wlog:
            warnings.simplefilter("always", ConvergenceWarning)
            s = ica.fit_transform(samples)
        if any(issubclass(w.category, ConvergenceWarning) for w in wlog):
            raise RuntimeError("FastICA did not converge")
        w = np.asarray(ica.components_, dtype=np.float64)
    except Exception:
        # Fallback to PCA-like proxy if ICA fails to converge.
        x = samples - samples.mean(axis=0, keepdims=True)
        u, sv, _ = np.linalg.svd(x, full_matrices=False)
        s = u[:, :n_comp] * sv[:n_comp][None, :]
        w = np.eye(n_comp, dtype=np.float64)

    # Logistic nonlinearity derivative term from Infomax objective.
    y = sigmoid(s)
    jac_diag = np.clip(y * (1.0 - y), 1e-8, None)
    nonlin_term = float(np.mean(np.sum(np.log(jac_diag), axis=1)))
    linear_term = _logabsdet_or_gram(w)
    return float(linear_term + nonlin_term)


def mcica_entropy_score(x_corr: np.ndarray, r_mat: np.ndarray, n_components: int | None = None) -> float:
    """MCICA-inspired objective H(Y)-H(X).

    x_corr: [n_vox]
    r_mat: [n_ref, n_vox]
    """
    d = np.vstack([x_corr[None, :], r_mat]).astype(np.float64)
    return infomax_logistic_score(
        observations_by_voxel=d,
        n_components=n_components,
        max_iter=300,
        tol=1e-4,
        random_state=0,
    )


def masked_voxel_indices(mask: np.ndarray, max_voxels: int | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    """Return flat brain-mask voxel indices, optionally deterministically subsampled."""
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    idx = np.flatnonzero(mm).astype(np.int64)
    if idx.size == 0:
        raise ValueError("Mask contains no voxels.")
    if max_voxels is None or int(max_voxels) <= 0 or idx.size <= int(max_voxels):
        return idx
    rr = rng or np.random.default_rng(0)
    return np.sort(rr.choice(idx, size=int(max_voxels), replace=False)).astype(np.int64)


def mcica_entropy_score_chunked(
    x_corr: np.ndarray,
    r_mat: np.ndarray,
    n_components: int | None = None,
    chunk_size: int = 8192,
) -> float:
    """Chunk-compatible objective entrypoint.

    The current Infomax surrogate fits ICA/SVD globally, so exact chunking is not
    mathematically separable. This function keeps the public v2 API explicit and
    returns the same value as the full objective; callers can still pass full-mask
    voxel arrays without hidden downsampling.
    """
    del chunk_size
    return mcica_entropy_score(x_corr=x_corr, r_mat=r_mat, n_components=n_components)


def optimize_weights_cem(
    score_fn: Callable[[np.ndarray], float],
    n_basis: int,
    rng: np.random.Generator,
    config: CEMConfig | None = None,
) -> tuple[np.ndarray, float]:
    cfg = config or CEMConfig()
    n_elite = int(max(1, min(cfg.n_elite, cfg.pop_size)))

    mu = np.zeros(n_basis, dtype=np.float64)
    sigma = np.ones(n_basis, dtype=np.float64) * cfg.init_sigma

    best_p = stable_softmax(mu)
    best_score = score_fn(best_p)

    for _ in range(cfg.n_steps):
        logits = mu[None, :] + sigma[None, :] * rng.standard_normal((cfg.pop_size, n_basis))
        p_all = stable_softmax(logits, axis=1)
        scores = np.array([score_fn(p_all[i]) for i in range(cfg.pop_size)], dtype=np.float64)

        elite_idx = np.argsort(scores)[-n_elite:]
        elite = logits[elite_idx]

        mu = elite.mean(axis=0)
        sigma = np.maximum(elite.std(axis=0), cfg.min_sigma)

        step_best_idx = int(np.argmax(scores))
        step_best_score = float(scores[step_best_idx])
        if step_best_score > best_score:
            best_score = step_best_score
            best_p = p_all[step_best_idx]

    return best_p.astype(np.float32), float(best_score)


def optimize_weights_cem_with_trace(
    score_fn: Callable[[np.ndarray], float],
    n_basis: int,
    rng: np.random.Generator,
    config: CEMConfig | None = None,
) -> tuple[np.ndarray, float, list[float], list[float]]:
    """CEM optimizer that also returns objective traces for reporting/debugging."""
    cfg = config or CEMConfig()
    n_elite = int(max(1, min(cfg.n_elite, cfg.pop_size)))

    mu = np.zeros(n_basis, dtype=np.float64)
    sigma = np.ones(n_basis, dtype=np.float64) * cfg.init_sigma

    best_p = stable_softmax(mu)
    best_score = float(score_fn(best_p))
    best_trace: list[float] = [best_score]
    mean_trace: list[float] = [best_score]

    for _ in range(cfg.n_steps):
        logits = mu[None, :] + sigma[None, :] * rng.standard_normal((cfg.pop_size, n_basis))
        p_all = stable_softmax(logits, axis=1)
        scores = np.array([score_fn(p_all[i]) for i in range(cfg.pop_size)], dtype=np.float64)

        elite_idx = np.argsort(scores)[-n_elite:]
        elite = logits[elite_idx]

        mu = elite.mean(axis=0)
        sigma = np.maximum(elite.std(axis=0), cfg.min_sigma)

        step_best_idx = int(np.argmax(scores))
        step_best_score = float(scores[step_best_idx])
        step_mean_score = float(np.mean(scores))
        mean_trace.append(step_mean_score)
        if step_best_score > best_score:
            best_score = step_best_score
            best_p = p_all[step_best_idx]
        best_trace.append(best_score)

    return best_p.astype(np.float32), float(best_score), best_trace, mean_trace


def sample_voxels_for_objective(
    ref_volumes: np.ndarray,
    n_voxels: int,
    rng: np.random.Generator,
    mask: np.ndarray | None = None,
    mode: str = "random_mask_subset",
) -> np.ndarray:
    """Select informative voxels from reference volumes for objective computation."""
    if mask is not None:
        idx = masked_voxel_indices(mask)
        if str(mode).lower() == "full_brain_mask" or int(n_voxels) <= 0 or idx.size <= int(n_voxels):
            return idx
        return np.sort(rng.choice(idx, size=int(n_voxels), replace=False)).astype(np.int64)

    # Use variance mask to avoid mostly-background voxels.
    ref = ref_volumes.reshape(ref_volumes.shape[0], -1)
    v = np.var(ref, axis=0)
    if np.all(v <= 0):
        pool = np.arange(ref.shape[1])
    else:
        thr = np.percentile(v, 60.0)
        pool = np.where(v >= thr)[0]
        if len(pool) < n_voxels:
            pool = np.argsort(v)[-max(n_voxels, len(pool)) :]
    if len(pool) <= n_voxels:
        return pool
    return rng.choice(pool, size=n_voxels, replace=False)
