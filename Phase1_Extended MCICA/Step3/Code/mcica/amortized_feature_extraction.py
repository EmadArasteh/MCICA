from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA


@dataclass
class FeatureConfig:
    stride: int = 4
    include_spatial: bool = True
    include_pca: bool = True
    pca_components: int = 5
    histogram_bins: int = 32


class FeatureNormalizer:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, features: list[np.ndarray]) -> "FeatureNormalizer":
        x = np.stack([np.asarray(f, dtype=np.float32).reshape(-1) for f in features], axis=0)
        self.mean_ = x.mean(axis=0).astype(np.float32)
        self.std_ = (x.std(axis=0) + 1e-6).astype(np.float32)
        return self

    def transform(self, feature: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureNormalizer must be fitted before transform.")
        f = np.asarray(feature, dtype=np.float32).reshape(-1)
        return ((f - self.mean_) / self.std_).astype(np.float32)


def _down(vol: np.ndarray, stride: int) -> np.ndarray:
    s = max(1, int(stride))
    return np.asarray(vol, dtype=np.float32)[::s, ::s, ::s].reshape(-1)


def _safe_stats(refs: np.ndarray) -> list[np.ndarray]:
    r = np.asarray(refs, dtype=np.float32)
    mean = np.mean(r, axis=0)
    std = np.std(r, axis=0)
    median = np.median(r, axis=0)
    q10, q25, q75, q90 = np.percentile(r, [10, 25, 75, 90], axis=0)
    mad = np.median(np.abs(r - median[None, ...]), axis=0)
    iqr = q75 - q25
    cv = std / (np.abs(mean) + 1e-6)
    return [mean, std, std * std, median, q10, q25, q75, q90, mad, iqr, cv]


def expanded_feature(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    mask: np.ndarray | None = None,
    cfg: FeatureConfig | None = None,
) -> tuple[np.ndarray, Dict[str, int | float]]:
    cfg = cfg or FeatureConfig()
    refs = np.asarray(reference_volumes, dtype=np.float32)
    corr = np.asarray(corrupted_volume, dtype=np.float32)
    stride = int(cfg.stride)
    parts: list[np.ndarray] = []
    n_corr = 0
    n_ref = 0

    c0 = _down(corr, stride)
    parts.append(c0)
    n_corr += int(c0.size)

    for stat in _safe_stats(refs):
        d = _down(stat, stride)
        parts.append(d)
        n_ref += int(d.size)

    ref_mean = np.mean(refs, axis=0)
    ref_std = np.std(refs, axis=0)
    if cfg.include_spatial:
        spatial = [
            ndimage.gaussian_gradient_magnitude(ref_mean, sigma=1.0),
            ndimage.laplace(ref_mean),
            ndimage.uniform_filter(ref_mean, size=3),
            ndimage.uniform_filter(ref_std, size=3),
            ndimage.uniform_filter(ref_mean, size=5),
            ndimage.uniform_filter(ref_std, size=5),
        ]
        for arr in spatial:
            d = _down(arr, stride)
            parts.append(d)
            n_ref += int(d.size)

    if cfg.include_pca and refs.shape[0] >= 2:
        flat = refs.reshape(refs.shape[0], -1)
        n_comp = int(max(1, min(cfg.pca_components, refs.shape[0], flat.shape[1])))
        try:
            pca = PCA(n_components=n_comp, random_state=0)
            pcs = pca.fit_transform(flat.T).T.reshape(n_comp, *refs.shape[1:])
            for pc in pcs:
                d = _down(pc, stride)
                parts.append(d)
                n_ref += int(d.size)
            parts.append(np.asarray(pca.explained_variance_ratio_, dtype=np.float32))
            n_ref += int(n_comp)
        except Exception:
            pass

    mm = np.asarray(mask, dtype=bool) if mask is not None else np.isfinite(corr)
    bins = int(max(4, cfg.histogram_bins))
    for arr in [corr, ref_mean, ref_std]:
        vals = np.asarray(arr, dtype=np.float32)[mm]
        if vals.size == 0:
            hist = np.zeros(bins, dtype=np.float32)
        else:
            hist, _ = np.histogram(vals, bins=bins, density=True)
            hist = hist.astype(np.float32)
        parts.append(hist)
        n_ref += int(hist.size)

    feat = np.concatenate([p.reshape(-1).astype(np.float32) for p in parts], axis=0)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    meta = {
        "feature_dim": int(feat.size),
        "corrupted_feature_dim": int(n_corr),
        "reference_feature_dim": int(n_ref),
        "reference_to_corrupted_ratio": float(n_ref / max(n_corr, 1)),
    }
    return feat, meta
