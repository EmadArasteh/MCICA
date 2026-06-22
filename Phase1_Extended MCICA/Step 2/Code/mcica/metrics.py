from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def _mask_values(a: np.ndarray, mask: np.ndarray | None, strict: bool = False) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float32)
    if mask is None:
        if strict:
            raise ValueError("A brain mask is required when strict=True.")
        return arr.reshape(-1)
    mm = np.asarray(mask, dtype=bool)
    if mm.shape != arr.shape:
        raise ValueError(f"Mask shape {mm.shape} does not match volume shape {arr.shape}.")
    if int(np.count_nonzero(mm)) == 0:
        raise ValueError("Mask contains no voxels.")
    return arr[mm].reshape(-1)


def mse(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None, strict: bool = False) -> float:
    aa = _mask_values(a, mask, strict=strict)
    bb = _mask_values(b, mask, strict=strict)
    d = aa - bb
    return float(np.mean(d * d))


def psnr(
    a: np.ndarray,
    b: np.ndarray,
    data_range: float | None = None,
    mask: np.ndarray | None = None,
    strict: bool = False,
) -> float:
    m = mse(a, b, mask=mask, strict=strict)
    if m <= 1e-12:
        return 99.0
    if data_range is None:
        aa = _mask_values(a, mask, strict=strict)
        bb = _mask_values(b, mask, strict=strict)
        mx = max(float(np.max(aa)), float(np.max(bb)))
        mn = min(float(np.min(aa)), float(np.min(bb)))
        data_range = max(mx - mn, 1e-6)
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(m))


def ssim_3d(
    a: np.ndarray,
    b: np.ndarray,
    sigma: float = 1.2,
    mask: np.ndarray | None = None,
    strict: bool = False,
) -> float:
    """Compute a simple 3D SSIM approximation using local Gaussian statistics."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Input shapes differ: {a.shape} vs {b.shape}")

    if mask is not None:
        vals_a = _mask_values(a, mask, strict=strict)
        vals_b = _mask_values(b, mask, strict=strict)
        dr = max(float(np.max(vals_a) - np.min(vals_a)), float(np.max(vals_b) - np.min(vals_b)), 1e-6)
    else:
        if strict:
            raise ValueError("A brain mask is required when strict=True.")
        dr = max(float(np.max(a) - np.min(a)), float(np.max(b) - np.min(b)), 1e-6)

    c1 = (0.01 * dr) ** 2
    c2 = (0.03 * dr) ** 2

    mu_a = gaussian_filter(a, sigma=sigma)
    mu_b = gaussian_filter(b, sigma=sigma)

    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = gaussian_filter(a * a, sigma=sigma) - mu_a2
    sigma_b2 = gaussian_filter(b * b, sigma=sigma) - mu_b2
    sigma_ab = gaussian_filter(a * b, sigma=sigma) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)

    ssim_map = num / (den + 1e-12)
    if mask is None:
        return float(np.mean(ssim_map))
    return float(np.mean(ssim_map[np.asarray(mask, dtype=bool)]))
