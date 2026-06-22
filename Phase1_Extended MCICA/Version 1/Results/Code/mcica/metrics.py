from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    return float(np.mean(d * d))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float | None = None) -> float:
    m = mse(a, b)
    if m <= 1e-12:
        return 99.0
    if data_range is None:
        mx = max(float(np.max(a)), float(np.max(b)))
        mn = min(float(np.min(a)), float(np.min(b)))
        data_range = max(mx - mn, 1e-6)
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(m))


def ssim_3d(a: np.ndarray, b: np.ndarray, sigma: float = 1.2) -> float:
    """Compute a simple 3D SSIM approximation using local Gaussian statistics."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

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
    return float(np.mean(ssim_map))
