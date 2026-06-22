from __future__ import annotations

from typing import Dict

import numpy as np

from .activation_metrics import centroid


def activation_mass_trajectory(
    recovered_4d: np.ndarray,
    activation_4d: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
) -> Dict[str, float]:
    rec = np.asarray(recovered_4d, dtype=np.float32)
    tru = np.asarray(activation_4d, dtype=np.float32)
    mm = np.asarray(mask, dtype=bool)
    cl = np.asarray(cluster_mask, dtype=bool) & mm
    mass_err = []
    centroid_err = []
    for t in range(rec.shape[0]):
        true_mass_raw = float(np.sum(tru[t][cl]))
        if abs(true_mass_raw) < 1e-6:
            continue
        true_mass = true_mass_raw
        rec_mass = float(np.sum(rec[t][cl]))
        mass_err.append(abs(rec_mass - true_mass) / abs(true_mass))
        c_t = centroid(np.maximum(tru[t], 0.0) * cl)
        c_r = centroid(np.maximum(rec[t], 0.0) * cl)
        if np.all(np.isfinite(c_t)) and np.all(np.isfinite(c_r)):
            centroid_err.append(float(np.linalg.norm(c_t - c_r)))
    return {
        "mass_relative_error_mean": float(np.mean(mass_err)) if mass_err else float("nan"),
        "mass_relative_error_max": float(np.max(mass_err)) if mass_err else float("nan"),
        "centroid_trajectory_error_mean": float(np.mean(centroid_err)) if centroid_err else float("nan"),
    }
