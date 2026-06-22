from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import numpy as np


def _r2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    yhat = x @ beta
    ss_res = np.sum((y - yhat) ** 2, axis=0)
    yc = y - y.mean(axis=0, keepdims=True)
    ss_tot = np.sum(yc * yc, axis=0) + 1e-8
    return np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0)


def _beta_task(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    x = np.column_stack([h, np.ones(len(h), dtype=np.float64)])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta[0]


def regression_leakage_summary(
    corrected_by_method: Dict[str, np.ndarray],
    activation_4d: np.ndarray,
    h: np.ndarray,
    motion_params: np.ndarray,
    mask: np.ndarray,
    cluster_mask: np.ndarray,
    out_csv: str | Path,
) -> list[dict]:
    mm = np.asarray(mask, dtype=bool).reshape(-1)
    cl = np.asarray(cluster_mask, dtype=bool).reshape(-1) & mm
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    mot = np.asarray(motion_params, dtype=np.float64)
    mot = (mot - mot.mean(axis=0, keepdims=True)) / (mot.std(axis=0, keepdims=True) + 1e-8)
    ones = np.ones((len(h), 1), dtype=np.float64)
    x_a = np.column_stack([h, ones[:, 0]])
    x_m = np.column_stack([mot, ones])
    x_am = np.column_stack([h, mot, ones[:, 0]])

    true_y = np.asarray(activation_4d, dtype=np.float64).reshape(activation_4d.shape[0], -1)[:, mm]
    beta_true = _beta_task(true_y, h)
    true_cluster = cl[mm]
    beta_true_cluster = float(np.mean(beta_true[true_cluster])) if np.any(true_cluster) else float(np.mean(beta_true))

    rows = []
    for method, vol in corrected_by_method.items():
        y = np.asarray(vol, dtype=np.float64).reshape(vol.shape[0], -1)[:, mm]
        r2_a = _r2(y, x_a)
        r2_m = _r2(y, x_m)
        r2_am = _r2(y, x_am)
        beta = _beta_task(y, h)
        unique_task = np.clip(r2_am - r2_m, 0.0, 1.0)
        unique_motion = np.clip(r2_am - r2_a, 0.0, 1.0)
        shared = np.clip(r2_a + r2_m - r2_am, 0.0, 1.0)
        for region, region_mask in {
            "cluster": true_cluster,
            "noncluster": ~true_cluster,
            "brain": np.ones_like(true_cluster, dtype=bool),
        }.items():
            if not np.any(region_mask):
                continue
            rows.append(
                {
                    "method": method,
                    "region": region,
                    "r2_task": float(np.mean(r2_a[region_mask])),
                    "r2_motion": float(np.mean(r2_m[region_mask])),
                    "r2_task_given_motion": float(np.mean(unique_task[region_mask])),
                    "r2_motion_given_task": float(np.mean(unique_motion[region_mask])),
                    "r2_shared": float(np.mean(shared[region_mask])),
                    "beta_task_mean": float(np.mean(beta[region_mask])),
                    "beta_attenuation_vs_true": float(np.mean(beta[region_mask]) / (beta_true_cluster + 1e-8)),
                    "leakage_glm_beta_ratio": float(np.mean(beta[region_mask]) / (beta_true_cluster + 1e-8)),
                }
            )

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    return rows
