from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def effective_basis_count(p: np.ndarray) -> float:
    pp = np.asarray(p, dtype=np.float64).reshape(-1)
    s = float(np.sum(pp))
    if s <= 1e-12:
        return 0.0
    pp = pp / s
    return float(1.0 / (np.sum(pp * pp) + 1e-12))


def write_topk_basis_csv(
    method: str,
    p: np.ndarray,
    basis_params: np.ndarray | None,
    true_inverse: np.ndarray | None,
    out_csv: str | Path,
    top_k: int = 4,
    extra_meta: Dict[str, object] | None = None,
) -> list[dict]:
    pp = np.asarray(p, dtype=np.float32).reshape(-1)
    k = min(int(top_k), pp.size)
    idx = np.argsort(pp)[-k:][::-1] if k > 0 else np.array([], dtype=int)
    bp = np.asarray(basis_params, dtype=np.float32) if basis_params is not None else None
    true = np.asarray(true_inverse, dtype=np.float32).reshape(-1) if true_inverse is not None else None
    rows = []
    for rank, ii in enumerate(idx, start=1):
        theta = bp[ii] if bp is not None and ii < bp.shape[0] else np.full(6, np.nan, dtype=np.float32)
        dist = float(np.linalg.norm(theta - true)) if true is not None and np.all(np.isfinite(theta)) else float("nan")
        row = {
            "method": method,
            "rank": rank,
            "candidate_idx": int(ii),
            "p_weight": float(pp[ii]),
            "theta_tx": float(theta[0]),
            "theta_ty": float(theta[1]),
            "theta_tz": float(theta[2]),
            "theta_rx": float(theta[3]),
            "theta_ry": float(theta[4]),
            "theta_rz": float(theta[5]),
            "dist_to_true_inv": dist,
            "effective_basis_count": effective_basis_count(pp),
        }
        if extra_meta:
            for key, value in extra_meta.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    row[str(key)] = value
        rows.append(row)

    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}) if rows else ["method"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_adaptive_ancestry(rounds: list[dict], true_inverse: np.ndarray | None, out_path: str | Path) -> bool:
    if not rounds:
        return False
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    true = np.asarray(true_inverse, dtype=np.float32).reshape(-1) if true_inverse is not None else None
    for r in rounds:
        params = np.asarray(r.get("params", []), dtype=np.float32)
        if params.ndim != 2 or params.shape[1] < 6:
            continue
        ax.scatter(params[:, 0], params[:, 3], s=16, alpha=0.45, label=f"round {r.get('round', '?')}")
        mu = np.asarray(r.get("mean", []), dtype=np.float32)
        if mu.size >= 6:
            ax.scatter([mu[0]], [mu[3]], marker="x", s=70, color="black")
    if true is not None and true.size >= 6:
        ax.scatter([true[0]], [true[3]], marker="*", s=110, color="gold", edgecolor="black", label="true inverse")
    ax.set_xlabel("tx")
    ax.set_ylabel("rx")
    ax.set_title("Adaptive candidate ancestry")
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return True
