from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..transforms import apply_transform_from_array


@dataclass
class FlowConfig:
    steps: int = 60
    lr: float = 5e-3
    hidden_dim: int = 128
    p_entropy_lambda: float = 5e-3
    softmax_temperature: float = 0.45
    topk_sparsify: int = 4
    reconstruction_mode: str = "param_transform"  # weighted_sum | param_transform | hybrid
    hybrid_alpha: float = 0.15
    reconstruction_order: int = 3
    basis_mode: str = "legacy"  # legacy | liao_dense_pca | oracle_included_diagnostic


class AffineCoupling(nn.Module):
    def __init__(self, dim: int, mask: torch.Tensor, hidden_dim: int):
        super().__init__()
        self.dim = dim
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.mask
        x_a = x * m
        st = self.net(x_a)
        s, t = torch.chunk(st, 2, dim=-1)
        s = torch.tanh(s) * (1.0 - m)
        t = t * (1.0 - m)
        y = x_a + (1.0 - m) * (x * torch.exp(s) + t)
        logdet = torch.sum(s, dim=-1)
        return y, logdet


class TinyFlow(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        m1 = torch.tensor([(i % 2) for i in range(dim)], dtype=torch.float32)
        m2 = 1.0 - m1
        self.layers = nn.ModuleList(
            [
                AffineCoupling(dim, m1, hidden_dim),
                AffineCoupling(dim, m2, hidden_dim),
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = x
        logdet = torch.zeros(x.shape[0], device=x.device)
        for layer in self.layers:
            z, ld = layer(z)
            logdet = logdet + ld
        return z, logdet


def _gaussian_entropy(samples: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = samples - samples.mean(dim=0, keepdim=True)
    n = max(int(x.shape[0]), 2)
    cov = (x.T @ x) / float(n - 1)
    cov = cov + eps * torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
    sign, logdet = torch.linalg.slogdet(cov)
    bad = (sign <= 0).float()
    return 0.5 * (logdet - bad * 1e3)


def _sparsify_weights(p: np.ndarray, top_k: int) -> np.ndarray:
    pp = np.asarray(p, dtype=np.float32).reshape(-1)
    k = int(max(0, top_k))
    if k <= 0 or k >= pp.size:
        s = float(np.sum(pp) + 1e-8)
        return (pp / s).astype(np.float32)
    keep = np.argpartition(pp, -k)[-k:]
    out = np.zeros_like(pp, dtype=np.float32)
    out[keep] = pp[keep]
    s = float(np.sum(out) + 1e-8)
    out /= s
    return out.astype(np.float32)


def run_flow_mcica(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    basis_params: np.ndarray,
    basis_matrix: np.ndarray,
    voxel_idx: np.ndarray,
    device: str,
    cfg: FlowConfig,
) -> Dict:
    dev = torch.device(device)

    b_sub = torch.from_numpy(basis_matrix[:, voxel_idx].astype(np.float32)).to(dev)
    r_sub = torch.from_numpy(reference_volumes.reshape(reference_volumes.shape[0], -1)[:, voxel_idx].astype(np.float32)).to(dev)

    logits = nn.Parameter(torch.zeros(b_sub.shape[0], device=dev))
    flow = TinyFlow(dim=r_sub.shape[0] + 1, hidden_dim=cfg.hidden_dim).to(dev)

    opt = torch.optim.Adam([logits] + list(flow.parameters()), lr=cfg.lr)

    best_score = -1e9
    best_p = None
    objective_trace: list[float] = []
    loss_trace: list[float] = []
    entropy_trace: list[float] = []

    for _ in range(cfg.steps):
        temp = float(max(1e-3, cfg.softmax_temperature))
        p = F.softmax(logits / temp, dim=0)
        x_corr = p @ b_sub

        d = torch.cat([x_corr.unsqueeze(0), r_sub], dim=0).T  # [n_vox, dim]
        z, logdet = flow(d)

        hx = _gaussian_entropy(d)
        hz = _gaussian_entropy(z)

        score = (hz + logdet.mean()) - hx
        p_entropy = -(p * torch.log(p + 1e-8)).sum()
        loss = -score + cfg.p_entropy_lambda * p_entropy

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([logits] + list(flow.parameters()), max_norm=5.0)
        opt.step()

        s_val = float(score.detach().cpu())
        objective_trace.append(s_val)
        loss_trace.append(float(loss.detach().cpu()))
        entropy_trace.append(float(p_entropy.detach().cpu()))
        if s_val > best_score:
            best_score = s_val
            best_p = p.detach().cpu().numpy().astype(np.float32)

    if best_p is None:
        temp = float(max(1e-3, cfg.softmax_temperature))
        best_p = F.softmax(logits.detach() / temp, dim=0).cpu().numpy().astype(np.float32)

    p_hat = _sparsify_weights(best_p, cfg.topk_sparsify)
    est_params = (p_hat @ basis_params).astype(np.float32)
    corrected_weighted = (p_hat @ basis_matrix).reshape(corrupted_volume.shape).astype(np.float32)
    corrected_param = apply_transform_from_array(
        corrupted_volume,
        est_params,
        order=int(cfg.reconstruction_order),
    ).astype(np.float32)

    mode = str(cfg.reconstruction_mode).strip().lower()
    if mode == "weighted_sum":
        corrected = corrected_weighted
    elif mode == "hybrid":
        a = float(np.clip(cfg.hybrid_alpha, 0.0, 1.0))
        corrected = ((1.0 - a) * corrected_param + a * corrected_weighted).astype(np.float32)
    else:
        corrected = corrected_param

    return {
        "method": "flow_mcica",
        "corrected_volume": corrected,
        "p_hat": p_hat,
        "estimated_params": est_params,
        "objective": float(best_score),
        "n_basis": int(basis_matrix.shape[0]),
        "optimization_meta": {
            "objective_trace": objective_trace,
            "loss_trace": loss_trace,
            "p_entropy_trace": entropy_trace,
            "basis_mode": str(getattr(cfg, "basis_mode", "legacy")),
        },
        "reconstruction_meta": {
            "mode": mode,
            "topk_sparsify": int(cfg.topk_sparsify),
        },
    }
