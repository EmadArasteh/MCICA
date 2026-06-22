from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..transforms import apply_transform_from_array


@dataclass
class AmortizedConfig:
    downsample_stride: int = 4
    hidden_dim: int = 384
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-5
    orth_lambda: float = 2e-3
    p_entropy_lambda: float = 5e-3
    softmax_temperature: float = 0.45
    topk_sparsify: int = 4
    reconstruction_mode: str = "param_transform"  # weighted_sum | param_transform | hybrid
    hybrid_alpha: float = 0.15
    reconstruction_order: int = 3
    basis_mode: str = "legacy"  # legacy | liao_dense_pca | oracle_included_diagnostic


class AmortizedNet(nn.Module):
    def __init__(self, input_dim: int, n_basis: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_basis),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AmortizedMCICA:
    def __init__(self, n_basis: int, n_ref: int, input_dim: int, device: str, cfg: AmortizedConfig):
        self.n_basis = n_basis
        self.n_ref = n_ref
        self.input_dim = input_dim
        self.device = torch.device(device)
        self.cfg = cfg

        self.model = AmortizedNet(input_dim=input_dim, n_basis=n_basis, hidden_dim=cfg.hidden_dim).to(self.device)
        # Learned linear unmixing proxy (modernized learnable ICA core)
        self.w = nn.Parameter(torch.eye(n_ref + 1, dtype=torch.float32, device=self.device))

    @staticmethod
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

    @staticmethod
    def _gaussian_entropy(samples: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        # samples: [n_samples, n_dims]
        x = samples - samples.mean(dim=0, keepdim=True)
        n = max(int(x.shape[0]), 2)
        cov = (x.T @ x) / float(n - 1)
        cov = cov + eps * torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
        sign, logdet = torch.linalg.slogdet(cov)
        bad = (sign <= 0).float()
        return 0.5 * (logdet - bad * 1e3)

    @staticmethod
    def _feature(corrupted_volume: np.ndarray, reference_volumes: np.ndarray, stride: int) -> np.ndarray:
        c = corrupted_volume[::stride, ::stride, ::stride].reshape(-1)
        r_mean = np.mean(reference_volumes, axis=0)[::stride, ::stride, ::stride].reshape(-1)
        r_std = np.std(reference_volumes, axis=0)[::stride, ::stride, ::stride].reshape(-1)
        feat = np.concatenate([c, r_mean, r_std], axis=0).astype(np.float32)
        # z-score feature for stable training
        feat = (feat - feat.mean()) / (feat.std() + 1e-6)
        return feat

    def fit(self, train_items: List[Dict]) -> Dict:
        params = list(self.model.parameters()) + [self.w]
        opt = torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)

        history = []
        self.model.train()
        for _ in range(self.cfg.epochs):
            losses = []
            for item in train_items:
                feat = torch.from_numpy(item["feature"]).to(self.device)
                b_sub = torch.from_numpy(item["basis_sub"]).to(self.device)  # [n_basis, n_vox]
                r_sub = torch.from_numpy(item["ref_sub"]).to(self.device)    # [n_ref, n_vox]

                logits = self.model(feat)
                temp = float(max(1e-3, self.cfg.softmax_temperature))
                p = F.softmax(logits / temp, dim=0)
                x_corr = p @ b_sub

                d = torch.cat([x_corr.unsqueeze(0), r_sub], dim=0)  # [n_ref+1, n_vox]
                samples = d.T
                s = samples @ self.w.T
                y = torch.sigmoid(s)

                hx = self._gaussian_entropy(samples)
                hy = self._gaussian_entropy(y)
                score = hy - hx

                # Regularizers: keep W near orthonormal and avoid degenerate peaky/flat p.
                ww = self.w @ self.w.T
                ortho = ((ww - torch.eye(ww.shape[0], device=self.device)) ** 2).mean()
                p_entropy = -(p * torch.log(p + 1e-8)).sum()

                loss = -score + self.cfg.orth_lambda * ortho + self.cfg.p_entropy_lambda * p_entropy

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
                opt.step()
                losses.append(float(loss.detach().cpu()))
            history.append(float(np.mean(losses)))

        return {
            "final_loss": float(history[-1]) if history else None,
            "train_loss_curve": history,
        }

    def infer(
        self,
        corrupted_volume: np.ndarray,
        reference_volumes: np.ndarray,
        basis_params: np.ndarray,
        basis_matrix: np.ndarray,
    ) -> Dict:
        feat = self._feature(corrupted_volume, reference_volumes, stride=self.cfg.downsample_stride)
        return self.infer_with_feature(
            corrupted_volume=corrupted_volume,
            basis_params=basis_params,
            basis_matrix=basis_matrix,
            feature=feat,
            method_name="amortized_mcica",
        )

    def infer_with_feature(
        self,
        corrupted_volume: np.ndarray,
        basis_params: np.ndarray,
        basis_matrix: np.ndarray,
        feature: np.ndarray,
        method_name: str = "amortized_mcica",
    ) -> Dict:
        self.model.eval()
        feat = np.asarray(feature, dtype=np.float32).reshape(-1)

        with torch.no_grad():
            f = torch.from_numpy(feat).to(self.device)
            logits = self.model(f)
            temp = float(max(1e-3, self.cfg.softmax_temperature))
            p = F.softmax(logits / temp, dim=0).detach().cpu().numpy().astype(np.float32)

        p_hat = self._sparsify_weights(p, self.cfg.topk_sparsify)
        est_params = (p_hat @ basis_params).astype(np.float32)
        corrected_weighted = (p_hat @ basis_matrix).reshape(corrupted_volume.shape).astype(np.float32)
        corrected_param = apply_transform_from_array(
            corrupted_volume,
            est_params,
            order=int(self.cfg.reconstruction_order),
        ).astype(np.float32)

        mode = str(self.cfg.reconstruction_mode).strip().lower()
        if mode == "weighted_sum":
            corrected = corrected_weighted
        elif mode == "hybrid":
            a = float(np.clip(self.cfg.hybrid_alpha, 0.0, 1.0))
            corrected = ((1.0 - a) * corrected_param + a * corrected_weighted).astype(np.float32)
        else:
            corrected = corrected_param

        return {
            "method": method_name,
            "corrected_volume": corrected,
            "p_hat": p_hat,
            "estimated_params": est_params,
            "objective": None,
            "n_basis": int(basis_matrix.shape[0]),
            "reconstruction_meta": {
                "mode": mode,
                "topk_sparsify": int(self.cfg.topk_sparsify),
                "basis_mode": str(getattr(self.cfg, "basis_mode", "legacy")),
            },
        }


def prepare_amortized_item(
    corrupted_volume: np.ndarray,
    reference_volumes: np.ndarray,
    basis_matrix: np.ndarray,
    voxel_idx: np.ndarray,
    cfg: AmortizedConfig,
) -> Dict:
    feat = AmortizedMCICA._feature(corrupted_volume, reference_volumes, stride=cfg.downsample_stride)
    b_sub = basis_matrix[:, voxel_idx].astype(np.float32)
    r_sub = reference_volumes.reshape(reference_volumes.shape[0], -1)[:, voxel_idx].astype(np.float32)
    return {
        "feature": feat,
        "basis_sub": b_sub,
        "ref_sub": r_sub,
    }
