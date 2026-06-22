from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import gamma

from .io_utils import load_events_tsv
from .transforms import apply_transform_from_array, invert_params_exact


@dataclass
class ActivationConfig:
    mode: str = "event_hrf"
    location: str = "motor_like"
    n_clusters: int = 2
    sigma_vox: Tuple[float, float, float] = (4.0, 4.0, 3.0)
    amplitude_fraction: float = 0.05
    coupling: str = "low"
    seed: int = 13
    task_label_contains: str = "Task"


def canonical_hrf(tr: float, length: float = 32.0) -> np.ndarray:
    t = np.arange(0.0, float(length), float(tr), dtype=np.float64)
    h = gamma.pdf(t, 6.0) - (gamma.pdf(t, 16.0) / 6.0)
    h = np.maximum(h, 0.0)
    if float(np.max(h)) > 0:
        h = h / float(np.max(h))
    return h.astype(np.float32)


def task_regressor_from_events(
    events_path: str | Path,
    n_timepoints: int,
    tr: float,
    mode: str = "event_hrf",
    task_label_contains: str = "Task",
) -> np.ndarray:
    events = load_events_tsv(events_path)
    raw = np.zeros(int(n_timepoints), dtype=np.float32)
    needle = str(task_label_contains).lower()
    for ev in events:
        label = str(ev.get("trial_type", ""))
        if needle and needle not in label.lower():
            continue
        onset = float(ev.get("onset", 0.0))
        duration = float(ev.get("duration", 0.0))
        start = max(0, int(np.floor(onset / tr)))
        stop = min(int(n_timepoints), int(np.ceil((onset + duration) / tr)))
        raw[start:stop] = 1.0

    mode = str(mode).lower()
    if mode == "block":
        h = raw
    elif mode == "sinusoidal":
        tt = np.arange(int(n_timepoints), dtype=np.float32) * float(tr)
        period = 30.0
        h = 0.5 + 0.5 * np.sin(2.0 * np.pi * tt / period)
    else:
        hrf = canonical_hrf(tr)
        h = np.convolve(raw, hrf, mode="full")[: int(n_timepoints)]
    h = np.asarray(h, dtype=np.float32)
    h = h - float(np.min(h))
    mx = float(np.max(h))
    if mx > 1e-8:
        h = h / mx
    return h.astype(np.float32)


def _nearest_mask_coord(mask: np.ndarray, target: Iterable[float]) -> np.ndarray:
    coords = np.argwhere(np.asarray(mask, dtype=bool))
    if coords.size == 0:
        raise ValueError("Mask contains no voxels.")
    target_arr = np.asarray(tuple(target), dtype=np.float64)
    d = np.sum((coords.astype(np.float64) - target_arr[None, :]) ** 2, axis=1)
    return coords[int(np.argmin(d))].astype(np.float32)


def activation_spatial_map(
    mask: np.ndarray,
    reference_volume: np.ndarray,
    cfg: ActivationConfig,
) -> tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    mm = np.asarray(mask, dtype=bool)
    shape = np.asarray(mm.shape, dtype=np.float32)
    rng = np.random.default_rng(int(cfg.seed))
    loc = str(cfg.location).lower()

    if loc == "random_mask":
        dist = distance_transform_edt(mm)
        coords = np.argwhere(dist >= 5.0)
        if coords.size == 0:
            coords = np.argwhere(mm)
        chosen = coords[rng.choice(np.arange(coords.shape[0]), size=int(cfg.n_clusters), replace=coords.shape[0] < int(cfg.n_clusters))]
        centers = [c.astype(np.float32) for c in chosen]
    elif loc == "thalamus_like":
        c = np.argwhere(mm).mean(axis=0)
        c[2] = max(0.0, c[2] - 4.0)
        centers = [_nearest_mask_coord(mm, c)]
    else:
        y = 0.55 * shape[1]
        z = 0.65 * shape[2]
        centers = [
            _nearest_mask_coord(mm, (0.30 * shape[0], y, z)),
            _nearest_mask_coord(mm, (0.70 * shape[0], y, z)),
        ][: int(max(1, cfg.n_clusters))]

    grid = np.indices(mm.shape, dtype=np.float32)
    spatial = np.zeros(mm.shape, dtype=np.float32)
    sig = np.asarray(cfg.sigma_vox, dtype=np.float32).reshape(3)
    sig = np.maximum(sig, 1.0)
    for c in centers:
        q = ((grid[0] - c[0]) / sig[0]) ** 2 + ((grid[1] - c[1]) / sig[1]) ** 2 + ((grid[2] - c[2]) / sig[2]) ** 2
        spatial += np.exp(-0.5 * q).astype(np.float32)
    spatial *= mm.astype(np.float32)

    vals = np.asarray(reference_volume, dtype=np.float32)[mm]
    amp = float(cfg.amplitude_fraction) * float(np.median(np.abs(vals)) if vals.size else 1.0)
    if float(np.max(spatial)) > 0:
        spatial = spatial / float(np.max(spatial)) * amp
    cluster = (spatial >= 0.5 * float(np.max(spatial))) & mm if float(np.max(spatial)) > 0 else np.zeros_like(mm)
    meta: Dict[str, object] = {
        "centers_vox": [np.asarray(c, dtype=float).round(3).tolist() for c in centers],
        "amplitude": amp,
        "n_cluster_voxels": int(np.count_nonzero(cluster)),
        "location": loc,
    }
    return spatial.astype(np.float32), cluster.astype(bool), meta


def sample_motion_series(
    h: np.ndarray,
    rng: np.random.Generator,
    t_abs_max: float = 0.25,
    r_choices: Iterable[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
    coupling: str = "low",
) -> np.ndarray:
    n_t = int(len(h))
    rot_choices = np.asarray(tuple(r_choices), dtype=np.float32)
    trans = rng.uniform(-float(t_abs_max), float(t_abs_max), size=(n_t, 3)).astype(np.float32)
    rots = rng.choice(rot_choices, size=(n_t, 3), replace=True).astype(np.float32)
    base = np.concatenate([trans, rots], axis=1).astype(np.float32)
    coupling = str(coupling).lower()
    strength = {"none": 0.0, "low": 0.12, "high": 0.35}.get(coupling, 0.12)
    if strength > 0:
        direction = rng.normal(0.0, 1.0, size=6).astype(np.float32)
        direction[:3] *= float(t_abs_max)
        direction[3:] *= 2.0
        direction = direction / (float(np.linalg.norm(direction)) + 1e-8)
        base += strength * np.asarray(h, dtype=np.float32)[:, None] * direction[None, :]
    base[:, :3] = np.clip(base[:, :3], -float(t_abs_max), float(t_abs_max))
    base[:, 3:] = np.clip(base[:, 3:], -2.5, 2.5)
    return base.astype(np.float32)


def build_activation_run(
    bold_4d: np.ndarray,
    time_indices: np.ndarray,
    mask: np.ndarray,
    events_path: str | Path,
    tr: float,
    rng: np.random.Generator,
    cfg: ActivationConfig,
) -> Dict[str, object]:
    all_h = task_regressor_from_events(events_path, bold_4d.shape[-1], tr, mode=cfg.mode, task_label_contains=cfg.task_label_contains)
    idx = np.asarray(time_indices, dtype=int).reshape(-1)
    clean_4d = bold_4d[..., idx].transpose(3, 0, 1, 2).astype(np.float32)
    ref_vol = np.mean(clean_4d, axis=0)
    spatial, cluster, spatial_meta = activation_spatial_map(mask, ref_vol, cfg)
    h = all_h[idx].astype(np.float32)
    a_4d = h[:, None, None, None] * spatial[None, ...]
    true_4d = clean_4d + a_4d
    motion = sample_motion_series(h, rng, coupling=cfg.coupling)

    corrupted = []
    inv_params = []
    for t in range(len(idx)):
        corrupted.append(apply_transform_from_array(true_4d[t], motion[t], order=3))
        inv_params.append(invert_params_exact(motion[t], true_4d[t].shape))
    corr_4d = np.stack(corrupted, axis=0).astype(np.float32)
    inv = np.stack(inv_params, axis=0).astype(np.float32)
    return {
        "time_indices": idx.astype(np.int32),
        "clean_4d": clean_4d,
        "activation_spatial": spatial,
        "activation_cluster": cluster,
        "h": h,
        "activation_4d": a_4d.astype(np.float32),
        "true_4d": true_4d.astype(np.float32),
        "corrupted_4d": corr_4d,
        "motion_params": motion,
        "inverse_params": inv,
        "meta": {
            "activation": spatial_meta,
            "coupling": str(cfg.coupling),
            "mode": str(cfg.mode),
        },
    }


def save_activation_ground_truth(payload: Dict[str, object], affine: np.ndarray, out_dir: str | Path, prefix: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for key in ["activation_spatial", "activation_cluster"]:
        arr = np.asarray(payload[key])
        nib.save(nib.Nifti1Image(arr.astype(np.float32), affine), str(out / f"{prefix}_{key}.nii.gz"))
    for key in ["activation_4d", "true_4d", "corrupted_4d", "clean_4d"]:
        arr = np.asarray(payload[key])
        # Stored as X,Y,Z,T for NIfTI.
        arr4 = arr.transpose(1, 2, 3, 0).astype(np.float32)
        nib.save(nib.Nifti1Image(arr4, affine), str(out / f"{prefix}_{key}.nii.gz"))
    sidecar = {
        "time_indices": np.asarray(payload["time_indices"]).astype(int).tolist(),
        "h": np.asarray(payload["h"]).astype(float).round(6).tolist(),
        "motion_params": np.asarray(payload["motion_params"]).astype(float).round(6).tolist(),
        "inverse_params": np.asarray(payload["inverse_params"]).astype(float).round(6).tolist(),
        "meta": payload.get("meta", {}),
    }
    (out / f"{prefix}_activation_ground_truth.json").write_text(json.dumps(sidecar, indent=2) + "\n")
