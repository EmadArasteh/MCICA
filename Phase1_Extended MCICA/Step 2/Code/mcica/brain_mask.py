from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage


@dataclass
class BrainMaskConfig:
    source: str = "auto_union"
    threshold_method: str = "otsu"
    erosion_iters: int = 0
    dilation_iters: int = 0
    keep_largest_component: bool = True
    fill_holes: bool = True
    min_fraction: float = 0.05
    max_fraction: float = 0.75


def _otsu_threshold(vals: np.ndarray, n_bins: int = 256) -> float:
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    if float(np.max(x)) <= float(np.min(x)):
        return float(np.min(x))
    hist, edges = np.histogram(x, bins=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1]).astype(np.float64)[::-1]
    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1.0)
    mean2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(weight2[::-1], 1.0))[::-1]
    variance12 = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if variance12.size == 0:
        return float(np.percentile(x, 35.0))
    return float(centers[:-1][int(np.argmax(variance12))])


def _threshold_volume(vol: np.ndarray, method: str) -> np.ndarray:
    v = np.asarray(vol, dtype=np.float32)
    finite = np.isfinite(v)
    vals = v[finite]
    if vals.size == 0:
        return np.ones_like(v, dtype=bool)
    method = str(method).lower()
    if method == "percentile_5":
        thr = float(np.percentile(vals, 5.0))
    elif method == "percentile_10":
        thr = float(np.percentile(vals, 10.0))
    elif method == "percentile_20":
        thr = float(np.percentile(vals, 20.0))
    else:
        thr = _otsu_threshold(vals)
    mask = finite & (v > thr)
    if int(np.count_nonzero(mask)) < 64:
        mask = finite & (v > float(np.percentile(vals, 20.0)))
    if int(np.count_nonzero(mask)) < 64:
        mask = finite
    return mask.astype(bool)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    lab, n_lab = ndimage.label(np.asarray(mask, dtype=bool))
    if n_lab <= 1:
        return np.asarray(mask, dtype=bool)
    counts = np.bincount(lab.reshape(-1))
    counts[0] = 0
    return lab == int(np.argmax(counts))


def make_brain_mask(
    reference_mean: np.ndarray,
    clean_volume: np.ndarray | None = None,
    cfg: BrainMaskConfig | None = None,
) -> tuple[np.ndarray, Dict[str, float | str | int | bool]]:
    cfg = cfg or BrainMaskConfig()
    source = str(cfg.source).lower()
    ref_mask = _threshold_volume(reference_mean, cfg.threshold_method)
    clean_mask = _threshold_volume(clean_volume, cfg.threshold_method) if clean_volume is not None else ref_mask

    if source == "auto_clean":
        mask = clean_mask
    elif source == "auto_reference":
        mask = ref_mask
    elif source == "auto_union":
        mask = ref_mask | clean_mask
    else:
        mask = ref_mask

    if cfg.keep_largest_component:
        mask = _largest_component(mask)
    if cfg.fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    if int(cfg.erosion_iters) > 0:
        mask = ndimage.binary_erosion(mask, iterations=int(cfg.erosion_iters))
    if int(cfg.dilation_iters) > 0:
        mask = ndimage.binary_dilation(mask, iterations=int(cfg.dilation_iters))

    mask = np.asarray(mask, dtype=bool)
    frac = float(np.count_nonzero(mask) / mask.size)
    meta: Dict[str, float | str | int | bool] = {
        "source": source,
        "threshold_method": str(cfg.threshold_method),
        "n_voxels": int(np.count_nonzero(mask)),
        "total_voxels": int(mask.size),
        "mask_volume_fraction": frac,
        "plausible_fraction": bool(float(cfg.min_fraction) <= frac <= float(cfg.max_fraction)),
        "erosion_iters": int(cfg.erosion_iters),
        "dilation_iters": int(cfg.dilation_iters),
    }
    return mask, meta


def save_mask_nifti(mask: np.ndarray, affine: np.ndarray, out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(mask, dtype=np.uint8), affine=np.asarray(affine, dtype=np.float64))
    nib.save(img, str(out))


def plot_mask_diagnostic(volume: np.ndarray, mask: np.ndarray, out_path: str | Path, title: str = "Brain mask") -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vol = np.asarray(volume, dtype=np.float32)
    mm = np.asarray(mask, dtype=bool)
    display_mask = make_display_mask(mm, erosion_iters=1)
    z = int(vol.shape[2] // 2)
    sl = vol[:, :, z]
    sl_mask = mm[:, :, z]
    crop_bbox = display_slice_bbox(display_mask, z, padding=8, transpose=True)
    sl_display = masked_slice_for_display(sl, display_mask[:, :, z], transpose=True, crop_bbox=crop_bbox)
    finite = sl[np.isfinite(sl) & sl_mask]
    lo, hi = np.percentile(finite, [2, 98]) if finite.size else (0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8))
    axes[0].imshow(sl_display, cmap="gray", origin="lower", vmin=lo, vmax=hi)
    axes[0].contour(
        crop_to_bbox(sl_mask.T.astype(np.float32), crop_bbox),
        levels=[0.5],
        colors=["#ffd400"],
        linewidths=1.3,
        origin="lower",
    )
    axes[0].set_title("Analysis mask contour on brain-only view")
    axes[0].set_axis_off()

    display_overlay = np.ma.masked_where(
        ~crop_to_bbox(display_mask[:, :, z].T, crop_bbox),
        crop_to_bbox(display_mask[:, :, z].T, crop_bbox),
    )
    axes[1].imshow(sl_display, cmap="gray", origin="lower", vmin=lo, vmax=hi)
    axes[1].imshow(display_overlay, cmap="autumn", alpha=0.28, origin="lower")
    axes[1].set_title("Display-mask preview")
    axes[1].set_axis_off()

    fig.suptitle(f"{title}: {int(np.count_nonzero(mm))} analysis voxels", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def mask_indices(mask: np.ndarray) -> np.ndarray:
    mm = np.asarray(mask, dtype=bool)
    if int(np.count_nonzero(mm)) == 0:
        raise ValueError("Mask contains no voxels.")
    return np.flatnonzero(mm.reshape(-1)).astype(np.int64)


def make_display_mask(mask: np.ndarray, erosion_iters: int = 1) -> np.ndarray:
    """
    Slightly stricter visualization-only mask used to suppress thin boundary halos.

    The analysis mask remains unchanged; this helper is only for display panels.
    """
    mm = np.asarray(mask, dtype=bool)
    if not np.any(mm):
        return mm
    disp = _largest_component(ndimage.binary_fill_holes(mm))
    if int(erosion_iters) > 0:
        eroded = ndimage.binary_erosion(disp, iterations=int(erosion_iters))
        if int(np.count_nonzero(eroded)) > max(256, int(0.55 * np.count_nonzero(disp))):
            disp = eroded
    disp = _largest_component(ndimage.binary_fill_holes(disp))
    return np.asarray(disp, dtype=bool)


def apply_display_brain_mask(volume: np.ndarray, mask: np.ndarray, fill_value: float = 0.0) -> np.ndarray:
    arr = np.asarray(volume, dtype=np.float32).copy()
    mm = np.asarray(mask, dtype=bool)
    arr[~mm] = float(fill_value)
    return arr


def display_slice_bbox(
    mask_or_slice: np.ndarray,
    z: int | None = None,
    *,
    padding: int = 6,
    transpose: bool = True,
) -> tuple[int, int, int, int]:
    """
    Bounding box of the display mask on a 2D slice, optionally expanded by padding.
    """
    mm = np.asarray(mask_or_slice, dtype=bool)
    if z is not None:
        mm = mm[:, :, int(z)]
    if transpose:
        mm = mm.T
    if mm.ndim != 2 or not np.any(mm):
        return (0, int(mm.shape[0]), 0, int(mm.shape[1])) if mm.ndim == 2 else (0, 0, 0, 0)
    coords = np.argwhere(mm)
    r0, c0 = coords.min(axis=0)
    r1, c1 = coords.max(axis=0) + 1
    pad = max(int(padding), 0)
    r0 = max(int(r0) - pad, 0)
    c0 = max(int(c0) - pad, 0)
    r1 = min(int(r1) + pad, int(mm.shape[0]))
    c1 = min(int(c1) + pad, int(mm.shape[1]))
    return (r0, r1, c0, c1)


def crop_to_bbox(arr: np.ndarray, bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    if bbox is None:
        return np.asarray(arr)
    r0, r1, c0, c1 = [int(v) for v in bbox]
    x = np.asarray(arr)
    if x.ndim < 2:
        return x
    return x[r0:r1, c0:c1]


def masked_slice_for_display(
    volume_or_slice: np.ndarray,
    mask_or_slice: np.ndarray,
    z: int | None = None,
    *,
    fill_value: float = 0.0,
    transpose: bool = True,
    crop_bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """
    Return a display-ready masked 2D slice with non-brain voxels forced to `fill_value`.
    """
    vol = np.asarray(volume_or_slice, dtype=np.float32)
    mm = np.asarray(mask_or_slice, dtype=bool)
    if z is None:
        sl = vol
        sl_mask = mm
    else:
        sl = vol[:, :, int(z)]
        sl_mask = mm[:, :, int(z)]
    out = np.asarray(sl, dtype=np.float32).copy()
    out[~sl_mask] = float(fill_value)
    if transpose:
        out = out.T
    out = crop_to_bbox(out, crop_bbox)
    return out.astype(np.float32)
