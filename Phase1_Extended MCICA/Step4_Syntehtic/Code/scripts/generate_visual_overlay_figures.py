#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from mcica.multi_subject_report import _format_param_vector, _motion_strength_metrics, _normalize_slice
from mcica.transforms import apply_transform_from_array


MOTION_CASES = [
    ("Translation", np.array([2.0, -1.2, 0.6, 0.0, 0.0, 0.0], dtype=np.float32)),
    ("Rotation", np.array([0.0, 0.0, 0.0, 1.5, -2.0, 1.0], dtype=np.float32)),
    ("Combined", np.array([1.3, -0.9, 0.4, 1.2, -1.0, 1.8], dtype=np.float32)),
]

PREFERRED_METHODS = [
    ("corrupted_input", "Corrupted residual"),
    ("baseline_mcica_liao_pca", "Baseline residual"),
    ("adaptive_direct_refine_liao_seed", "Adaptive residual"),
    ("flow_mcica_liao_pca", "Flow residual"),
    ("oracle_inverse_motion", "Oracle residual"),
    ("adaptive_hybrid_liao_seed", "Hybrid residual"),
    ("baseline_mcica_legacy", "Legacy residual"),
    ("adaptive_static_liao_pca", "Adaptive static residual"),
    ("fsl_mcflirt_default", "FSL residual"),
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_4d(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32), dtype=np.float32)


def _savefig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")


def _subject_from_results(results_root: Path, subject_arg: str | None) -> str:
    if subject_arg:
        return subject_arg
    meta = _read_json(results_root / "metrics" / "one_subject_benchmark_meta.json")
    subject = str(meta.get("subject", "")).strip()
    if subject:
        return subject
    gt_dir = results_root / "activation_ground_truth"
    for path in sorted(gt_dir.glob("*_true_4d.nii.gz")):
        name = path.name.replace("_true_4d.nii.gz", "")
        if name:
            return name
    raise FileNotFoundError(f"Could not infer subject under {results_root}")


def _choose_reference_frame(results_root: Path, truth_4d: np.ndarray) -> int:
    diag_meta = _read_json(results_root / "metrics" / "liao_diagnostics_meta.json")
    for key in ("selected_frame", "target_idx"):
        try:
            idx = int(diag_meta.get(key))
            if 0 <= idx < truth_4d.shape[-1]:
                return idx
        except Exception:
            pass
    bench_meta = _read_json(results_root / "metrics" / "one_subject_benchmark_meta.json")
    refs = bench_meta.get("reference_indices", [])
    if isinstance(refs, list) and refs:
        try:
            idx = int(refs[0])
            if 0 <= idx < truth_4d.shape[-1]:
                return idx
        except Exception:
            pass
    return int(truth_4d.shape[-1] // 2)


def _build_motion_intuition_figure(truth_4d: np.ndarray, frame_idx: int, out_path: Path) -> dict[str, Any]:
    truth = np.asarray(truth_4d[..., frame_idx], dtype=np.float32)
    z = int(np.clip(round(truth.shape[2] * 0.5), 0, truth.shape[2] - 1))
    truth_sl = _normalize_slice(truth[:, :, z].T)

    fig, axes = plt.subplots(len(MOTION_CASES), 4, figsize=(13.6, 8.8))
    cases_meta: list[dict[str, Any]] = []
    for i, (label, params) in enumerate(MOTION_CASES):
        moved = apply_transform_from_array(truth, params, order=3).astype(np.float32)
        moved_sl = _normalize_slice(moved[:, :, z].T)
        diff_abs = np.abs(moved_sl - truth_sl)
        diff_signed = moved_sl - truth_sl
        scale = float(np.nanpercentile(np.abs(diff_signed), 99.0)) + 1e-6
        signed_alpha = np.clip(np.abs(diff_signed) / scale, 0.0, 1.0)
        metrics = _motion_strength_metrics(truth, params)

        axes[i, 0].imshow(truth_sl, cmap="gray", vmin=0, vmax=1, origin="lower")
        axes[i, 1].imshow(moved_sl, cmap="gray", vmin=0, vmax=1, origin="lower")
        axes[i, 2].imshow(diff_abs, cmap="magma", origin="lower")
        axes[i, 3].imshow(truth_sl, cmap="gray", vmin=0, vmax=1, origin="lower")
        axes[i, 3].imshow(diff_signed, cmap="coolwarm", alpha=signed_alpha, origin="lower", vmin=-0.30, vmax=0.30)
        axes[i, 0].set_ylabel(label, fontsize=9)
        axes[i, 0].set_title("Clean", fontsize=9)
        axes[i, 1].set_title("Corrupted", fontsize=9)
        axes[i, 2].set_title("|Corrupted-Clean|", fontsize=9)
        axes[i, 3].set_title("Signed mismatch overlay", fontsize=9)
        for j in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 3].text(
            0.02,
            0.98,
            f"params={_format_param_vector(params)}\n"
            f"brain RMS={metrics['disp_rms']:.2f} vox\n"
            f"P95={metrics['disp_p95']:.2f} vox\n"
            f">0.5 vox={metrics['pct_gt_0p5']:.1f}%",
            transform=axes[i, 3].transAxes,
            fontsize=7.4,
            color="white",
            ha="left",
            va="top",
            bbox=dict(facecolor="black", alpha=0.35, edgecolor="none", pad=2.0),
        )
        cases_meta.append(
            {
                "label": label,
                "params": [float(x) for x in params],
                "disp_rms": float(metrics["disp_rms"]),
                "disp_p95": float(metrics["disp_p95"]),
                "pct_gt_0p5": float(metrics["pct_gt_0p5"]),
            }
        )

    fig.suptitle(
        "Synthetic motion intuition: translation, rotation, and combined motion create visible mismatch patterns after corruption",
        fontsize=12,
    )
    fig.tight_layout()
    _savefig(fig, out_path)
    plt.close(fig)
    return {"frame_index": int(frame_idx), "z_index": int(z), "cases": cases_meta, "path": str(out_path)}


def _preferred_method_columns(results_root: Path, subject: str, case_rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    available_rows = {str(r.get("method", "")) for r in case_rows}
    chosen: list[tuple[str, str]] = []
    for method, label in PREFERRED_METHODS:
        path = results_root / "corrected_outputs" / method / f"{subject}_{method}.nii.gz"
        if path.exists() and method in available_rows:
            chosen.append((method, label))
    return chosen[:5]


def _case_score(row: dict[str, str]) -> float:
    try:
        return float(row.get("param_l2_error", "nan"))
    except Exception:
        return float("nan")


def _choose_representative_cases(case_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    corrupted_rows = [r for r in case_rows if str(r.get("method", "")) == "corrupted_input"]
    if not corrupted_rows:
        return []
    finite_rows = [r for r in corrupted_rows if np.isfinite(_case_score(r))]
    rows = finite_rows or corrupted_rows
    rows = sorted(rows, key=_case_score)
    if len(rows) <= 3:
        return rows
    picks = sorted({0, len(rows) // 2, len(rows) - 1})
    return [rows[i] for i in picks]


def _metric_lookup(case_rows: list[dict[str, str]]) -> dict[tuple[str, int], dict[str, str]]:
    lookup: dict[tuple[str, int], dict[str, str]] = {}
    for row in case_rows:
        try:
            key = (str(row.get("method", "")), int(row.get("time_index", "0")))
        except Exception:
            continue
        lookup[key] = row
    return lookup


def _frame_lookup(results_root: Path, n_frames: int) -> dict[int, int]:
    meta = _read_json(results_root / "metrics" / "one_subject_benchmark_meta.json")
    time_indices = meta.get("time_indices", [])
    if isinstance(time_indices, list) and len(time_indices) == n_frames:
        lookup: dict[int, int] = {}
        for i, value in enumerate(time_indices):
            try:
                lookup[int(value)] = i
            except Exception:
                continue
        if lookup:
            return lookup
    return {int(i): int(i) for i in range(n_frames)}


def _resolve_frame_slot(tp: int, lookup: dict[int, int], n_frames: int) -> int:
    if tp in lookup:
        return int(lookup[tp])
    if 0 <= tp < n_frames:
        return int(tp)
    return int(np.clip(tp, 0, n_frames - 1))


def _build_residual_overlay_figure(
    results_root: Path,
    subject: str,
    truth_4d: np.ndarray,
    case_rows: list[dict[str, str]],
    out_path: Path,
    frame_lookup: dict[int, int],
) -> dict[str, Any]:
    method_cols = _preferred_method_columns(results_root, subject, case_rows)
    case_pick = _choose_representative_cases(case_rows)
    if not method_cols or not case_pick:
        return {}

    method_vols: dict[str, np.ndarray] = {}
    for method, _ in method_cols:
        method_path = results_root / "corrected_outputs" / method / f"{subject}_{method}.nii.gz"
        method_vols[method] = _load_4d(method_path)

    z = int(np.clip(round(truth_4d.shape[2] * 0.5), 0, truth_4d.shape[2] - 1))
    metric_by_key = _metric_lookup(case_rows)
    all_err = []
    for case in case_pick:
        tp = int(case["time_index"])
        frame_slot = _resolve_frame_slot(tp, frame_lookup, truth_4d.shape[-1])
        truth_sl = _normalize_slice(truth_4d[:, :, z, frame_slot].T)
        for method, _ in method_cols:
            vol_sl = _normalize_slice(method_vols[method][:, :, z, frame_slot].T)
            all_err.append(np.abs(vol_sl - truth_sl).reshape(-1))
    vmax = float(np.percentile(np.concatenate(all_err, axis=0), 99.2)) if all_err else 1.0
    vmax = max(vmax, 1e-6)

    fig, axes = plt.subplots(len(case_pick), len(method_cols), figsize=(3.4 * len(method_cols), 2.9 * len(case_pick) + 0.6), constrained_layout=True)
    if len(case_pick) == 1:
        axes = np.expand_dims(axes, axis=0)
    if len(method_cols) == 1:
        axes = np.expand_dims(axes, axis=1)

    case_meta: list[dict[str, Any]] = []
    for i, case in enumerate(case_pick):
        tp = int(case["time_index"])
        frame_slot = _resolve_frame_slot(tp, frame_lookup, truth_4d.shape[-1])
        truth = np.asarray(truth_4d[..., frame_slot], dtype=np.float32)
        truth_sl = _normalize_slice(truth[:, :, z].T)
        params = np.array(
            [
                float(case.get("true_inv_tx", 0.0)),
                float(case.get("true_inv_ty", 0.0)),
                float(case.get("true_inv_tz", 0.0)),
                float(case.get("true_inv_rx_deg", 0.0)),
                float(case.get("true_inv_ry_deg", 0.0)),
                float(case.get("true_inv_rz_deg", 0.0)),
            ],
            dtype=np.float32,
        )
        motion_metrics = _motion_strength_metrics(truth, params)
        axes[i, 0].set_ylabel(
            f"t={tp} | {case['case_id']}\n"
            f"params={_format_param_vector(params)}\n"
            f"RMS={motion_metrics['disp_rms']:.2f} vox, P95={motion_metrics['disp_p95']:.2f}, >0.5 vox={motion_metrics['pct_gt_0p5']:.1f}%",
            fontsize=8.2,
        )
        row_entry = {
            "time_index": tp,
            "case_id": str(case["case_id"]),
            "params": [float(x) for x in params],
            "disp_rms": float(motion_metrics["disp_rms"]),
        }
        for j, (method, title) in enumerate(method_cols):
            ax = axes[i, j]
            ax.imshow(truth_sl, cmap="gray", vmin=0, vmax=1, origin="lower")
            vol_sl = _normalize_slice(method_vols[method][:, :, z, frame_slot].T)
            err = np.abs(vol_sl - truth_sl)
            alpha = np.clip(err / vmax, 0.0, 1.0)
            ax.imshow(err, cmap="magma", vmin=0.0, vmax=vmax, alpha=alpha, origin="lower")
            mt = metric_by_key.get((method, tp), {})
            ax.text(
                0.02,
                0.98,
                f"SSIM {float(mt.get('ssim', 'nan')):.3f}\nPSNR {float(mt.get('psnr', 'nan')):.2f}\nMAE {float(mt.get('mae', 'nan')):.2f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                color="white",
                bbox=dict(facecolor="black", alpha=0.42, edgecolor="none", pad=2.0),
            )
            if i == 0:
                ax.set_title(title, fontsize=9.2)
            ax.set_xticks([])
            ax.set_yticks([])
        case_meta.append(row_entry)

    fig.suptitle(
        "Residual left after correction: truth anatomy as grayscale underlay, residual |Imethod-Itruth| as color overlay",
        fontsize=12.5,
    )
    _savefig(fig, out_path)
    plt.close(fig)
    return {
        "z_index": int(z),
        "methods": [{"method": m, "label": l} for m, l in method_cols],
        "cases": case_meta,
        "path": str(out_path),
    }


def build_figures(results_root: Path, subject_arg: str | None = None) -> dict[str, Any]:
    subject = _subject_from_results(results_root, subject_arg)
    gt_root = results_root / "activation_ground_truth"
    truth_4d = _load_4d(gt_root / f"{subject}_true_4d.nii.gz")
    case_rows = _read_csv(results_root / "metrics" / "one_subject_case_metrics.csv")
    frame_lookup = _frame_lookup(results_root, truth_4d.shape[-1])
    fig_dir = results_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    motion_meta = _build_motion_intuition_figure(
        truth_4d=truth_4d,
        frame_idx=_choose_reference_frame(results_root, truth_4d),
        out_path=fig_dir / "figure2_motion_intuition.png",
    )
    residual_meta = _build_residual_overlay_figure(
        results_root=results_root,
        subject=subject,
        truth_4d=truth_4d,
        case_rows=case_rows,
        out_path=fig_dir / "figure13_residual_examples.png",
        frame_lookup=frame_lookup,
    )
    manifest = {
        "subject": subject,
        "results_root": str(results_root),
        "motion_intuition": motion_meta,
        "residual_examples": residual_meta,
    }
    (results_root / "metrics" / "visual_overlay_figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Version1-style motion-intuition and residual-overlay figures for Step3/Step4 reports.")
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--subject", default=None)
    args = parser.parse_args()
    manifest = build_figures(Path(args.results_root), args.subject)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
