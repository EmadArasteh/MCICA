from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle
from scipy.ndimage import find_objects, label as nd_label

from .io_utils import ensure_dir, load_bold_4d, load_events_tsv, summarize_events, tr_and_duration_from_json_and_data
from .metrics import mse, psnr, ssim_3d
from .objective import CEMConfig, mcica_entropy_score, sample_voxels_for_objective
from .synthetic import build_basis_from_corrupted, generate_synthetic_cases, select_reference_timepoints_paper
from .transforms import apply_transform_from_array
from .methods import (
    AdaptiveBasisConfig,
    AmortizedConfig,
    AmortizedMCICA,
    BaselineMCICAConfig,
    FlowConfig,
    prepare_amortized_item,
    run_adaptive_basis_mcica,
    run_baseline_mcica,
    run_flow_mcica,
)

METHOD_ORDER = ["corrupted", "baseline_mcica", "amortized_mcica", "flow_mcica", "adaptive_basis_mcica"]
FIG_DPI = 260


@dataclass
class BenchmarkConfig:
    dataset_root: str
    subject: str = "sub-xp105"
    task: str = "motorloc"
    seed: int = 13
    n_train_cases: int = 18
    n_eval_cases: int = 10
    k_ref: int = 10
    n_basis: int = 100
    t_range: tuple[float, float] = (-2.5, 2.5)
    r_range_deg: tuple[float, float] = (-2.5, 2.5)
    objective_voxels: int = 3500
    use_gpu_if_available: bool = True
    require_gpu: bool = False


def _parse_csv_value(key: str, value: str):
    if key in {"case_id", "method"}:
        return str(value)
    s = str(value).strip()
    if s == "":
        return None
    try:
        if key in {"n_basis"}:
            return int(float(s))
        return float(s)
    except Exception:
        return s


def _record_key(row: Dict) -> Optional[Tuple[str, str]]:
    case_id = row.get("case_id")
    method = row.get("method")
    if case_id is None or method is None:
        return None
    return str(case_id), str(method)


def _load_existing_records(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    rows: List[Dict] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k: _parse_csv_value(k, v) for k, v in r.items()})
    return rows


def _dedupe_records(rows: List[Dict]) -> List[Dict]:
    keyed: Dict[Tuple[str, str], Dict] = {}
    extras: List[Dict] = []
    for r in rows:
        k = _record_key(r)
        if k is None:
            extras.append(r)
        else:
            keyed[k] = r
    out = list(keyed.values())
    out.extend(extras)
    out.sort(key=lambda x: (str(x.get("case_id", "")), str(x.get("method", ""))))
    return out


def _index_records(rows: List[Dict]) -> Dict[Tuple[str, str], Dict]:
    out: Dict[Tuple[str, str], Dict] = {}
    for r in rows:
        k = _record_key(r)
        if k is not None:
            out[k] = r
    return out


def _dict_to_dataclass(cfg_dict: Dict) -> BenchmarkConfig:
    d = dict(cfg_dict)
    if "t_range" in d:
        d["t_range"] = tuple(d["t_range"])
    if "r_range_deg" in d:
        d["r_range_deg"] = tuple(d["r_range_deg"])
    return BenchmarkConfig(**d)


def load_config(path: str | Path) -> BenchmarkConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _dict_to_dataclass(data)


def _compute_case_metrics(clean: np.ndarray, corrected: np.ndarray, est_params: np.ndarray, inv_params_true: np.ndarray) -> Dict[str, float]:
    out = {
        "mse": mse(clean, corrected),
        "psnr": psnr(clean, corrected),
        "ssim": ssim_3d(clean, corrected),
        "param_l2_error": float(np.linalg.norm(est_params - inv_params_true)),
        "tx_err": float(abs(est_params[0] - inv_params_true[0])),
        "ty_err": float(abs(est_params[1] - inv_params_true[1])),
        "tz_err": float(abs(est_params[2] - inv_params_true[2])),
        "rx_err": float(abs(est_params[3] - inv_params_true[3])),
        "ry_err": float(abs(est_params[4] - inv_params_true[4])),
        "rz_err": float(abs(est_params[5] - inv_params_true[5])),
    }
    return out


def _aggregate(records: List[Dict]) -> Dict[str, Dict[str, float]]:
    by_method: Dict[str, List[Dict]] = {}
    for r in records:
        by_method.setdefault(r["method"], []).append(r)

    summary: Dict[str, Dict[str, float]] = {}
    metric_keys = [
        "mse",
        "psnr",
        "ssim",
        "param_l2_error",
        "runtime_sec",
        "objective",
    ]

    for m, rows in by_method.items():
        s = {"n_cases": len(rows)}
        for k in metric_keys:
            vals = [x[k] for x in rows if x.get(k) is not None]
            if vals:
                s[f"{k}_mean"] = float(np.mean(vals))
                s[f"{k}_std"] = float(np.std(vals))
            else:
                s[f"{k}_mean"] = None
                s[f"{k}_std"] = None
        summary[m] = s
    return summary


def _write_csv(rows: List[Dict], path: Path) -> None:
    keys = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _plot_summary(summary: Dict[str, Dict[str, float]], out_dir: Path) -> None:
    methods = [m for m in summary.keys() if m != "corrupted"]

    def bar(metric: str, ylabel: str, filename: str, higher_is_better: bool):
        vals = [summary[m].get(f"{metric}_mean") for m in methods]
        errs = [summary[m].get(f"{metric}_std") for m in methods]
        plt.figure(figsize=(9, 4))
        x = np.arange(len(methods))
        plt.bar(x, vals, yerr=errs, capsize=3)
        plt.xticks(x, methods, rotation=20, ha="right")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} ({'higher is better' if higher_is_better else 'lower is better'})")
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=FIG_DPI)
        plt.close()

    bar("ssim", "SSIM", "ssim_bar.png", True)
    bar("psnr", "PSNR", "psnr_bar.png", True)
    bar("param_l2_error", "Transform L2 error", "param_err_bar.png", False)


def _plot_training_histories(
    amortized_training: Dict,
    optimization_traces: Dict[str, Dict],
    out_path: Path,
) -> bool:
    def _clean_curve(x) -> list[float]:
        if x is None:
            return []
        vals = []
        for v in x:
            try:
                fv = float(v)
            except Exception:
                continue
            if np.isfinite(fv):
                vals.append(fv)
        return vals

    amort_curve = _clean_curve((amortized_training or {}).get("train_loss_curve"))
    baseline_curve = _clean_curve((optimization_traces.get("baseline_mcica", {}) or {}).get("objective_trace"))
    flow_curve = _clean_curve((optimization_traces.get("flow_mcica", {}) or {}).get("objective_trace"))
    adaptive_curve = _clean_curve((optimization_traces.get("adaptive_basis_mcica", {}) or {}).get("objective_trace"))

    have_any = bool(amort_curve or baseline_curve or flow_curve or adaptive_curve)
    if not have_any:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    ax0 = axes[0]
    if amort_curve:
        ax0.plot(np.arange(1, len(amort_curve) + 1), amort_curve, color="#2ca02c", lw=2.0, marker="o", ms=3.0)
        ax0.set_title("Amortized MCICA training loss")
        ax0.set_xlabel("Epoch")
        ax0.set_ylabel("Loss")
        ax0.grid(alpha=0.25)
    else:
        ax0.text(0.5, 0.5, "No amortized training curve", ha="center", va="center", fontsize=10)
        ax0.axis("off")

    ax1 = axes[1]
    plotted = False
    if baseline_curve:
        ax1.plot(np.arange(len(baseline_curve)), baseline_curve, label="Baseline objective", color="#1f77b4", lw=2.0)
        plotted = True
    if flow_curve:
        ax1.plot(np.arange(len(flow_curve)), flow_curve, label="Flow objective", color="#ff7f0e", lw=2.0)
        plotted = True
    if adaptive_curve:
        ax1.plot(np.arange(len(adaptive_curve)), adaptive_curve, label="Adaptive objective", color="#d62728", lw=2.0)
        plotted = True
    if plotted:
        ax1.set_title("Optimization history (objective traces)")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Objective")
        ax1.grid(alpha=0.25)
        ax1.legend(fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No objective traces", ha="center", va="center", fontsize=10)
        ax1.axis("off")

    fig.suptitle("Training / Optimization Histories", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return True


def _write_data_structure_text(cfg: BenchmarkConfig, checks: Dict, out_path: Path) -> None:
    subject = cfg.subject
    task = cfg.task
    root = Path(cfg.dataset_root)
    lines = [
        "MCICA Data Structure Used",
        "=========================",
        f"dataset_root: {root}",
        "",
        "Layout:",
        f"{root.name}/",
        f"  task-{task}_events.tsv",
        f"  task-{task}_bold.json",
        f"  {subject}/",
        "    func/",
        f"      {subject}_task-{task}_bold.nii.gz",
        f"      {subject}_task-{task}_bold.json",
        "",
        "Data checks:",
        f"  n_timepoints: {checks['n_timepoints']}",
        f"  tr_seconds: {checks['tr_seconds']}",
        f"  run_duration_seconds: {checks['run_duration_seconds']}",
        f"  events_within_run: {checks['events_within_run']}",
        f"  n_events: {checks['event_summary']['n_events']}",
        f"  last_event_end: {checks['event_summary']['last_end']}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_slice_comparison(
    clean: np.ndarray,
    method_vols: Dict[str, np.ndarray],
    metrics_by_method: Dict[str, Dict[str, float]],
    out_path: Path,
    target_timepoint_idx: Optional[int] = None,
    case_id: Optional[str] = None,
) -> None:
    labels = {
        "corrupted": "Corrupted",
        "baseline_mcica": "Baseline MCICA",
        "amortized_mcica": "Amortized MCICA",
        "flow_mcica": "Flow MCICA",
        "adaptive_basis_mcica": "Adaptive Basis MCICA",
    }
    z_slices = [int(clean.shape[2] * 0.35), int(clean.shape[2] * 0.50), int(clean.shape[2] * 0.65)]
    z_slices = [max(0, min(clean.shape[2] - 1, z)) for z in z_slices]
    cols = ["clean"] + METHOD_ORDER
    n_rows = len(z_slices)
    n_cols = len(cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.55 * n_cols, 2.55 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    vmin = float(np.percentile(clean, 2))
    vmax = float(np.percentile(clean, 98))

    # Error hotspot threshold for circle annotations:
    # use high percentile across all shown methods/slices.
    err_vals = []
    for m in METHOD_ORDER:
        vv = method_vols.get(m)
        if vv is None:
            continue
        for z in z_slices:
            err_vals.append(np.abs(vv[:, :, z] - clean[:, :, z]).reshape(-1))
    if err_vals:
        err_cat = np.concatenate(err_vals, axis=0)
        hotspot_thr = float(np.percentile(err_cat, 98.5))
    else:
        hotspot_thr = 0.0

    def _hotspot_circles(err_sl: np.ndarray, threshold: float) -> List[tuple[float, float, float]]:
        if threshold <= 0.0:
            return []
        mask = err_sl >= threshold
        if not np.any(mask):
            return []
        lbl, n_comp = nd_label(mask)
        if int(n_comp) <= 0:
            return []
        min_area = max(10, int(0.002 * err_sl.size))
        out: List[tuple[float, float, float, float]] = []
        for i, slc in enumerate(find_objects(lbl), start=1):
            if slc is None:
                continue
            reg = lbl[slc] == i
            area = int(np.count_nonzero(reg))
            if area < min_area:
                continue
            ys, xs = np.where(reg)
            y0, x0 = int(slc[0].start), int(slc[1].start)
            cy = float(y0 + np.mean(ys))
            cx = float(x0 + np.mean(xs))
            h = int(slc[0].stop - slc[0].start)
            w = int(slc[1].stop - slc[1].start)
            rad = float(0.65 * max(h, w))
            score = float(np.max(err_sl[slc][reg]))
            out.append((score, cx, cy, rad))
        out.sort(key=lambda x: x[0], reverse=True)
        top = out[:3]
        return [(x[1], x[2], x[3]) for x in top]

    for i, z in enumerate(z_slices):
        for j, m in enumerate(cols):
            ax = axes[i, j]
            if m == "clean":
                vol = clean
                title = "Clean (target)"
            else:
                vol = method_vols[m]
                title = labels[m]
                mt = metrics_by_method.get(m, {})
                if mt.get("ssim") is not None and mt.get("psnr") is not None:
                    title += f"\nSSIM {mt['ssim']:.3f} | PSNR {mt['psnr']:.2f}"
            sl = vol[:, :, z].T
            ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
            if m != "clean":
                err_sl = np.abs((vol[:, :, z] - clean[:, :, z]).T)
                for cx, cy, rad in _hotspot_circles(err_sl, hotspot_thr):
                    ax.add_patch(Circle((cx, cy), radius=rad, fill=False, edgecolor="#f1c40f", linewidth=1.3))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=8)
            if j == 0:
                ax.set_ylabel(f"Axial z={z}", fontsize=8)
    meta = []
    if case_id is not None:
        meta.append(f"case={case_id}")
    if target_timepoint_idx is not None:
        meta.append(f"target_t={int(target_timepoint_idx)}")
    meta_txt = f" ({', '.join(meta)})" if meta else ""
    fig.suptitle(
        "Slice-level comparison: clean vs corrupted vs correction methods"
        + meta_txt
        + f"; circles show |error| hotspots (>|P98.5|={hotspot_thr:.3g})",
        fontsize=10.5,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _plot_slice_error_map(clean: np.ndarray, method_vols: Dict[str, np.ndarray], out_path: Path) -> None:
    labels = {
        "corrupted": "Corrupted |error|",
        "baseline_mcica": "Baseline |error|",
        "amortized_mcica": "Amortized |error|",
        "flow_mcica": "Flow |error|",
        "adaptive_basis_mcica": "Adaptive |error|",
    }
    z_slices = [int(clean.shape[2] * 0.35), int(clean.shape[2] * 0.50), int(clean.shape[2] * 0.65)]
    z_slices = [max(0, min(clean.shape[2] - 1, z)) for z in z_slices]
    n_rows = len(z_slices)
    n_cols = len(METHOD_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.65 * n_cols, 2.55 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    vmax = float(np.percentile(np.abs(method_vols["corrupted"] - clean), 99))
    for i, z in enumerate(z_slices):
        for j, m in enumerate(METHOD_ORDER):
            ax = axes[i, j]
            err = np.abs(method_vols[m] - clean)
            sl = err[:, :, z].T
            ax.imshow(sl, cmap="inferno", vmin=0.0, vmax=vmax, origin="lower")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(labels[m], fontsize=8)
            if j == 0:
                ax.set_ylabel(f"Axial z={z}", fontsize=8)
    fig.suptitle("Absolute error maps relative to clean target (same case/timepoint as comparison figure)", fontsize=10.8, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _objective_curve_for_case(case, ref_sub: np.ndarray, voxel_idx: np.ndarray, out_dir: Path):
    alphas = np.linspace(0.0, 1.4, 15)
    scores = []
    displacements = []

    for a in alphas:
        p = case.true_inverse_params * float(a)
        vol = apply_transform_from_array(case.corrupted_volume, p, order=1)
        x = vol.reshape(-1)[voxel_idx]
        sc = mcica_entropy_score(x, ref_sub)
        scores.append(sc)
        displacements.append(float(np.linalg.norm(p)))

    plt.figure(figsize=(6, 4))
    plt.plot(displacements, scores, marker="o")
    plt.xlabel("Correction displacement norm")
    plt.ylabel("MCICA objective H(Y)-H(X)")
    plt.title("Objective curve vs displacement")
    plt.tight_layout()
    plt.savefig(out_dir / "objective_curve.png", dpi=FIG_DPI)
    plt.close()

    with open(out_dir / "objective_curve.json", "w", encoding="utf-8") as f:
        json.dump({"displacements": displacements, "scores": scores}, f, indent=2)


def run_benchmark(cfg: BenchmarkConfig, output_dir: str | Path) -> Dict:
    out_dir = ensure_dir(output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    dataset_root = Path(cfg.dataset_root)
    bold_path = dataset_root / cfg.subject / "func" / f"{cfg.subject}_task-{cfg.task}_bold.nii.gz"
    bold_json = dataset_root / cfg.subject / "func" / f"{cfg.subject}_task-{cfg.task}_bold.json"
    task_json = dataset_root / f"task-{cfg.task}_bold.json"
    events_path = dataset_root / f"task-{cfg.task}_events.tsv"

    bold_4d, _ = load_bold_4d(bold_path)
    n_t = bold_4d.shape[-1]
    timing = tr_and_duration_from_json_and_data(bold_json, task_json, n_t)
    events = load_events_tsv(events_path)
    event_summary = summarize_events(events)

    checks = {
        "n_timepoints": int(n_t),
        "tr_seconds": timing["tr"],
        "run_duration_seconds": timing["duration"],
        "event_summary": event_summary,
        "events_within_run": bool(event_summary["last_end"] <= timing["duration"] + 1e-6),
    }
    _write_data_structure_text(cfg, checks, fig_dir / "data_structure.txt")

    print(f"[benchmark] Loaded BOLD shape: {bold_4d.shape}")
    print(f"[benchmark] TR={timing['tr']}s, run={timing['duration']}s, events_within_run={checks['events_within_run']}")

    existing_records = _dedupe_records(_load_existing_records(out_dir / "case_metrics.csv"))
    existing_index = _index_records(existing_records)
    print(f"[benchmark] Existing records loaded: {len(existing_records)}")

    def _is_finite_number(x) -> bool:
        try:
            if x is None:
                return False
            fx = float(x)
            return bool(np.isfinite(fx))
        except Exception:
            return False

    def _record_complete_for_method(row: Optional[Dict], method: str) -> bool:
        if not isinstance(row, dict):
            return False
        # All stored rows should at least have the core image/runtime metrics.
        required = ["ssim", "psnr", "param_l2_error", "runtime_sec"]
        for k in required:
            if not _is_finite_number(row.get(k)):
                return False
        # Objective-bearing methods should have objective stored for reporting.
        if method in {"baseline_mcica", "amortized_mcica", "flow_mcica", "adaptive_basis_mcica"}:
            if not _is_finite_number(row.get("objective")):
                return False
        return True

    existing_summary_payload: Dict = {}
    existing_summary = out_dir / "summary.json"
    if existing_summary.exists():
        try:
            with open(existing_summary, "r", encoding="utf-8") as f:
                existing_summary_payload = json.load(f)
        except Exception:
            existing_summary_payload = {}

    ref_ensemble, ref_info = select_reference_timepoints_paper(
        bold_4d=bold_4d,
        k_ref=cfg.k_ref,
        downsample_stride=4,
        max_voxels=6000,
    )

    train_cases = generate_synthetic_cases(
        bold_4d=bold_4d,
        n_cases=cfg.n_train_cases,
        rng=np.random.default_rng(cfg.seed + 11),
        t_range=cfg.t_range,
        r_range_deg=cfg.r_range_deg,
        k_ref=cfg.k_ref,
        preselected_reference_ensemble=ref_ensemble,
        preselected_reference_info=ref_info,
    )
    eval_cases = generate_synthetic_cases(
        bold_4d=bold_4d,
        n_cases=cfg.n_eval_cases,
        rng=np.random.default_rng(cfg.seed + 29),
        t_range=cfg.t_range,
        r_range_deg=cfg.r_range_deg,
        k_ref=cfg.k_ref,
        preselected_reference_ensemble=ref_ensemble,
        preselected_reference_info=ref_info,
    )
    print(f"[benchmark] Synthetic cases: train={cfg.n_train_cases}, eval={cfg.n_eval_cases}")

    use_cuda = bool(cfg.use_gpu_if_available and torch.cuda.is_available())
    if cfg.require_gpu and not use_cuda:
        raise RuntimeError(
            "GPU was requested (require_gpu=true) but CUDA is not available. "
            "Submit to a GPU node or disable require_gpu."
        )
    device = "cuda" if use_cuda else "cpu"

    c0 = eval_cases[0]
    visual_case_id = c0.case_id
    visual_target_timepoint = int(c0.target_idx)
    visual_reference_indices = (
        [int(x) for x in np.asarray(c0.reference_indices).reshape(-1).tolist()]
        if getattr(c0, "reference_indices", None) is not None
        else []
    )
    visual_comp_path = fig_dir / f"slice_comparison_{visual_case_id}.png"
    visual_err_path = fig_dir / f"slice_error_{visual_case_id}.png"
    vis_payload_existing = existing_summary_payload.get("visualization", {})
    if not isinstance(vis_payload_existing, dict):
        vis_payload_existing = {}
    has_hotspot_overlay = bool(vis_payload_existing.get("slice_hotspot_overlay", False))
    need_visual = (not (visual_comp_path.exists() and visual_err_path.exists())) or (not has_hotspot_overlay)

    existing_opt_traces = existing_summary_payload.get("optimization_traces", {})
    if not isinstance(existing_opt_traces, dict):
        existing_opt_traces = {}

    def _has_objective_trace(method_name: str) -> bool:
        d = existing_opt_traces.get(method_name, {})
        if not isinstance(d, dict):
            return False
        tr = d.get("objective_trace")
        return isinstance(tr, list) and len(tr) > 0

    need_opt_trace = {
        "baseline_mcica": not _has_objective_trace("baseline_mcica"),
        "flow_mcica": not _has_objective_trace("flow_mcica"),
        "adaptive_basis_mcica": not _has_objective_trace("adaptive_basis_mcica"),
    }
    need_any_opt_trace = any(need_opt_trace.values())

    need_amortized_eval = any(
        not _record_complete_for_method(existing_index.get((c.case_id, "amortized_mcica")), "amortized_mcica")
        for c in eval_cases
    )
    existing_amortized_training = existing_summary_payload.get("amortized_training", {})
    if not isinstance(existing_amortized_training, dict):
        existing_amortized_training = {}
    amort_curve_existing = existing_amortized_training.get("train_loss_curve")
    need_amortized_curve = not (isinstance(amort_curve_existing, list) and len(amort_curve_existing) > 0)
    need_amortized = need_amortized_eval or need_visual or need_amortized_curve

    amort_cfg = AmortizedConfig()
    amort_model: Optional[AmortizedMCICA] = None
    amort_train_info = {"final_loss": None, "train_loss_curve": []}

    if need_amortized:
        train_items = []
        feature_dim = None
        for c in train_cases:
            _, b_mat = build_basis_from_corrupted(
                c.corrupted_volume,
                rng,
                n_basis=cfg.n_basis,
                t_range=cfg.t_range,
                r_range_deg=cfg.r_range_deg,
                reference_volumes=c.reference_volumes,
                include_identity=True,
            )
            vox_idx = sample_voxels_for_objective(c.reference_volumes, cfg.objective_voxels, rng)
            item = prepare_amortized_item(
                corrupted_volume=c.corrupted_volume,
                reference_volumes=c.reference_volumes,
                basis_matrix=b_mat,
                voxel_idx=vox_idx,
                cfg=amort_cfg,
            )
            train_items.append(item)
            if feature_dim is None:
                feature_dim = int(item["feature"].shape[0])

        amort_model = AmortizedMCICA(
            n_basis=cfg.n_basis,
            n_ref=cfg.k_ref,
            input_dim=int(feature_dim),
            device=device,
            cfg=amort_cfg,
        )
        print(f"[benchmark] Training amortized model on device={device} ...")
        amort_train_info = amort_model.fit(train_items)
        print("[benchmark] Amortized training done.")
    else:
        amort_train_info = existing_amortized_training or amort_train_info

    cem_cfg = CEMConfig()
    baseline_cfg = BaselineMCICAConfig(
        no_comps=int(max(6, min(35, cfg.n_basis - 1))),
        no_basis=int(max(8, min(50, cfg.n_basis))),
    )
    adaptive_cfg = AdaptiveBasisConfig()
    flow_cfg = FlowConfig()

    new_records: List[Dict] = []
    optimization_traces: Dict[str, Dict] = dict(existing_opt_traces)

    def _checkpoint_records() -> None:
        records_chk = _dedupe_records(existing_records + new_records)
        _write_csv(records_chk, out_dir / "case_metrics.csv")

    visual_clean = c0.clean_volume
    visual_vols: Dict[str, np.ndarray] = {"corrupted": c0.corrupted_volume}

    for i_case, c in enumerate(eval_cases):
        print(f"[benchmark] Eval case {i_case + 1}/{len(eval_cases)}: {c.case_id}")
        case_id = c.case_id
        clean = c.clean_volume
        corr = c.corrupted_volume

        missing_eval_methods = [
            m
            for m in METHOD_ORDER
            if not _record_complete_for_method(existing_index.get((case_id, m)), m)
        ]
        need_case_visual = need_visual and case_id == visual_case_id
        need_case_trace = need_any_opt_trace and case_id == visual_case_id
        if not missing_eval_methods and not need_case_visual and not need_case_trace:
            continue

        vox_idx = sample_voxels_for_objective(c.reference_volumes, cfg.objective_voxels, rng)
        basis_params, basis_mat = build_basis_from_corrupted(
            c.corrupted_volume,
            rng,
            n_basis=cfg.n_basis,
            t_range=cfg.t_range,
            r_range_deg=cfg.r_range_deg,
            reference_volumes=c.reference_volumes,
            include_identity=True,
        )

        if "corrupted" in missing_eval_methods:
            r0 = {
                "case_id": case_id,
                "method": "corrupted",
                "objective": None,
                "runtime_sec": 0.0,
                "n_basis": 0,
            }
            r0.update(_compute_case_metrics(clean, corr, np.zeros(6, dtype=np.float32), c.true_inverse_params))
            new_records.append(r0)
            _checkpoint_records()

        if need_case_visual:
            visual_vols["corrupted"] = corr

        do_baseline = (
            ("baseline_mcica" in missing_eval_methods)
            or (need_case_visual and "baseline_mcica" not in visual_vols)
            or (need_case_trace and need_opt_trace.get("baseline_mcica", False))
        )
        if do_baseline:
            t0 = time.time()
            out_b = run_baseline_mcica(
                corrupted_volume=c.corrupted_volume,
                reference_volumes=c.reference_volumes,
                basis_params=basis_params,
                basis_matrix=basis_mat,
                voxel_idx=vox_idx,
                rng=rng,
                cem_config=cem_cfg,
                t_range=cfg.t_range,
                r_range_deg=cfg.r_range_deg,
                baseline_config=baseline_cfg,
            )
            dt = time.time() - t0
            if "baseline_mcica" in missing_eval_methods:
                rb = {
                    "case_id": case_id,
                    "method": out_b["method"],
                    "objective": out_b["objective"],
                    "runtime_sec": float(dt),
                    "n_basis": out_b["n_basis"],
                }
                rb.update(_compute_case_metrics(clean, out_b["corrected_volume"], out_b["estimated_params"], c.true_inverse_params))
                new_records.append(rb)
                _checkpoint_records()
            if need_case_visual:
                visual_vols["baseline_mcica"] = out_b["corrected_volume"]
            if need_case_trace and need_opt_trace.get("baseline_mcica", False):
                meta = out_b.get("optimization_meta", {}) if isinstance(out_b, dict) else {}
                if isinstance(meta, dict):
                    optimization_traces["baseline_mcica"] = {
                        "objective_trace": list(meta.get("objective_trace", []) or []),
                        "lambda_final": float(meta.get("lambda_final", 0.0)),
                        "mode": str(meta.get("mode", "joint_eq1113")),
                    }
                    need_opt_trace["baseline_mcica"] = False

        do_amortized = (
            ("amortized_mcica" in missing_eval_methods)
            or (need_case_visual and "amortized_mcica" not in visual_vols)
        )
        if do_amortized:
            if amort_model is None:
                raise RuntimeError("Internal error: amortized model is required but was not initialized.")
            t0 = time.time()
            out_a = amort_model.infer(
                corrupted_volume=c.corrupted_volume,
                reference_volumes=c.reference_volumes,
                basis_params=basis_params,
                basis_matrix=basis_mat,
            )
            dt = time.time() - t0
            if "amortized_mcica" in missing_eval_methods:
                ref_sub = c.reference_volumes.reshape(c.reference_volumes.shape[0], -1)[:, vox_idx]
                corr_sub = out_a["corrected_volume"].reshape(-1)[vox_idx]
                try:
                    amort_objective = float(mcica_entropy_score(corr_sub, ref_sub))
                except Exception:
                    amort_objective = None
                ra = {
                    "case_id": case_id,
                    "method": out_a["method"],
                    "objective": amort_objective,
                    "runtime_sec": float(dt),
                    "n_basis": out_a["n_basis"],
                }
                ra.update(_compute_case_metrics(clean, out_a["corrected_volume"], out_a["estimated_params"], c.true_inverse_params))
                new_records.append(ra)
                _checkpoint_records()
            if need_case_visual:
                visual_vols["amortized_mcica"] = out_a["corrected_volume"]

        do_flow = (
            ("flow_mcica" in missing_eval_methods)
            or (need_case_visual and "flow_mcica" not in visual_vols)
            or (need_case_trace and need_opt_trace.get("flow_mcica", False))
        )
        if do_flow:
            t0 = time.time()
            out_f = run_flow_mcica(
                corrupted_volume=c.corrupted_volume,
                reference_volumes=c.reference_volumes,
                basis_params=basis_params,
                basis_matrix=basis_mat,
                voxel_idx=vox_idx,
                device=device,
                cfg=flow_cfg,
            )
            dt = time.time() - t0
            if "flow_mcica" in missing_eval_methods:
                rf = {
                    "case_id": case_id,
                    "method": out_f["method"],
                    "objective": out_f["objective"],
                    "runtime_sec": float(dt),
                    "n_basis": out_f["n_basis"],
                }
                rf.update(_compute_case_metrics(clean, out_f["corrected_volume"], out_f["estimated_params"], c.true_inverse_params))
                new_records.append(rf)
                _checkpoint_records()
            if need_case_visual:
                visual_vols["flow_mcica"] = out_f["corrected_volume"]
            if need_case_trace and need_opt_trace.get("flow_mcica", False):
                meta = out_f.get("optimization_meta", {}) if isinstance(out_f, dict) else {}
                if isinstance(meta, dict):
                    optimization_traces["flow_mcica"] = {
                        "objective_trace": list(meta.get("objective_trace", []) or []),
                        "loss_trace": list(meta.get("loss_trace", []) or []),
                        "p_entropy_trace": list(meta.get("p_entropy_trace", []) or []),
                    }
                    need_opt_trace["flow_mcica"] = False

        do_adaptive = (
            ("adaptive_basis_mcica" in missing_eval_methods)
            or (need_case_visual and "adaptive_basis_mcica" not in visual_vols)
            or (need_case_trace and need_opt_trace.get("adaptive_basis_mcica", False))
        )
        if do_adaptive:
            t0 = time.time()
            out_ad = run_adaptive_basis_mcica(
                corrupted_volume=c.corrupted_volume,
                reference_volumes=c.reference_volumes,
                voxel_idx=vox_idx,
                rng=rng,
                basis_cfg=adaptive_cfg,
                cem_config=cem_cfg,
            )
            dt = time.time() - t0
            if "adaptive_basis_mcica" in missing_eval_methods:
                rad = {
                    "case_id": case_id,
                    "method": out_ad["method"],
                    "objective": out_ad["objective"],
                    "runtime_sec": float(dt),
                    "n_basis": out_ad["n_basis"],
                }
                rad.update(_compute_case_metrics(clean, out_ad["corrected_volume"], out_ad["estimated_params"], c.true_inverse_params))
                new_records.append(rad)
                _checkpoint_records()
            if need_case_visual:
                visual_vols["adaptive_basis_mcica"] = out_ad["corrected_volume"]
            if need_case_trace and need_opt_trace.get("adaptive_basis_mcica", False):
                meta = out_ad.get("optimization_meta", {}) if isinstance(out_ad, dict) else {}
                if isinstance(meta, dict):
                    optimization_traces["adaptive_basis_mcica"] = {
                        "objective_trace": list(meta.get("objective_trace", []) or []),
                        "population_mean_objective_trace": list(meta.get("population_mean_objective_trace", []) or []),
                    }
                    need_opt_trace["adaptive_basis_mcica"] = False

    records = _dedupe_records(existing_records + new_records)
    index = _index_records(records)
    summary = _aggregate(records)
    print(f"[benchmark] New records added this run: {len(new_records)}")

    # Objective curve for feasibility (first eval case).
    objective_curve_png = fig_dir / "objective_curve.png"
    objective_curve_json = fig_dir / "objective_curve.json"
    if (not objective_curve_png.exists()) or (not objective_curve_json.exists()):
        vox_idx0 = sample_voxels_for_objective(c0.reference_volumes, cfg.objective_voxels, rng)
        ref_sub0 = c0.reference_volumes.reshape(c0.reference_volumes.shape[0], -1)[:, vox_idx0]
        _objective_curve_for_case(c0, ref_sub0, vox_idx0, fig_dir)

    # Slice-level visualizations for first eval case.
    if need_visual and all(m in visual_vols for m in METHOD_ORDER):
        metrics_by_method: Dict[str, Dict[str, float]] = {}
        for m in METHOD_ORDER:
            row = index.get((visual_case_id, m))
            if row is None:
                continue
            metrics_by_method[m] = {
                "ssim": row.get("ssim"),
                "psnr": row.get("psnr"),
                "param_l2_error": row.get("param_l2_error"),
            }
        _plot_slice_comparison(
            visual_clean,
            visual_vols,
            metrics_by_method,
            visual_comp_path,
            target_timepoint_idx=visual_target_timepoint,
            case_id=visual_case_id,
        )
        _plot_slice_error_map(visual_clean, visual_vols, visual_err_path)

    training_history_path = fig_dir / "training_history.png"
    training_history_exists = _plot_training_histories(
        amortized_training=amort_train_info,
        optimization_traces=optimization_traces,
        out_path=training_history_path,
    )
    if (not training_history_exists) and training_history_path.exists():
        training_history_exists = True

    _write_csv(records, out_dir / "case_metrics.csv")
    _plot_summary(summary, fig_dir)

    artifact = {
        "config": cfg.__dict__,
        "dataset_checks": checks,
        "device": device,
        "postprocessing": {
            "extended_sharp_reconstruction": True,
            "extended_reconstruction_mode": "param_transform",
            "extended_topk_sparsify": 4,
        },
        "amortized_training": amort_train_info,
        "optimization_traces": optimization_traces,
        "summary": summary,
        "resume_stats": {
            "existing_records_loaded": len(existing_records),
            "new_records_added": len(new_records),
            "total_records_written": len(records),
            "expected_total_records": int(cfg.n_eval_cases * len(METHOD_ORDER)),
        },
        "visualization": {
            "slice_case_id": visual_case_id,
            "slice_target_timepoint_index": int(visual_target_timepoint),
            "slice_reference_indices": visual_reference_indices,
            "slice_hotspot_overlay": True,
            "slice_hotspot_threshold_percentile": 98.5,
            "slice_comparison_figure": f"figures/{visual_comp_path.name}",
            "slice_error_figure": f"figures/{visual_err_path.name}",
            "data_structure_text": "figures/data_structure.txt",
            "training_history_figure": f"figures/{training_history_path.name}" if training_history_exists else None,
        },
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    return artifact
