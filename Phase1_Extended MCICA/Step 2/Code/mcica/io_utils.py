from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np


def load_bold_4d(nifti_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a 4D BOLD NIfTI and return data + affine.

    Data is float32 to keep memory manageable.
    """
    img = nib.load(str(nifti_path))
    data = img.get_fdata(dtype=np.float32)
    return data, img.affine


def load_json(path: str | Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_events_tsv(path: str | Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def tr_and_duration_from_json_and_data(
    bold_json_path: str | Path, task_json_path: str | Path, n_timepoints: int
) -> Dict[str, float]:
    sub_j = load_json(bold_json_path)
    task_j = load_json(task_json_path)
    tr_sub = float(sub_j["RepetitionTime"])
    tr_task = float(task_j["RepetitionTime"])
    if abs(tr_sub - tr_task) > 1e-6:
        raise ValueError(f"TR mismatch: subject json {tr_sub} vs task json {tr_task}")
    return {
        "tr": tr_sub,
        "duration": tr_sub * float(n_timepoints),
    }


def summarize_events(events: List[Dict[str, str]]) -> Dict:
    if not events:
        return {
            "n_events": 0,
            "last_end": 0.0,
            "trial_type_counts": {},
        }

    trial_type_counts: Dict[str, int] = {}
    last_end = 0.0
    for row in events:
        onset = float(row["onset"])
        duration = float(row["duration"])
        last_end = max(last_end, onset + duration)
        tt = row.get("trial_type", "")
        trial_type_counts[tt] = trial_type_counts.get(tt, 0) + 1
    return {
        "n_events": len(events),
        "last_end": last_end,
        "trial_type_counts": trial_type_counts,
    }


def choose_reference_indices(target_idx: int, n_timepoints: int, k_ref: int = 10) -> np.ndarray:
    """Pick k reference timepoints away from the target index.

    This mirrors the "relatively motionless subseries" idea while keeping selection deterministic.
    """
    all_idx = np.arange(n_timepoints)
    # Prefer frames not too close to target to avoid accidental leakage of nearly identical volume.
    keep = all_idx[np.abs(all_idx - target_idx) >= 3]
    if len(keep) < k_ref:
        keep = all_idx[all_idx != target_idx]
    if len(keep) <= k_ref:
        return keep
    # Evenly spaced deterministic selection
    picks = np.linspace(0, len(keep) - 1, num=k_ref, dtype=int)
    return keep[picks]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
