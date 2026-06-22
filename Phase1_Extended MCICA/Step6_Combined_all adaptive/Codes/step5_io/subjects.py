"""Subject discovery for Step5 datasets."""
from __future__ import annotations

from pathlib import Path


def discover_subjects(dataset_root: Path, prefix: str = "sub-") -> list[str]:
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root missing: {root}")
    subs = sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith(prefix) and (p / "func").exists()
    )
    return subs


def bold_path(dataset_root: Path, subject: str) -> Path:
    return Path(dataset_root) / subject / "func" / f"{subject}_task-motorloc_bold.nii.gz"
