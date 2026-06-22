"""Dataset resolution helpers for Step5."""
from __future__ import annotations

import json
from pathlib import Path


def resolve_real_root(cfg: dict) -> Path:
    return Path(cfg["datasets"]["real"]["root"]).resolve()


def resolve_synthetic_root(cfg: dict) -> Path:
    return Path(cfg["datasets"]["synthetic"]["root"]).resolve()


def is_brainweb(root: Path) -> bool:
    return "brainweb" in str(root).lower() or (root / "derivatives" / "ground_truth").exists()


def dataset_label(dataset: str) -> str:
    return "real" if dataset == "real" else "synthetic"


def write_data_manifest(cfg: dict, out_path: Path) -> None:
    manifest = {
        "real_root": str(resolve_real_root(cfg)),
        "synthetic_root": str(resolve_synthetic_root(cfg)),
        "real_subjects": cfg.get("active_real_subjects", []),
        "synthetic_subjects": cfg.get("active_synthetic_subjects", []),
        "profile": cfg.get("profile"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
