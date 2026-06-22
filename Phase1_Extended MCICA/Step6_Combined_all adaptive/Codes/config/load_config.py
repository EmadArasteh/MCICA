"""Load and resolve Step5 YAML configuration."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent / "step5_config.yaml"


def load_config(path: str | Path | None = None, profile: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with cfg_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if profile:
        cfg["profile"] = profile
    prof = str(cfg.get("profile", "full"))
    if prof == "smoke":
        cfg["active_real_subjects"] = [cfg["smoke"]["real_subject"]]
        cfg["active_synthetic_subjects"] = [cfg["smoke"]["synthetic_subject"]]
        cfg["n_timepoints"] = int(cfg["smoke"]["n_timepoints"])
        cfg["sweep_pool_sizes"] = list(cfg["sweep"]["smoke_pool_sizes"])
        cfg["sweep_pca_components"] = list(cfg["sweep"]["smoke_pca_components"])
    else:
        cfg["active_real_subjects"] = list(cfg["datasets"]["real"]["subjects"])
        cfg["active_synthetic_subjects"] = list(cfg["datasets"]["synthetic"]["subjects"])
        cfg["n_timepoints"] = int(cfg["full"]["n_timepoints"])
        cfg["sweep_pool_sizes"] = list(cfg["sweep"]["pool_sizes"])
        cfg["sweep_pca_components"] = list(cfg["sweep"]["pca_components"])
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def profile_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    prof = str(cfg.get("profile", "full"))
    if prof == "smoke":
        return dict(cfg.get("smoke", {}))
    return dict(cfg.get("full", {}))
