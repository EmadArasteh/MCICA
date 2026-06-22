"""Dataset helpers for Step4 synthetic MCICA benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

BRAINWEB_DATA_ROOT = Path(
    "/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs"
)
SIMTB_DATA_ROOT = Path(
    "/scratch/earasteh/MCICA/Data/simtb-master/generated/clean_noiseless_pseudo3d_motorloc_allsubs"
)
DEFAULT_SUBJECT = "sub-bw01"
DEFAULT_TASK = "motorloc"


def resolve_dataset_root(data_root: str | Path | None = None) -> Path:
    root = Path(data_root) if data_root else BRAINWEB_DATA_ROOT
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    return root.resolve()


def is_brainweb_dataset(dataset_root: str | Path) -> bool:
    root = Path(dataset_root)
    if "BrainWeb" in str(root) or "brainweb_synthetic" in root.name:
        return True
    manifest = root / "derivatives" / "ground_truth" / "brainweb_synthetic_manifest.json"
    if manifest.exists():
        return True
    desc = root / "dataset_description.json"
    if desc.exists():
        try:
            data = json.loads(desc.read_text(encoding="utf-8"))
            if data.get("SyntheticDataset") and "BrainWeb" in str(data.get("Name", "")):
                return True
        except Exception:
            pass
    return False


def is_simtb_dataset(dataset_root: str | Path) -> bool:
    root = Path(dataset_root)
    if "simtb" in str(root).lower() or "pseudo3d" in root.name:
        return True
    return (root / "dataset_export_manifest.json").exists()


def dataset_metadata(dataset_root: str | Path) -> tuple[str, str]:
    root = Path(dataset_root)
    if is_brainweb_dataset(root):
        name = "BrainWeb anatomical synthetic motorloc BOLD"
        desc = (
            "Controlled synthetic fMRI benchmark using BrainWeb ICBM Normal T1 anatomy "
            "resampled to the motorloc fMRI grid with injected HRF-convolved BOLD activation. "
            "This is not real fMRI and does not use SimTB pseudo-3D embedding."
        )
        manifest_path = root / "derivatives" / "ground_truth" / "brainweb_synthetic_manifest.json"
        if manifest_path.exists():
            try:
                mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                desc = mf.get("bold_model", desc)
            except Exception:
                pass
        return name, desc

    if is_simtb_dataset(root):
        export = root / "dataset_export_manifest.json"
        label = "clean_noiseless pseudo-3D SimTB embedding"
        desc = (
            "Controlled synthetic voxelwise BOLD benchmark built from clean_noiseless "
            "pseudo-3D SimTB data."
        )
        if export.exists():
            try:
                mf = json.loads(export.read_text(encoding="utf-8"))
                label = str(mf.get("label", label))
                desc = str(mf.get("benchmark_context", desc))
            except Exception:
                pass
        return label, desc

    desc_path = root / "dataset_description.json"
    if desc_path.exists():
        try:
            data = json.loads(desc_path.read_text(encoding="utf-8"))
            return str(data.get("Name", root.name)), str(data.get("Description", ""))
        except Exception:
            pass
    return root.name, "Synthetic BOLD benchmark dataset"


def load_brainweb_manifest(dataset_root: str | Path) -> dict:
    path = Path(dataset_root) / "derivatives" / "ground_truth" / "brainweb_synthetic_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_subject_manifest(dataset_root: str | Path, subject: str) -> dict:
    root = Path(dataset_root)
    path = root / "derivatives" / "ground_truth" / subject / f"{subject}_manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}
