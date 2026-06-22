from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np


def require_mcflirt() -> str:
    exe = shutil.which("mcflirt")
    if not exe:
        raise RuntimeError(
            "FSL MCFLIRT is enabled but `mcflirt` is not on PATH. "
            "Load FSL first, for example: module load fsl/6.0.7.20"
        )
    return exe


def save_4d_nifti_txyz(vol_txyz: np.ndarray, affine: np.ndarray, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(vol_txyz, dtype=np.float32).transpose(1, 2, 3, 0)
    nib.save(nib.Nifti1Image(arr, affine), str(out))


def load_4d_nifti_txyz(path: str | Path) -> np.ndarray:
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    return data.transpose(3, 0, 1, 2).astype(np.float32)


def run_mcflirt(
    corrupted_4d_txyz: np.ndarray,
    affine: np.ndarray,
    out_dir: str | Path,
    prefix: str,
    cost: str = "normcorr",
    reffile: str | Path | None = None,
    sinc_final: bool = False,
    method_name: str = "fsl_mcflirt",
    output_suffix: str = "fsl_mcflirt",
) -> Dict[str, object]:
    require_mcflirt()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    in_path = (out / f"{prefix}_fsl_input.nii.gz").resolve()
    out_base = (out / f"{prefix}_{output_suffix}").resolve()
    save_4d_nifti_txyz(corrupted_4d_txyz, affine, in_path)
    cmd = [
        "mcflirt",
        "-in",
        str(in_path),
        "-out",
        str(out_base),
        "-cost",
        str(cost),
        "-plots",
        "-mats",
    ]
    if reffile is not None:
        cmd.extend(["-reffile", str(Path(reffile).resolve())])
    if sinc_final:
        cmd.append("-sinc_final")
    proc = subprocess.run(cmd, cwd=out, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    out_path = out_base.with_suffix(".nii.gz")
    if not out_path.exists():
        candidate = Path(str(out_base) + ".nii.gz")
        out_path = candidate if candidate.exists() else out_base
    corrected = load_4d_nifti_txyz(out_path)
    par_path = Path(str(out_base) + ".par")
    params = None
    if par_path.exists():
        try:
            params = np.loadtxt(par_path, dtype=np.float32)
        except Exception:
            params = None
    return {
        "method": method_name,
        "corrected_4d": corrected,
        "motion_params": params,
        "input_path": str(in_path),
        "output_path": str(out_path),
        "par_path": str(par_path) if par_path.exists() else None,
        "command": cmd,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
