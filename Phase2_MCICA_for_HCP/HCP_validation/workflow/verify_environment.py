#!/usr/bin/env python3
from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


COMMANDS = [
    "fslmaths",
    "flirt",
    "fnirt",
    "mcflirt",
    "topup",
    "applytopup",
    "applywarp",
    "convertwarp",
    "melodic",
    "fix",
    "dual_regression",
    "fugue",
    "fsl_sub",
    "wb_command",
    "3dvolreg",
    "afni",
    "apptainer",
    "gradient_unwarp.py",
    "sbatch",
    "squeue",
    "sinfo",
]

MODULES = [
    "numpy",
    "scipy",
    "pandas",
    "nibabel",
    "nilearn",
    "sklearn",
    "statsmodels",
    "matplotlib",
    "psutil",
    "pydantic",
    "pytest",
    "yaml",
    "torch",
    "gradunwarp",
]


def command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return (result.stdout or result.stderr).strip().splitlines()[0]
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def main() -> int:
    validation_root = Path(
        os.environ.get(
            "HCP_VALIDATION_ROOT",
            "/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation",
        )
    )
    output = validation_root / "audit" / "environment_verification.json"

    commands = {name: shutil.which(name) for name in COMMANDS}
    modules: dict[str, dict[str, str]] = {}
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            modules[name] = {
                "status": "READY",
                "version": str(getattr(module, "__version__", "installed")),
                "path": str(getattr(module, "__file__", "")),
            }
        except Exception as exc:
            modules[name] = {
                "status": "MISSING/BLOCKED",
                "version": "",
                "path": f"{type(exc).__name__}: {exc}",
            }

    torch_details: dict[str, object] = {}
    try:
        import torch

        torch_details = {
            "version": torch.__version__,
            "compiled_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        torch_details = {"error": f"{type(exc).__name__}: {exc}"}

    hcp_dir = Path(os.environ.get("HCPPIPEDIR", ""))
    payload = {
        "python": {"path": sys.executable, "version": sys.version},
        "commands": commands,
        "modules": modules,
        "torch": torch_details,
        "environment": {
            key: os.environ.get(key, "")
            for key in [
                "HCPPIPEDIR",
                "FSLDIR",
                "FREESURFER_HOME",
                "FS_LICENSE",
                "CARET7DIR",
                "HCP_DATA_ROOT",
            ]
        },
        "versions": {
            "fsl": command_output(["cat", os.path.join(os.environ.get("FSLDIR", ""), "etc", "fslversion")]),
            "workbench": command_output(["wb_command", "-version"]),
            "afni": command_output(["afni", "-ver"]),
            "apptainer": command_output(["apptainer", "--version"]),
            "slurm": command_output(["sbatch", "--version"]),
            "hcp_pipelines": command_output(["git", "-C", str(hcp_dir), "describe", "--tags", "--always"])
            if hcp_dir.is_dir()
            else "MISSING",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    missing_commands = [name for name, path in commands.items() if path is None]
    missing_modules = [name for name, detail in modules.items() if detail["status"] != "READY"]
    print(json.dumps(payload, indent=2))
    if missing_commands or missing_modules:
        print(f"Missing commands: {missing_commands}", file=sys.stderr)
        print(f"Missing Python modules: {missing_modules}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
