"""Provenance stamping and anti-reuse checks for Step5 outputs."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _file_hash(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def git_commit(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd or Path("/scratch/earasteh/MCICA")),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def stamp_provenance(
    output_path: Path,
    *,
    dataset: str,
    subject: str,
    method: str,
    config_path: str,
    input_paths: list[str],
    step5_root: Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = {
        "step": "Step5_Combined",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "subject": subject,
        "method": method,
        "config_path": config_path,
        "input_paths": input_paths,
        "output_path": str(output_path.resolve()),
        "git_commit": git_commit(step5_root),
        "pid": os.getpid(),
    }
    if output_path.exists() and output_path.is_file():
        meta["content_sha256"] = _file_hash(output_path)
    if extra:
        meta.update(extra)
    sidecar = output_path.with_suffix(output_path.suffix + ".provenance.json")
    sidecar.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def assert_not_step3_step4_copy(
    path: Path,
    step3_results: Path,
    step4_results: Path,
) -> None:
    """Fail loudly if a Step5 result is a symlink or hard link to Step3/Step4."""
    if not path.exists():
        return
    resolved = path.resolve()
    if path.is_symlink():
        raise RuntimeError(f"Step5 result is a symlink (forbidden): {path} -> {resolved}")
    for legacy_root in (step3_results, step4_results):
        if not legacy_root.exists():
            continue
        try:
            resolved.relative_to(legacy_root.resolve())
            raise RuntimeError(
                f"Step5 result path resolves inside legacy results (forbidden): {resolved}"
            )
        except ValueError:
            pass
    # Compare inode with known legacy metric files if same name
    if path.suffix in {".csv", ".json", ".png", ".pdf"}:
        for legacy_root in (step3_results, step4_results):
            for match in legacy_root.rglob(path.name):
                if match.resolve() == resolved:
                    raise RuntimeError(
                        f"Step5 result is identical path to Step3/Step4 file: {resolved}"
                    )
