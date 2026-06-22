#!/usr/bin/env python3
"""Step5 smoke test — acceptance gate before full run."""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes"))

from config.load_config import load_config
from pipeline.provenance import assert_not_step3_step4_copy


def _run(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# cmd: {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        return proc.returncode


def _python_bin() -> str:
    for candidate in (
        ROOT / ".venv/bin/python",
        Path("/scratch/earasteh/MCICA/Step3/.venv/bin/python"),
        Path("/scratch/earasteh/MCICA/Step 2/.venv/bin/python"),
    ):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "Codes/config/step5_config.yaml"))
    args = p.parse_args()
    cfg = load_config(args.config, profile="smoke")
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_dir = Path(cfg["paths"]["logs"]) / f"smoke_{ts}"
    results = Path(cfg["paths"]["results"]) / "smoke"
    py = _python_bin()
    codes = ROOT / "Codes"
    failures = []

    for dataset, subject in (
        ("real", cfg["smoke"]["real_subject"]),
        ("synthetic", cfg["smoke"]["synthetic_subject"]),
    ):
        out = results / dataset / subject
        rc = _run([
            py, str(codes / "pipeline/run_subject.py"),
            "--dataset", dataset, "--subject", subject,
            "--output-dir", str(out), "--profile", "smoke",
        ], log_dir / f"benchmark_{dataset}_{subject}.log")
        if rc != 0:
            failures.append(f"benchmark {dataset}/{subject} exit {rc}")
        summary = out / "metrics/method_summary.csv"
        if not summary.exists():
            failures.append(f"missing {summary}")
        else:
            try:
                assert_not_step3_step4_copy(
                    summary,
                    Path(cfg["provenance"]["step3_results"]),
                    Path(cfg["provenance"]["step4_results"]),
                )
            except RuntimeError as exc:
                failures.append(str(exc))

        rc = _run([
            py, str(codes / "sweeps/basis_pca_sweep.py"),
            "--dataset", dataset, "--subject", subject,
            "--output-dir", str(out / "sweep"), "--profile", "smoke",
        ], log_dir / f"sweep_{dataset}_{subject}.log")
        if rc != 0:
            failures.append(f"sweep {dataset}/{subject} exit {rc}")

    rc = _run([
        py, str(codes / "pipeline/aggregate.py"),
        "--profile", "smoke",
    ], log_dir / "aggregate.log")
    if rc != 0:
        failures.append(f"aggregate exit {rc}")

    rc = _run([
        py, str(codes / "report/build_report.py"), "--profile", "smoke",
    ], log_dir / "report.log")
    if rc != 0:
        failures.append(f"report exit {rc}")

    rc = _run([
        py, str(codes / "paper/build_paper.py"), "--profile", "smoke",
    ], log_dir / "paper.log")
    if rc != 0:
        failures.append(f"paper exit {rc}")

    summary_path = log_dir / "smoke_summary.txt"
    if failures:
        summary_path.write_text("SMOKE FAILED\n" + "\n".join(failures) + "\n", encoding="utf-8")
        print("SMOKE TEST FAILED:", failures, file=sys.stderr)
        return 1
    summary_path.write_text("SMOKE PASSED\n", encoding="utf-8")
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
