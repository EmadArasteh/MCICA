#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from mcica.benchmark import load_config, run_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description="Run MCICA synthetic benchmark")
    ap.add_argument("--config", required=True, help="Path to benchmark config JSON")
    ap.add_argument("--output-dir", default=None, help="Output directory (default timestamped)")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("/scratch/earasteh/MCICA/Results") / f"benchmark_{stamp}"
    else:
        out_dir = Path(args.output_dir)

    result = run_benchmark(cfg, out_dir)
    print(f"Benchmark finished: {out_dir}")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
