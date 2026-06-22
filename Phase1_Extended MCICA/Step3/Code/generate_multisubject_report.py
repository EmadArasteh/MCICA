#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from mcica.multi_subject_report import generate_multisubject_report


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate extended multi-subject MCICA report")
    ap.add_argument(
        "--results-root",
        required=True,
        help="Directory containing sub-*/case_metrics.csv and sub-*/summary.json",
    )
    ap.add_argument("--compile-pdf", action="store_true", help="Compile LaTeX to PDF")
    args = ap.parse_args()

    out = generate_multisubject_report(Path(args.results_root), compile_pdf=args.compile_pdf)
    print(f"Wrote extended report artifact: {out}")


if __name__ == "__main__":
    main()
