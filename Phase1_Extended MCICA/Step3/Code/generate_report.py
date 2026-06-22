#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from mcica.report import build_report_tex


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate LaTeX and PDF report for MCICA benchmark")
    ap.add_argument("--summary", required=True, help="Path to summary.json from benchmark")
    ap.add_argument("--tex", default=None, help="Output .tex path (default: <summary_dir>/mcica_report.tex)")
    ap.add_argument("--compile-pdf", action="store_true", help="Compile PDF with latexmk")
    args = ap.parse_args()

    summary = Path(args.summary)
    if args.tex is None:
        tex_path = summary.parent / "mcica_report.tex"
    else:
        tex_path = Path(args.tex)

    build_report_tex(summary, tex_path)
    print(f"Wrote LaTeX: {tex_path}")

    if args.compile_pdf:
        cmd = ["latexmk", "-pdf", tex_path.name]
        subprocess.run(cmd, cwd=tex_path.parent, check=True)
        print(f"Compiled PDF: {tex_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
