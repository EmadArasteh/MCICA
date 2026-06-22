#!/usr/bin/env python3
"""Make Report/ contain exactly one integrated MCICA report.

The old ``Report/current`` LaTeX report is the extended current-benchmark
body. The newer ``MCICA_Step2_integrated_final_report.tex`` is the final
cross-regime synthesis. This script merges them into one final LaTeX/PDF/MD
set, moves all old report assets into ``Results/integrated_final/report_sources``,
and leaves ``Report`` with only:

* MCICA_Step2_integrated_final_report.tex
* MCICA_Step2_integrated_final_report.pdf
* MCICA_Step2_integrated_results_summary.md
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


STEP_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = STEP_ROOT / "Report"
RESULTS_ROOT = STEP_ROOT / "Results"
INTEGRATED_ROOT = RESULTS_ROOT / "integrated_final"
FINAL_TEX = REPORT_ROOT / "MCICA_Step2_integrated_final_report.tex"
FINAL_PDF = REPORT_ROOT / "MCICA_Step2_integrated_final_report.pdf"
FINAL_MD = REPORT_ROOT / "MCICA_Step2_integrated_results_summary.md"


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(STEP_ROOT))
    except ValueError:
        return str(path)


def read_text(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def extract_document_body(tex: str) -> str:
    match = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, flags=re.S)
    if not match:
        return tex
    body = match.group(1)
    body = re.sub(r"\\maketitle\s*", "", body)
    return body.strip()


def rewrite_legacy_graphic_paths(body: str, legacy_root_rel: str) -> str:
    # Current report figures were normally relative to Report/.
    body = body.replace("{figures/", "{" + legacy_root_rel + "/figures/")
    body = body.replace("{current/figures/", "{" + legacy_root_rel + "/current/figures/")
    return body


def soften_legacy_paths(body: str) -> str:
    body = body.replace(
        r"\paragraph{Result root.} \texttt{Results/current}",
        r"\paragraph{Original result root.} \texttt{Results/current} at run time; consolidated now into \texttt{Results/integrated\_final/source\_consolidated/current}.",
    )
    body = body.replace(
        r"\texttt{Results/current}",
        r"\texttt{Results/integrated\_final/source\_consolidated/current}",
    )
    body = body.replace(
        "This report restores the extended Version 1 reporting style",
        "This retained current-benchmark section restores the extended Version 1 reporting style",
    )
    return body


def build_final_tex(legacy_tex: str, integrated_tex: str, legacy_root_rel: str) -> str:
    legacy_body = soften_legacy_paths(rewrite_legacy_graphic_paths(extract_document_body(legacy_tex), legacy_root_rel))
    integrated_body = extract_document_body(integrated_tex)
    integrated_body = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", integrated_body, flags=re.S).strip()
    integrated_body = integrated_body.replace(
        r"\section{Integrated provenance and comparability}",
        r"\section{Integrated final synthesis: provenance and comparability}",
        1,
    )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return rf"""\documentclass[11pt]{{article}}
\usepackage[margin=0.82in]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{longtable}}
\usepackage{{array}}
\usepackage{{graphicx}}
\usepackage{{float}}
\usepackage{{hyperref}}
\usepackage{{amsmath,amssymb}}
\usepackage{{xcolor}}
\setlength{{\LTleft}}{{0pt}}
\setlength{{\LTright}}{{0pt}}
\setlength{{\parskip}}{{0.55em}}
\setlength{{\parindent}}{{0pt}}
\title{{MCICA Step 2 Integrated Extended Final Report\\Current Benchmark + Figure 75 FC Stress Test}}
\author{{Integrated from former Report/current and final Figure 75 synthesis}}
\date{{{generated_at}}}
\begin{{document}}
\maketitle

\begin{{abstract}}
This is the single integrated MCICA Step 2 report. It retains the scientifically valid extended current-benchmark report material formerly stored under \texttt{{Report/current}}, then integrates the newer Figure~75 dynamic-basis functional-connectivity stress test and final source-consolidation provenance. The current low-motion benchmark and the moderate/high stress test are deliberately interpreted as complementary regimes, not as one pooled ranking.
\end{{abstract}}

\section{{Reader guide: what this single report replaces}}
This file replaces the previous fragmented report set in \texttt{{Report/}}. The former extended current report is preserved here as Part~I because it contains the detailed dataset, mask, synthetic activation, method, leakage, variance-scatter, and ImprovementV6 benchmark documentation. The final synthesis sections then add the Figure~75 FC stress-test results, dynamic recomputed-basis methods, source consolidation, and final defensible interpretation. Older report files and figures have been moved to \texttt{{Results/integrated\_final/report\_sources}} for provenance.

\section{{Part I: retained extended current benchmark report}}
{legacy_body}

\clearpage
\section{{Part II: integrated final extension and Figure 75 stress test}}
{integrated_body}

\end{{document}}
"""


def copy_existing_final_to_archive(archive_root: Path) -> None:
    previous = archive_root / "previous_integrated_final_report_files"
    previous.mkdir(parents=True, exist_ok=True)
    for path in [FINAL_TEX, FINAL_PDF, FINAL_MD]:
        if path.exists():
            shutil.copy2(path, previous / path.name)


def move_old_report_contents(archive_root: Path) -> list[dict[str, str]]:
    moved: list[dict[str, str]] = []
    archive_root.mkdir(parents=True, exist_ok=True)
    keep = {FINAL_TEX.name, FINAL_PDF.name, FINAL_MD.name}
    for path in sorted(REPORT_ROOT.iterdir()):
        if path.name in keep:
            continue
        dst = archive_root / path.name
        if dst.exists():
            dst = archive_root / f"{path.stem}_conflict{path.suffix}"
        shutil.move(str(path), str(dst))
        moved.append({"source": rel(path), "destination": rel(dst)})
    return moved


def compile_pdf() -> None:
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", FINAL_TEX.name],
            cwd=str(REPORT_ROOT),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
        )


def clean_aux_files(archive_root: Path) -> list[dict[str, str]]:
    moved: list[dict[str, str]] = []
    aux_root = archive_root / "latex_auxiliary_after_final_compile"
    aux_root.mkdir(parents=True, exist_ok=True)
    for suffix in [".aux", ".log", ".out", ".toc", ".lof", ".lot"]:
        path = FINAL_TEX.with_suffix(suffix)
        if path.exists():
            dst = aux_root / path.name
            shutil.move(str(path), str(dst))
            moved.append({"source": rel(path), "destination": rel(dst)})
    return moved


def update_summary_md(archive_root: Path, moved: list[dict[str, str]]) -> None:
    marker = "<!-- SINGLE_REPORT_FINALIZATION -->"
    note = f"""

{marker}

## Single-report finalization

On {datetime.now().isoformat(timespec="seconds")}, the former extended current report
from `Report/current` was merged into the final integrated report. The `Report`
folder is now intentionally reduced to one LaTeX file, one PDF, and one markdown
summary:

- `Report/MCICA_Step2_integrated_final_report.tex`
- `Report/MCICA_Step2_integrated_final_report.pdf`
- `Report/MCICA_Step2_integrated_results_summary.md`

Former report assets, old report variants, figures, logs, CSV/JSON summaries,
and LaTeX auxiliary files were moved to `{rel(archive_root)}` for provenance.
"""
    text = read_text(FINAL_MD)
    if marker in text:
        text = text.split(marker)[0].rstrip() + note
    else:
        text = text.rstrip() + note
    FINAL_MD.write_text(text)


def update_integrated_provenance(archive_root: Path, moved: list[dict[str, str]], aux_moved: list[dict[str, str]]) -> None:
    prov = INTEGRATED_ROOT / "INTEGRATION_PROVENANCE.md"
    with prov.open("a") as handle:
        handle.write("\n## Single Report folder finalization\n\n")
        handle.write(f"- Timestamp: {datetime.now().isoformat(timespec='seconds')}\n")
        handle.write("- Final Report folder contents: one `.tex`, one `.pdf`, one `.md`.\n")
        handle.write(f"- Former report files moved to: `{rel(archive_root)}`\n")
        handle.write(f"- Moved report entries: {len(moved)}\n")
        handle.write(f"- Moved LaTeX auxiliary files: {len(aux_moved)}\n")

    manifest_path = INTEGRATED_ROOT / "integration_manifest.json"
    manifest = json.loads(read_text(manifest_path)) if manifest_path.exists() else {}
    manifest["single_report_folder_finalization"] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "archive_root": rel(archive_root),
        "moved_report_entries": moved,
        "moved_aux_entries": aux_moved,
        "final_report_files": [rel(FINAL_TEX), rel(FINAL_PDF), rel(FINAL_MD)],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))


def sync_final_report_to_integrated() -> None:
    out = INTEGRATED_ROOT / "report"
    out.mkdir(parents=True, exist_ok=True)
    for path in [FINAL_TEX, FINAL_PDF, FINAL_MD]:
        if path.exists():
            shutil.copy2(path, out / path.name)


def main() -> None:
    ts = stamp()
    archive_root = INTEGRATED_ROOT / "report_sources" / f"legacy_Report_{ts}"
    old_current_tex = REPORT_ROOT / "current" / "mcica_multisubject_v2_report.tex"
    fallback_current_tex = INTEGRATED_ROOT / "reports" / "source_reports" / "current_mcica_multisubject_v2_report.tex"
    legacy_tex = read_text(old_current_tex) or read_text(fallback_current_tex)
    integrated_tex = read_text(FINAL_TEX)
    if not legacy_tex:
        raise SystemExit("Could not locate former extended current report LaTeX.")
    if not integrated_tex:
        raise SystemExit("Could not locate integrated final report LaTeX.")

    copy_existing_final_to_archive(archive_root)
    moved = move_old_report_contents(archive_root)
    legacy_root_rel = os.path.relpath(archive_root, REPORT_ROOT)
    FINAL_TEX.write_text(build_final_tex(legacy_tex, integrated_tex, legacy_root_rel))
    update_summary_md(archive_root, moved)
    compile_pdf()
    aux_moved = clean_aux_files(archive_root)
    sync_final_report_to_integrated()
    update_integrated_provenance(archive_root, moved, aux_moved)

    summary = {
        "archive_root": rel(archive_root),
        "final_report_files": [rel(FINAL_TEX), rel(FINAL_PDF), rel(FINAL_MD)],
        "moved_report_entries": len(moved),
        "moved_aux_entries": len(aux_moved),
    }
    (archive_root / "single_report_finalization_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
