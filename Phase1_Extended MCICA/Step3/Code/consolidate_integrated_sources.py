#!/usr/bin/env python3
"""Consolidate legacy MCICA result folders into Results/integrated_final.

The integrated report already selects and summarizes the final scientific
outputs. This post-integration consolidation moves all remaining unique files
from ``Results/current`` and ``Results/figure75_fc_stress`` into
``Results/integrated_final/source_consolidated`` and removes the old source
folders only after every source file is either present by content in
``integrated_final`` or moved there.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


STEP_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = STEP_ROOT / "Results"
INTEGRATED_ROOT = RESULTS_ROOT / "integrated_final"
CURRENT_ROOT = RESULTS_ROOT / "current"
FIG75_ROOT = RESULTS_ROOT / "figure75_fc_stress"
REPORT_ROOT = STEP_ROOT / "Report"


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(STEP_ROOT))
    except ValueError:
        return str(path)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def list_regular_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.is_file() and not path.is_symlink():
                out.append(path)
    return sorted(out)


def list_symlinks(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.rglob("*") if p.is_symlink()])


def index_integrated_files() -> dict[int, list[Path]]:
    by_size: dict[int, list[Path]] = {}
    for path in list_regular_files(INTEGRATED_ROOT):
        # Source folders are siblings of integrated_final, so no source files
        # are indexed here. Keep source_consolidated indexed to make reruns
        # idempotent.
        try:
            by_size.setdefault(path.stat().st_size, []).append(path)
        except FileNotFoundError:
            continue
    return by_size


def content_duplicate(path: Path, candidates: list[Path], hash_cache: dict[Path, str]) -> Path | None:
    if not candidates:
        return None
    src_hash = file_sha256(path)
    for candidate in candidates:
        try:
            candidate_hash = hash_cache.get(candidate)
            if candidate_hash is None:
                candidate_hash = file_sha256(candidate)
                hash_cache[candidate] = candidate_hash
            if candidate_hash == src_hash:
                return candidate
        except FileNotFoundError:
            continue
    return None


def unique_destination(destination: Path) -> Path:
    if not destination.exists() and not destination.is_symlink():
        return destination
    stem = destination.stem
    suffix = destination.suffix
    parent = destination.parent
    for idx in range(1, 10000):
        candidate = parent / f"{stem}_conflict{idx}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    raise RuntimeError(f"Could not choose unique destination for {destination}")


def remove_raw_symlinks(records: list[dict[str, object]]) -> None:
    raw_links = INTEGRATED_ROOT / "raw_links"
    if not raw_links.exists():
        return
    for link in list_symlinks(raw_links):
        target = os.readlink(link)
        link.unlink()
        records.append({"action": "remove_symlink", "source": rel(link), "target": target})
    # Remove now-empty directories from the bottom up.
    for path in sorted([p for p in raw_links.rglob("*") if p.is_dir()], key=lambda p: len(p.parts), reverse=True):
        try:
            path.rmdir()
        except OSError:
            pass
    readme = raw_links / "README.md"
    readme.write_text(
        "# Raw links replaced\n\n"
        "The original raw symlinks pointed to `Results/current` and "
        "`Results/figure75_fc_stress`. Those source folders have been "
        "consolidated into `Results/integrated_final/source_consolidated`, "
        "so this directory is retained only as a pointer for older manifests.\n"
    )


def consolidate_source(source_root: Path, destination_name: str, dry_run: bool = False) -> dict[str, object]:
    destination_root = INTEGRATED_ROOT / "source_consolidated" / destination_name
    ensure_dir(destination_root)
    integrated_by_size = index_integrated_files()
    hash_cache: dict[Path, str] = {}
    records: list[dict[str, object]] = []
    source_files = list_regular_files(source_root)
    source_symlinks = list_symlinks(source_root)
    moved = 0
    duplicate_removed = 0
    symlinks_moved = 0

    for src in source_files:
        rel_src = src.relative_to(source_root)
        candidates = integrated_by_size.get(src.stat().st_size, [])
        duplicate = content_duplicate(src, candidates, hash_cache)
        if duplicate is not None:
            records.append({"action": "remove_duplicate", "source": rel(src), "duplicate_of": rel(duplicate), "size": src.stat().st_size})
            if not dry_run:
                src.unlink()
            duplicate_removed += 1
            continue

        dst = unique_destination(destination_root / rel_src)
        records.append({"action": "move_unique", "source": rel(src), "destination": rel(dst), "size": src.stat().st_size})
        if not dry_run:
            ensure_dir(dst.parent)
            shutil.move(str(src), str(dst))
        moved += 1
        # Add moved file to index for same-source duplicate detection.
        if not dry_run and dst.exists():
            integrated_by_size.setdefault(dst.stat().st_size, []).append(dst)

    for src in source_symlinks:
        if not src.exists() and not src.is_symlink():
            continue
        rel_src = src.relative_to(source_root)
        dst = unique_destination(destination_root / rel_src)
        target = os.readlink(src)
        records.append({"action": "move_symlink", "source": rel(src), "destination": rel(dst), "target": target})
        if not dry_run:
            ensure_dir(dst.parent)
            shutil.move(str(src), str(dst))
        symlinks_moved += 1

    removed_source_root = False
    if not dry_run and source_root.exists():
        remaining_files = list_regular_files(source_root) + list_symlinks(source_root)
        if remaining_files:
            raise RuntimeError(f"Source root still has files after consolidation: {source_root} ({len(remaining_files)} files)")
        shutil.rmtree(source_root)
        removed_source_root = True

    return {
        "source_root": rel(source_root),
        "destination_root": rel(destination_root),
        "source_file_count": len(source_files),
        "moved_unique_count": moved,
        "duplicate_removed_count": duplicate_removed,
        "symlinks_moved_count": symlinks_moved,
        "removed_source_root": removed_source_root,
        "records": records,
    }


def append_markdown_note(summary: dict[str, object]) -> None:
    md_path = REPORT_ROOT / "MCICA_Step2_integrated_results_summary.md"
    if not md_path.exists():
        return
    marker = "<!-- SOURCE_CONSOLIDATION_NOTE -->"
    text = md_path.read_text()
    note = f"""

{marker}

## Post-integration source consolidation

On {summary['timestamp']}, the former source result folders `Results/current` and
`Results/figure75_fc_stress` were consolidated into
`Results/integrated_final/source_consolidated`. Files already present in
`integrated_final` by identical SHA-256 content were removed as duplicates from
the old source folders; unique raw/intermediate files were moved into the
consolidated source tree. The old source folders were then removed, so the
integrated folder is now the single result root.

Consolidation manifest: `Results/integrated_final/source_consolidated/consolidation_manifest.json`.
"""
    if marker in text:
        text = text.split(marker)[0].rstrip() + note
    else:
        text = text.rstrip() + note
    md_path.write_text(text)
    ensure_dir(INTEGRATED_ROOT / "report")
    shutil.copy2(md_path, INTEGRATED_ROOT / "report" / md_path.name)


def append_tex_note(summary: dict[str, object], compile_pdf: bool) -> None:
    tex_path = REPORT_ROOT / "MCICA_Step2_integrated_final_report.tex"
    if not tex_path.exists():
        return
    marker = "% SOURCE_CONSOLIDATION_NOTE"
    text = tex_path.read_text()
    note = rf"""
{marker}
\section{{Post-integration source consolidation}}
On {summary['timestamp']}, the former source result folders \texttt{{Results/current}} and \texttt{{Results/figure75\_fc\_stress}} were consolidated into \texttt{{Results/integrated\_final/source\_consolidated}}. Files already present in \texttt{{integrated\_final}} by identical SHA-256 content were removed as duplicates from the old source folders; unique raw/intermediate files were moved into the consolidated source tree. The old source folders were then removed, so \texttt{{Results/integrated\_final}} is now the single result root. The machine-readable consolidation manifest is \texttt{{Results/integrated\_final/source\_consolidated/consolidation\_manifest.json}}.

"""
    if marker in text:
        before = text.split(marker)[0].rstrip()
        after = "\\section{Final conclusion}" + text.split("\\section{Final conclusion}", 1)[1] if "\\section{Final conclusion}" in text else "\\end{document}\n"
        text = before + "\n\n" + note + "\n" + after
    elif "\\section{Final conclusion}" in text:
        text = text.replace("\\section{Final conclusion}", note + "\n\\section{Final conclusion}", 1)
    else:
        text = text.replace("\\end{document}", note + "\n\\end{document}", 1)
    tex_path.write_text(text)
    if compile_pdf:
        for _ in range(2):
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=str(tex_path.parent),
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=240,
            )
    ensure_dir(INTEGRATED_ROOT / "report")
    shutil.copy2(tex_path, INTEGRATED_ROOT / "report" / tex_path.name)
    pdf_path = tex_path.with_suffix(".pdf")
    if pdf_path.exists():
        shutil.copy2(pdf_path, INTEGRATED_ROOT / "report" / pdf_path.name)


def update_integration_manifest(summary: dict[str, object]) -> None:
    manifest_path = INTEGRATED_ROOT / "integration_manifest.json"
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    manifest["post_integration_source_consolidation"] = summary
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))


def append_provenance(summary: dict[str, object]) -> None:
    path = INTEGRATED_ROOT / "INTEGRATION_PROVENANCE.md"
    lines = [
        "",
        "## Post-integration source consolidation",
        "",
        f"- Timestamp: {summary['timestamp']}",
        f"- Destination: `{summary['destination_root']}`",
        f"- Raw symlinks removed: {summary['raw_symlink_records']}",
        f"- Former source folders removed: `{summary['source_folders_removed']}`",
        f"- Manifest: `Results/integrated_final/source_consolidated/consolidation_manifest.json`",
        "",
        "### Source folder actions",
        "",
    ]
    for source in summary["sources"]:
        lines.extend(
            [
                f"- `{source['source_root']}` -> `{source['destination_root']}`",
                f"  - source files: {source['source_file_count']}",
                f"  - moved unique files: {source['moved_unique_count']}",
                f"  - duplicate files removed: {source['duplicate_removed_count']}",
                f"  - source root removed: {source['removed_source_root']}",
            ]
        )
    with path.open("a") as handle:
        handle.write("\n".join(lines) + "\n")


def write_csv_log(path: Path, source_summaries: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    fieldnames = ["source_root", "action", "source", "destination", "duplicate_of", "target", "size"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source in source_summaries:
            for record in source["records"]:
                row = {key: "" for key in fieldnames}
                row["source_root"] = source["source_root"]
                for key in fieldnames:
                    if key in record:
                        row[key] = record[key]
                writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Move legacy current/Figure75 outputs into integrated_final and remove source folders.")
    parser.add_argument("--compile-pdf", action="store_true", help="Recompile the integrated PDF after adding the consolidation note.")
    parser.add_argument("--dry-run", action="store_true", help="Plan consolidation without moving/deleting files.")
    args = parser.parse_args()

    if not INTEGRATED_ROOT.exists():
        raise SystemExit(f"Missing integrated root: {INTEGRATED_ROOT}")

    stamp = now_stamp()
    raw_records: list[dict[str, object]] = []
    if not args.dry_run:
        remove_raw_symlinks(raw_records)

    sources = []
    if CURRENT_ROOT.exists():
        sources.append(consolidate_source(CURRENT_ROOT, "current", dry_run=args.dry_run))
    if FIG75_ROOT.exists():
        sources.append(consolidate_source(FIG75_ROOT, "figure75_fc_stress", dry_run=args.dry_run))

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "destination_root": rel(INTEGRATED_ROOT / "source_consolidated"),
        "dry_run": args.dry_run,
        "sources": [{k: v for k, v in source.items() if k != "records"} for source in sources],
        "raw_symlink_records": raw_records,
        "source_folders_removed": {
            "Results/current": not CURRENT_ROOT.exists(),
            "Results/figure75_fc_stress": not FIG75_ROOT.exists(),
        },
    }

    manifest_path = INTEGRATED_ROOT / "source_consolidated" / "consolidation_manifest.json"
    ensure_dir(manifest_path.parent)
    manifest_path.write_text(json.dumps({**summary, "source_records": sources}, indent=2, default=str))
    write_csv_log(INTEGRATED_ROOT / "source_consolidated" / "consolidation_actions.csv", sources)

    if not args.dry_run:
        update_integration_manifest(summary)
        append_provenance(summary)
        append_markdown_note(summary)
        append_tex_note(summary, compile_pdf=args.compile_pdf)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
