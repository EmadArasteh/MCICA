#!/usr/bin/env python3

from __future__ import annotations

import argparse
import binascii
import csv
import shutil
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath


DATA = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
DOWNLOADS = DATA / "downloads"
SUBJECTS = DATA / "subjects"
MANIFESTS = DATA / "manifests" / "extraction"

ARCHIVES = {
    "151526": DOWNLOADS / "151526_StructuralRecommended.zip",
    "792564": DOWNLOADS / "792564_StructuralRecommended.zip",
}


def relative_subject_path(name: str, subject: str) -> Path | None:
    cleaned = name.replace("\\", "/")
    parts = [
        part for part in PurePosixPath(cleaned).parts
        if part not in ("", "/", ".")
    ]

    if ".." in parts:
        raise RuntimeError(f"Unsafe ZIP member: {name}")

    if subject not in parts:
        return None

    index = parts.index(subject)
    relative = parts[index + 1:]

    if not relative:
        return None

    return Path(*relative)


def crc32_file(path: Path) -> int:
    crc = 0

    with path.open("rb") as stream:
        while True:
            block = stream.read(16 * 1024 * 1024)
            if not block:
                break
            crc = binascii.crc32(block, crc)

    return crc & 0xFFFFFFFF


def inspect_subject(subject: str, archive: Path):
    subject_root = SUBJECTS / subject

    if not subject_root.is_dir():
        raise RuntimeError(f"Missing extracted subject tree: {subject_root}")

    if not archive.is_file():
        raise RuntimeError(f"Missing archive: {archive}")

    entries = []
    conflicts = []

    with zipfile.ZipFile(archive, "r", allowZip64=True) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue

            mode = (info.external_attr >> 16) & 0xFFFF

            if stat.S_ISLNK(mode):
                raise RuntimeError(
                    f"Symbolic link is not permitted: {info.filename}"
                )

            relative = relative_subject_path(info.filename, subject)

            if relative is None:
                continue

            destination = subject_root / relative
            status = "NEW"

            if destination.exists():
                if not destination.is_file():
                    conflicts.append(
                        f"{relative}: destination exists but is not a file"
                    )
                    status = "CONFLICT"
                elif destination.stat().st_size != info.file_size:
                    conflicts.append(
                        f"{relative}: size differs "
                        f"(existing={destination.stat().st_size}, "
                        f"archive={info.file_size})"
                    )
                    status = "CONFLICT"
                elif crc32_file(destination) != info.CRC:
                    conflicts.append(
                        f"{relative}: CRC differs"
                    )
                    status = "CONFLICT"
                else:
                    status = "IDENTICAL_EXISTING"

            entries.append((info, relative, status))

    return entries, conflicts


def merge_subject(subject: str, archive: Path, entries, run_id: str):
    subject_root = SUBJECTS / subject
    added = 0
    skipped = 0
    rows = []

    with zipfile.ZipFile(archive, "r", allowZip64=True) as zf:
        for info, relative, status in entries:
            destination = subject_root / relative

            if status == "IDENTICAL_EXISTING":
                skipped += 1
            elif status == "NEW":
                destination.parent.mkdir(parents=True, exist_ok=True)

                temporary = destination.with_name(
                    destination.name + f".partial_{run_id}"
                )

                with zf.open(info, "r") as source:
                    with temporary.open("wb") as output:
                        shutil.copyfileobj(
                            source,
                            output,
                            length=16 * 1024 * 1024,
                        )

                if temporary.stat().st_size != info.file_size:
                    raise RuntimeError(
                        f"Extracted-size mismatch: {temporary}"
                    )

                if crc32_file(temporary) != info.CRC:
                    raise RuntimeError(
                        f"Extracted CRC mismatch: {temporary}"
                    )

                temporary.replace(destination)
                added += 1

            rows.append(
                {
                    "subject": subject,
                    "relative_path": str(relative),
                    "source_archive": archive.name,
                    "size_bytes": info.file_size,
                    "crc32": f"{info.CRC:08x}",
                    "merge_status": status,
                }
            )

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    manifest = (
        MANIFESTS
        / f"{subject}_StructuralRecommended_merge_{run_id}.tsv"
    )

    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject",
                "relative_path",
                "source_archive",
                "size_bytes",
                "crc32",
                "merge_status",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"{subject}: added={added}, "
        f"identical_existing={skipped}"
    )
    print(f"Manifest: {manifest}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=("audit", "merge"),
    )
    args = parser.parse_args()

    inspected = {}

    for subject, archive in ARCHIVES.items():
        print(f"\n=== {subject} ===")
        print(f"Archive: {archive}")

        entries, conflicts = inspect_subject(subject, archive)

        counts = {
            status: sum(item[2] == status for item in entries)
            for status in (
                "NEW",
                "IDENTICAL_EXISTING",
                "CONFLICT",
            )
        }

        print(f"Files discovered: {len(entries)}")
        print(f"New files: {counts['NEW']}")
        print(
            "Identical existing files: "
            f"{counts['IDENTICAL_EXISTING']}"
        )
        print(f"Conflicts: {len(conflicts)}")

        if conflicts:
            for conflict in conflicts[:100]:
                print(f"CONFLICT: {conflict}")
            raise RuntimeError(
                f"Merge audit failed for subject {subject}"
            )

        inspected[subject] = (archive, entries)

    print("\nSTRUCTURAL RECOMMENDED MERGE AUDIT: PASS")

    if args.mode == "audit":
        print("No files were merged.")
        return 0

    run_id = time.strftime("%Y%m%d_%H%M%S")

    for subject, (archive, entries) in inspected.items():
        merge_subject(
            subject,
            archive,
            entries,
            run_id,
        )

    print("\nSTRUCTURAL RECOMMENDED MERGE: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
