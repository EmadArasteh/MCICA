#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import os
import shutil
import stat
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


DATA_ROOT = Path("/scratch/earasteh/Datasets/HCP_YA_2025")
DOWNLOADS = DATA_ROOT / "downloads"
SUBJECTS_ROOT = DATA_ROOT / "subjects"
MANIFEST_ROOT = DATA_ROOT / "manifests" / "extraction"

EXPECTED_ARCHIVES = {
    "151526": [
        "151526_3T_rfMRI_REST1_unproc.zip",
        "151526_3T_rfMRI_REST2_unproc.zip",
        "151526_Rest3TRecommended.zip",
        "151526_StructuralExtended.zip",
    ],
    "792564": [
        "792564_3T_rfMRI_REST1_unproc.zip",
        "792564_3T_rfMRI_REST2_unproc.zip",
        "792564_Rest3TRecommended.zip",
        "792564_StructuralExtended.zip",
    ],
}


@dataclass(frozen=True)
class ArchiveEntry:
    archive: Path
    member_name: str
    relative_path: str
    size: int
    crc32: int
    unix_mode: int
    date_time: tuple[int, int, int, int, int, int]


def normalize_member(
    member_name: str,
    subject: str,
    is_directory: bool,
) -> str | None:
    """Return path relative to the subject root."""

    cleaned = member_name.replace("\\", "/")
    parts = [
        part
        for part in PurePosixPath(cleaned).parts
        if part not in ("", "/", ".")
    ]

    if ".." in parts:
        raise RuntimeError(
            f"Unsafe parent-directory component in ZIP member: {member_name}"
        )

    if subject not in parts:
        return None

    subject_index = parts.index(subject)
    relative_parts = parts[subject_index + 1 :]

    if is_directory or not relative_parts:
        return None

    return str(PurePosixPath(*relative_parts))


def inspect_subject(subject: str) -> tuple[
    dict[str, list[ArchiveEntry]],
    list[tuple[str, str]],
]:
    entries: dict[str, list[ArchiveEntry]] = defaultdict(list)
    external_files: list[tuple[str, str]] = []

    for archive_name in EXPECTED_ARCHIVES[subject]:
        archive = DOWNLOADS / archive_name

        if not archive.is_file():
            raise FileNotFoundError(f"Missing expected archive: {archive}")

        if archive.stat().st_size <= 0:
            raise RuntimeError(f"Archive is empty: {archive}")

        print(f"Inspecting: {archive.name}")

        with zipfile.ZipFile(archive, "r", allowZip64=True) as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0xFFFF

                if stat.S_ISLNK(mode):
                    raise RuntimeError(
                        f"Symbolic link found in {archive.name}: "
                        f"{info.filename}"
                    )

                relative_path = normalize_member(
                    info.filename,
                    subject,
                    info.is_dir(),
                )

                if relative_path is None:
                    if not info.is_dir():
                        external_files.append(
                            (archive.name, info.filename)
                        )
                    continue

                entries[relative_path].append(
                    ArchiveEntry(
                        archive=archive,
                        member_name=info.filename,
                        relative_path=relative_path,
                        size=info.file_size,
                        crc32=info.CRC,
                        unix_mode=mode,
                        date_time=info.date_time,
                    )
                )

    return entries, external_files


def check_collisions(
    subject: str,
    entries: dict[str, list[ArchiveEntry]],
) -> int:
    duplicate_count = 0
    conflicts: list[str] = []

    for relative_path, records in entries.items():
        if len(records) <= 1:
            continue

        duplicate_count += 1
        signatures = {
            (record.size, record.crc32)
            for record in records
        }

        if len(signatures) != 1:
            description = [
                (
                    f"{record.archive.name}: "
                    f"size={record.size}, "
                    f"crc32={record.crc32:08x}"
                )
                for record in records
            ]

            conflicts.append(
                f"{relative_path}\n    " + "\n    ".join(description)
            )

    if conflicts:
        print(
            f"\nERROR: conflicting duplicate files for subject {subject}:",
            file=sys.stderr,
        )
        print("\n".join(conflicts), file=sys.stderr)
        raise RuntimeError(
            f"Archive collision audit failed for subject {subject}"
        )

    return duplicate_count


def extract_subject(
    subject: str,
    entries: dict[str, list[ArchiveEntry]],
    run_id: str,
) -> None:
    final_root = SUBJECTS_ROOT / subject
    temporary_root = SUBJECTS_ROOT / f".{subject}.extracting_{run_id}"

    if final_root.exists() and any(final_root.iterdir()):
        raise RuntimeError(
            f"Final subject directory already exists and is not empty: "
            f"{final_root}"
        )

    if final_root.exists():
        final_root.rmdir()

    if temporary_root.exists():
        raise RuntimeError(
            f"Temporary extraction directory already exists: "
            f"{temporary_root}"
        )

    temporary_root.mkdir(parents=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)

    selected: dict[str, ArchiveEntry] = {
        relative_path: records[0]
        for relative_path, records in entries.items()
    }

    selected_by_archive: dict[Path, list[ArchiveEntry]] = defaultdict(list)

    for record in selected.values():
        selected_by_archive[record.archive].append(record)

    extracted_count = 0

    try:
        for archive, records in sorted(
            selected_by_archive.items(),
            key=lambda item: item[0].name,
        ):
            print(
                f"Extracting {len(records)} unique files from "
                f"{archive.name}"
            )

            with zipfile.ZipFile(archive, "r", allowZip64=True) as zf:
                for record in sorted(
                    records,
                    key=lambda item: item.relative_path,
                ):
                    destination = (
                        temporary_root
                        / Path(record.relative_path)
                    )

                    destination.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    with zf.open(record.member_name, "r") as source:
                        with destination.open("wb") as output:
                            shutil.copyfileobj(
                                source,
                                output,
                                length=16 * 1024 * 1024,
                            )

                    actual_size = destination.stat().st_size

                    if actual_size != record.size:
                        raise RuntimeError(
                            f"Extracted-size mismatch: {destination}; "
                            f"expected {record.size}, got {actual_size}"
                        )

                    permissions = record.unix_mode & 0o777

                    if permissions:
                        os.chmod(destination, permissions)

                    try:
                        timestamp = time.mktime(
                            record.date_time + (0, 0, -1)
                        )
                        os.utime(
                            destination,
                            (timestamp, timestamp),
                        )
                    except (OverflowError, OSError, ValueError):
                        pass

                    extracted_count += 1

        manifest_path = (
            MANIFEST_ROOT
            / f"{subject}_extraction_manifest_{run_id}.tsv"
        )

        with manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(
                [
                    "subject",
                    "relative_path",
                    "source_archive",
                    "source_member",
                    "size_bytes",
                    "crc32",
                    "duplicate_sources",
                ]
            )

            for relative_path, records in sorted(entries.items()):
                selected_record = records[0]

                writer.writerow(
                    [
                        subject,
                        relative_path,
                        selected_record.archive.name,
                        selected_record.member_name,
                        selected_record.size,
                        f"{selected_record.crc32:08x}",
                        len(records),
                    ]
                )

        temporary_root.rename(final_root)

        print(
            f"Subject {subject}: extracted {extracted_count} files"
        )
        print(f"Final tree: {final_root}")
        print(f"Manifest: {manifest_path}")

    except Exception:
        print(
            f"Extraction failed. Temporary data retained at: "
            f"{temporary_root}",
            file=sys.stderr,
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit or collision-safely extract the selected HCP-YA "
            "subject archives."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("audit", "extract"),
    )
    args = parser.parse_args()

    SUBJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)

    inspected: dict[str, dict[str, list[ArchiveEntry]]] = {}

    for subject in EXPECTED_ARCHIVES:
        print(f"\n=== Subject {subject} ===")

        entries, external_files = inspect_subject(subject)

        if external_files:
            print(
                "\nERROR: files outside the expected subject directory "
                "were found:",
                file=sys.stderr,
            )

            for archive_name, member_name in external_files[:100]:
                print(
                    f"  {archive_name}: {member_name}",
                    file=sys.stderr,
                )

            raise RuntimeError(
                "Unexpected archive layout. Review before extraction."
            )

        duplicate_count = check_collisions(subject, entries)

        print(f"Unique relative files: {len(entries)}")
        print(
            "Identical duplicate relative paths: "
            f"{duplicate_count}"
        )
        print("Conflicting duplicate paths: 0")

        inspected[subject] = entries

    print("\nARCHIVE LAYOUT AND COLLISION AUDIT: PASS")

    if args.mode == "audit":
        print("No files were extracted.")
        return 0

    run_id = time.strftime("%Y%m%d_%H%M%S")

    for subject, entries in inspected.items():
        extract_subject(subject, entries, run_id)

    print("\nHCP SELECTED-SUBJECT EXTRACTION: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
