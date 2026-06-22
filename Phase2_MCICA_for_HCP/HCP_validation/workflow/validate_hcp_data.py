#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import nibabel as nib


RUN = "rfMRI_REST1_LR"
SELECTED_SUBJECTS = ("151526", "792564")
EXPECTED_ARCHIVES = {
    "151526": (
        ("UnprocRfmri", "151526_3T_rfMRI_REST1_unproc.zip"),
        ("UnprocRfmri", "151526_3T_rfMRI_REST2_unproc.zip"),
        ("RestFmriRecommended", "151526_Rest3TRecommended.zip"),
        ("StructuralExtended", "151526_StructuralExtended.zip"),
        ("StructuralRecommended", "151526_StructuralRecommended.zip"),
    ),
    "792564": (
        ("UnprocRfmri", "792564_3T_rfMRI_REST1_unproc.zip"),
        ("UnprocRfmri", "792564_3T_rfMRI_REST2_unproc.zip"),
        ("RestFmriRecommended", "792564_Rest3TRecommended.zip"),
        ("StructuralExtended", "792564_StructuralExtended.zip"),
        ("StructuralRecommended", "792564_StructuralRecommended.zip"),
    ),
}
EXPECTED_ARCHIVE_COUNT = sum(len(archives) for archives in EXPECTED_ARCHIVES.values())
EXPECTED_SELECTED_FILE_COUNT = EXPECTED_ARCHIVE_COUNT * 2


@dataclass
class Check:
    subject_id: str
    category: str
    item: str
    status: str
    path: str
    detail: str


@dataclass
class ArchiveCheck:
    subject_id: str
    archive: str
    package_role: str
    size_bytes: int
    expected_md5: str
    computed_md5: str
    archive_present: bool
    checksum_sidecar_present: bool
    archive_checksum_valid: bool
    archive_extracted: bool
    subject_tree_valid: bool
    production_ready: bool
    status: str
    detail: str


def first_match(subject: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(subject.glob(pattern))
        if matches:
            return matches[0]
    return None


def add_path_check(
    checks: list[Check],
    subject_id: str,
    category: str,
    item: str,
    subject: Path,
    patterns: list[str],
) -> Path | None:
    path = first_match(subject, patterns)
    checks.append(
        Check(
            subject_id,
            category,
            item,
            "PASS" if path else "MISSING",
            str(path or ""),
            "Found" if path else "Expected one of: " + " | ".join(patterns),
        )
    )
    return path


def nifti_detail(path: Path, expect_4d: bool = False) -> tuple[str, str, int | None]:
    try:
        image = nib.load(str(path))
        shape = image.shape
        zooms = image.header.get_zooms()
        n_time = int(shape[3]) if len(shape) == 4 else None
        problems = []
        if expect_4d and len(shape) != 4:
            problems.append("not 4D")
        if expect_4d and n_time != 1200:
            problems.append(f"expected 1200 timepoints, found {n_time}")
        if expect_4d and len(zooms) >= 4 and abs(float(zooms[3]) - 0.72) > 1e-4:
            problems.append(f"expected TR 0.72 s, found {zooms[3]}")
        affine_ok = bool((image.affine == image.affine).all())
        if not affine_ok:
            problems.append("affine contains NaN")
        detail = f"shape={shape}; zooms={zooms}; affine_finite={affine_ok}"
        return ("FAIL" if problems else "PASS", detail + ("; " + "; ".join(problems) if problems else ""), n_time)
    except Exception as exc:
        return "FAIL", f"{type(exc).__name__}: {exc}", None


def line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return sum(1 for line in handle if line.strip())


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_md5_sidecar(sidecar: Path, expected_filename: str) -> tuple[str, str]:
    text = sidecar.read_text(encoding="ascii", errors="replace").strip()
    match = re.fullmatch(r"([0-9a-fA-F]{32})\s+\*?(.+)", text)
    if not match:
        return "", "Invalid MD5 sidecar format"
    digest, filename = match.groups()
    filename = filename.strip()
    if filename != expected_filename:
        return digest.lower(), f"Sidecar names {filename!r}, expected {expected_filename!r}"
    return digest.lower(), ""


def validate_archives(root: Path) -> tuple[list[ArchiveCheck], dict[str, object]]:
    downloads = root / "downloads"
    subjects_root = root / "subjects"
    checks: list[ArchiveCheck] = []

    for subject_id in SELECTED_SUBJECTS:
        subject_tree_exists = (subjects_root / subject_id).is_dir()
        for package_role, archive_name in EXPECTED_ARCHIVES[subject_id]:
            archive = downloads / archive_name
            sidecar = downloads / f"{archive_name}.md5"
            archive_present = archive.is_file()
            sidecar_present = sidecar.is_file()
            size_bytes = archive.stat().st_size if archive_present else 0
            expected_md5 = ""
            computed_md5 = ""
            problems: list[str] = []

            if not archive_present:
                problems.append("Archive missing")
            elif size_bytes == 0:
                problems.append("Archive is zero bytes")
            if not sidecar_present:
                problems.append("MD5 sidecar missing")
            else:
                expected_md5, sidecar_problem = read_md5_sidecar(sidecar, archive_name)
                if sidecar_problem:
                    problems.append(sidecar_problem)
            if archive_present and size_bytes > 0 and expected_md5:
                computed_md5 = file_digest(archive, "md5")
                if computed_md5 != expected_md5:
                    problems.append("Computed MD5 does not match BALSA sidecar")

            checksum_valid = bool(
                archive_present
                and sidecar_present
                and size_bytes > 0
                and expected_md5
                and computed_md5 == expected_md5
            )
            checks.append(
                ArchiveCheck(
                    subject_id=subject_id,
                    archive=archive_name,
                    package_role=package_role,
                    size_bytes=size_bytes,
                    expected_md5=expected_md5,
                    computed_md5=computed_md5,
                    archive_present=archive_present,
                    checksum_sidecar_present=sidecar_present,
                    archive_checksum_valid=checksum_valid,
                    archive_extracted=subject_tree_exists,
                    subject_tree_valid=False,
                    production_ready=False,
                    status="PASS" if checksum_valid and not problems else "FAIL",
                    detail="; ".join(problems) if problems else "Archive and BALSA MD5 sidecar verified",
                )
            )

    selected_entries = sorted(
        path.name
        for path in downloads.iterdir()
        if path.name.startswith(SELECTED_SUBJECTS)
    ) if downloads.exists() else []
    expected_entries = sorted(
        name
        for subject_id in SELECTED_SUBJECTS
        for _, archive_name in EXPECTED_ARCHIVES[subject_id]
        for name in (archive_name, f"{archive_name}.md5")
    )
    download_directories = sorted(
        path.name for path in downloads.iterdir() if path.is_dir()
    ) if downloads.exists() else []
    unexpected_entries = sorted(set(selected_entries) - set(expected_entries))
    missing_entries = sorted(set(expected_entries) - set(selected_entries))
    inventory_ok = (
        len(selected_entries) == EXPECTED_SELECTED_FILE_COUNT
        and not unexpected_entries
        and not missing_entries
        and not download_directories
    )
    subject_directories_present = all(
        (subjects_root / subject_id).is_dir() for subject_id in SELECTED_SUBJECTS
    )
    metadata: dict[str, object] = {
        "downloads_root": str(downloads),
        "selected_subject_file_count": len(selected_entries),
        "expected_selected_subject_file_count": EXPECTED_SELECTED_FILE_COUNT,
        "expected_zip_count": EXPECTED_ARCHIVE_COUNT,
        "expected_md5_sidecar_count": EXPECTED_ARCHIVE_COUNT,
        "unexpected_selected_subject_entries": unexpected_entries,
        "missing_selected_subject_entries": missing_entries,
        "download_directories": download_directories,
        "inventory_ok": inventory_ok,
        "subject_directories_present": subject_directories_present,
    }
    return checks, metadata


def validate_subject(subject: Path) -> list[Check]:
    sid = subject.name
    checks: list[Check] = []

    release_files = list(subject.glob("release-notes/**/*")) + list(subject.glob("*release*"))
    release_text = " ".join(str(path) for path in release_files).lower()
    mixed = "s1200" in release_text
    checks.append(
        Check(
            sid,
            "release",
            "HCP-YA 2025 only",
            "FAIL" if mixed else ("PASS" if release_files else "WARN"),
            "",
            "S1200 marker found" if mixed else ("Release metadata found" if release_files else "No release marker; verify manually"),
        )
    )

    raw = add_path_check(
        checks,
        sid,
        "UnprocRfmri",
        f"{RUN} raw NIfTI",
        subject,
        [f"unprocessed/3T/{RUN}/{sid}_3T_{RUN}.nii.gz"],
    )
    sbref = add_path_check(
        checks,
        sid,
        "UnprocRfmri",
        f"{RUN} SBRef",
        subject,
        [f"unprocessed/3T/{RUN}/{sid}_3T_{RUN}_SBRef.nii.gz"],
    )
    for pe in ["LR", "RL"]:
        add_path_check(
            checks,
            sid,
            "UnprocRfmri",
            f"SpinEchoFieldMap_{pe}",
            subject,
            [f"unprocessed/3T/{RUN}/{sid}_3T_SpinEchoFieldMap_{pe}.nii.gz"],
        )

    for item, patterns in {
        "T1w_acpc_dc_restore": ["T1w/T1w_acpc_dc_restore.nii.gz"],
        "T1w_acpc_dc_restore_brain": ["T1w/T1w_acpc_dc_restore_brain.nii.gz"],
        "acpc_dc2standard": ["MNINonLinear/xfms/acpc_dc2standard.nii.gz"],
        "standard2acpc_dc": ["MNINonLinear/xfms/standard2acpc_dc.nii.gz"],
        "brainmask_fs": ["MNINonLinear/brainmask_fs.nii.gz", "T1w/brainmask_fs.nii.gz"],
        "BiasField_acpc_dc": ["T1w/BiasField_acpc_dc.nii.gz"],
        "wmparc": ["T1w/wmparc.nii.gz", "MNINonLinear/wmparc.nii.gz"],
    }.items():
        add_path_check(checks, sid, "StructuralRecommended", item, subject, patterns)

    for item, patterns in {
        "fsaverage_LR32k surfaces": ["MNINonLinear/fsaverage_LR32k/*.surf.gii"],
        "native surfaces": ["MNINonLinear/Native/*.surf.gii", "T1w/Native/*.surf.gii"],
    }.items():
        add_path_check(checks, sid, "StructuralExtended", item, subject, patterns)

    movement: dict[str, Path | None] = {}
    for name in [
        "Movement_Regressors.txt",
        "Movement_RelativeRMS.txt",
        "Movement_RelativeRMS_mean.txt",
        "Movement_AbsoluteRMS.txt",
    ]:
        movement[name] = add_path_check(
            checks,
            sid,
            "RestFmriRecommended",
            name,
            subject,
            [f"MNINonLinear/Results/{RUN}/{name}", f"**/{RUN}/{name}"],
        )

    n_time = None
    if raw:
        status, detail, n_time = nifti_detail(raw, expect_4d=True)
        checks.append(Check(sid, "integrity", "raw NIfTI metadata", status, str(raw), detail))
    if sbref:
        status, detail, _ = nifti_detail(sbref)
        checks.append(Check(sid, "integrity", "SBRef NIfTI metadata", status, str(sbref), detail))
    regressors = movement.get("Movement_Regressors.txt")
    if regressors and n_time is not None:
        count = line_count(regressors)
        checks.append(
            Check(
                sid,
                "integrity",
                "movement/timepoint length",
                "PASS" if count == n_time else "FAIL",
                str(regressors),
                f"movement_rows={count}; n_timepoints={n_time}",
            )
        )
    return checks


def write_outputs(root: Path, checks: list[Check], project_root: Path) -> None:
    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    project_reports = project_root / "reports"
    project_reports.mkdir(parents=True, exist_ok=True)

    tsv_path = manifest_dir / "data_validation.tsv"
    with tsv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(Check.__dataclass_fields__), delimiter="\t")
        writer.writeheader()
        writer.writerows(asdict(check) for check in checks)

    subjects = sorted({check.subject_id for check in checks})
    summary = {
        "data_root": str(root),
        "subjects_found": subjects,
        "checks": [asdict(check) for check in checks],
        "counts": {
            status: sum(check.status == status for check in checks)
            for status in ["PASS", "WARN", "MISSING", "FAIL"]
        },
    }
    (manifest_dir / "data_validation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# HCP-YA 2025 Data Validation",
        "",
        f"- Data root: `{root}`",
        f"- Subjects found: {len(subjects)}",
        f"- PASS: {summary['counts']['PASS']}",
        f"- WARN: {summary['counts']['WARN']}",
        f"- MISSING: {summary['counts']['MISSING']}",
        f"- FAIL: {summary['counts']['FAIL']}",
        "",
    ]
    if not subjects:
        archive_count = len(list((root / "downloads").glob("*.zip")))
        lines += [
            f"No extracted subject directories are present. Found {archive_count} ZIP "
            f"archives in `{root / 'downloads'}`; archive acquisition does not satisfy "
            "the extracted subject-tree validation stage.",
            "",
            f"Extraction/ingestion remains intentionally pending under `{root / 'subjects'}`.",
            "",
        ]
    else:
        lines += ["## Non-passing checks", ""]
        for check in checks:
            if check.status != "PASS":
                lines.append(
                    f"- `{check.status}` {check.subject_id} / {check.category} / "
                    f"{check.item}: {check.detail}"
                )
        lines.append("")
    (project_reports / "data_validation.md").write_text("\n".join(lines), encoding="utf-8")


def write_archive_outputs(
    root: Path,
    checks: list[ArchiveCheck],
    metadata: dict[str, object],
    project_root: Path,
) -> None:
    manifest_dir = root / "manifests"
    report_dir = project_root / "reports"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    tsv_path = manifest_dir / "archive_validation.tsv"
    with tsv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(ArchiveCheck.__dataclass_fields__),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(asdict(check) for check in checks)

    counts = {
        status: sum(check.status == status for check in checks)
        for status in ("PASS", "FAIL")
    }
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "data_root": str(root),
        **metadata,
        "counts": counts,
        "archive_acquisition_ready": bool(metadata["inventory_ok"]),
        "archive_integrity_ready": bool(
            metadata["inventory_ok"]
            and counts["PASS"] == EXPECTED_ARCHIVE_COUNT
            and counts["FAIL"] == 0
        ),
        "extraction_ingestion_evaluated": False,
        "extraction_ingestion_ready": None,
        "pipeline_runtime_evaluated": False,
        "pipeline_runtime_ready": None,
        "production_processing_ready": False,
        "checks": [asdict(check) for check in checks],
    }
    (manifest_dir / "archive_validation.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# HCP-YA 2025 Archive Validation",
        "",
        f"- Generated: `{payload['generated_at']}`",
        f"- Downloads root: `{metadata['downloads_root']}`",
        f"- Selected-subject files: {metadata['selected_subject_file_count']} / "
        f"{metadata['expected_selected_subject_file_count']}",
        f"- Archive checks: {counts['PASS']} PASS, {counts['FAIL']} FAIL",
        f"- Archive acquisition readiness: {'COMPLETE' if payload['archive_acquisition_ready'] else 'INCOMPLETE'}",
        f"- Archive integrity readiness: {'COMPLETE' if payload['archive_integrity_ready'] else 'INCOMPLETE'}",
        "- Extraction/ingestion readiness: "
        + (
            "SUBJECT DIRECTORIES PRESENT; NOT EVALUATED BY THIS ARCHIVE VALIDATOR"
            if metadata["subject_directories_present"]
            else "NOT EVALUATED BY THIS ARCHIVE VALIDATOR"
        ),
        "- Pipeline runtime readiness: NOT EVALUATED BY THIS DATA VALIDATOR",
        "- Production processing readiness: NOT STARTED",
        "",
        "| Subject | Archive | Package role | Size (bytes) | Expected MD5 | Computed MD5 | Status |",
        "|---|---|---|---:|---|---|---|",
    ]
    for check in checks:
        lines.append(
            f"| {check.subject_id} | `{check.archive}` | `{check.package_role}` | "
            f"{check.size_bytes} | `{check.expected_md5}` | `{check.computed_md5}` | "
            f"**{check.status}** |"
        )
    lines += [
        "",
        "This archive-validation run did not extract or modify any archive or "
        "subject file. Archive integrity validation is not equivalent to validation "
        "of the existing merged HCP subject trees.",
        "",
    ]
    if metadata["unexpected_selected_subject_entries"]:
        lines.append(
            "Unexpected selected-subject entries: "
            + ", ".join(f"`{name}`" for name in metadata["unexpected_selected_subject_entries"])
        )
    if metadata["missing_selected_subject_entries"]:
        lines.append(
            "Missing selected-subject entries: "
            + ", ".join(f"`{name}`" for name in metadata["missing_selected_subject_entries"])
        )
    if metadata["download_directories"]:
        lines.append(
            "Unexpected directories in downloads: "
            + ", ".join(f"`{name}`" for name in metadata["download_directories"])
        )
    (report_dir / "archive_validation.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate staged HCP-YA 2025 Phase 2 data.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/scratch/earasteh/Datasets/HCP_YA_2025"),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP/HCP_validation"),
    )
    parser.add_argument("--subjects-file", type=Path)
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument(
        "--stage",
        choices=("archives", "subjects"),
        default="subjects",
        help="Validate downloaded archives or extracted subject trees.",
    )
    args = parser.parse_args()

    if args.stage == "archives":
        checks, metadata = validate_archives(args.data_root)
        write_archive_outputs(args.data_root, checks, metadata, args.project_root)
        return 0 if metadata["inventory_ok"] and all(check.status == "PASS" for check in checks) else 1

    subjects_root = args.data_root / "subjects"
    allowed = None
    if args.subjects_file:
        allowed = {
            line.strip().split()[0]
            for line in args.subjects_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
    subjects = [
        path
        for path in sorted(subjects_root.iterdir() if subjects_root.exists() else [])
        if path.is_dir() and path.name.isdigit() and (allowed is None or path.name in allowed)
    ]
    checks = [check for subject in subjects for check in validate_subject(subject)]
    write_outputs(args.data_root, checks, args.project_root)
    if not subjects:
        return 0 if args.allow_empty else 2
    return 1 if any(check.status in {"MISSING", "FAIL"} for check in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
