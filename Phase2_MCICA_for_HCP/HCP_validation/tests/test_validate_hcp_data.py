from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


SCRIPT = Path(__file__).parents[1] / "workflow" / "validate_hcp_data.py"
SPEC = importlib.util.spec_from_file_location("validate_hcp_data", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_nifti_detail_accepts_readable_3d_image(tmp_path: Path) -> None:
    path = tmp_path / "sbref.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6), dtype=np.float32), np.eye(4)), path)
    status, detail, n_time = MODULE.nifti_detail(path)
    assert status == "PASS"
    assert "shape=(4, 5, 6)" in detail
    assert n_time is None


def test_nifti_detail_rejects_wrong_rest_shape_and_tr(tmp_path: Path) -> None:
    path = tmp_path / "rest.nii.gz"
    image = nib.Nifti1Image(np.zeros((4, 5, 6, 3), dtype=np.float32), np.eye(4))
    image.header.set_zooms((2.0, 2.0, 2.0, 1.0))
    nib.save(image, path)
    status, detail, n_time = MODULE.nifti_detail(path, expect_4d=True)
    assert status == "FAIL"
    assert n_time == 3
    assert "expected 1200 timepoints" in detail
    assert "expected TR 0.72 s" in detail


def create_expected_archive_set(root: Path) -> None:
    downloads = root / "downloads"
    downloads.mkdir(parents=True)
    (root / "subjects").mkdir()
    for subject_id in MODULE.SELECTED_SUBJECTS:
        for _, archive_name in MODULE.EXPECTED_ARCHIVES[subject_id]:
            content = f"test archive {archive_name}\n".encode()
            archive = downloads / archive_name
            archive.write_bytes(content)
            digest = hashlib.md5(content).hexdigest()
            (downloads / f"{archive_name}.md5").write_text(
                f"{digest}  {archive_name}\n",
                encoding="ascii",
            )


def test_validate_archives_accepts_complete_md5_verified_set(tmp_path: Path) -> None:
    create_expected_archive_set(tmp_path)
    checks, metadata = MODULE.validate_archives(tmp_path)
    assert metadata["inventory_ok"] is True
    assert metadata["selected_subject_file_count"] == 20
    assert metadata["expected_zip_count"] == 10
    assert metadata["subject_directories_present"] is False
    assert len(checks) == 10
    assert all(check.status == "PASS" for check in checks)
    assert {
        check.subject_id
        for check in checks
        if check.package_role == "StructuralRecommended"
    } == {"151526", "792564"}
    assert all(check.archive_checksum_valid for check in checks)
    assert all(not check.archive_extracted for check in checks)
    assert all(not check.subject_tree_valid for check in checks)
    assert all(not check.production_ready for check in checks)


def test_validate_archives_rejects_md5_mismatch(tmp_path: Path) -> None:
    create_expected_archive_set(tmp_path)
    archive_name = MODULE.EXPECTED_ARCHIVES["151526"][0][1]
    (tmp_path / "downloads" / archive_name).write_bytes(b"changed")
    checks, metadata = MODULE.validate_archives(tmp_path)
    failed = next(check for check in checks if check.archive == archive_name)
    assert metadata["inventory_ok"] is True
    assert failed.status == "FAIL"
    assert failed.archive_checksum_valid is False
    assert "does not match" in failed.detail


def test_read_md5_sidecar_rejects_wrong_filename(tmp_path: Path) -> None:
    sidecar = tmp_path / "archive.zip.md5"
    sidecar.write_text(f"{'0' * 32}  wrong.zip\r\n", encoding="ascii")
    digest, problem = MODULE.read_md5_sidecar(sidecar, "archive.zip")
    assert digest == "0" * 32
    assert "expected" in problem


def test_archive_report_does_not_claim_to_evaluate_runtime(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    project_root = tmp_path / "project"
    create_expected_archive_set(data_root)
    checks, metadata = MODULE.validate_archives(data_root)

    MODULE.write_archive_outputs(data_root, checks, metadata, project_root)

    payload = json.loads(
        (data_root / "manifests" / "archive_validation.json").read_text(
            encoding="utf-8"
        )
    )
    report = (project_root / "reports" / "archive_validation.md").read_text(
        encoding="utf-8"
    )
    assert payload["pipeline_runtime_evaluated"] is False
    assert payload["pipeline_runtime_ready"] is None
    assert payload["extraction_ingestion_evaluated"] is False
    assert payload["extraction_ingestion_ready"] is None
    assert "Pipeline runtime readiness: NOT EVALUATED BY THIS DATA VALIDATOR" in report
