from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml


SCRIPT = Path(__file__).parents[1] / "workflow" / "gate_e_baseline.py"
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("gate_e_baseline", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def make_nifti(path: Path, shape: tuple[int, ...], tr: float = 0.72) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros(shape, dtype=np.float32)
    image = nib.Nifti1Image(data, np.eye(4))
    if len(shape) == 4:
        image.header.set_zooms((2.0, 2.0, 2.0, tr))
    else:
        image.header.set_zooms((2.0, 2.0, 2.0))
    nib.save(image, path)
    return path


def fixture_unit(tmp_path: Path, *, frames: int = 1200, tr: float = 0.72) -> object:
    raw = make_nifti(tmp_path / "151526_3T_rfMRI_REST1_LR.nii.gz", (2, 3, 4, frames), tr)
    sbref = make_nifti(tmp_path / "151526_3T_rfMRI_REST1_LR_SBRef.nii.gz", (2, 3, 4))
    lr = make_nifti(tmp_path / "151526_3T_SpinEchoFieldMap_LR.nii.gz", (2, 3, 4))
    rl = make_nifti(tmp_path / "151526_3T_SpinEchoFieldMap_RL.nii.gz", (2, 3, 4))
    return MODULE.RunUnit(
        subject_id="151526",
        motion_group="high",
        run="rfMRI_REST1_LR",
        phase_encoding="LR",
        raw_fmri=str(raw),
        sbref=str(sbref),
        spin_echo_lr=str(lr),
        spin_echo_rl=str(rl),
        official_result_dir=str(tmp_path / "official"),
        expected_frames=1200,
        expected_tr=0.72,
        input_status="NOT_VALIDATED",
    )


def test_discovery_returns_exactly_eight_unique_units() -> None:
    units = MODULE.discover_units(validate=True)
    assert len(units) == 8
    assert len({unit.key for unit in units}) == 8
    assert {unit.subject_id for unit in units} == {"151526", "792564"}
    assert sum(unit.subject_id == "151526" for unit in units) == 4
    assert sum(unit.subject_id == "792564" for unit in units) == 4


def test_792564_is_mid_not_low() -> None:
    units = MODULE.discover_units(validate=False)
    groups = {unit.motion_group for unit in units if unit.subject_id == "792564"}
    assert groups == {"mid"}


def test_missing_raw_fails(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path)
    Path(unit.raw_fmri).unlink()
    result = MODULE.validate_unit(unit)
    assert result["status"] == "FAIL"
    assert any("raw missing" in error for error in result["errors"])


def test_missing_sbref_fails(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path)
    Path(unit.sbref).unlink()
    result = MODULE.validate_unit(unit)
    assert result["status"] == "FAIL"
    assert any("SBRef missing" in error for error in result["errors"])


def test_multivolume_sbref_fails(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path)
    make_nifti(Path(unit.sbref), (2, 3, 4, 2))
    result = MODULE.validate_unit(unit)
    assert result["status"] == "FAIL"
    assert any("exactly one 3D volume" in error for error in result["errors"])


@pytest.mark.parametrize(
    ("frames", "tr", "message"),
    [(1199, 0.72, "frame count"), (1200, 1.0, "raw TR")],
)
def test_wrong_frame_count_or_tr_fails(
    tmp_path: Path, frames: int, tr: float, message: str
) -> None:
    unit = fixture_unit(tmp_path, frames=frames, tr=tr)
    result = MODULE.validate_unit(unit)
    assert result["status"] == "FAIL"
    assert any(message in error for error in result["errors"])


def test_parity_fails_closed_while_gradient_file_absent() -> None:
    with pytest.raises(MODULE.GateEError, match="parity run is blocked"):
        MODULE.load_configuration("parity")


def test_no_gdc_configuration_resolves_none() -> None:
    _, config = MODULE.load_configuration("no-gdc-sensitivity")
    assert config["analysis"]["GradientDistortionCoeffs"] == "NONE"
    assert config["analysis"]["gdc_enabled"] is False
    assert config["analysis"]["hcp_parity"] is False


def test_unknown_and_omitted_gdc_modes_fail() -> None:
    with pytest.raises(MODULE.GateEError, match="Unknown GDC mode"):
        MODULE.load_configuration("automatic")


def test_output_path_has_nonparity_labels_and_no_dynamic_collision(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path)
    _, config = MODULE.load_configuration("no-gdc-sensitivity")
    output = MODULE.run_output_root(unit, config, tmp_path / "outputs")
    assert "no_gdc" in str(output)
    assert "nonparity" in str(output)
    bad = yaml.safe_load(yaml.safe_dump(config))
    bad["outputs"]["root_component"] = "dynamic_no_gdc_nonparity"
    with pytest.raises(MODULE.GateEError, match="colliding"):
        MODULE.run_output_root(unit, bad, tmp_path)


def test_dry_run_renders_exact_official_interface(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path)
    path, config = MODULE.load_configuration("no-gdc-sensitivity")
    record = MODULE.dry_run_record(unit, path, config, tmp_path / "out")
    payload = record["container_payload"]
    assert "--expected-frames 1200" in payload
    assert "run_gate_e_flirt_container.sh" in payload
    assert "GradientDistortionCoeffs" not in payload
    assert record["GradientDistortionCoeffs"] == "NONE"
    assert record["processing_started"] is False


def test_configuration_contract_hash_is_stable() -> None:
    _, config = MODULE.load_configuration("no-gdc-sensitivity")
    first = MODULE.configuration_contract_sha256(config)
    second = MODULE.configuration_contract_sha256(
        yaml.safe_load(yaml.safe_dump(config, sort_keys=True))
    )
    assert first == second
    assert first == config["integrity"]["configuration_contract_sha256"]


def create_synthetic_outputs(root: Path, unit: object, matrix_count: int = 1200) -> None:
    (root / "motion/matrices").mkdir(parents=True)
    (root / "diagnostics").mkdir()
    (root / "validation").mkdir()
    (root / "workspace").mkdir()
    (root / "motion/motion_parameters.par").write_text(
        "\n".join(["0 0 0 0 0 0"] * unit.expected_frames) + "\n"
    )
    (root / "motion/movement_regressors.txt").write_text(
        "\n".join([" ".join(["0"] * 12)] * unit.expected_frames) + "\n"
    )
    (root / "motion/movement_regressors_dt.txt").write_text(
        "\n".join([" ".join(["0"] * 12)] * unit.expected_frames) + "\n"
    )
    for index in range(matrix_count):
        np.savetxt(root / "motion/matrices" / f"MAT_{index:04d}", np.eye(4))
    (root / "diagnostics/ecclog").write_text("synthetic\n")
    ref = nib.load(unit.sbref)
    count = nib.Nifti1Image(
        np.full(ref.shape, unit.expected_frames, dtype=np.float32), ref.affine
    )
    mask = nib.Nifti1Image(np.ones(ref.shape, dtype=np.uint8), ref.affine)
    nib.save(count, root / "diagnostics/transformed_fov_coverage_count.nii.gz")
    nib.save(mask, root / "diagnostics/common_transformed_fov_coverage_mask.nii.gz")
    for name in ("config_resolved.yaml", "command.sh", "runtime_versions.txt"):
        (root / name).write_text("synthetic\n")
    (root / "validation/installed_script_checksum_verification.txt").write_text(
        "synthetic\n"
    )
    temporary = nib.Nifti1Image(
        np.zeros((*ref.shape, unit.expected_frames), dtype=np.float32), ref.affine
    )
    temporary.header.set_zooms((2.0, 2.0, 2.0, unit.expected_tr))
    nib.save(temporary, root / "workspace/temporary_resampled_series.nii.gz")
    provenance = {field: None for field in MODULE.MANDATORY_PROVENANCE_FIELDS}
    provenance.update(
        {
            "schema_version": 1,
            "cross_run_reference_used": False,
            "fMRIReferenceReg_argument": "linear",
            "fMRIReferenceReg_effective_role": "NOT_APPLICABLE",
            "gdc_mode": "no-gdc-sensitivity",
            "temporary_series_scientific_output": False,
        }
    )
    (root / "provenance.json").write_text(json.dumps(provenance))


def test_synthetic_output_validation_accepts_1200_matrices(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path / "inputs")
    root = tmp_path / "historical_no_gdc_nonparity" / "run"
    create_synthetic_outputs(root, unit)
    result = MODULE.validate_outputs(root, unit, require_temporary=True)
    assert result["status"] == "PASS", result["errors"]
    assert result["matrix_count"] == 1200


def test_output_validation_rejects_missing_or_malformed_matrices(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path / "inputs")
    missing_root = tmp_path / "missing_no_gdc_nonparity"
    create_synthetic_outputs(missing_root, unit, matrix_count=1199)
    missing = MODULE.validate_outputs(missing_root, unit, require_temporary=True)
    assert missing["status"] == "FAIL"
    assert any("matrix count" in error for error in missing["errors"])

    malformed_root = tmp_path / "malformed_no_gdc_nonparity"
    create_synthetic_outputs(malformed_root, unit)
    np.savetxt(malformed_root / "motion/matrices/MAT_0000", np.eye(3))
    malformed = MODULE.validate_outputs(malformed_root, unit, require_temporary=True)
    assert malformed["status"] == "FAIL"
    assert any("Malformed matrix" in error for error in malformed["errors"])


def test_provenance_schema_contains_all_mandatory_fields() -> None:
    schema = json.loads(MODULE.PROVENANCE_SCHEMA.read_text())
    required = set(schema["required"])
    for field in (
        "configuration_sha256",
        "wrapper_sha256",
        "container_runner_sha256",
        "official_script_sha256",
        "transform_direction",
        "exit_status",
    ):
        assert field in required


def test_frozen_artifact_lock_contains_full_required_hashes() -> None:
    lock_path = MODULE.CONFIG_ROOT / "gate_e_frozen_artifacts.yaml"
    lock = yaml.safe_load(lock_path.read_text())
    hashes = [
        lock["runtime"]["qunex_sif"]["sha256"],
        *lock["installed_official_scripts"].values(),
        lock["project_artifacts"]["gate_e_configuration"]["file_sha256"],
        lock["project_artifacts"]["gate_e_configuration"]["contract_sha256"],
        lock["project_artifacts"]["host_wrapper"]["sha256"],
        lock["project_artifacts"]["container_runner"]["sha256"],
        lock["decision_sources"]["source_paper"]["sha256"],
        lock["decision_sources"]["extended_roadmap_at_decision"]["sha256"],
        lock["decision_sources"]["dynamic_method_document_at_decision"]["sha256"],
    ]
    assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes)


def test_safe_resume_rejects_completed_or_identity_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "existing"
    root.mkdir(parents=True)
    (root / "provenance.json").write_text(json.dumps({"run_identity_sha256": "wrong"}))
    with pytest.raises(MODULE.GateEError, match="identity mismatch"):
        MODULE.validate_resume_directory(root, safe_resume=True, identity="expected")

    (root / "provenance.json").write_text(
        json.dumps({"run_identity_sha256": "expected"})
    )
    MODULE.validate_resume_directory(root, safe_resume=True, identity="expected")
    (root / "COMPLETE").write_text("done\n")
    with pytest.raises(MODULE.GateEError, match="already complete"):
        MODULE.validate_resume_directory(root, safe_resume=True, identity="expected")


def test_existing_nonempty_output_requires_safe_resume(tmp_path: Path) -> None:
    root = tmp_path / "existing"
    root.mkdir()
    (root / "unrelated.txt").write_text("occupied\n")
    with pytest.raises(MODULE.GateEError, match="Existing nonempty"):
        MODULE.validate_resume_directory(root, safe_resume=False, identity="expected")


def test_shell_scripts_exist_and_are_executable() -> None:
    assert MODULE.CONTAINER_RUNNER.is_file()
    assert MODULE.CONTAINER_RUNNER.stat().st_mode & 0o111
    slurm = MODULE.PROJECT_ROOT / "HCP_validation/slurm/smoke_gate_e_hcp_baseline.sbatch"
    assert slurm.is_file()
    assert slurm.stat().st_mode & 0o111


def test_temporary_series_is_never_scientific_output(tmp_path: Path) -> None:
    unit = fixture_unit(tmp_path / "inputs")
    root = tmp_path / "temporary_no_gdc_nonparity"
    create_synthetic_outputs(root, unit)
    report = MODULE.validate_outputs(root, unit, require_temporary=True)
    assert report["temporary_series"]["scientific_output"] is False


def test_real_execution_is_authorization_guarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unit = fixture_unit(tmp_path / "inputs", frames=2)
    monkeypatch.delenv(MODULE.AUTHORIZATION_VARIABLE, raising=False)
    with pytest.raises(MODULE.GateEError, match="not authorized"):
        MODULE.execute_unit(
            unit,
            output_root=tmp_path / "outputs",
            synthetic=False,
        )
