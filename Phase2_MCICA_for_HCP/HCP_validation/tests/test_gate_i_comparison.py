from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_i_comparison.py"
SPEC = importlib.util.spec_from_file_location("gate_i_comparison", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def save_nifti(path: Path, data: np.ndarray, tr: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    image = nib.Nifti1Image(data, affine)
    if data.ndim == 4 and tr is not None:
        image.header.set_zooms((2.0, 2.0, 2.0, tr))
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    nib.save(image, path)
    return path


def branch_pair(tmp_path: Path) -> tuple[object, object]:
    shape = (4, 5, 6)
    frames = 2
    raw = save_nifti(tmp_path / "inputs/raw.nii.gz", np.zeros(shape + (frames,)), 0.72)
    t1 = save_nifti(tmp_path / "inputs/t1.nii.gz", np.zeros(shape))
    scout = save_nifti(tmp_path / "inputs/scout.nii.gz", np.zeros(shape))
    brain = save_nifti(tmp_path / "inputs/brain.nii.gz", np.ones(shape))
    bias = save_nifti(tmp_path / "inputs/bias.nii.gz", np.ones(shape))
    zero = np.zeros(shape + (3,), dtype=np.float32)
    gdc = save_nifti(tmp_path / "inputs/gdc.nii.gz", zero)
    epi = save_nifti(tmp_path / "inputs/epi.nii.gz", zero)
    standard = save_nifti(tmp_path / "inputs/standard.nii.gz", zero)
    specs = []
    for branch in ("H0", "D0"):
        root = tmp_path / branch
        motion = root / "motion"
        motion.mkdir(parents=True)
        for index in range(frames):
            np.savetxt(motion / f"MAT_{index:04d}", np.eye(4))
        result = root / "result"
        specs.append(
            WORKFLOW.BranchSpec(
                branch=branch,
                workdir=str(result / "work"),
                input_fmri=str(raw),
                t1_image=str(t1),
                final_resolution=2.0,
                fmri_folder=str(result / "fmri"),
                fmri2struct=str(epi),
                struct2std=str(standard),
                output_warp=str(result / "xfms/out"),
                output_inverse_warp=str(result / "xfms/inv"),
                motion_dir=str(motion),
                motion_prefix="MAT_",
                output_fmri=str(result / "output/resampled"),
                brain_mask_no_ext=str(brain).removesuffix(".nii.gz"),
                bias_field=str(bias),
                zero_gdc_warp=str(gdc),
                scout=str(scout),
                scout_gdc=str(scout),
                output_scout=str(result / "output/scout"),
                output_jacobian=str(result / "output/jacobian"),
                expected_frames=frames,
            )
        )
    return specs[0], specs[1]


def make_valid_outputs(spec: object, value: float = 0.0) -> None:
    output = Path(f"{spec.output_fmri}.nii.gz")
    coverage = Path(f"{spec.output_fmri}_mask.nii.gz")
    source = nib.load(spec.input_fmri)
    data = np.full(source.shape, value, dtype=np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(data, source.affine)
    image.header.set_zooms(source.header.get_zooms())
    nib.save(image, output)
    nib.save(
        nib.Nifti1Image(np.ones(source.shape[:3], dtype=np.uint8), source.affine),
        coverage,
    )
    work = Path(spec.workdir)
    work.mkdir(parents=True, exist_ok=True)
    (work / "exact_command.sh").write_text("#!/bin/bash\n")
    (work / "runtime_versions.txt").write_text("synthetic\n")


def test_frozen_config_uses_historical_spline_one_resampling() -> None:
    payload = WORKFLOW.load_configuration()
    assert payload["analysis"]["GradientDistortionCoeffs"] == "NONE"
    assert payload["resampling"]["use_workbench_resample"] is False
    assert payload["resampling"]["interpolation"] == "FSL applywarp spline"
    assert payload["resampling"]["scientific_resampling_operations_per_frame"] == 1
    assert payload["resampling"]["temporary_gate_e_series_allowed"] is False


def test_exact_eight_run_gate_i_dry_run() -> None:
    result = WORKFLOW.dry_run_all()
    assert result["status"] == "PASS"
    assert result["run_count"] == 8
    assert all(record["processing_started"] is False for record in result["records"])
    assert result["real_data_smoke"] == "NOT YET AUTHORIZED"


def test_branch_pair_allows_only_motion_and_output_paths_to_differ(tmp_path: Path) -> None:
    h0, d0 = branch_pair(tmp_path)
    result = WORKFLOW.validate_branch_pair(h0, d0)
    assert result["status"] == "PASS", result["errors"]


def test_branch_pair_rejects_nonmotion_difference(tmp_path: Path) -> None:
    h0, d0 = branch_pair(tmp_path)
    changed = WORKFLOW.BranchSpec(**{**d0.__dict__, "final_resolution": 3.0})
    result = WORKFLOW.validate_branch_pair(h0, changed)
    assert result["status"] == "FAIL"
    assert "non-motion contracts differ" in result["errors"][0]


def test_branch_output_validation_checks_frames_tr_and_coverage(tmp_path: Path) -> None:
    h0, _ = branch_pair(tmp_path)
    make_valid_outputs(h0)
    result = WORKFLOW.validate_branch_output(h0)
    assert result["status"] == "PASS", result["errors"]
    Path(f"{h0.output_fmri}_mask.nii.gz").unlink()
    failed = WORKFLOW.validate_branch_output(h0)
    assert failed["status"] == "FAIL"
    assert any("common coverage mask" in error for error in failed["errors"])


def test_identical_motion_branches_produce_comparison_identity_fixture(
    tmp_path: Path,
) -> None:
    h0, d0 = branch_pair(tmp_path)
    make_valid_outputs(h0, value=1.0)
    make_valid_outputs(d0, value=1.0)
    result = WORKFLOW.compare_branch_outputs(h0, d0)
    assert result["status"] == "PASS", result["errors"]
    assert result["max_abs_branch_difference"] == 0.0


def test_comparison_detects_branch_output_difference(tmp_path: Path) -> None:
    h0, d0 = branch_pair(tmp_path)
    make_valid_outputs(h0, value=1.0)
    make_valid_outputs(d0, value=2.0)
    result = WORKFLOW.compare_branch_outputs(h0, d0)
    assert result["status"] == "PASS"
    assert result["max_abs_branch_difference"] == 1.0


def test_real_execution_is_guarded_before_container_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h0, _ = branch_pair(tmp_path)
    monkeypatch.delenv(WORKFLOW.AUTHORIZATION_VARIABLE, raising=False)
    with pytest.raises(WORKFLOW.GateIError, match="not authorized"):
        WORKFLOW.run_branch(h0, synthetic=False)


def test_pair_spec_loader_preserves_h0_d0_invariants(tmp_path: Path) -> None:
    h0, d0 = branch_pair(tmp_path)
    spec_path = tmp_path / "pair.json"
    spec_path.write_text(json.dumps({"H0": asdict(h0), "D0": asdict(d0)}))
    loaded_h0, loaded_d0 = WORKFLOW.load_pair_spec(spec_path)
    assert loaded_h0 == h0
    assert loaded_d0 == d0


def test_validate_pair_spec_outputs_is_read_only(tmp_path: Path) -> None:
    h0, d0 = branch_pair(tmp_path)
    make_valid_outputs(h0, value=1.0)
    make_valid_outputs(d0, value=1.0)
    spec_path = tmp_path / "pair.json"
    spec_path.write_text(json.dumps({"H0": asdict(h0), "D0": asdict(d0)}))
    result = WORKFLOW.validate_pair_spec_outputs(spec_path)
    assert result["status"] == "PASS"
    assert result["processing_started"] is False


def test_pair_spec_loader_rejects_nonmotion_difference(tmp_path: Path) -> None:
    h0, d0 = branch_pair(tmp_path)
    changed = WORKFLOW.BranchSpec(**{**d0.__dict__, "final_resolution": 3.0})
    spec_path = tmp_path / "pair.json"
    spec_path.write_text(json.dumps({"H0": asdict(h0), "D0": asdict(changed)}))
    with pytest.raises(WORKFLOW.GateIError, match="violates invariants"):
        WORKFLOW.load_pair_spec(spec_path)


def test_safe_resume_requires_matching_contract(tmp_path: Path) -> None:
    h0, _ = branch_pair(tmp_path)
    make_valid_outputs(h0)
    contract = WORKFLOW._completion_contract(h0)
    contract_hash = WORKFLOW.canonical_sha256(contract)
    completion = Path(h0.workdir).parent / "completion.json"
    completion.write_text(json.dumps({"contract_sha256": contract_hash}))
    resumed = WORKFLOW.run_branch(h0, synthetic=True)
    assert resumed["resume"] == "SKIPPED_VALID_COMPLETE_OUTPUT"
    np.savetxt(Path(h0.motion_dir) / "MAT_0000", np.diag([1.0, 1.0, 1.0, 2.0]))
    with pytest.raises(WORKFLOW.GateIError, match="contract-mismatched"):
        WORKFLOW.run_branch(h0, synthetic=True)


def test_incomplete_collision_is_rejected(tmp_path: Path) -> None:
    h0, _ = branch_pair(tmp_path)
    Path(h0.workdir).parent.mkdir(parents=True)
    with pytest.raises(WORKFLOW.GateIError, match="without valid completion"):
        WORKFLOW.run_branch(h0, synthetic=True)


def test_completed_container_smoke_records_one_resampling() -> None:
    report_path = (
        PROJECT_ROOT
        / "HCP_validation/tmp/gate_i_synthetic_smoke/synthetic_smoke_report.json"
    )
    assert report_path.is_file()
    report = json.loads(report_path.read_text())
    assert report["status"] == "PASS"
    assert report["comparison"]["max_abs_branch_difference"] == 0.0
    for branch in ("H0", "D0"):
        audit_path = (
            PROJECT_ROOT
            / f"HCP_validation/tmp/gate_i_synthetic_smoke/{branch}/result/"
            "resampling_audit.json"
        )
        audit = json.loads(audit_path.read_text())
        assert audit["operation_count_per_frame"] == 1
        assert audit["interpolation"] == "FSL applywarp spline"
        assert audit["temporary_gate_e_series_used"] is False
