from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[2]
SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_i_common_resources.py"
SPEC = importlib.util.spec_from_file_location("gate_i_common_resources", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def test_common_resource_configuration_is_explicit_and_shared() -> None:
    config = WORKFLOW.load_configuration()
    assert config["analysis"]["GradientDistortionCoeffs"] == "NONE"
    assert config["distortion_and_registration"]["susceptibility_method"] == "TOPUP"
    assert config["distortion_and_registration"]["effective_echo_spacing_seconds"] == 0.00058
    assert config["sharing_contract"]["h0_d0_use_identical_resources"] is True
    assert config["sharing_contract"]["motion_estimation_performed"] is False


def test_all_eight_common_resource_dry_runs_validate_inputs() -> None:
    units = WORKFLOW.discover_units()
    assert len(units) == 8
    results = [WORKFLOW.dry_run(unit, WORKFLOW.output_dir(unit)) for unit in units]
    assert all(result["status"] == "PASS" for result in results)
    assert all(result["processing_started"] is False for result in results)
    assert {
        result["run"].rsplit("_", 1)[-1]
        for result in results
    } == {"LR", "RL"}


def test_real_common_resource_execution_is_authorization_guarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unit = WORKFLOW.discover_units()[0]
    monkeypatch.delenv(WORKFLOW.AUTHORIZATION_VARIABLE, raising=False)
    with pytest.raises(WORKFLOW.CommonResourceError, match="not authorized"):
        WORKFLOW.execute(unit, Path("/tmp/never-created-common-resource"))


def test_container_command_binds_license_and_freezes_no_gdc() -> None:
    unit = WORKFLOW.discover_units()[0]
    command = WORKFLOW.container_command(unit, Path("/tmp/common"))
    rendered = " ".join(command)
    assert "license.txt:/opt/freesurfer/freesurfer/license.txt:ro" in rendered
    assert "run_gate_i_common_resources_container.sh" in rendered
    assert unit.subject_id in command
