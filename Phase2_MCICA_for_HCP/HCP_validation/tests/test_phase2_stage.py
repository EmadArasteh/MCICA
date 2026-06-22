from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).parents[2]
SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/phase2_stage.py"
SPEC = importlib.util.spec_from_file_location("phase2_stage", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def test_stage_manifest_and_paths_cover_eight_units() -> None:
    rows = WORKFLOW.manifest_rows()
    assert len(rows) == 8
    assert rows[0]["subject_id"] == "151526"
    assert rows[0]["run"] == "rfMRI_REST1_LR"
    assert WORKFLOW.paths(rows[0])["common"].name == "rfMRI_REST1_LR"


def test_pair_spec_changes_only_branch_motion_and_outputs(tmp_path: Path, monkeypatch) -> None:
    row = WORKFLOW.manifest_rows()[0]
    run_paths = WORKFLOW.paths(row)
    run_paths["pair_spec"] = tmp_path / "pair_spec.json"
    path = WORKFLOW.write_pair_spec(row, run_paths)
    payload = json.loads(path.read_text())
    assert set(payload) == {"H0", "D0"}
    assert payload["H0"]["input_fmri"] == payload["D0"]["input_fmri"]
    assert payload["H0"]["fmri2struct"] == payload["D0"]["fmri2struct"]
    assert payload["H0"]["motion_dir"] != payload["D0"]["motion_dir"]
    assert payload["H0"]["output_fmri"] != payload["D0"]["output_fmri"]


def test_submit_script_defaults_to_nonmutating_plan() -> None:
    script = PROJECT_ROOT / "HCP_validation/bin/submit_phase2_no_gdc.sh"
    result = subprocess.run(
        ["bash", str(script), "--scope", "smoke"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
    assert "Dry plan only" in result.stdout
    assert "NO-GDC SENSITIVITY / NON-PARITY" in result.stdout


def test_index_range_parser() -> None:
    assert WORKFLOW.parse_indices("0") == [0]
    assert WORKFLOW.parse_indices("0-7") == list(range(8))
