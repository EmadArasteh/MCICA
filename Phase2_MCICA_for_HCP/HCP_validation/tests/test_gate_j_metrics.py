from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dynamic_adaptive_mcica.hcp_metrics import (  # noqa: E402
    MetricError,
    branch_motion_summary,
    component_metrics,
    connectivity_reliability,
    correlation,
    efficiency_metrics,
    evaluate_false_win_guardrails,
    fixed_template_dual_regression,
    jenkinson_fd,
    lagged_absolute_correlations,
    make_edge_mask,
    power_fd,
    paired_reproducibility_metrics,
    registration_metrics,
    reproducibility_metrics,
    signal_preservation_metrics,
    weighted_overlap,
)


SCRIPT = PROJECT_ROOT / "HCP_validation/workflow/gate_j_metrics.py"
SPEC = importlib.util.spec_from_file_location("gate_j_metrics", SCRIPT)
WORKFLOW = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = WORKFLOW
SPEC.loader.exec_module(WORKFLOW)


def test_lagged_ica_fd_metrics_recover_zero_lag_association() -> None:
    fd = np.linspace(0.0, 1.0, 50)
    result = lagged_absolute_correlations(fd, fd)
    assert result["r_fd_abs"] == pytest.approx(1.0)
    assert result["r_fd_lagged_max_abs"] == pytest.approx(1.0)


def test_weighted_tissue_placement_is_spatially_specific() -> None:
    component = np.zeros((7, 7, 7))
    component[2:5, 2:5, 2:5] = 2.0
    gm = np.zeros_like(component)
    gm[2:5, 2:5, 2:5] = 1.0
    csf = 1.0 - gm
    assert weighted_overlap(component, gm) == pytest.approx(1.0)
    assert weighted_overlap(component, csf) == pytest.approx(0.0)


def test_edge_mask_is_not_a_brain_mask() -> None:
    brain = np.ones((7, 7, 7), dtype=bool)
    edge = make_edge_mask(brain, iterations=1)
    assert np.count_nonzero(edge) < np.count_nonzero(brain)
    assert not edge[3, 3, 3]
    assert edge[0, 0, 0]


def test_fixed_template_dual_regression_shapes_and_recovery() -> None:
    shape = (7, 8, 9)
    timepoints = 60
    grid = np.indices(shape, dtype=np.float64)
    first = np.exp(-((grid[0] - 2.0) ** 2 + (grid[1] - 3.0) ** 2 + (grid[2] - 4.0) ** 2) / 3.0)
    second = np.exp(-((grid[0] - 5.0) ** 2 + (grid[1] - 5.0) ** 2 + (grid[2] - 6.0) ** 2) / 2.0)
    templates = np.stack([first, second])
    time = np.linspace(0.0, 4.0 * np.pi, timepoints)
    signals = np.stack([np.sin(time), np.cos(0.7 * time)], axis=1)
    data = (
        signals[:, 0, None, None, None] * first[None, ...]
        + signals[:, 1, None, None, None] * second[None, ...]
    )
    result = fixed_template_dual_regression(data, templates, np.ones(shape, dtype=bool))
    assert result["timecourses"].shape == (timepoints, 2)
    assert result["maps"].shape == (2,) + shape
    assert abs(correlation(result["timecourses"][:, 0], signals[:, 0])) > 0.9


def test_power_fd_translation_and_rotation_units() -> None:
    params = np.zeros((3, 6))
    params[1, 0] = 1.0
    params[2, 3] = 0.1
    fd = power_fd(params, head_radius_mm=50.0)
    np.testing.assert_allclose(fd, [0.0, 1.0, 6.0])


def test_jenkinson_fd_known_translation() -> None:
    matrices = np.repeat(np.eye(4)[None, ...], 2, axis=0)
    matrices[1, 0, 3] = 2.0
    fd = jenkinson_fd(matrices)
    np.testing.assert_allclose(fd, [0.0, 2.0])


def test_branch_motion_summary_is_diagnostic_and_finite() -> None:
    matrices = np.repeat(np.eye(4)[None, ...], 3, axis=0)
    matrices[1, 0, 3] = 1.0
    matrices[2, 0, 3] = 2.0
    result = branch_motion_summary(matrices)
    assert result["power_fd_mean"] > 0
    assert result["jenkinson_fd_mean"] > 0


def test_signal_preservation_panel_is_finite() -> None:
    rng = np.random.default_rng(4)
    data = 100.0 + rng.normal(size=(40, 6, 7, 8))
    brain = np.ones((6, 7, 8), dtype=bool)
    gm = np.ones_like(brain, dtype=np.float64)
    result = signal_preservation_metrics(
        data,
        brain,
        gm,
        voxel_sizes_mm=(2.0, 2.0, 2.0),
    )
    for field in (
        "spatial_fwhm_mm",
        "edge_sharpness_normalized",
        "temporal_sd_median",
        "tsnr_median",
        "effective_temporal_dof",
        "gm_bold_variance",
    ):
        assert np.isfinite(result[field])


def test_false_win_guardrail_flags_smoothing_and_signal_loss() -> None:
    h0 = {
        "spatial_fwhm_mm": 4.0,
        "edge_sharpness_normalized": 1.0,
        "temporal_sd_median": 1.0,
        "tsnr_median": 100.0,
        "effective_temporal_dof": 90.0,
        "gm_bold_variance": 1.0,
        "failed_or_censored_fraction": 0.0,
    }
    d0 = {
        **h0,
        "spatial_fwhm_mm": 5.0,
        "edge_sharpness_normalized": 0.7,
        "gm_bold_variance": 0.7,
    }
    thresholds = WORKFLOW.load_configuration()["stage1_technical_guardrails"]
    result = evaluate_false_win_guardrails(
        h0,
        d0,
        thresholds,
        contamination_improved=True,
    )
    assert result["likely_smoothing_or_signal_loss_false_win"] is True
    assert "spatial_fwhm_increase" in result["triggered"]


def test_component_metrics_include_all_primary_concentrations() -> None:
    maps = np.zeros((1, 5, 5, 5))
    maps[0, 1:4, 1:4, 1:4] = 1.0
    time = np.linspace(0.0, 2.0 * np.pi, 30)
    series = np.sin(time)[:, None]
    fd = np.cos(time)
    gm = np.zeros((5, 5, 5))
    gm[1:4, 1:4, 1:4] = 1.0
    wm = np.zeros_like(gm)
    csf = 1.0 - gm
    rows = component_metrics(
        maps,
        series,
        fd,
        gm,
        wm,
        csf,
        np.ones_like(gm, dtype=bool),
    )
    assert len(rows) == 1
    assert rows[0]["gm_concentration"] == pytest.approx(1.0)
    assert rows[0]["csf_concentration"] == pytest.approx(0.0)


def test_reproducibility_identity_maps() -> None:
    maps = np.zeros((1, 5, 5, 5))
    maps[0, 1:4, 1:4, 1:4] = 3.0
    result = reproducibility_metrics(maps, maps, map_threshold=2.3)
    assert result[0]["spatial_correlation"] == pytest.approx(1.0)
    assert result[0]["thresholded_dice"] == pytest.approx(1.0)


def test_connectivity_and_paired_reproducibility_are_identical_for_same_run() -> None:
    time = np.linspace(0.0, 6.0 * np.pi, 80)
    timecourses = np.stack(
        [np.sin(time), np.cos(0.7 * time), np.sin(0.4 * time + 0.2)],
        axis=1,
    )
    assert connectivity_reliability(timecourses, timecourses) == pytest.approx(1.0)
    maps = np.zeros((3, 7, 7, 7))
    maps[0, 1:4, 1:4, 1:4] = 3.0
    maps[1, 3:6, 1:4, 2:5] = 3.0
    maps[2, 2:5, 3:6, 3:6] = 3.0
    rows = paired_reproducibility_metrics(
        maps,
        maps,
        timecourses,
        timecourses,
    )
    assert all(row["connectivity_reliability"] == pytest.approx(1.0) for row in rows)


def test_registration_metrics_identity_is_high() -> None:
    image = np.arange(5 * 6 * 7, dtype=np.float64).reshape(5, 6, 7)
    result = registration_metrics(image, image, np.ones_like(image, dtype=bool))
    assert result["registration_ncc"] == pytest.approx(1.0)
    assert result["registration_nmi"] >= 1.0


def test_resampling_audit_pair_rejects_extra_interpolation(tmp_path: Path) -> None:
    valid = {
        "operation_count_per_frame": 1,
        "interpolation": "FSL applywarp spline",
        "wb_resample": False,
        "input_is_original_raw_series": True,
        "temporary_gate_e_series_used": False,
        "gradient_distortion_mode": "NONE / zero relative warp",
        "transform_order": ["motion", "registration"],
        "installed_one_step_script_sha256": "a" * 64,
    }
    h0 = tmp_path / "h0.json"
    d0 = tmp_path / "d0.json"
    h0.write_text(json.dumps(valid))
    d0.write_text(json.dumps({**valid, "operation_count_per_frame": 2}))
    result = WORKFLOW.validate_resampling_audit_pair(h0, d0)
    assert result["status"] == "FAIL"
    assert any("count is not one" in error for error in result["errors"])


def test_missing_primary_values_fail_without_imputation() -> None:
    with pytest.raises(MetricError, match="NaN or infinity"):
        lagged_absolute_correlations(
            np.array([0.0, np.nan, 1.0]),
            np.array([0.0, 0.5, 1.0]),
        )
    config = WORKFLOW.load_configuration()
    assert config["missing_values"]["imputation"] == "forbidden"


def test_efficiency_ratio_reports_cost_not_composite_score() -> None:
    result = efficiency_metrics(10.0, 25.0, 0.0, 2.0)
    assert result["E_time"] == pytest.approx(2.5)
    assert result["E_GPU"] is None


def test_synthetic_gate_j_smoke_passes_guardrails_and_outputs() -> None:
    root = PROJECT_ROOT / "HCP_validation/tmp/gate_j_synthetic_smoke"
    report = json.loads((root / "synthetic_smoke_report.json").read_text())
    assert report["status"] == "PASS"
    assert report["d0_contamination_score"] < report["h0_contamination_score"]
    assert report["guardrails"]["triggered"] == []
    validation = WORKFLOW.validate_outputs(root / "outputs")
    assert validation["status"] == "PASS", validation["errors"]
    resource_rows = list(
        csv.DictReader(
            (root / "outputs/resource_metrics.tsv").open(),
            delimiter="\t",
        )
    )
    # The checked-in 2026-06-19 synthetic artifact predates peak-RSS
    # instrumentation; newly generated Gate J outputs contain a numeric value.
    peak_ram = resource_rows[0]["peak_ram_gb"]
    assert peak_ram == "NA" or float(peak_ram) > 0


def test_real_file_evaluation_is_authorization_guarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(WORKFLOW.AUTHORIZATION_VARIABLE, raising=False)
    with pytest.raises(WORKFLOW.GateJError, match="not authorized"):
        WORKFLOW.evaluate_pair_files(
            tmp_path / "h0.nii.gz",
            tmp_path / "d0.nii.gz",
            tmp_path / "templates.nii.gz",
            tmp_path / "fd.txt",
            tmp_path / "gm.nii.gz",
            tmp_path / "wm.nii.gz",
            tmp_path / "csf.nii.gz",
            tmp_path / "brain.nii.gz",
            tmp_path / "registration.nii.gz",
            tmp_path / "h0_audit.json",
            tmp_path / "d0_audit.json",
            tmp_path / "h0_world",
            tmp_path / "d0_world",
            tmp_path / "out",
            subject_id="x",
            run="y",
            synthetic=False,
        )
