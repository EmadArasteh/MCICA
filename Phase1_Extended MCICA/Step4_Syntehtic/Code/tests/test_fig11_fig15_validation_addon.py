from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_step3_liao_report import _build_fig11_fig15_report
from run_liao_fig11_fig15_validation import (
    _method_availability_row,
    histogram_mutual_information,
    record_method_failure,
    transform_metadata,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _fake_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n")


def test_histogram_mutual_information_is_symmetric_and_nonnegative() -> None:
    rng = np.random.default_rng(123)
    a = rng.normal(size=(5, 5, 5)).astype(np.float32)
    b = (a + 0.1 * rng.normal(size=a.shape)).astype(np.float32)
    mask = np.ones(a.shape, dtype=bool)
    mi_ab = histogram_mutual_information(a, b, mask, n_bins=16)
    mi_ba = histogram_mutual_information(b, a, mask, n_bins=16)
    assert mi_ab >= 0.0
    assert np.isclose(mi_ab, mi_ba)


def test_transform_metadata_schema_records_center_and_direction() -> None:
    params = np.array([0.12, 0.12, 0.12, 1.0, 1.0, 1.0], dtype=np.float32)
    inv = -params
    meta = transform_metadata("paper_like_012vox_1deg", params, inv)
    assert meta["motion_case"] == "paper_like_012vox_1deg"
    assert meta["rotation_center"] == "image center"
    assert meta["translation_units"] == "voxels"
    assert "inverse_params_json" in meta


def test_method_availability_failure_row_contains_error_message() -> None:
    rows = [_method_availability_row("known_inverse_cubic", True, "computed")]
    record_method_failure(rows, "flow_mcica_liao_pca", "disabled", RuntimeError("too slow"))
    failed = rows[-1]
    assert failed["available"] is False
    assert failed["method"] == "flow_mcica_liao_pca"
    assert "too slow" in failed["error_message"]


def test_fig11_fig15_report_addon_mode_with_tiny_fixtures(tmp_path: Path) -> None:
    results = tmp_path / "results"
    report = tmp_path / "report"
    metrics = results / "metrics"
    figures = results / "figures"
    _write_csv(
        metrics / "liao_fig11_frame_motion_method_summary.csv",
        [
            {"frame_label": "manual_frame_003", "frame_idx": 3, "motion_case": "paper_like_012vox_1deg", "method": "known_inverse_cubic", "method_label": "Known-transform cubic inverse", "MAE": 2.0, "percent_voxels_better_than_cubic": 0.0},
            {"frame_label": "manual_frame_003", "frame_idx": 3, "motion_case": "paper_like_012vox_1deg", "method": "lms_pca_diagnostic", "method_label": "LMS/PCA diagnostic (truth-used; not deployable)", "MAE": 1.0, "percent_voxels_better_than_cubic": 70.0},
            {"frame_label": "manual_frame_003", "frame_idx": 3, "motion_case": "paper_like_012vox_1deg", "method": "baseline_mcica_liao_pca", "method_label": "Baseline MCICA (Liao PCA/eigenbasis)", "MAE": 3.0, "percent_voxels_better_than_cubic": 20.0},
        ],
    )
    _write_csv(metrics / "liao_fig15_mi_summary.csv", [{"method": "baseline_mcica_liao_pca", "method_label": "Baseline MCICA (Liao PCA/eigenbasis)", "mean_MI": 0.3, "median_MI": 0.3, "delta_mean_MI_vs_corrupted": 0.1, "percent_timepoints_MI_increased_vs_corrupted": 100.0}])
    _write_csv(metrics / "multi_timepoint_motion_summary.csv", [{"mode": "one_at_a_time_correction", "n_moved_timepoints": 1, "percent_cases_better_than_cubic": 0.0}])
    _write_csv(metrics / "reference_corruption_robustness.csv", [{"n_corrupted_reference_frames": 0, "mcica_better_than_cubic": "False"}])
    _write_csv(metrics / "method_availability_fig11.csv", [{"method_label": "Known-transform cubic inverse", "available": True, "reason": "computed", "error_message": ""}])
    _write_csv(metrics / "selected_reference_frames.csv", [{"subject": "sub-xp101", "frame_idx": 3, "rank": 1, "principal_axis_discrepancy": 0.0, "mean_intensity": 1.0, "std_intensity": 0.1}])
    (results / "RUN_LIMITATIONS.md").write_text("# RUN LIMITATIONS\n\n- none\n", encoding="utf-8")
    for name in [
        "liao_fig11_signed_main_frame003_paper_like_012vox_1deg.png",
        "liao_fig11_abs_main_frame003_paper_like_012vox_1deg.png",
        "liao_fig11_mae_by_motion_case.png",
        "liao_fig11_percent_voxels_better_than_cubic.png",
        "liao_fig11_boundary_vs_interior_better_than_cubic.png",
        "multi_timepoint_mae_vs_num_moved_frames.png",
        "multi_timepoint_percent_cases_better_than_cubic.png",
        "reference_corruption_mae_vs_n_corrupted_refs.png",
        "between_slice_motion_mae_by_slice.png",
        "liao_fig15_baseline_mcica_liao_pca_mi_curve.png",
        "liao_fig15_all_methods_mi_spaghetti.png",
        "liao_fig15_mi_summary_bar.png",
    ]:
        _fake_png(figures / name)
    paths = _build_fig11_fig15_report(results, report, compile_pdf=False)
    assert paths["md"].exists()
    assert (report / "latest_step3_liao_fig11_fig15_report.md").exists()
    text = paths["md"].read_text(encoding="utf-8")
    assert "Final Direct Answer Table" in text
    assert "Baseline MCICA (Liao PCA/eigenbasis)" in text
