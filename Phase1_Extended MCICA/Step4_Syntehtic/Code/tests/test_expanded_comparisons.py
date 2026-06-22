from __future__ import annotations

import csv
from pathlib import Path

from expanded_comparisons import (
    _section_multicriteria_ranking,
    euclidean_distance_mm,
    masked_mi,
    run_all_expanded_comparisons,
)
from run_benchmark_v2 import _report_tex_content


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def test_expanded_helpers_are_stable():
    same = masked_mi([0, 1, 2, 3], [0, 1, 2, 3], n_bins=4)
    shuffled = masked_mi([0, 1, 2, 3], [3, 2, 1, 0], n_bins=4)
    assert same >= 0.0
    assert shuffled >= 0.0
    assert abs(euclidean_distance_mm([0, 0, 0], [1, 2, 0], (2.0, 3.0, 4.0)) - (40.0 ** 0.5)) < 1e-6


def test_expanded_runner_creates_dirs_and_log_when_inputs_missing(tmp_path: Path):
    root = tmp_path / "results"
    out = run_all_expanded_comparisons(root, subjects=["sub-xp101"], method_keys=["baseline_mcica"])
    log_path = Path(out["log_path"])
    assert log_path.exists()
    text = log_path.read_text(encoding="utf-8")
    assert "7. Convergence properties" in text
    assert (root / "metrics" / "expanded").exists()
    assert (root / "figures" / "expanded").exists()


def test_multicriteria_ranking_prefers_better_method(tmp_path: Path):
    root = tmp_path / "results"
    _write_csv(
        root / "metrics" / "case_metrics.csv",
        [
            {"subject": "sub-xp101", "method": "baseline_mcica", "ssim": 0.80, "psnr": 25.0, "activation_map_corr_cluster": 0.40, "beta_attenuation": 0.92, "false_activation_outside_cluster_mean_norm": 0.40, "runtime_sec": 10.0},
            {"subject": "sub-xp102", "method": "baseline_mcica", "ssim": 0.81, "psnr": 25.2, "activation_map_corr_cluster": 0.41, "beta_attenuation": 0.91, "false_activation_outside_cluster_mean_norm": 0.39, "runtime_sec": 10.5},
            {"subject": "sub-xp101", "method": "adaptive_hybrid", "ssim": 0.93, "psnr": 31.0, "activation_map_corr_cluster": 0.72, "beta_attenuation": 0.99, "false_activation_outside_cluster_mean_norm": 0.18, "runtime_sec": 14.0},
            {"subject": "sub-xp102", "method": "adaptive_hybrid", "ssim": 0.94, "psnr": 31.2, "activation_map_corr_cluster": 0.73, "beta_attenuation": 1.01, "false_activation_outside_cluster_mean_norm": 0.17, "runtime_sec": 14.2},
        ],
    )
    _write_csv(
        root / "metrics" / "expanded" / "mean_pairwise_mi.csv",
        [
            {"subject": "sub-xp101", "method": "baseline_mcica", "mean_pairwise_mi": 0.20},
            {"subject": "sub-xp102", "method": "baseline_mcica", "mean_pairwise_mi": 0.21},
            {"subject": "sub-xp101", "method": "adaptive_hybrid", "mean_pairwise_mi": 0.33},
            {"subject": "sub-xp102", "method": "adaptive_hybrid", "mean_pairwise_mi": 0.34},
        ],
    )
    _write_csv(
        root / "metrics" / "expanded" / "mae_summary.csv",
        [
            {"method": "baseline_mcica", "mae_mean": 8.0},
            {"method": "adaptive_hybrid", "mae_mean": 5.0},
        ],
    )
    _write_csv(
        root / "metrics" / "expanded" / "fc_summary.csv",
        [
            {"subject": "sub-xp101", "method": "baseline_mcica", "fc_mean": 0.20},
            {"subject": "sub-xp102", "method": "baseline_mcica", "fc_mean": 0.19},
            {"subject": "sub-xp101", "method": "adaptive_hybrid", "fc_mean": 0.07},
            {"subject": "sub-xp102", "method": "adaptive_hybrid", "fc_mean": 0.08},
        ],
    )
    _write_csv(
        root / "metrics" / "expanded" / "subject_qc_measures.csv",
        [
            {"subject": "sub-xp101", "method": "baseline_mcica", "valid_scans_fraction": 0.50},
            {"subject": "sub-xp102", "method": "baseline_mcica", "valid_scans_fraction": 0.55},
            {"subject": "sub-xp101", "method": "adaptive_hybrid", "valid_scans_fraction": 0.90},
            {"subject": "sub-xp102", "method": "adaptive_hybrid", "valid_scans_fraction": 0.92},
        ],
    )
    _section_multicriteria_ranking(root)
    rows = list(csv.DictReader((root / "metrics" / "expanded" / "multicriteria_ranking_table.csv").open()))
    by_method = {row["method"]: row for row in rows}
    assert float(by_method["adaptive_hybrid"]["mean_rank"]) < float(by_method["baseline_mcica"]["mean_rank"])


def test_report_text_includes_expanded_section():
    summary = {
        "results_root": "/tmp/results/current",
        "subjects": ["sub-xp101"],
        "methods": ["baseline_mcica", "adaptive_hybrid"],
        "global_summary": [],
        "activation_summary": [],
        "leakage_rows": [],
        "variance_rows": [],
        "implementation_audit": [],
        "methodology_meta": {"preprocessing_caveat": "Step 2 itself performs no extra smoothing.", "dataset_root": "/tmp/ds", "task": "motorloc", "dataset_name": "ds002336", "full_run_shape_summary": "--"},
        "activation_metric_sanity": {"all_passed": True, "cases": []},
        "activation_metric_diagnostics": {},
        "expanded_report": {
            "ranking_rows": [
                {"method": "adaptive_hybrid", "ssim_mean": 0.93, "rho_C_mean": 0.72, "atten_C_mean": 0.99, "FNm_mean": 0.18, "fc_mean_abs": 0.08, "runtime_mean": 14.1, "mean_rank": 1.2},
            ],
            "log_lines": ["5. FC distribution\tDONE\t1.000s\t", "7. Convergence properties\tSKIPPED\t0.000s\tConvergence logs not found"],
        },
    }
    tex = _report_tex_content(
        summary,
        figure_entries=[("figures/expanded/fig_fc_all_methods_overlay.png", "FC overlay caption")],
    )
    assert "\\section{Expanded Comparisons}" in tex
    assert "FC overlay caption" in tex
    assert "Completed sections: 1." in tex
