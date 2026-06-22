from __future__ import annotations

import csv
import json
from pathlib import Path

from run_benchmark_v2 import _load_completed_subject_checkpoint, _report_tex_content


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def test_report_text_uses_updated_dataset_and_leakage_language():
    summary = {
        "results_root": "/tmp/results/current",
        "n_subjects": 2,
        "subjects": ["sub-xp101", "sub-xp102"],
        "methods": ["baseline_mcica", "adaptive_direct_refine"],
        "global_summary": [
            {
                "method": "baseline_mcica",
                "ssim_mean": 0.8,
                "ssim_std": 0.01,
                "psnr_mean": 25.0,
                "psnr_std": 0.2,
                "param_l2_error_mean": 1.2,
                "param_l2_error_std": 0.1,
                "runtime_sec_mean": 10.0,
                "runtime_sec_std": 1.0,
            }
        ],
        "activation_summary": [
            {
                "method": "baseline_mcica",
                "activation_map_corr_mean": 0.4,
                "activation_map_corr_std": 0.01,
                "activation_map_corr_cluster_mean": 0.7,
                "activation_map_corr_cluster_std": 0.01,
                "activation_map_corr_dilated_mean": 0.65,
                "activation_map_corr_dilated_std": 0.01,
                "activation_dice_mean": 0.3,
                "activation_dice_std": 0.02,
                "activation_percent_retained_mean": 0.8,
                "activation_percent_retained_std": 0.03,
                "beta_attenuation_mean": 0.95,
                "beta_attenuation_std": 0.02,
                "false_activation_outside_cluster_mean": 0.2,
                "false_activation_outside_cluster_std": 0.01,
                "false_activation_outside_cluster_mean_norm_mean": 0.05,
                "false_activation_outside_cluster_mean_norm_std": 0.01,
            }
        ],
        "leakage_rows": [
            {
                "method": "baseline_mcica",
                "region": "cluster",
                "r2_task": 0.7,
                "r2_motion": 0.1,
                "r2_task_given_motion": 0.6,
                "r2_motion_given_task": 0.02,
                "r2_shared": 0.05,
                "leakage_glm_beta_ratio": 0.9,
            }
        ],
        "variance_rows": [],
        "implementation_audit": [],
        "methodology_meta": {
            "dataset_root": "/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs",
            "task": "motorloc",
            "dataset_name": "A multi-modal human neuroimaging dataset for data integration",
            "dataset_doi": "10.18112/openneuro.ds002336.v2.0.2",
            "preprocessing_caveat": "Step 2 itself performs no extra smoothing, normalization, skull stripping, or detrending.",
            "bold_shape_xyz_t": (106, 106, 32, 166),
            "sampled_bold_shape_xyz_t": (106, 106, 32, 8),
            "full_run_shape_summary": "sub-xp101: (106, 106, 32, 163); sub-xp102: (106, 106, 32, 166)",
            "subject_shape_table": [
                {"subject": "sub-xp101", "shape": [106, 106, 32, 163], "tr_seconds": 2.0},
                {"subject": "sub-xp102", "shape": [106, 106, 32, 166], "tr_seconds": 2.0},
            ],
            "tr_seconds": 2.0,
            "n_volumes_full_run": 166,
            "voxel_size_mm": (1.981, 1.981, 4.0),
            "representative_subject": "sub-xp101",
            "mask_table": [],
            "reference_table": [],
            "activation_properties": {
                "centers_vox": [[32.0, 58.0, 21.0], [74.0, 58.0, 21.0]],
                "centers_world": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                "hemisphere": "bilateral",
                "anatomy": "bilateral motor-like peri-Rolandic cortex (synthetic placement)",
                "cluster_voxels": 678,
                "peak_amplitude": 39.18,
                "mean_cluster_amplitude": 17.0,
                "visualization_time_indices": [0, 23, 46],
            },
            "psc_cluster_pct": 2.5,
            "snr_activation_cluster": 1.2,
            "motion_param_summary": {
                "translation_l2_min": 0.1,
                "translation_l2_max": 0.5,
                "rotation_l2_deg_min": 0.2,
                "rotation_l2_deg_max": 2.5,
            },
            "config": {
                "n_basis": 32,
                "k_ref": 10,
                "activation": {"sigma_vox": [4.0, 4.0, 3.0], "amplitude_fraction": 0.05, "coupling": "low"},
                "baseline": {"joint_steps": 80},
                "adaptive_static": {"n_coarse": 20},
                "adaptive_iterative": {"rounds": 3},
                "direct_refine": {"maxiter": 20},
                "amortized": {"downsample_stride": 4},
            },
            "feature_dims": {
                "current_feature_dim": 19008,
                "expanded_feature_dim": 189120,
                "expanded_reference_to_corrupted_ratio": 8.95,
            },
            "fsl_command": "mcflirt -in <input> -out <output> -cost normcorr -plots -mats",
        },
        "oracle_ablation_rows": [],
        "activation_metric_sanity": {"all_passed": True, "cases": []},
        "activation_metric_diagnostics": {
            "n_subjects_checked": 1,
            "same_voxel_space_all_subjects": True,
            "cluster_within_mask_all_subjects": True,
            "nan_beta_hat_total": 0,
            "nan_beta_true_total": 0,
            "glm_input": "recovered_activation_component",
            "h_centered_mean_max_abs": 0.0,
        },
    }
    tex = _report_tex_content(summary, figure_entries=[])
    assert "Representative full-run shape & (106, 106, 32, 166)" in tex
    assert "sub-xp101: (106, 106, 32, 163); sub-xp102: (106, 106, 32, 166)" in tex
    assert "TR (s) & 2.0000" in tex
    assert "Leakage GLM beta ratio" in tex
    assert "mcflirt -in <input> -out <output> -cost normcorr -plots -mats" in tex
    assert r"construction}\n" not in tex
    assert r"details}\n" not in tex


def test_completed_checkpoint_rejected_when_runtime_and_params_missing(tmp_path: Path):
    out_root = tmp_path / "results"
    subject = "sub-xp101"
    subject_dir = out_root / subject
    corrected_dir = out_root / "corrected_outputs"
    subject_dir.mkdir(parents=True, exist_ok=True)
    corrected_dir.mkdir(parents=True, exist_ok=True)
    (corrected_dir / f"{subject}_baseline_mcica.nii.gz").write_bytes(b"fake")
    (subject_dir / "summary_v2.json").write_text(json.dumps({"subject": subject}) + "\n")
    _write_csv(
        subject_dir / "case_metrics_v2.csv",
        [
            {
                "subject": subject,
                "method": "baseline_mcica",
                "time_index": 0,
                "runtime_sec": "",
                "param_l2_error": "",
                "status_flag": "",
            }
        ],
    )
    _write_csv(subject_dir / "activation_preservation_summary_v2.csv", [{"subject": subject, "method": "baseline_mcica"}])
    _write_csv(subject_dir / "fsl_regression_leakage_summary_v2.csv", [{"subject": subject, "method": "baseline_mcica"}])
    _write_csv(subject_dir / "variance_scatter_summary_v2.csv", [{"subject": subject, "method": "baseline_mcica"}])
    assert _load_completed_subject_checkpoint(out_root, subject, ["baseline_mcica"]) is None


def test_report_text_marks_simtb_pseudo3d_as_controlled_synthetic():
    summary = {
        "results_root": "/tmp/results/simtb",
        "n_subjects": 1,
        "subjects": ["sub-xp101"],
        "methods": ["baseline_mcica"],
        "global_summary": [],
        "activation_summary": [],
        "leakage_rows": [],
        "variance_rows": [],
        "implementation_audit": [],
        "oracle_ablation_rows": [],
        "activation_metric_sanity": {"all_passed": True, "cases": []},
        "activation_metric_diagnostics": {
            "n_subjects_checked": 1,
            "same_voxel_space_all_subjects": True,
            "cluster_within_mask_all_subjects": True,
            "nan_beta_hat_total": 0,
            "nan_beta_true_total": 0,
            "glm_input": "recovered_activation_component",
            "h_centered_mean_max_abs": 0.0,
        },
        "methodology_meta": {
            "dataset_root": "/scratch/earasteh/MCICA/Data/simtb-master/generated/noisy_nomotion_pseudo3d_motorloc_allsubs",
            "task": "motorloc",
            "dataset_name": "Controlled synthetic voxelwise BOLD benchmark: pseudo-3D SimTB embedding (noisy_nomotion)",
            "dataset_doi": "",
            "preprocessing_caveat": "Pseudo-3D SimTB inputs only.",
            "clean_bold_definition": "Pre-motion SimTB-derived pseudo-3D BOLD loaded from the dataset root before Step 2 injects synthetic activation or synthetic rigid motion.",
            "dataset_source_description": "Local pseudo-3D SimTB embedding used as a controlled synthetic voxelwise BOLD benchmark",
            "realism_note": "This is a controlled synthetic voxelwise BOLD benchmark, not a fully realistic real-motion fMRI benchmark.",
            "is_synthetic_pseudo3d": True,
            "bold_shape_xyz_t": (106, 106, 32, 166),
            "sampled_bold_shape_xyz_t": (106, 106, 32, 3),
            "full_run_shape_summary": "sub-xp101: (106, 106, 32, 166)",
            "subject_shape_table": [{"subject": "sub-xp101", "shape": [106, 106, 32, 166], "tr_seconds": 2.0}],
            "tr_seconds": 2.0,
            "n_volumes_full_run": 166,
            "voxel_size_mm": (1.981, 1.981, 4.0),
            "representative_subject": "sub-xp101",
            "mask_table": [],
            "reference_table": [],
            "motion_param_summary": {},
            "activation_properties": {"visualization_time_indices": [0, 20, 40]},
            "feature_dims": {},
            "config": {
                "n_basis": 32,
                "k_ref": 10,
                "activation": {"sigma_vox": [4.0, 4.0, 3.0], "amplitude_fraction": 0.05, "coupling": "low"},
                "baseline": {"joint_steps": 80},
                "adaptive_static": {"n_coarse": 20},
                "adaptive_iterative": {"rounds": 3},
                "direct_refine": {"maxiter": 20},
                "amortized": {"downsample_stride": 4},
            },
            "fsl_command": "mcflirt -in <input> -out <output> -cost normcorr -plots -mats",
        },
    }
    tex = _report_tex_content(summary, figure_entries=[])
    assert "controlled synthetic voxelwise BOLD benchmark" in tex
    assert "pseudo-3D SimTB embedding" in tex
    assert "not a fully realistic real-motion fMRI benchmark" in tex


def test_report_text_mentions_controlled_synthetic_pseudo3d_context():
    summary = {
        "results_root": "/tmp/results/simtb",
        "n_subjects": 1,
        "subjects": ["sub-xp101"],
        "methods": ["baseline_mcica"],
        "global_summary": [],
        "activation_summary": [],
        "leakage_rows": [],
        "variance_rows": [],
        "implementation_audit": [],
        "activation_metric_sanity": {"all_passed": True, "cases": []},
        "activation_metric_diagnostics": {
            "n_subjects_checked": 1,
            "same_voxel_space_all_subjects": True,
            "cluster_within_mask_all_subjects": True,
            "nan_beta_hat_total": 0,
            "nan_beta_true_total": 0,
            "glm_input": "recovered_activation_component",
            "h_centered_mean_max_abs": 0.0,
        },
        "methodology_meta": {
            "dataset_root": "/scratch/earasteh/MCICA/Data/simtb-master/generated/noisy_nomotion_pseudo3d_motorloc_allsubs",
            "task": "motorloc",
            "dataset_name": "Controlled synthetic voxelwise BOLD benchmark: pseudo-3D SimTB embedding (noisy_nomotion)",
            "dataset_doi": "",
            "preprocessing_caveat": "Pseudo-3D SimTB input only.",
            "clean_bold_definition": "pre-motion SimTB-derived pseudo-3D BOLD loaded from the dataset root before Step 2 injects synthetic activation or synthetic rigid motion.",
            "dataset_source_description": "Local pseudo-3D SimTB embedding used as a controlled synthetic voxelwise BOLD benchmark",
            "realism_note": "This is a controlled synthetic voxelwise BOLD benchmark, not a fully realistic real-motion fMRI benchmark.",
            "is_synthetic_pseudo3d": True,
            "bold_shape_xyz_t": (106, 106, 32, 166),
            "sampled_bold_shape_xyz_t": (106, 106, 32, 8),
            "full_run_shape_summary": "sub-xp101: (106, 106, 32, 166)",
            "subject_shape_table": [{"subject": "sub-xp101", "shape": [106, 106, 32, 166], "tr_seconds": 2.0}],
            "tr_seconds": 2.0,
            "n_volumes_full_run": 166,
            "voxel_size_mm": (1.981, 1.981, 4.0),
            "representative_subject": "sub-xp101",
            "mask_table": [],
            "reference_table": [],
            "activation_properties": {"visualization_time_indices": [0]},
            "motion_param_summary": {"translation_l2_min": 0.1, "translation_l2_max": 0.2, "rotation_l2_deg_min": 0.1, "rotation_l2_deg_max": 0.2},
            "config": {"n_basis": 32, "k_ref": 10, "activation": {"coupling": "low"}, "baseline": {}, "adaptive_static": {}, "adaptive_iterative": {}, "direct_refine": {}, "amortized": {}},
            "feature_dims": {"current_feature_dim": 1, "expanded_feature_dim": 2, "expanded_reference_to_corrupted_ratio": 2.0},
            "fsl_command": "mcflirt -in <input> -out <output> -cost normcorr -plots -mats",
        },
        "oracle_ablation_rows": [],
    }
    tex = _report_tex_content(summary, figure_entries=[])
    assert "controlled synthetic voxelwise BOLD benchmark" in tex
    assert "pseudo-3D SimTB embedding" in tex
    assert "not a fully realistic real-motion fMRI benchmark" in tex
