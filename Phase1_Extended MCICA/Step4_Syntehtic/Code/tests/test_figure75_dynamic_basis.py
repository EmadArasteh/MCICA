from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figure75_dynamic_basis import (  # noqa: E402
    SubjectStressData,
    _write_csv,
    reference_condition_indices,
    sample_temporally_smooth_motion,
)
from mcica.methods.dynamic_recomputed_basis import (  # noqa: E402
    DynamicRecomputedBasisConfig,
    build_local_transform_cloud,
    run_dynamic_recomputed_basis_mcica,
)


def _dummy_subject_data() -> SubjectStressData:
    rng = np.random.default_rng(4)
    shape = (9, 8, 7, 48)
    bold = rng.normal(100.0, 5.0, size=shape).astype(np.float32)
    mask = np.zeros(shape[:3], dtype=bool)
    mask[2:7, 2:6, 2:5] = True
    all_h = np.zeros(shape[-1], dtype=np.float32)
    all_h[10:18] = 0.8
    all_h[30:36] = 0.1
    t = 6
    clean = bold[..., :t].transpose(3, 0, 1, 2).astype(np.float32)
    return SubjectStressData(
        subject="sub-test",
        regime="high",
        affine=np.eye(4),
        time_indices=np.arange(t, dtype=np.int32),
        clean_4d=clean,
        true_4d=clean.copy(),
        corrupted_4d=clean.copy(),
        oracle_4d=clean.copy(),
        activation_4d=np.zeros_like(clean),
        activation_spatial=np.zeros(shape[:3], dtype=np.float32),
        activation_cluster=mask.copy(),
        h=np.zeros(t, dtype=np.float32),
        motion_params=np.zeros((t, 6), dtype=np.float32),
        inverse_params=np.zeros((t, 6), dtype=np.float32),
        mask=mask,
        all_h=all_h,
        bold_4d=bold,
    )


def test_smooth_high_motion_l2_exceeds_moderate():
    moderate = sample_temporally_smooth_motion(32, "moderate", seed=3)
    high = sample_temporally_smooth_motion(32, "high", seed=3)
    assert float(np.mean(np.linalg.norm(high[:, :3], axis=1))) > float(np.mean(np.linalg.norm(moderate[:, :3], axis=1)))
    assert float(np.mean(np.abs(np.diff(high[:, 0])))) < 2.0


def test_reference_conditions_k_and_task_low_contract():
    data = _dummy_subject_data()
    k20 = reference_condition_indices(data, "K20_medoid")
    task_low = reference_condition_indices(data, "K_task_low")
    assert len(k20) == 20
    assert len(task_low) >= 10
    assert np.all(data.all_h[task_low] < 0.2)


def test_local_transform_cloud_includes_seed_and_requested_size():
    seed = np.array([0.1, -0.2, 0.3, 1.0, -1.0, 0.5], dtype=np.float32)
    cfg = DynamicRecomputedBasisConfig(basis_size=16, local_translation_range=0.2, local_rotation_range=0.5)
    cloud = build_local_transform_cloud(seed, cfg, rng=1)
    assert cloud.shape[1] == 6
    assert cloud.shape[0] <= 16
    assert np.any(np.all(np.isclose(cloud, seed[None, :]), axis=1))


def test_drb_weights_are_nonnegative_sum_to_one_and_prefilter_keeps_top_candidates():
    rng = np.random.default_rng(2)
    vol = rng.normal(0.0, 1.0, size=(8, 8, 6)).astype(np.float32)
    refs = np.stack([vol + rng.normal(0.0, 0.02, size=vol.shape).astype(np.float32) for _ in range(4)], axis=0)
    mask = np.ones(vol.shape, dtype=bool)
    cfg = DynamicRecomputedBasisConfig(basis_size=16, mi_prefilter_keep=6, maxiter=8, method_name="DRB_MI_prefilter_128_to32")
    out = run_dynamic_recomputed_basis_mcica(vol, refs, np.zeros(6, dtype=np.float32), mask, cfg=cfg, rng=2)
    p = np.asarray(out["p_hat"], dtype=np.float64)
    assert out["n_basis"] == 6
    assert np.all(p >= -1e-8)
    assert np.isclose(float(np.sum(p)), 1.0, atol=1e-5)
    assert np.isfinite(float(out["weight_entropy"]))


def test_activation_aware_diagnostic_label_is_not_deployable():
    rng = np.random.default_rng(5)
    vol = rng.normal(0.0, 1.0, size=(7, 7, 5)).astype(np.float32)
    refs = np.stack([vol.copy(), vol + 0.01], axis=0).astype(np.float32)
    mask = np.ones(vol.shape, dtype=bool)
    act = np.zeros(vol.shape, dtype=bool)
    act[2:5, 2:5, 2:4] = True
    cfg = DynamicRecomputedBasisConfig(basis_size=8, maxiter=6, activation_weight=0.05, not_deployable=True, method_name="DRB_activation_aware_diagnostic")
    out = run_dynamic_recomputed_basis_mcica(vol, refs, np.zeros(6, dtype=np.float32), mask, cfg=cfg, rng=5, activation_mask=act, activation_anchor_volume=vol)
    assert out["optimization_meta"]["not_deployable"] is True
    assert "not deployable" in out["optimization_meta"]["activation_aware_label"]


def test_metrics_csv_required_columns_and_no_nan(tmp_path: Path):
    path = tmp_path / "dynamic_basis_method_metrics_by_subject.csv"
    row = {
        "subject": "sub-test",
        "motion_regime": "high",
        "method": "DRB_B64",
        "reference_condition": "K10_medoid_current",
        "basis_size": 64,
        "pass_count": 1,
        "SSIM": 0.9,
        "PSNR": 30.0,
        "MAE": 1.0,
        "rhoC": 0.8,
        "AttenC": 1.0,
        "FNm": 0.2,
        "short_abs_FC": 0.1,
        "runtime": 2.0,
    }
    _write_csv([row], path)
    with path.open(newline="") as f:
        loaded = list(csv.DictReader(f))
    required = {"subject", "motion_regime", "method", "SSIM", "MAE", "rhoC", "AttenC", "FNm", "short_abs_FC", "runtime"}
    assert required.issubset(loaded[0].keys())
    for key in ["SSIM", "MAE", "rhoC", "AttenC", "FNm"]:
        assert np.isfinite(float(loaded[0][key]))
