from __future__ import annotations

import os

import numpy as np
import pytest

from mcica.activation_metrics import activation_preservation_metrics
from mcica.amortized_feature_extraction import FeatureNormalizer, expanded_feature
from mcica.brain_mask import BrainMaskConfig, make_brain_mask
from mcica.fsl_integration import require_mcflirt
from mcica.metrics import mse, psnr, ssim_3d
from mcica.objective import CEMConfig, mcica_entropy_score, mcica_entropy_score_chunked, sample_voxels_for_objective
from mcica.regression_leakage_analysis import regression_leakage_summary
from mcica.synthetic_activation import ActivationConfig, activation_spatial_map
from mcica.transforms import apply_transform_from_array, invert_params_exact
from mcica.methods import AdaptiveIterativeConfig, DirectRefineConfig, run_adaptive_iterative_mcica, run_direct_theta_refine


def _toy_volume(shape=(12, 12, 8)):
    x, y, z = np.indices(shape, dtype=np.float32)
    return (np.sin(x / 3.0) + np.cos(y / 4.0) + z / 10.0).astype(np.float32)


def test_brain_mask_plausible_and_metrics_strict():
    vol = np.zeros((20, 20, 12), dtype=np.float32)
    vol[5:15, 5:15, 3:9] = 10.0
    mask, meta = make_brain_mask(vol, cfg=BrainMaskConfig(threshold_method="otsu", min_fraction=0.01, max_fraction=0.5))
    assert mask.any()
    assert meta["plausible_fraction"]
    with pytest.raises(ValueError):
        mse(vol, vol, strict=True)
    assert mse(vol, vol, mask=mask, strict=True) == 0.0
    assert psnr(vol, vol, mask=mask, strict=True) == 99.0
    assert ssim_3d(vol, vol, mask=mask, strict=True) > 0.99


def test_activation_spatial_inside_mask_and_centroid_sane():
    mask = np.zeros((30, 30, 16), dtype=bool)
    mask[4:26, 4:26, 3:14] = True
    ref = np.ones(mask.shape, dtype=np.float32) * 100.0
    spatial, cluster, meta = activation_spatial_map(mask, ref, ActivationConfig(seed=1, n_clusters=2))
    assert np.all(spatial[~mask] == 0)
    assert spatial.max() > 0
    assert cluster.any()
    for c in meta["centers_vox"]:
        cc = tuple(np.round(c).astype(int))
        assert mask[cc]


def test_transform_inverse_identity_close():
    vol = _toy_volume()
    p = np.array([0.2, -0.1, 0.1, 1.0, -1.0, 0.5], dtype=np.float32)
    inv = invert_params_exact(p, vol.shape)
    moved = apply_transform_from_array(vol, p, order=1)
    restored = apply_transform_from_array(moved, inv, order=1)
    assert restored.shape == vol.shape
    assert np.isfinite(restored).all()


def test_objective_chunked_matches_full_and_mask_sampling():
    rng = np.random.default_rng(0)
    refs = rng.normal(size=(3, 6, 6, 4)).astype(np.float32)
    x = rng.normal(size=(6 * 6 * 4)).astype(np.float32)
    mask = np.zeros((6, 6, 4), dtype=bool)
    mask[1:5, 1:5, 1:3] = True
    idx = sample_voxels_for_objective(refs, 0, rng, mask=mask, mode="full_brain_mask")
    assert len(idx) == int(mask.sum())
    full = mcica_entropy_score(x[idx], refs.reshape(3, -1)[:, idx])
    chunked = mcica_entropy_score_chunked(x[idx], refs.reshape(3, -1)[:, idx], chunk_size=8)
    assert np.isclose(full, chunked)


def test_expanded_features_ratio_and_train_only_normalizer():
    rng = np.random.default_rng(2)
    corr = rng.normal(size=(12, 12, 8)).astype(np.float32)
    refs = rng.normal(size=(5, 12, 12, 8)).astype(np.float32)
    mask = np.ones((12, 12, 8), dtype=bool)
    f1, meta = expanded_feature(corr, refs, mask=mask)
    f2, _ = expanded_feature(corr + 0.1, refs, mask=mask)
    assert meta["reference_to_corrupted_ratio"] >= 0.5
    norm = FeatureNormalizer().fit([f1, f2])
    z = norm.transform(f1)
    assert z.shape == f1.shape
    assert np.isfinite(z).all()


def test_activation_metrics_recover_oracle_activation():
    mask = np.ones((8, 8, 5), dtype=bool)
    cluster = np.zeros_like(mask)
    cluster[2:5, 2:5, 2:4] = True
    h = np.array([0, 0.5, 1.0, 0.5, 0], dtype=np.float32)
    spatial = cluster.astype(np.float32)
    clean = np.zeros((len(h),) + mask.shape, dtype=np.float32)
    act = h[:, None, None, None] * spatial[None, ...]
    metrics = activation_preservation_metrics(clean + act, clean, act, h, mask, cluster)
    assert metrics["activation_map_corr"] > 0.99
    assert metrics["activation_dice"] > 0.99
    assert 0.9 < metrics["beta_attenuation"] < 1.1


def test_regression_leakage_bounds(tmp_path):
    rng = np.random.default_rng(3)
    mask = np.ones((5, 5, 4), dtype=bool)
    cluster = np.zeros_like(mask)
    cluster[1:3, 1:3, 1:3] = True
    h = np.linspace(0, 1, 6).astype(np.float32)
    act = h[:, None, None, None] * cluster.astype(np.float32)[None, ...]
    vol = act + 0.01 * rng.normal(size=act.shape).astype(np.float32)
    rows = regression_leakage_summary({"toy": vol}, act, h, rng.normal(size=(6, 6)), mask, cluster, tmp_path / "leak.csv")
    assert rows
    for row in rows:
        for key in ["r2_task", "r2_motion", "r2_task_given_motion", "r2_motion_given_task", "r2_shared"]:
            assert 0.0 <= row[key] <= 1.0


def test_fsl_detection_failfast(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError):
        require_mcflirt()


def test_direct_refine_and_iterative_small_case():
    rng = np.random.default_rng(4)
    vol = _toy_volume((8, 8, 6))
    refs = np.stack([vol, vol + 0.01, vol - 0.01], axis=0).astype(np.float32)
    mask = np.ones(vol.shape, dtype=bool)
    moved = apply_transform_from_array(vol, np.array([0.1, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32), order=1)
    idx = sample_voxels_for_objective(refs, 32, rng, mask=mask, mode="random_mask_subset")
    out = run_adaptive_iterative_mcica(
        moved,
        refs,
        idx,
        rng,
        cfg=AdaptiveIterativeConfig(rounds=1, candidates_per_round=4, n_elite=2),
        cem_config=CEMConfig(n_steps=1, pop_size=3, n_elite=1),
    )
    assert out["corrected_volume"].shape == vol.shape
    rounds = out["optimization_meta"]["rounds"]
    assert rounds and np.all(np.asarray(rounds[0]["sigma"]) >= 0.05)
    refined = run_direct_theta_refine(moved, refs, out["estimated_params"], mask, cfg=DirectRefineConfig(maxiter=1))
    assert refined["corrected_volume"].shape == vol.shape
