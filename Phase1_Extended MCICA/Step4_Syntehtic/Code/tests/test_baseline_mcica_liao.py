from __future__ import annotations

import numpy as np

from mcica.metrics import ssim_3d
from mcica.methods.baseline_mcica import BaselineMCICAConfig, run_baseline_mcica
from mcica.methods.baseline_mcica_liao import (
    BaselineMCICALiaoConfig,
    build_liao_dense_pca_basis,
    project_liao_weights,
    run_baseline_mcica_liao,
)
from mcica.objective import CEMConfig
from mcica.transforms import apply_transform_from_array, invert_params_exact


def _blob(shape=(16, 16, 16)) -> np.ndarray:
    grid = np.indices(shape).astype(np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0)[:, None, None, None] / 2.0
    r2 = np.sum(((grid - center) / 4.0) ** 2, axis=0)
    vol = np.exp(-0.5 * r2)
    vol += 0.25 * np.exp(-0.5 * (((grid[0] - 5.0) / 2.0) ** 2 + ((grid[1] - 9.0) / 3.0) ** 2 + ((grid[2] - 7.0) / 2.5) ** 2))
    return vol.astype(np.float32)


def _cfg(**kwargs) -> BaselineMCICALiaoConfig:
    base = dict(
        rotation_grid_deg=(-1.0, 0.0, 1.0),
        translations_per_rotation=1,
        translation_abs_max=0.35,
        pca_min_components=3,
        pca_max_components=12,
        pca_max_voxels=1200,
        objective_voxels=900,
        joint_steps=12,
        joint_batch_voxels=900,
        joint_eval_every=2,
        rescale_mode="off",
    )
    base.update(kwargs)
    return BaselineMCICALiaoConfig(**base)


def test_identity_case_is_finite_and_high_ssim() -> None:
    rng = np.random.default_rng(1)
    clean = _blob()
    refs = np.stack([clean, clean * 1.01, clean * 0.99], axis=0).astype(np.float32)
    mask = clean > np.percentile(clean, 35)
    out = run_baseline_mcica_liao(clean, refs, mask, rng, cfg=_cfg())
    assert np.all(np.isfinite(out["corrected_volume"]))
    assert int(out["optimization_meta"]["n_pca_components"]) > 0
    assert float(out["optimization_meta"]["pca_variance_explained"]) >= 0.0
    assert ssim_3d(clean, out["corrected_volume"], mask=mask, strict=True) > 0.55


def test_small_translation_improves_over_corrupted_against_reference() -> None:
    rng = np.random.default_rng(2)
    clean = _blob()
    motion = np.array([0.35, -0.25, 0.2, 0.0, 0.0, 0.0], dtype=np.float32)
    corrupted = apply_transform_from_array(clean, motion, order=1)
    refs = np.stack([clean, clean * 1.005, clean * 0.995], axis=0).astype(np.float32)
    mask = clean > np.percentile(clean, 35)
    out = run_baseline_mcica_liao(corrupted, refs, mask, rng, cfg=_cfg(joint_steps=18))
    corrupted_ssim = ssim_3d(clean, corrupted, mask=mask, strict=True)
    corrected_ssim = ssim_3d(clean, out["corrected_volume"], mask=mask, strict=True)
    assert corrected_ssim >= corrupted_ssim - 0.02
    assert np.all(np.isfinite(out["corrected_volume"]))


def test_random_small_rigid_not_catastrophically_worse_than_legacy_smoke() -> None:
    rng = np.random.default_rng(3)
    clean = _blob()
    motion = np.array([0.2, -0.15, 0.1, 0.8, -0.4, 0.5], dtype=np.float32)
    corrupted = apply_transform_from_array(clean, motion, order=1)
    refs = np.stack([clean, clean * 1.01, clean * 0.99], axis=0).astype(np.float32)
    mask = clean > np.percentile(clean, 35)
    basis_params = np.stack([np.zeros(6, dtype=np.float32), invert_params_exact(motion, clean.shape)], axis=0)
    basis_mat = np.stack([apply_transform_from_array(corrupted, p, order=1).reshape(-1) for p in basis_params], axis=0).astype(np.float32)
    vox = np.flatnonzero(mask.reshape(-1))
    legacy = run_baseline_mcica(
        corrupted,
        refs,
        basis_params,
        basis_mat,
        vox,
        rng,
        cem_config=CEMConfig(n_steps=1, pop_size=4, n_elite=2),
        baseline_config=BaselineMCICAConfig(no_basis=8, joint_steps=4, joint_batch_voxels=500, interpolation_order=1),
    )
    liao = run_baseline_mcica_liao(corrupted, refs, mask, rng, cfg=_cfg(interpolation_order=1, joint_steps=10))
    liao_ssim = ssim_3d(clean, liao["corrected_volume"], mask=mask, strict=True)
    legacy_ssim = ssim_3d(clean, legacy["corrected_volume"], mask=mask, strict=True)
    assert np.isfinite(liao_ssim)
    assert liao_ssim >= legacy_ssim - 0.25


def test_constraint_sanity() -> None:
    p = np.array([-1.0, 2.0, 3.0], dtype=np.float32)
    l2 = project_liao_weights(p, "unit_l2")
    simplex = project_liao_weights(p, "simplex")
    nonneg = project_liao_weights(p, "unit_l2_nonnegative")
    assert np.isclose(np.linalg.norm(l2), 1.0, atol=1e-5)
    assert np.isclose(np.sum(simplex), 1.0, atol=1e-5)
    assert np.all(simplex >= -1e-7)
    assert np.isclose(np.linalg.norm(nonneg), 1.0, atol=1e-5)
    assert np.all(nonneg >= -1e-7)


def test_pca_basis_shape_and_no_truth_leakage_flag() -> None:
    rng = np.random.default_rng(4)
    clean = _blob()
    refs = np.stack([clean, clean * 1.01, clean * 0.99], axis=0).astype(np.float32)
    mask = clean > np.percentile(clean, 35)
    cfg = _cfg(include_oracle_candidate=False)
    basis = build_liao_dense_pca_basis(clean, refs, rng, cfg=cfg, mask_or_idx=mask)
    assert basis["components"].shape[0] == basis["n_pca_components"]
    assert basis["components"].shape[1] == clean.size
    assert basis["n_pool"] >= basis["n_pca_components"]
    assert not cfg.include_oracle_candidate
