from __future__ import annotations

import numpy as np

from mcica.liao_basis import (
    build_liao_dense_transform_pool,
    build_liao_pca_eigenbasis,
    build_liao_small_transform_pool,
    fit_lms_weights_to_truth,
    project_liao_weights,
)


def _toy(shape=(12, 12, 8)) -> np.ndarray:
    x, y, z = np.indices(shape, dtype=np.float32)
    return (np.sin(x / 4.0) + np.cos(y / 5.0) + z / 8.0).astype(np.float32)


def test_liao_pool_sizes_and_identity() -> None:
    full = build_liao_dense_transform_pool(rng_seed=1)
    small = build_liao_small_transform_pool(rng_seed=1)
    assert full.shape == (375, 6)
    assert small.shape == (54, 6)
    assert np.any(np.all(np.isclose(full, 0.0), axis=1))
    assert np.any(np.all(np.isclose(small, 0.0), axis=1))


def test_unit_l2_projection() -> None:
    p = project_liao_weights(np.array([3.0, 4.0], dtype=np.float32), "unit_l2")
    assert np.isclose(np.linalg.norm(p), 1.0, atol=1e-6)
    q = project_liao_weights(np.array([-1.0, 2.0, 3.0], dtype=np.float32), "simplex")
    assert np.isclose(np.sum(q), 1.0, atol=1e-6)
    assert np.all(q >= -1e-7)


def test_pca_basis_metadata_and_lms_shape() -> None:
    vol = _toy()
    mask = np.ones(vol.shape, dtype=bool)
    pool = build_liao_small_transform_pool(rng_seed=2)
    basis = build_liao_pca_eigenbasis(
        vol,
        pool,
        mask,
        interpolation_order=1,
        max_components=12,
        min_components=4,
        pca_max_voxels=500,
        rng_seed=2,
        config_name="test_small",
    )
    assert basis["basis_eigenimages"].shape[0] == basis["n_components_retained"]
    assert basis["basis_eigenimages"].shape[1:] == vol.shape
    assert basis["metadata"]["n_pool"] == 54
    assert basis["metadata"]["brain_mask_voxel_count"] == vol.size
    lms = fit_lms_weights_to_truth(basis["basis_eigenimages"], basis["pool_mean"], vol, mask)
    assert lms["corrected_volume"].shape == vol.shape
    assert np.isfinite(lms["mae"])
