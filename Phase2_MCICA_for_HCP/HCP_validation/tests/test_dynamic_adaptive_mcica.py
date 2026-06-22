from __future__ import annotations

import numpy as np

from dynamic_adaptive_mcica import (
    DirectRefineConfig,
    DynamicSmootherConfig,
    confidence_lambdas,
    run_dynamic_adaptive_mcica_b,
)


def test_confidence_lambdas_match_step7_rule() -> None:
    schedule = confidence_lambdas(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(schedule["q_normalized"], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(schedule["lambda_velocity"], [0.005, 0.025, 0.05])
    np.testing.assert_allclose(schedule["lambda_acceleration"], [0.002, 0.01, 0.02])


def test_method_b_smoke_returns_rigid_trajectory() -> None:
    grid = np.indices((7, 7, 7), dtype=np.float32)
    reference = np.exp(
        -(
            (grid[0] - 3.0) ** 2
            + (grid[1] - 3.0) ** 2
            + (grid[2] - 3.0) ** 2
        )
        / 4.0
    ).astype(np.float32)
    data = np.stack([reference, reference], axis=0)
    refs = np.stack([reference, reference], axis=0)
    mask = reference > 0.05
    initial = np.zeros((2, 6), dtype=np.float32)

    result = run_dynamic_adaptive_mcica_b(
        data,
        refs,
        mask,
        initial,
        seed_config=DirectRefineConfig(maxiter=1),
        smoother_config=DynamicSmootherConfig(irls_iterations=1),
        quadratic_voxels=100,
        random_seed=7,
    )

    assert result["method"] == "adaptive_dynamic_mcica_B_confidence_adaptive"
    assert np.asarray(result["params"]).shape == (2, 6)
    assert np.isfinite(np.asarray(result["params"])).all()
    assert result["parameter_units"] == {
        "translation": "voxels",
        "rotation": "degrees",
    }

