from __future__ import annotations

import time

import numpy as np

from .method_b import run_method_b
from .motion import (
    DynamicSmootherConfig,
    build_quadratic_terms,
    infer_rotation_voxel_scale,
)
from .seed import DirectRefineConfig, refine_seed_trajectory


def run_dynamic_adaptive_mcica_b(
    corrupted_4d: np.ndarray,
    reference_volumes: np.ndarray,
    mask: np.ndarray,
    initial_params: np.ndarray,
    *,
    seed_config: DirectRefineConfig | None = None,
    smoother_config: DynamicSmootherConfig | None = None,
    quadratic_voxels: int = 3000,
    random_seed: int = 42,
) -> dict[str, object]:
    """Run the Phase-1 method labelled ``B adaptive weights``.

    Parameters
    ----------
    corrupted_4d
        Array in time-first order ``[T, X, Y, Z]``.
    reference_volumes
        Reference ensemble in ``[R, X, Y, Z]`` order.
    mask
        Three-dimensional brain mask.
    initial_params
        Upstream rigid initialization, shape ``[T, 6]``. The six values are
        translations in voxels followed by Euler rotations in degrees.

    Notes
    -----
    The function returns rigid parameters only. It does not resample the 4D
    series, which is the correct starting point for the Phase 2 HCP transform
    adapter and one-step resampling design.
    """

    data = np.asarray(corrupted_4d, dtype=np.float32)
    refs = np.asarray(reference_volumes, dtype=np.float32)
    roi = np.asarray(mask, dtype=bool)
    if data.ndim != 4:
        raise ValueError(f"corrupted_4d must be [T,X,Y,Z], got {data.shape}")
    if refs.ndim != 4 or refs.shape[1:] != data.shape[1:]:
        raise ValueError("reference_volumes must be [R,X,Y,Z] on the data grid")
    if roi.shape != data.shape[1:]:
        raise ValueError("mask shape must match the spatial data shape")

    total_started = time.perf_counter()
    seed_started = time.perf_counter()
    refined_seeds, seed_records = refine_seed_trajectory(
        data,
        refs,
        initial_params,
        roi,
        seed_config,
    )
    seed_runtime = time.perf_counter() - seed_started
    reference_mean = np.mean(refs, axis=0).astype(np.float32)
    quadratic_started = time.perf_counter()
    quadratic = build_quadratic_terms(
        data,
        reference_mean,
        roi,
        refined_seeds,
        max_voxels=int(quadratic_voxels),
        rng=np.random.default_rng(int(random_seed)),
        interpolation_order=1,
    )
    quadratic_runtime = time.perf_counter() - quadratic_started
    rotation_voxel_scale, brain_radius = infer_rotation_voxel_scale(roi)
    smoother_started = time.perf_counter()
    result = run_method_b(quadratic, rotation_voxel_scale, smoother_config)
    smoother_runtime = time.perf_counter() - smoother_started
    total_runtime = time.perf_counter() - total_started
    result.update(
        {
            "initial_params": np.asarray(initial_params, dtype=np.float32),
            "refined_seed_params": refined_seeds,
            "seed_records": seed_records,
            "quadratic_terms": quadratic,
            "brain_radius_vox_95pct": float(brain_radius),
            "parameter_units": {
                "translation": "voxels",
                "rotation": "degrees",
            },
            "array_order": "[T,X,Y,Z]",
            "stage_runtime_seconds": {
                "adaptive_direct_refine": float(seed_runtime),
                "local_quadratic_construction": float(quadratic_runtime),
                "confidence_adaptive_temporal_smoother": float(smoother_runtime),
                "total_method_b": float(total_runtime),
            },
            "phase2_status": (
                "Gate G matrix conversion and Gate H physical initialization "
                "are implemented; Gate I/J integration and authorized real-data "
                "validation remain required before HCP production use"
            ),
        }
    )
    return result
