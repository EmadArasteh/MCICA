"""Phase 2 copy of Phase 1 Step 7 Method B (``B adaptive weights``)."""

from .method_b import confidence_lambdas, run_method_b
from .motion import DynamicSmootherConfig, QuadraticTerms
from .initializer import (
    InitializerError,
    PrincipalAxesInitializerConfig,
    estimate_principal_axes_initializer,
    initialize_trajectory,
)
from .hcp_metrics import (
    MetricError,
    branch_motion_summary,
    component_metrics,
    connectivity_reliability,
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
    world_matrices_to_motion_parameters,
)
from .nifti_adapter import (
    NiftiGeometry,
    TransformAdapterError,
    dynamic_params_to_matrices,
    flirt_to_world_matrix,
    load_nifti_geometry,
    voxel_to_world_matrix,
    world_to_flirt_matrix,
    world_to_voxel_matrix,
)
from .pipeline import run_dynamic_adaptive_mcica_b
from .seed import DirectRefineConfig, refine_seed_trajectory, run_direct_theta_refine

__all__ = [
    "DirectRefineConfig",
    "DynamicSmootherConfig",
    "InitializerError",
    "MetricError",
    "NiftiGeometry",
    "PrincipalAxesInitializerConfig",
    "QuadraticTerms",
    "TransformAdapterError",
    "confidence_lambdas",
    "branch_motion_summary",
    "dynamic_params_to_matrices",
    "component_metrics",
    "connectivity_reliability",
    "estimate_principal_axes_initializer",
    "evaluate_false_win_guardrails",
    "fixed_template_dual_regression",
    "flirt_to_world_matrix",
    "load_nifti_geometry",
    "initialize_trajectory",
    "jenkinson_fd",
    "lagged_absolute_correlations",
    "make_edge_mask",
    "power_fd",
    "paired_reproducibility_metrics",
    "registration_metrics",
    "refine_seed_trajectory",
    "run_direct_theta_refine",
    "run_dynamic_adaptive_mcica_b",
    "run_method_b",
    "reproducibility_metrics",
    "signal_preservation_metrics",
    "voxel_to_world_matrix",
    "world_to_flirt_matrix",
    "world_to_voxel_matrix",
    "weighted_overlap",
    "world_matrices_to_motion_parameters",
]
