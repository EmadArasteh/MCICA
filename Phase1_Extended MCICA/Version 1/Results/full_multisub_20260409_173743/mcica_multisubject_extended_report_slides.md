# Extended Multi-Subject MCICA Benchmark

## Scope
- Results root: `/scratch/earasteh/MCICA/Results/full_multisub_20260409_173743`
- Completed subjects aggregated from `sub-*` directories.
- Methods: corrupted, Baseline MCICA, Amortized MCICA, Flow MCICA, Adaptive Basis MCICA.

## End-to-End Benchmark Pipeline
- Clean target frame `vclean` selected from low-discrepancy timepoints.
- Synthetic rigid corruption `vcorr = T(delta) vclean`.
- Reference ensemble `R` selected by medoid + nearest neighbors in discrepancy space.
- Basis volumes `B` built from candidate inverse transforms around coarse prealignment.
- Method-specific correction predicts/optimizes weights `p` and reconstructs `vhat`.
- Metrics: SSIM, PSNR, objective, parameter L2 error, runtime.

![Main Methodology Figure](figures_multisub/figure1_methodology_main.png)


## Notation (Core Symbols)
- `vt`: corrupted target volume at time `t`
- `R`: low-motion reference set (`K x Nv`)
- `B`: basis candidate matrix (`M x Nv`)
- `p` / `p_theta`: basis weights (optimized / predicted)
- `W`: linear unmixing matrix in baseline MCICA
- `f_theta`: amortized encoder MLP
- `f_psi`: invertible flow map
- `delta`: forward synthetic rigid parameters
- `delta^-1`: ground-truth inverse transform
- `J_MCICA`: entropy-difference objective family

### Baseline MCICA
| Parameter | Value |
|---|---|
| `apply_post_linear_rescale` | `True` |
| `coarse_grid_points` | `3` |
| `downsample_stride` | `4` |
| `extra_range` | `0.1` |
| `interpolation_order` | `3` |
| `joint_batch_voxels` | `2200` |
| `joint_eval_every` | `4` |
| `joint_lr_lambda` | `0.01` |
| `joint_lr_p` | `0.01` |
| `joint_lr_w` | `0.001` |
| `joint_project_p_each_step` | `True` |
| `joint_project_p_nonnegative` | `True` |
| `joint_steps` | `220` |
| `joint_w_singular_max` | `1000` |
| `joint_w_singular_min` | `0.001` |
| `min_range` | `0.05` |
| `min_transform_pool` | `32` |
| `movement_voxels` | `2500` |
| `nesting` | `4` |
| `no_basis` | `50` |
| `no_comps` | `10` |
| `optimizer` | `joint_eq1113` |
| `rescale_gain_max` | `2` |
| `rescale_gain_min` | `0.5` |
| `rescale_mode` | `global_mean_std` |
| `use_inverse_basis_params` | `False` |
| `use_mahal` | `True` |

### Amortized MCICA
| Parameter | Value |
|---|---|
| `downsample_stride` | `4` |
| `epochs` | `20` |
| `hidden_dim` | `384` |
| `hybrid_alpha` | `0.15` |
| `lr` | `0.001` |
| `orth_lambda` | `0.002` |
| `p_entropy_lambda` | `0.005` |
| `reconstruction_mode` | `param_transform` |
| `reconstruction_order` | `3` |
| `softmax_temperature` | `0.45` |
| `topk_sparsify` | `4` |
| `weight_decay` | `1e-05` |

### Flow MCICA
| Parameter | Value |
|---|---|
| `hidden_dim` | `128` |
| `hybrid_alpha` | `0.15` |
| `lr` | `0.005` |
| `p_entropy_lambda` | `0.005` |
| `reconstruction_mode` | `param_transform` |
| `reconstruction_order` | `3` |
| `softmax_temperature` | `0.45` |
| `steps` | `60` |
| `topk_sparsify` | `4` |

### Adaptive Basis MCICA
| Parameter | Value |
|---|---|
| `coarse_r_range` | `[-3, 3]` |
| `coarse_t_range` | `[-3, 3]` |
| `hybrid_alpha` | `0.15` |
| `local_per_center` | `4` |
| `local_r_sigma` | `0.5` |
| `local_t_sigma` | `0.5` |
| `n_coarse` | `20` |
| `reconstruction_mode` | `param_transform` |
| `reconstruction_order` | `3` |
| `top_k` | `4` |
| `topk_sparsify` | `4` |

- Amortized feature dimensionality: `17496` (3 x `5832` channels)


## Synthetic Corruption Intuition
- Translation and rotation create characteristic edge displacements and anatomical mismatch.
- Absolute-difference maps show where alignment error is concentrated.
![Synthetic Motion Intuition](figures_multisub/figure2_motion_intuition.png)


## Metric Interpretation
- SSIM/PSNR/objective: higher is better (within objective family for objective values).
- Parameter L2 error/runtime: lower is better.
![Metric Explainer](figures_multisub/figure3_metric_explainer.png)


## Method Differences at a Glance
![Method Block Diagrams](figures_multisub/figure7_method_block_diagrams.png)


## Reference Selection Details
- Representative subject: `sub-xp101`
- Low-motion references follow Appendix-B style: principal-axes prealignment discrepancy, then medoid + nearest neighbors.
- Selected references: `[73, 75, 74, 72, 58, 120, 81, 71, 94, 63]`
- Eval target indices: `[6, 27, 48, 70, 91, 113, 134, 156]`

![Reference Selection](figures_multisub/figure10_reference_selection.png)


## Global Summary Table
| Method | SSIM | PSNR | Objective | Param L2 Err | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Corrupted | 0.818 | 26.706 | - | 2.137 | 0.000 |
| Baseline MCICA | 0.822 | 27.041 | -14.652 | 2.042 | 206.845 |
| Amortized MCICA | 0.812 | 27.057 | -525000036.777 | 2.143 | 0.222 |
| Flow MCICA | 0.775 | 25.432 | 40.997 | 2.550 | 0.584 |
| Adaptive Basis MCICA | 0.912 | 31.381 | -57.385 | 0.704 | 58.169 |

## Core Benchmark Figures
![SSIM Heatmap](figures_multisub/figure2_ssim_heatmap.png)

![PSNR Heatmap](figures_multisub/figure3_psnr_heatmap.png)

![Objective vs Parameter Error](figures_multisub/figure4_objective_vs_dispnorm.png)

![Runtime vs SSIM](figures_multisub/figure5_runtime_vs_ssim.png)

![Best-Method Counts](figures_multisub/figure6_best_method_counts.png)


## Figure 8: Neural Training Histories
- Representative subject: `sub-xp101`
- Mean amortized loss change (%): `-43.747`
- Mean flow objective delta: `39.791`
- Mean adaptive objective delta: `0.085`
![Figure 8](figures_multisub/figure8_training_histories.png)


## Aggregate Training Diagnostics
![Training Aggregate](figures_multisub/figure9_training_aggregate.png)


## Strengths and Limitations (Method-Level)
- Baseline MCICA: faithful classical reference; iterative and case-wise costly.
- Amortized MCICA: fastest inference; quality depends on feature sufficiency and training.
- Flow MCICA: nonlinear flexibility; objective family differs, so objective magnitudes are not directly comparable to baseline.
- Adaptive Basis MCICA: strongest and most stable image fidelity/parameter recovery in this benchmark due to coarse-to-fine basis refinement.


## Slice Comparison (sub-xp101)

![sub-xp101 Comparison](sub-xp101/figures/slice_comparison_case_000.png)

![sub-xp101 Error Map](sub-xp101/figures/slice_error_case_000.png)


## Slice Comparison (sub-xp102)

![sub-xp102 Comparison](sub-xp102/figures/slice_comparison_case_000.png)

![sub-xp102 Error Map](sub-xp102/figures/slice_error_case_000.png)


## Slice Comparison (sub-xp103)

![sub-xp103 Comparison](sub-xp103/figures/slice_comparison_case_000.png)

![sub-xp103 Error Map](sub-xp103/figures/slice_error_case_000.png)


## Slice Comparison (sub-xp104)

![sub-xp104 Comparison](sub-xp104/figures/slice_comparison_case_000.png)

![sub-xp104 Error Map](sub-xp104/figures/slice_error_case_000.png)


## Slice Comparison (sub-xp105)

![sub-xp105 Comparison](sub-xp105/figures/slice_comparison_case_000.png)

![sub-xp105 Error Map](sub-xp105/figures/slice_error_case_000.png)


## Slice Comparison (sub-xp106)

![sub-xp106 Comparison](sub-xp106/figures/slice_comparison_case_000.png)

![sub-xp106 Error Map](sub-xp106/figures/slice_error_case_000.png)
