% MCICA Unified Benchmark Presentation
% earasteh Lab
% April 2026

# MCICA Unified Benchmark Presentation

- Single merged deck (technical + visual + revision summary)
- Source benchmark: `full_multisub_20260409_173743`
- Subjects: `sub-xp101 ... sub-xp110`
- Methods: Baseline, Amortized, Flow, Adaptive Basis

# What data are we correcting?

:::: {.columns}
::: {.column width="66%"}
![Dataset Context](figures_multisub/figure0_dataset_context.png)
:::
::: {.column width="34%"}
- Input = **4D task BOLD/EPI**
- Not T1, not activation maps
- Clean target = observed BOLD frame
- Corruption = known synthetic rigid motion
- Goal = recover BOLD intensity volume
:::
::::

# Baseline comes from the original MCICA paper

:::: {.columns}
::: {.column width="66%"}
![Paper Baseline Context](figures_multisub/figure0_paper_baseline_context.png)
:::
::: {.column width="34%"}
- Liao/Krolik/McKeown, TMI 2005
- Motion changes BOLD statistics
- Maximize entropy-difference criterion
- Correct via basis-weight vector `p`
- Reference ensemble, not one arbitrary volume
:::
::::

# Paper figures guide this benchmark

- Fig. 1: motion disrupts voxel/timepoint statistics
- Fig. 4: objective should peak near zero displacement
- Fig. 5: basis weights can select correct correction
- Fig. 10: transformed basis images cover small motion
- Figs. 13-14: reference selection + motor-task validation

# Agenda

- Paper baseline and data modality
- Motivation and problem framing
- End-to-end benchmark pipeline
- Method variants and tradeoffs
- Quantitative and qualitative results
- Training/revision highlights
- Final recommendations

# Why motion correction still matters

- fMRI signal contains neural + motion-induced variation
- Pure registration cannot disentangle all sources
- Need correction frameworks beyond simple alignment
- Benchmark objective: compare MCICA-family methods fairly

# Benchmark setup: what is held fixed

- Same clean dataset and subject pool for all methods
- Same synthetic rigid corruption protocol
- Same reference-selection strategy (medoid + nearest)
- Same evaluation metrics and reporting pipeline

# End-to-end pipeline: clean -> corruption -> correction -> metrics

:::: {.columns}
::: {.column width="68%"}
![Main Methodology Figure](figures_multisub/figure1_methodology_main.png)
:::
::: {.column width="32%"}
- Panel A-C: synthetic setup and basis construction
- Panel D-G: method-specific correction pathways
- Direct comparison under identical upstream protocol
:::
::::

# Notation essentials (compact)

- `v_t`: corrupted target volume
- `R`: low-motion reference ensemble
- `B`: basis candidate matrix
- `p` / `p_theta`: basis weights (optimized / predicted)
- `v_hat = p^T B`: reconstructed corrected volume

# Baseline MCICA: classical iterative reference

:::: {.columns}
::: {.column width="62%"}
![Baseline](figures_presentation/baseline_panel.png)
:::
::: {.column width="38%"}
- Infomax-style MCICA objective
- Joint iterative updates per case
- Strong historical baseline
- Highest compute cost in benchmark
:::
::::

# Amortized MCICA: fastest inference path

:::: {.columns}
::: {.column width="62%"}
![Amortized](figures_presentation/amortized_panel.png)
:::
::: {.column width="38%"}
- 6.91M-parameter MLP predicts basis logits
- Trained per subject on 20 synthetic cases
- One-pass inference (very low latency)
- Top-k sparsification for sharper synthesis
- Tradeoff: speed vs fidelity consistency
:::
::::

# Flow MCICA: nonlinear objective family

:::: {.columns}
::: {.column width="62%"}
![Flow](figures_presentation/flow_panel.png)
:::
::: {.column width="38%"}
- 41.8k optimized variables per case
- Two affine coupling layers
- Invertible flow replaces linear-only mapping
- Includes log-det Jacobian term
- Objective scale differs from baseline family
:::
::::

# What neural network is actually used?

:::: {.columns}
::: {.column width="50%"}
**Amortized MCICA**

- Input: target + reference mean + reference std
- Feature size: `17,496`
- MLP: `17496 -> 384 -> 384 -> 100`
- Trained params: **6,905,309**
- Reused for held-out cases
:::
::: {.column width="50%"}
**Flow MCICA**

- Input per voxel: corrected target + 10 references
- Flow dimension: `11`
- Couplings: `11 -> 128 -> 128 -> 22`
- Optimized per case: **41,872**
- No global pretraining
:::
::::

Baseline and Adaptive Basis MCICA use **no neural network**.

# Adaptive Basis MCICA: candidate refinement first

:::: {.columns}
::: {.column width="62%"}
![Adaptive](figures_presentation/adaptive_panel.png)
:::
::: {.column width="38%"}
- Coarse search -> top-k -> local refinement
- Optimizes on refined basis support
- Best aggregate fidelity/recovery in this benchmark
- Practical runtime-quality compromise
:::
::::

# Method differences in one visual

:::: {.columns}
::: {.column width="64%"}
![Method Blocks](figures_multisub/figure7_method_block_diagrams.png)
:::
::: {.column width="36%"}
- Baseline: iterative joint optimization
- Amortized: learned one-pass `p_theta`
- Flow: nonlinear invertible objective
- Adaptive: refined basis + MCICA optimization
:::
::::

# Synthetic corruption intuition

:::: {.columns}
::: {.column width="66%"}
![Motion Intuition](figures_multisub/figure2_motion_intuition.png)
:::
::: {.column width="34%"}
- Translation and rotation create boundary mismatch
- Error clusters near cortex/edges
- Validates need for basis-aware correction
:::
::::

# Metric interpretation (what better means)

:::: {.columns}
::: {.column width="65%"}
![Metric Explainer](figures_multisub/figure3_metric_explainer.png)
:::
::: {.column width="35%"}
- Higher: SSIM, PSNR, objective (within family)
- Lower: parameter L2 error, runtime
- SSIM/PSNR are main image-fidelity indicators
:::
::::

# Reference selection diagnostics

:::: {.columns}
::: {.column width="66%"}
![Reference Selection](figures_multisub/figure10_reference_selection.png)
:::
::: {.column width="34%"}
- Medoid by minimum total discrepancy
- Reference set = medoid + nearest neighbors
- Ensures low-motion anchor for correction
:::
::::

# Global summary table (merged benchmark view)

| Method | SSIM | PSNR | Objective | Param L2 Err | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Corrupted | 0.818 | 26.706 | - | 2.137 | 0.000 |
| Baseline MCICA | 0.822 | 27.041 | -14.652 | 2.042 | 206.845 |
| Amortized MCICA | 0.812 | 27.057 | -525000036.777 | 2.143 | 0.222 |
| Flow MCICA | 0.775 | 25.432 | 40.997 | 2.550 | 0.584 |
| Adaptive Basis MCICA | 0.912 | 31.381 | -57.385 | 0.704 | 58.169 |

# Scorecard: key aggregate comparison

:::: {.columns}
::: {.column width="68%"}
![Global Scorecard](figures_presentation/global_comparison_scorecard.png)
:::
::: {.column width="32%"}
- Adaptive Basis leads SSIM/PSNR and parameter recovery
- Amortized is fastest by large margin
- Baseline remains reference, but heavy runtime
:::
::::

# SSIM heatmap: subject-level consistency

:::: {.columns}
::: {.column width="66%"}
![SSIM Heatmap](figures_multisub/figure2_ssim_heatmap.png)
:::
::: {.column width="34%"}
- Adaptive Basis wins most subjects
- Baseline near corrupted in several cases
- Flow weaker in this configuration
:::
::::

# PSNR heatmap: same ranking trend

:::: {.columns}
::: {.column width="66%"}
![PSNR Heatmap](figures_multisub/figure3_psnr_heatmap.png)
:::
::: {.column width="34%"}
- Adaptive Basis strongest PSNR profile
- Amortized competitive on selected subjects
- Flow underperforms for image-space quality
:::
::::

# Runtime-quality frontier

:::: {.columns}
::: {.column width="64%"}
![Runtime vs SSIM](figures_multisub/figure5_runtime_vs_ssim.png)
:::
::: {.column width="36%"}
- Amortized: latency-optimal operating point
- Adaptive: best quality at moderate runtime
- Baseline: expensive for modest average gain
:::
::::

# Best-method counts across subjects

:::: {.columns}
::: {.column width="64%"}
![Best Method Counts](figures_multisub/figure6_best_method_counts.png)
:::
::: {.column width="36%"}
- Adaptive dominates quality-centric metrics
- Other methods win fewer subject-level cases
- Confirms robustness of adaptive strategy
:::
::::

# Training diagnostics: representative and aggregate

:::: {.columns}
::: {.column width="50%"}
![Training Histories](figures_multisub/figure8_training_histories.png)
:::
::: {.column width="50%"}
![Training Aggregate](figures_multisub/figure9_training_aggregate.png)
:::
::::

# Training traces give optimization context

- Mean amortized loss change: `-43.747%`
- Mean flow objective delta: `+39.791`
- Mean adaptive objective delta: `+0.085`

# Qualitative evidence: slices and residual errors

:::: {.columns}
::: {.column width="58%"}
![Slice Comparison](sub-xp101/figures/slice_comparison_case_000.png)
:::
::: {.column width="42%"}
![Slice Error Map](sub-xp101/figures/slice_error_case_000.png)
- Adaptive Basis shows clearest recovery
- Flow appears smoother/blurry in representative case
:::
::::

# Revision highlights merged from changelog

- Added explicit notation and symbol definitions
- Reorganized methods into intuition -> math -> pipeline -> tradeoff
- Added new explanatory figures (pipeline, motion intuition, metric explainer)
- Added hyperparameter transparency and training diagnostics
- Improved figure captions and cross-method interpretation

# Final recommendations

- Quality-first default: **Adaptive Basis MCICA**
- Latency-first default: **Amortized MCICA**
- Keep **Baseline MCICA** as classical reference line
- Treat **Flow MCICA** as promising but calibration-sensitive
- Next phase: broader task validation + uncertainty estimates
