# Step5 Combined MCICA Long-Form Report

Generated: 2026-06-13T22:14:39.534871Z

Completed paired indices: 1, 2, 4, 5, 6

Excluded pairs:

| Pair | Real subject | Synthetic subject | Real metrics | Synthetic metrics |
| --- | --- | --- | --- | --- |
| 3 | sub-xp103 | sub-bw03 | True | False |
| 7 | sub-xp107 | sub-bw07 | True | False |
| 8 | sub-xp108 | sub-bw08 | True | False |
| 9 | sub-xp109 | sub-bw09 | True | False |
| 10 | sub-xp110 | sub-bw10 | True | False |


## Main finding

Adaptive direct refinement improves image fidelity and FC-distribution preservation over baseline MCICA on the completed paired set:

- Real MAE: 52.003 +/- 6.072 to 27.205 +/- 7.153
- Synthetic MAE: 90.073 +/- 0.045 to 60.686 +/- 0.154
- Real FC W1: 0.104 +/- 0.026 to 0.052 +/- 0.052
- Synthetic FC W1: 0.328 +/- 0.001 to 0.278 +/- 0.008

Activation preservation is mixed by metric: adaptive improves cluster-level preservation and beta retention, while baseline has higher synthetic whole-map activation correlation.

## Figure Manifest

| File | Section | Caption |
| --- | --- | --- |
| F01_completed_pair_status.png | analysis_set | Configured pair completion audit. Only green pairs are used for paired real/synthetic claims. |
| F02_image_fidelity_mean_sd.png | main_results | Mean +/- subject-level SD for SSIM, PSNR, and MAE across completed pairs. |
| F03_baseline_adaptive_pair_deltas.png | main_results | Pairwise baseline-to-adaptive differences. Positive values favor adaptive. |
| F04_subject_method_mae_heatmap.png | subject_variability | Subject-by-method heatmap for mae_mean. |
| F05_subject_method_ssim_heatmap.png | subject_variability | Subject-by-method heatmap for ssim_mean. |
| F06_case_metric_distributions.png | case_level | Case-level MAE and SSIM distributions over all analyzed time points. |
| F07_fc_wasserstein_mean_sd.png | fc | FC Wasserstein distance to clean/truth distribution; lower is closer to truth. |
| F08_fc_wasserstein_by_pair.png | fc | Per-pair FC Wasserstein trajectories by method. |
| F09_activation_preservation_summary.png | activation | Activation whole-map, cluster-level, and beta-retention summaries. |
| F10_motion_fidelity_vs_activation_preservation.png | activation | Tradeoff plot linking motion fidelity to cluster-level activation preservation. |
| F11_beta_vs_false_activation.png | activation | Activation beta retention plotted against normalized false outside-cluster activation. |
| F12_runtime_summary.png | runtime | Recorded runtime summaries. These are reported but not treated as end-to-end deployment budgets. |
| F13_timecourse_mae_mean.png | case_level | Mean case-level MAE by time index across completed subjects. |
| F14_timecourse_ssim_mean.png | case_level | Mean case-level SSIM by time index across completed subjects. |
| F15_oracle_gap.png | main_results | Deployable-method gap to the non-deployable oracle inverse-motion comparator. |
| pair01_real_sub-xp101_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 1 real/sub-xp101. |
| pair01_synthetic_sub-bw01_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 1 synthetic/sub-bw01. |
| pair01_activation_targets.png | per_subject | Activation target, activation cluster, and clean anatomy slices for completed pair 1. |
| pair01_real_sub-xp101_residual_montage.png | per_subject | Residual montage for pair 1 real/sub-xp101: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair01_synthetic_sub-bw01_residual_montage.png | per_subject | Residual montage for pair 1 synthetic/sub-bw01: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair02_real_sub-xp102_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 2 real/sub-xp102. |
| pair02_synthetic_sub-bw02_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 2 synthetic/sub-bw02. |
| pair02_activation_targets.png | per_subject | Activation target, activation cluster, and clean anatomy slices for completed pair 2. |
| pair02_real_sub-xp102_residual_montage.png | per_subject | Residual montage for pair 2 real/sub-xp102: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair02_synthetic_sub-bw02_residual_montage.png | per_subject | Residual montage for pair 2 synthetic/sub-bw02: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair04_real_sub-xp104_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 4 real/sub-xp104. |
| pair04_synthetic_sub-bw04_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 4 synthetic/sub-bw04. |
| pair04_activation_targets.png | per_subject | Activation target, activation cluster, and clean anatomy slices for completed pair 4. |
| pair04_real_sub-xp104_residual_montage.png | per_subject | Residual montage for pair 4 real/sub-xp104: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair04_synthetic_sub-bw04_residual_montage.png | per_subject | Residual montage for pair 4 synthetic/sub-bw04: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair05_real_sub-xp105_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 5 real/sub-xp105. |
| pair05_synthetic_sub-bw05_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 5 synthetic/sub-bw05. |
| pair05_activation_targets.png | per_subject | Activation target, activation cluster, and clean anatomy slices for completed pair 5. |
| pair05_real_sub-xp105_residual_montage.png | per_subject | Residual montage for pair 5 real/sub-xp105: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair05_synthetic_sub-bw05_residual_montage.png | per_subject | Residual montage for pair 5 synthetic/sub-bw05: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair06_real_sub-xp106_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 6 real/sub-xp106. |
| pair06_synthetic_sub-bw06_fc_distribution.png | per_subject | Per-subject FC distribution diagnostic for pair 6 synthetic/sub-bw06. |
| pair06_activation_targets.png | per_subject | Activation target, activation cluster, and clean anatomy slices for completed pair 6. |
| pair06_real_sub-xp106_residual_montage.png | per_subject | Residual montage for pair 6 real/sub-xp106: clean, corrupted, deployable methods, and oracle at a high-motion time point. |
| pair06_synthetic_sub-bw06_residual_montage.png | per_subject | Residual montage for pair 6 synthetic/sub-bw06: clean, corrupted, deployable methods, and oracle at a high-motion time point. |

