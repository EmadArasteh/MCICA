# MCICA Step3 Liao One-Subject Report

Results root: `/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819`

## Why Step3 Exists

Step3 rebuilds the one-subject experiment in a clean directory because Step2 mixed historical raw-basis baselines, partial Liao repairs, ImprovementV6 material, Figure 75 FC stress-test outputs, and report-generation logic. This report treats legacy raw-basis methods and Liao PCA/eigenbasis methods as separate named methods.

## Liao Target

The target implementation is the Rui Liao-style dense shifted/rotated pool: 375 candidate images in the full setting, PCA/eigenimages retaining up to 100 components or about 99.9% variance, a unit-L2 motion-compensation constraint for deployable MCICA, and the conceptual Fig. 10/Fig. 11 diagnostics. “Better than oracle” below means lower voxel-intensity error after resampling/interpolation, not better knowledge of physical motion.

## Direct Answers

- Translation sweep LMS/PCA below known-transform cubic inverse at 3/11 finite points (27.3%). Values: -0.25, 0.0, 0.25. Best LMS minus cubic margin: -4.1152 at 0.0.
- Rotation sweep LMS/PCA below known-transform cubic inverse at 5/13 finite points (38.5%). Values: -2.0, -1.0, 0.0, 1.0, 2.0. Best LMS minus cubic margin: -3.8753 at -1.0.
- Translation sweep MCICA/PCA below cubic at 0/1 finite MCICA points. Rotation sweep MCICA/PCA below cubic at 0/1 finite MCICA points.
- Fig. 11 representative voxel-wise LMS/PCA lower-error fraction: whole mask 52.92%, boundary 56.31%, interior 52.11%.
- Fig. 11 representative voxel-wise MCICA/PCA lower-error fraction: whole mask 21.59%, boundary 17.32%, interior 22.60%.
- Best LMS/PCA component-sweep row: displacement `paper_representative`, k=173, MAE=20.4352, cubic MAE=25.6359.

The LMS/PCA diagnostic is intentionally non-deployable because it uses the known motionless target to solve the least-squares weights. Deployable MCICA/PCA is evaluated separately and should not inherit LMS/PCA claims unless its own rows cross the cubic inverse floor.

## Liao-Specific Diagnostics

**Figure L1.** Translation sweep: moved image, known-transform cubic inverse, LMS/PCA diagnostic, and MCICA/PCA where run.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/liao_fig10_translation_mae_vs_shift.png)

**Figure L2.** Rotation sweep with the same curves and lower-than-cubic shaded regions.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/liao_fig10_rotation_mae_vs_rotation.png)

**Figure L3.** PCA/eigenimage count versus MAE with cubic inverse reference lines.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/liao_pca_component_sweep_mae.png)

**Figure L4.** PCA/eigenimage count versus SSIM with cubic inverse reference lines.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/liao_pca_component_sweep_ssim.png)

**Figure L5.** Voxel-index absolute error for movement, cubic inverse, LMS/PCA, and MCICA/PCA.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/liao_fig11_voxel_index_error_absolute.png)

**Figure L6.** Histogram of voxel-wise error improvement relative to cubic inverse.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/voxelwise_better_than_oracle_histogram.png)

**Figure L7.** Synthetic-only oracle-candidate inclusion diagnostic.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/oracle_candidate_inclusion_mae.png)

## One-Subject Method Comparison

**Figure M1.** One-subject SSIM, PSNR, and MAE bar plot with explicit legacy versus Liao labels.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/M1_one_subject_ssim_psnr_mae_bar.png)

**Figure M2.** Motion fidelity versus activation preservation.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/M2_motion_fidelity_vs_activation_preservation.png)

**Figure M3.** Activation attenuation versus false outside activation.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/M3_activation_attenuation_vs_false_outside.png)

**Figure M4.** Variance scatter/reduction summary.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/M4_variance_scatter_reduction_summary.png)

**Figure M5.** Which methods used legacy raw basis, Liao PCA/eigenbasis, seed-only direct refine, retraining-required amortized models, or external comparison.

![](/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/M5_extended_methods_basis_audit_plot.png)

**Figure M6.** Missing figure: `/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_full_reduced_20260525_055819/figures/M6_fc_distribution_exploratory.png`

### Method Summary

| method | display_name | basis_mode | ssim_mean | psnr_mean | mae_mean | activation_map_corr_mean |
| --- | --- | --- | --- | --- | --- | --- |
| adaptive_direct_refine_legacy_seed | Adaptive Direct Refine (legacy seed) | legacy_seed | 0.9007745981216431 | 27.627335812498686 | 45.099613189697266 | 0.0 |
| adaptive_direct_refine_liao_seed | Adaptive Direct Refine (Liao seed) | liao_seed | 0.6267696022987366 | 20.39277067022352 | 100.174560546875 | 0.0 |
| adaptive_hybrid_legacy | Adaptive Hybrid (legacy seed) | legacy_seed | 0.33670574426651 | 17.63883010043284 | 149.24179077148438 | 0.0 |
| adaptive_hybrid_liao_seed | Adaptive Hybrid (Liao seed) | liao_seed | 0.6895415782928467 | 22.491318013666238 | 85.08343505859375 | 0.0 |
| adaptive_static_legacy | Adaptive Static (legacy raw basis) | legacy_raw | 0.8926222324371338 | 27.253175617160316 | 47.14393997192383 | 0.0 |
| adaptive_static_liao_pca | Adaptive Static (Liao PCA/eigenbasis) | liao_pca | 0.8356072306632996 | 25.84366769452013 | 55.01724624633789 | 0.0 |
| baseline_mcica_legacy | Baseline MCICA (legacy Step2 raw basis) | legacy_raw | 0.8867316246032715 | 26.765435020681444 | 49.13153076171875 | 0.0 |
| baseline_mcica_liao_pca | Baseline MCICA (Liao PCA/eigenbasis) | liao_pca | 0.8550847768783569 | 26.454856123949412 | 51.250633239746094 | 0.0 |
| corrupted_input | Corrupted input | none | 0.6136519908905029 | 20.5446310219047 | 100.3646469116211 | 0.0 |
| flow_mcica_legacy | Flow MCICA (legacy raw basis) | legacy_raw | 0.8985767364501953 | 26.966110492792957 | 47.32536315917969 | 0.0 |
| flow_mcica_liao_pca | Flow MCICA (Liao PCA/eigenbasis) | liao_pca | 0.6777245998382568 | 21.79113337404503 | 87.3842544555664 | 0.0 |
| oracle_inverse_motion | Oracle inverse motion | oracle_inverse | 0.9554786086082458 | 31.66149142377941 | 23.039894104003906 | 0.0 |

### Extended-Method Basis Audit

| method | basis_type | can_use_liao_basis | step3_variant_implemented | audit_category |
| --- | --- | --- | --- | --- |
| baseline_mcica_legacy | legacy_raw | yes_kept_as_comparator | baseline_mcica_legacy | legacy_raw_basis |
| baseline_mcica_liao_pca | liao_pca_eigenbasis | yes | baseline_mcica_liao_pca | liao_pca_eigenbasis |
| flow_mcica | legacy_raw_or_liao_pca | yes | flow_mcica_legacy;flow_mcica_liao_pca | both_basis_modes |
| amortized_current | legacy_raw | requires_retraining | amortized_current_legacy_documented | requires_retraining |
| amortized_expanded | legacy_raw | requires_retraining | amortized_expanded_legacy_documented | requires_retraining |
| adaptive_static | legacy_raw_or_liao_pca | yes | adaptive_static_legacy;adaptive_static_liao_pca | both_basis_modes |
| adaptive_iterative | legacy_raw | seed_only_without_redesign | documented_seed_only | legacy_raw_basis |
| adaptive_direct_refine | direct_refine | no_pca_inside_seed_only | adaptive_direct_refine_legacy_seed;adaptive_direct_refine_liao_seed | direct_refine_seed_only |
| adaptive_hybrid | legacy_raw_seed_or_liao_seed | seed_only | adaptive_hybrid_legacy;adaptive_hybrid_liao_seed | direct_refine_seed_only |
| drb | legacy_raw_seed_or_liao_seed | seed_only_or_deferred_pca_rewrite | drb_legacy;drb_liao_seed_when_enabled | seed_only_deferred |
| fsl_mcflirt | not_applicable | no | fsl_mcflirt_default | external_comparator |

### Oracle-Candidate Inclusion

| setting | diagnostic_label | oracle_cubic_mae | lms_pca_mae | n_pool | n_pca_components |
| --- | --- | --- | --- | --- | --- |
| oracle_candidate_excluded | oracle candidate excluded | 25.6358585357666 | 21.466259002685547 | 375 | 100 |
| oracle_candidate_included | oracle candidate included: diagnostic only, not deployable | 25.6358585357666 | 21.525737762451172 | 376 | 100 |

## FC Note

FC distribution summaries are exploratory in this one-subject, short-run setting. If corrupted input is closer to zero or closer to the true distribution than corrected methods, that should be reported as such rather than treated as a failure of the whole Liao basis diagnostic.

| method | display_name | mean_abs_fc | wasserstein_to_true | n_pairs |
| --- | --- | --- | --- | --- |
| not_meaningful |  |  |  |  |

## Honest Conclusion

The report’s primary scientific distinction is non-deployable representational capacity versus deployable registration. If LMS/PCA beats cubic inverse while MCICA/PCA does not, the Liao eigenimage span can reduce interpolation error in principle, but the Step3 Infomax weight estimator did not recover those oracle weights reliably under this one-subject setting. If both beat cubic only at some voxels or boundary regions, the conclusion should be local rather than global. If neither beats cubic, the dense PCA basis did not overcome the interpolation floor in this benchmark/run configuration.
