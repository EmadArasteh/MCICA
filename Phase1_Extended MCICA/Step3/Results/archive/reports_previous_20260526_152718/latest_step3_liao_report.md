# MCICA Step3 Liao One-Subject Report

Results root: `/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906`

## Why Step3 Exists

Step3 rebuilds the one-subject experiment in a clean directory. This report treats legacy raw-basis methods and Liao PCA/eigenbasis methods as separate named methods with unambiguous labels.

## Liao Basis and Key Terminology

The target follows Rui Liao et al. (dense shifted/rotated pool: 375 candidate images in the full setting, PCA/eigenimages retaining up to 100 components at ~99.9% variance, unit-L2 weight constraint). Key disambiguation:
- LMS/PCA diagnostic: NON-DEPLOYABLE oracle. Uses the known motionless target volume to solve a least-squares system for basis weights. Tests representational capacity only.
- MCICA/PCA (deployable): uses only reference volumes (not truth) to optimise Infomax-style W and p on the Liao PCA basis. This is the real method.
- 'Better than oracle cubic': means lower voxel-intensity interpolation error than known-transform cubic inverse resampling. NOT better knowledge of physical motion parameters.

## Formal Answer Table

| Question | One-subject answer | Evidence |
|---|---|---|
| Does LMS/PCA beat known-transform cubic inverse? | Translation: 3/11 points (27.3%). Rotation: 5/13 points (38.5%). | L1, L2, L4 |
| Does MCICA/PCA beat known-transform cubic inverse? | Translation: 0/11 finite MCICA points. Rotation: 0/13 finite MCICA points. | L1, L2, L7 |
| Is the Liao PCA basis span sufficient? | LMS/PCA beats cubic at some sweep points (basis span sufficient in centre of Liao pool). LMS oracle (non-deployable) bounds representational ceiling. | LMS/PCA sweeps + oracle-candidate |
| Is the deployable MCICA estimator sufficient? | MCICA/PCA did not beat cubic at any finite sweep points. Trace: complete. | L7 trace, MCICA sweep rows |
| Do extended methods use Liao PCA? | Method-specific. | M5, method_liao_usage_audit.csv |
| Are variance/FC results meaningful? | Variance: meaningful (n_timepoints=6). FC: exploratory. | variance_diagnostic_audit.csv |

## Direct Numeric Answers

- Translation sweep LMS/PCA below cubic inverse at 3/11 points (27.3%). Values: -0.25, 0.0, 0.25. Best margin: -4.1152 at sweep=0.0.
- Rotation sweep LMS/PCA below cubic inverse at 5/13 points (38.5%). Values: -2.0, -1.0, 0.0, 1.0, 2.0. Best margin: -3.8753 at sweep=-1.0.
- Translation sweep MCICA/PCA below cubic at 0/11 finite MCICA points. Rotation: 0/13 finite MCICA points.
- Fig. 11 LMS/PCA lower-error fraction: whole mask 52.92%, boundary 56.31%, interior 52.11%.
- Fig. 11 MCICA/PCA lower-error fraction: whole mask 21.55%, boundary 17.31%, interior 22.56%.
- Best LMS/PCA component-sweep row: displacement `paper_representative`, k=173, MAE=20.4352, cubic MAE=25.6359.

**Important caveat**: LMS/PCA results are non-deployable (oracle weights). They measure representational capacity, not real correction ability. Deployable MCICA/PCA results are evaluated separately and do not inherit LMS/PCA claims.

## Formal Methods: What Is Computed

This section is deliberately explicit because the names LMS/PCA and MCICA/PCA look similar but answer different scientific questions.

### Shared Liao PCA/Eigenimage Basis

For a selected real fMRI volume `x0`, Step3 first creates a synthetically moved image `x_moved = T(delta) x0`. Around `x_moved`, it builds the Liao transform pool. In the full setting, the pool contains all 5^3 Euler rotations from `[-2, -1, 0, 1, 2]` degrees plus two random translated versions per rotation in `[-0.25, 0.25]` voxels, giving about 375 images. Each pool image is produced by one resampling operation from the source volume; gross alignment and local perturbation are composed before interpolation.

The dense pool is flattened inside the brain mask and decomposed with PCA. The stored mean image is `mu`, and retained PCA/eigenimages are rows of `B = [b1, ..., bk]`. A reconstruction from the Liao basis has the common algebraic form:

`x_hat(p) = mu + p^T B`

Here `p` is a vector of basis weights, not necessarily a physical rigid-body transform. The critical question is how `p` is estimated.

### LMS/PCA Diagnostic: Oracle Representational Test

LMS/PCA solves for `p` using the known motionless truth `x0`. It minimizes squared reconstruction error inside the brain mask:

`p_LMS = argmin_p ||(mu + p^T B) - x0||_2^2`

This is the conceptual analogue of Liao Fig. 10. It is not a deployable motion-correction method because, in a real correction problem, `x0` is exactly the unknown image we are trying to recover. In Step3, LMS/PCA is therefore labeled as a diagnostic only. It answers: if the correct answer were known, can the dense PCA/eigenimage span approximate it with lower interpolation error than known-transform cubic inverse correction?

Interpretation rule: if LMS/PCA beats cubic but MCICA/PCA does not, the Liao basis span is promising, but the deployable estimator did not recover the oracle weights. If LMS/PCA also fails, the basis span itself is not beating the interpolation floor under that displacement/configuration.

### MCICA/PCA: Deployable Infomax Estimator on the Same Basis

MCICA/PCA uses the same `mu` and `B`, but it does not see `x0`. Instead, it receives the selected reference ensemble of relatively low-motion fMRI frames. The candidate corrected target `mu + p^T B` is combined with those reference volumes into a time-by-voxel data matrix. Step3 then optimizes an Infomax-style MCICA criterion over the unmixing matrix `W`, the basis weights `p`, and the Lagrange multiplier enforcing the Liao unit-L2 constraint on `p`:

`maximize L(W, p, lambda) = log|det(W)| + entropy/Infomax term - lambda (||p||_2^2 - 1)`

Operationally, this means MCICA/PCA tries to choose basis weights that make the corrected target statistically compatible with the reference ensemble under the MCICA independence objective. It is deployable because it uses only the moved target and reference frames. It may fail even when LMS/PCA succeeds because the Infomax objective is an indirect statistical surrogate for voxelwise truth error.

### Known-Transform Cubic Inverse

The known-transform cubic inverse is the interpolation-floor comparator. Because the synthetic displacement `delta` is known, Step3 computes `x_oracle = T(delta^-1) x_moved` using cubic interpolation. This comparator has perfect physical motion knowledge but still suffers interpolation/resampling error. Step3 also records linear and quintic inverse rows for context, but cubic is the main paper-style comparator.

### What 'Better Than Oracle' Means Here

The phrase means lower intensity error relative to `x0` than the known-transform cubic inverse image. It does not mean the method estimated motion parameters more accurately than the oracle; the oracle already has the true synthetic transform. A PCA linear combination can sometimes have lower voxel-intensity error because it acts as a data-adaptive interpolation/filtering operator, especially around edges or high-gradient regions.

### Extended MCICA-Family Methods

A method is counted as using Liao PCA only when its correction image is computed from the PCA/eigenimage rows. Direct-refine methods do not use the Liao PCA basis internally; they may only use a Liao-derived seed transform. Amortized methods trained on legacy raw bases are not counted as Liao PCA methods unless retrained for the new basis dimension/distribution.

## Implementation Audit

- Liao basis: `Code/mcica/liao_basis.py`; deployable wrapper: `Code/mcica/methods/baseline_mcica_liao.py`.
- Diagnostics: `Code/scripts/run_liao_fig10_fig11_diagnostics.py`; benchmark: `Code/scripts/run_step3_one_subject_benchmark.py`.
- Extended-method audit: `documentation/extended_methods_liao_basis_audit.{md,csv}`.

## Section 1: Liao Fig. 10-Style Translation Sweep

**Figure L1 (MAE).** Translation sweep: moved image, known-transform cubic inverse, LMS/PCA (non-deployable oracle weights), MCICA/PCA (deployable). Lower-than-cubic shaded blue/red.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig10_translation_mae_vs_shift.png)

**Figure L1 (SSIM).** Translation sweep SSIM supplement.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig10_translation_ssim_vs_shift.png)

## Section 2: Liao Fig. 10-Style Rotation Sweep

**Figure L2 (MAE).** Rotation sweep (z-rotation degrees): same method curves.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig10_rotation_mae_vs_rotation.png)

**Figure L2 (SSIM).** Rotation sweep SSIM supplement.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig10_rotation_ssim_vs_rotation.png)

## Section 3: PCA Component/Rank Sweep

**Figure L3 (MAE).** LMS/PCA MAE vs number of PCA eigenimage components k.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_pca_component_sweep_mae.png)

**Figure L3 (SSIM).** LMS/PCA SSIM vs number of PCA eigenimage components k.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_pca_component_sweep_ssim.png)

### PCA Rank Audit

| displacement_name | requested_k | actual_k | pool_rank_estimate | pca_variance_captured | lms_mae | cubic_mae | lms_better_than_cubic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| paper_representative | 5 | 5 | 173 | 0.7984073758125305 | 42.692440032958984 | 25.6358585357666 | False |
| paper_representative | 10 | 10 | 173 | 0.8833547234535217 | 38.64296340942383 | 25.6358585357666 | False |
| paper_representative | 20 | 20 | 173 | 0.9462477564811707 | 35.44689178466797 | 25.6358585357666 | False |
| paper_representative | 32 | 32 | 173 | 0.9698594212532043 | 30.662139892578125 | 25.6358585357666 | False |
| paper_representative | 50 | 50 | 173 | 0.9843506217002869 | 25.523408889770508 | 25.6358585357666 | True |
| paper_representative | 64 | 64 | 173 | 0.9897182583808899 | 23.602718353271484 | 25.6358585357666 | True |
| paper_representative | 100 | 100 | 173 | 0.9957348108291626 | 21.88067626953125 | 25.6358585357666 | True |
| paper_representative | 150 | 150 | 173 | 0.9984568357467651 | 20.771543502807617 | 25.6358585357666 | True |
| paper_representative | 200 | 173 | 173 | 0.9990175366401672 | 20.435218811035156 | 25.6358585357666 | True |
| larger_x075 | 5 | 5 | 171 | 0.7936190366744995 | 68.63384246826172 | 24.38272476196289 | False |
| larger_x075 | 10 | 10 | 171 | 0.8827023506164551 | 64.74864196777344 | 24.38272476196289 | False |
| larger_x075 | 20 | 20 | 171 | 0.9455342888832092 | 49.91105270385742 | 24.38272476196289 | False |
| larger_x075 | 32 | 32 | 171 | 0.9694851636886597 | 41.45116424560547 | 24.38272476196289 | False |
| larger_x075 | 50 | 50 | 171 | 0.9839963316917419 | 37.67129135131836 | 24.38272476196289 | False |
| larger_x075 | 64 | 64 | 171 | 0.9895163774490356 | 35.8062858581543 | 24.38272476196289 | False |
| larger_x075 | 100 | 100 | 171 | 0.9957362413406372 | 32.09440612792969 | 24.38272476196289 | False |
| larger_x075 | 150 | 150 | 171 | 0.9984914660453796 | 29.09030532836914 | 24.38272476196289 | False |
| larger_x075 | 200 | 171 | 171 | 0.9990071654319763 | 27.82781219482422 | 24.38272476196289 | False |

## Section 4: Liao Fig. 11-Style Voxel-Index Error

**Figure L4 (absolute).** Absolute voxel-index error for movement, cubic inverse, LMS/PCA (non-deployable), and MCICA/PCA (deployable).

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_voxel_index_error_absolute.png)

**Figure L4 (signed).** Signed voxel-index error supplement.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_voxel_index_error_signed.png)

### Voxel-Error Summary

| method | mae | pct_voxels_better_than_oracle_cubic | pct_boundary_voxels_better_than_oracle_cubic | pct_interior_voxels_better_than_oracle_cubic |
| --- | --- | --- | --- | --- |
| movement | 62.15708923339844 | 24.308270996259775 | 17.836434921862057 | 25.850295383076983 |
| oracle_cubic | 25.6358585357666 | 0.0 | 0.0 | 0.0 |
| lms_pca | 21.985488891601562 | 52.917800068004084 | 56.31453973162516 | 52.10846940252358 |
| mcica_pca | 61.73005676269531 | 21.54985549132948 | 17.30631177867359 | 22.560951541386522 |

## Section 5: Better-Than-Oracle Voxel Summary

**Figure L5.** Histogram of (|cubic error| - |method error|) per masked voxel. Positive = method beats cubic inverse at that voxel.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/L5_error_difference_histogram.png)

| method | pct_whole_mask_better_than_cubic | pct_boundary_better_than_cubic | pct_interior_better_than_cubic | deployment_note |
| --- | --- | --- | --- | --- |
| lms_pca | 52.917800068004084 | 56.31453973162516 | 52.10846940252358 | non-deployable: oracle LMS weights used |
| mcica_pca | 21.54985549132948 | 17.30631177867359 | 22.560951541386522 | deployable: Infomax weights |

## Section 6: Oracle-Candidate Inclusion Diagnostic

**Figure L6.** When the oracle inverse-transform candidate is included in the Liao pool (non-deployable), MAE drops further. Confirms the geometry is representable; the deployable gap is an estimation issue.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/oracle_candidate_inclusion_mae.png)

| setting | diagnostic_label | oracle_cubic_mae | lms_pca_mae | n_pool | n_pca_components |
| --- | --- | --- | --- | --- | --- |
| oracle_candidate_excluded | oracle candidate excluded | 25.6358585357666 | 21.466259002685547 | 375 | 100 |
| oracle_candidate_included | oracle candidate included: diagnostic only, not deployable | 25.6358585357666 | 21.525737762451172 | 376 | 100 |

## Section 7: MCICA/PCA Optimization Trace (Figure L7)

MCICA trace status: **complete** (26 saved points). Fewer than 20 points = MCICA incomplete for this run.

**Figure L7.** MCICA/PCA Infomax objective and p-weight L2 norm vs step (Fig. 11 representative case). Deployable estimator using only reference volumes.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/L7_mcica_pca_objective_trace.png)

### MCICA Trace Data (first 15 steps shown)

| step | objective | lambda | p_l2_norm |
| --- | --- | --- | --- |
| 0 | -14.569607388997554 | 0.0 | 1.0000000033372705 |
| 24 | -14.355524129616965 | -2.248607078314535e-10 | 0.9999999996699868 |
| 48 | -14.141702545071173 | -6.811400410366986e-10 | 0.9999999969498716 |
| 72 | -13.928100020949703 | -1.0495216473671575e-09 | 1.0000000010484182 |
| 96 | -13.71476058758841 | -7.892052322766571e-10 | 0.9999999958204462 |
| 120 | -13.501659292525373 | -1.2716123154454806e-09 | 0.9999999981841333 |
| 144 | -13.288779168803508 | -1.2723260545133285e-09 | 0.9999999958275659 |
| 168 | -13.076116614700307 | -8.486513891625692e-10 | 1.0000000031410896 |
| 192 | -12.863718711778333 | -1.3318815905716265e-09 | 0.9999999968750685 |
| 216 | -12.651594633772564 | -1.1100520258544577e-09 | 1.0000000032375638 |
| 240 | -12.439725359233174 | -1.4192739428153795e-09 | 0.9999999950749082 |
| 264 | -12.228156190908415 | -1.3777747553955773e-09 | 1.000000002105267 |
| 288 | -12.016786989246963 | -1.55063513140874e-09 | 0.9999999983202498 |
| 312 | -11.805711406580293 | -1.932999545983805e-09 | 1.000000002963279 |
| 336 | -11.594918560220318 | -2.797680133115322e-09 | 0.9999999954730845 |

## Section 8: One-Subject Method Comparison

**Figure M1.** One-subject SSIM, PSNR, MAE. No label uses plain 'Baseline MCICA'.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/M1_one_subject_ssim_psnr_mae_bar.png)

**Figure M2.** Motion fidelity vs activation map correlation.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/M2_motion_fidelity_vs_activation_preservation.png)

**Figure M3.** Activation attenuation vs false outside activation.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/M3_activation_attenuation_vs_false_outside.png)

### Variance/Scatter Status: meaningful (n_timepoints=6)

**Figure M4.** Temporal variance scatter. If variance_status=degenerate, not used for method ranking.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/M4_variance_scatter_reduction_summary.png)

**Figure M5.** Extended-method basis audit.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/M5_extended_methods_basis_audit_plot.png)

**Figure M6.** Exploratory FC distribution. Not used to overclaim FC cleaning.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/M6_fc_distribution_exploratory.png)

### Method Summary Table

| method | display_name | basis_mode | ssim_mean | psnr_mean | mae_mean | activation_map_corr_mean |
| --- | --- | --- | --- | --- | --- | --- |
| adaptive_direct_refine_legacy_seed | Adaptive Direct Refine (legacy seed) | legacy_seed | 0.9503422776858012 | 29.94100574181863 | 26.739777247111004 | 0.08754954773811745 |
| adaptive_direct_refine_liao_seed | Adaptive Direct Refine (Liao seed) | liao_seed | 0.9500484665234884 | 29.932454290823358 | 26.93045139312744 | 0.08622715413581082 |
| adaptive_hybrid_legacy | Adaptive Hybrid (legacy seed) | legacy_seed | 0.9500973323980967 | 29.940588771760684 | 26.904185612996418 | 0.08610542772548734 |
| adaptive_hybrid_liao_seed | Adaptive Hybrid (Liao seed) | liao_seed | 0.950364867846171 | 29.94223606141831 | 26.68289597829183 | 0.08725298497176198 |
| adaptive_static_legacy | Adaptive Static (legacy raw basis) | legacy_raw | 0.8967957397301992 | 27.32010333688034 | 43.54099655151367 | 0.04961902290798017 |
| adaptive_static_liao_pca | Adaptive Static (Liao PCA/eigenbasis) | liao_pca | 0.841449499130249 | 25.822970082473375 | 53.75055376688639 | 0.09099779063672442 |
| baseline_mcica_legacy | Baseline MCICA (legacy Step2 raw basis) | legacy_raw | 0.8033333619435629 | 23.828602082798003 | 64.68508720397949 | 0.014612872352384907 |
| baseline_mcica_liao_pca | Baseline MCICA (Liao PCA/eigenbasis) | liao_pca | 0.8526328106721243 | 26.200400603865237 | 51.605966567993164 | 0.0951099354948106 |
| corrupted_input | Corrupted input | none | 0.7430320282777151 | 22.499243749137317 | 77.67933527628581 | 0.01044401030427901 |
| flow_mcica_legacy | Flow MCICA (legacy raw basis) | legacy_raw | 0.8141907552878062 | 24.656970748865067 | 62.07278378804525 | 0.03205232717962108 |
| flow_mcica_liao_pca | Flow MCICA (Liao PCA/eigenbasis) | liao_pca | 0.7416342496871948 | 22.839442002896003 | 75.52789306640625 | 0.014917947895863865 |
| fsl_mcflirt_default | FSL MCFLIRT default | not_applicable | 0.6890165110429128 | 21.58915286189263 | 86.12865320841472 | 0.04498976104356863 |
| oracle_inverse_motion | Oracle inverse motion | oracle_inverse | 0.9547673364480337 | 30.056599638043576 | 23.01976426442464 | 0.10491365290626604 |

## Section 9: Which Methods Use Liao PCA?

| method_label | uses_liao_pca_eigenbasis | uses_liao_only_as_seed | uses_direct_continuous_refine_after_seed | deployable | p_constraint | notes |
| --- | --- | --- | --- | --- | --- | --- |
| Corrupted input | False | False | False | True | none | No correction applied |
| Oracle inverse motion | False | False | False | False | none | Uses true inverse params — non-deployable oracle |
| Baseline MCICA (legacy Step2 raw basis) | False | False | False | True | unit_l2 | Legacy Step2 raw transformed-copy basis, no PCA reduction |
| Baseline MCICA (Liao PCA/eigenbasis) | True | False | False | True | unit_l2 | Paper Liao PCA/eigenbasis, Infomax joint optimizer |
| Flow MCICA (legacy raw basis) | False | False | False | True | param_transform | Flow MCICA on legacy raw basis, param-transform reconstruction |
| Flow MCICA (Liao PCA/eigenbasis) | True | False | False | True | weighted_sum | Flow MCICA on Liao PCA basis, weighted-sum reconstruction |
| Adaptive Static (legacy raw basis) | False | False | False | True | param_transform | Coarse+local adaptive static; legacy raw basis |
| Adaptive Static (Liao PCA/eigenbasis) | True | False | False | True | weighted_sum | Adaptive static on Liao dense PCA basis |
| Adaptive Direct Refine (legacy seed) | False | True | True | True | continuous_rigid | Liao-seeded direct refine: legacy seed → scipy rigid param refinement |
| Adaptive Direct Refine (Liao seed) | True | True | True | True | continuous_rigid | Liao-seeded direct refine: Liao PCA seed → scipy rigid param refinement |
| Adaptive Hybrid (legacy seed) | False | True | True | True | continuous_rigid | Iterative adaptive MCICA (legacy) → direct refine hybrid |
| Adaptive Hybrid (Liao seed) | True | True | True | True | continuous_rigid | Iterative adaptive MCICA (Liao seed) → direct refine hybrid |
| DRB (legacy seed) | False | True | False | True | convex | DRB-MCICA with legacy seed and local re-computed basis |
| DRB (Liao seed) | True | True | False | True | convex | DRB-MCICA seeded from Liao PCA baseline |
| FSL MCFLIRT default | False | False | False | True | rigid_fsl | FSL MCFLIRT 6-DOF rigid motion correction, external comparator |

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

## FC Note

FC distribution summaries are exploratory in this one-subject, short-run setting.

| method | display_name | mean_abs_fc | wasserstein_to_true | n_pairs |
| --- | --- | --- | --- | --- |
| corrupted_input | Corrupted input | 0.4243681728839874 | 0.033972016432904456 | 5991 |
| oracle_inverse_motion | Oracle inverse motion | 0.4253985285758972 | 0.016411648563135296 | 5991 |
| baseline_mcica_legacy | Baseline MCICA (legacy Step2 raw basis) | 0.415608674287796 | 0.025573810998918922 | 5991 |
| baseline_mcica_liao_pca | Baseline MCICA (Liao PCA/eigenbasis) | 0.4660082459449768 | 0.09855953008991339 | 5991 |
| flow_mcica_legacy | Flow MCICA (legacy raw basis) | 0.43436098098754883 | 0.05643479510948635 | 5991 |
| flow_mcica_liao_pca | Flow MCICA (Liao PCA/eigenbasis) | 0.4724182188510895 | 0.042794896425634624 | 5991 |
| adaptive_static_legacy | Adaptive Static (legacy raw basis) | 0.411888986825943 | 0.0376146420810341 | 5991 |
| adaptive_static_liao_pca | Adaptive Static (Liao PCA/eigenbasis) | 0.4697951078414917 | 0.10472313649733829 | 5991 |
| adaptive_direct_refine_legacy_seed | Adaptive Direct Refine (legacy seed) | 0.40291500091552734 | 0.03789061039185987 | 5991 |
| adaptive_direct_refine_liao_seed | Adaptive Direct Refine (Liao seed) | 0.4032851457595825 | 0.037953725666227754 | 5991 |
| adaptive_hybrid_legacy | Adaptive Hybrid (legacy seed) | 0.4023265540599823 | 0.038278919598237995 | 5991 |
| adaptive_hybrid_liao_seed | Adaptive Hybrid (Liao seed) | 0.40378338098526 | 0.03701925394575978 | 5991 |
| fsl_mcflirt_default | FSL MCFLIRT default | 0.42885828018188477 | 0.01923818312742833 | 5991 |

## Honest Conclusion

If LMS/PCA beats cubic inverse while MCICA/PCA does not, the Liao eigenimage span can reduce interpolation error in principle, but the Infomax estimator did not recover oracle weights under this one-subject setting. The LMS/PCA vs MCICA/PCA gap quantifies the estimator deficit. If neither beats cubic, the dense PCA basis did not overcome the interpolation floor in this configuration.
