# MCICA Step 2 Integrated Results Summary

Generated: 2026-05-20T22:42:16

## Overall goal

MCICA Step 2 evaluates whether motion-correction methods can improve corrupted fMRI volumes while preserving synthetic task activation. The final integrated story keeps the original low-motion activation-aware benchmark from `Results/current` and adds the Figure 75 FC stress rerun from `Results/figure75_fc_stress/dynamic_basis_v1`.

## Regime compatibility

The two result families are intentionally **not pooled into one universal ranking**.

- `Results/current` is the low-motion activation-preservation benchmark: 8 sampled time points, K=10 references when configured, and the original subtle motion regime.
- `Results/figure75_fc_stress/dynamic_basis_v1` is a moderate/high temporally smooth stress test: 24 time points, regimes `moderate, high`, and AR(1)-smooth motion with larger motion amplitudes.
- Therefore, current results are used for activation-aware method ranking under the original benchmark, while Figure 75 stress results are used to test whether FC distribution diagnostics separate methods under stronger motion.

## Methods compared

| method | label | source_folder | regime | status |
| --- | --- | --- | --- | --- |
| adaptive_direct_refine | Adaptive Direct Refine | Results/current | low-motion activation-aware benchmark | retained |
| adaptive_direct_refine_v2_activation_aware | Adaptive Direct Refine V2 activation-aware diagnostic | Results/current | low-motion activation-aware benchmark | retained |
| adaptive_direct_refine_v2_mi | Adaptive Direct Refine V2 MI | Results/current | low-motion activation-aware benchmark | retained |
| adaptive_direct_refine_v2_ncc | Adaptive Direct Refine V2 NCC | Results/current | low-motion activation-aware benchmark | retained |
| adaptive_hybrid | Adaptive Hybrid | Results/current | low-motion activation-aware benchmark | retained |
| adaptive_iterative | Adaptive Iterative | Results/current | low-motion activation-aware benchmark | retained |
| adaptive_static | Adaptive Static | Results/current | low-motion activation-aware benchmark | retained |
| amortized_current | Amortized MCICA current | Results/current | low-motion activation-aware benchmark | retained |
| amortized_expanded | Amortized MCICA expanded | Results/current | low-motion activation-aware benchmark | retained |
| baseline_mcica | Baseline MCICA | Results/current | low-motion activation-aware benchmark | retained |
| corrupted | Corrupted input | Results/current | low-motion activation-aware benchmark | retained |
| flow_mcica | Flow MCICA | Results/current | low-motion activation-aware benchmark | retained |
| fsl_mcflirt | FSL MCFLIRT default | Results/current | low-motion activation-aware benchmark | retained |
| fsl_mcflirt_refmean | FSL MCFLIRT refmean | Results/current | low-motion activation-aware benchmark | retained |
| fsl_mcflirt_refmean_sinc | FSL MCFLIRT refmean+sinc | Results/current | low-motion activation-aware benchmark | retained |
| oracle_motion | Oracle inverse motion | Results/current | low-motion activation-aware benchmark | retained |
| DRB_2pass_B64 | DRB-MCICA-2pass B=64 | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | new stress-test extension |
| DRB_B64 | DRB-MCICA B=64 | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | new stress-test extension |
| DRB_activation_aware_diagnostic | DRB activation-aware diagnostic, not deployable | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | new stress-test extension |
| adaptive_direct_refine | Adaptive Direct Refine | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | rerun stress-test comparator |
| adaptive_hybrid | Adaptive Hybrid | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | rerun stress-test comparator |
| corrupted | Corrupted input | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | rerun stress-test comparator |
| direct_refine_v2_mi | Direct Refine V2 MI | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | rerun stress-test comparator |
| fsl_refmean | FSL MCFLIRT refmean | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | rerun stress-test comparator |
| oracle_motion | Oracle inverse motion | Results/figure75_fc_stress/dynamic_basis_v1 | moderate/high temporally smooth FC stress test | rerun stress-test comparator |

## Hyperparameter and provenance highlights

- Original/current run: subjects `sub-xp101, sub-xp102, sub-xp103, sub-xp104, sub-xp105, sub-xp106, sub-xp107, sub-xp108, sub-xp109, sub-xp110`, `n_timepoints=8`, `n_basis=32`, `reference_max_voxels=6000`.
- Figure 75 stress run: subjects `sub-xp101, sub-xp102, sub-xp103, sub-xp104, sub-xp105, sub-xp106, sub-xp107, sub-xp108, sub-xp109, sub-xp110`, regimes `moderate, high`, `n_timepoints=24`, FSL enabled `True`.
- Dynamic recomputed-basis methods were added only in the stress-test folder: `DRB_B64`, `DRB_2pass_B64`, and `DRB_activation_aware_diagnostic`.
- The activation-aware DRB diagnostic is synthetic-only and **not deployable** because it can use known activation-truth information during diagnostic selection.

| method_or_regime | source | key_settings |
| --- | --- | --- |
| Current low-motion benchmark | Results/current/configs/config_resolved.json | subjects=10; n_timepoints=8; k_ref=10; n_basis=32; objective_voxel_mode=full_brain_mask |
| Baseline MCICA | Code/mcica/methods/baseline_mcica.py | fixed transformed-copy basis; nominal n_basis=32; baseline.no_basis=24 |
| Adaptive Direct Refine | Code/mcica/methods/direct_theta_refine.py | continuous 6-DoF local optimization against mean reference; used as practical seed for stress-test DRB |
| Direct Refine V2 | Code/improvement_v6.py | NCC/MI/activation-aware diagnostic sweep; activation-aware variant is synthetic-only and not deployable |
| FSL MCFLIRT refmean | Code/mcica/fsl_integration.py | mcflirt -reffile <R_mean> -cost normcorr; refmean+sinc when available |
| Figure 75 stress data | Code/figure75_dynamic_basis.py | motion_regimes=moderate,high; n_timepoints=24; enable_fsl=True; AR(1)-smooth motion |
| DRB-MCICA | Code/mcica/methods/dynamic_recomputed_basis.py | direct-refine seed -> local transform cloud -> nonnegative convex basis weights; selected full run includes B=64 and 2-pass B=64 |
| DRB activation-aware diagnostic | Code/mcica/methods/dynamic_recomputed_basis.py | synthetic-only diagnostic; labelled not deployable; included to test activation-preservation upper diagnostic |

## Method equations

- Baseline MCICA / basis methods solve a constrained mixing problem: `v_hat(t) = sum_m p_m B_m(t)`, with `p_m >= 0` and `sum_m p_m = 1`, where `B_m` are transformed corrupted-volume basis images.
- Adaptive Direct Refine estimates a single continuous rigid transform: `theta_hat = argmin_theta MSE_Omega(T_theta v_corr, R_mean)`.
- Direct Refine V2 tests `MSE - alpha*NCC` and MI-augmented objectives; activation-aware variants are synthetic diagnostics only.
- FSL refmean uses MCFLIRT with an explicit clean mean-reference NIfTI rather than MCFLIRT's default internal reference.
- DRB-MCICA uses `theta_seed` from Adaptive Direct Refine, recomputes local basis transforms around that seed, and optimizes nonnegative weights; two-pass DRB rebuilds the local cloud around the first-pass effective transform.

## Current low-motion benchmark findings

| method | ssim | psnr | rhoC | AttenC | FNm | runtime |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle inverse motion | 0.9617129065096378 | 30.579818230645138 | 0.46814810123561745 | 0.9992656886577607 | 0.4401963463886297 | 0.07400954961776733 |
| Adaptive Direct Refine V2 MI | 0.9557293750345707 | 30.370457487866652 | 0.32407586440257496 | 0.9653562664985657 | 0.6421854619095033 | None |
| Adaptive Direct Refine V2 activation-aware diagnostic | 0.954718915373087 | 30.375183974675302 | 0.32573305388069806 | 0.9638577103614807 | 0.6532167738278725 | None |
| Adaptive Direct Refine | 0.954615143686533 | 30.367775723573953 | 0.33093187146329517 | 0.9632241368293762 | 0.6389141870027517 | 32.077126717567445 |
| Adaptive Hybrid | 0.9539581447839737 | 30.382555373325363 | 0.3297663306490368 | 0.9716113984584809 | 0.6352125512116642 | 307.7048997104168 |
| Adaptive Static | 0.9025660537183284 | 27.37747777302767 | 0.14254431085047098 | 0.9548852682113648 | 1.2773578920085957 | 92.05469605326653 |

Interpretation:

- Adaptive Direct Refine, Adaptive Hybrid, and the Direct Refine V2 variants remain the strongest practical family in the original low-motion activation-aware benchmark.
- FSL refmean/refmean+sinc are fairer FSL comparators than the historical default because they use the same explicit clean mean-reference target.
- Adaptive Iterative remains unstable/poorly tuned relative to its runtime and should not be the preferred standalone method unless a later repaired variant clearly improves it.

## Figure 75 FC stress-test findings

Stress completion status:

- Subject/regime pairs complete: 19/20
- Metric rows: 171 / expected 180
- Missing pairs: `[['sub-xp110', 'high']]`

High-motion summary by SSIM:

| motion_regime | method_label | SSIM_mean | MAE_mean | rhoC_mean | AttenC_mean | FNm_mean | short_minus_long_FC_mean | runtime_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high | Oracle inverse motion | 0.9597521785784651 | 25.713561689412153 | 0.6141916594069247 | 1.001000894440545 | 0.26788286272312606 | 0.008105274703767564 | 0.0 |
| high | FSL MCFLIRT refmean | 0.8439314859332862 | 59.822758047669026 | 0.3224712172434399 | 0.9875800344679091 | 0.5153988066675825 | -0.010629342661963569 | 4.769139475292629 |
| high | DRB-MCICA-2pass B=64 | 0.7201985834097421 | 83.96079374242711 | 0.2159561050720895 | 1.0380122131771512 | 0.7731409824834578 | 0.03549298312928942 | 105.3121706644694 |
| high | DRB activation-aware diagnostic, not deployable | 0.6764166237855399 | 92.93413679688065 | 0.20043907459658464 | 1.0612376001146104 | 0.7983334959613949 | 0.04243391421106127 | 52.58937594625685 |
| high | DRB-MCICA B=64 | 0.6753784602990857 | 93.11427425455165 | 0.20388198580898445 | 1.0409631729125977 | 0.8261703543205938 | 0.045634244879086815 | 52.336991257137726 |
| high | Adaptive Hybrid | 0.557896432225351 | 115.96711499602706 | 0.08235274243881885 | 1.0847478707631428 | 1.3456901686854212 | 0.06273650460773045 | 900.7376806471083 |
| high | Adaptive Direct Refine | 0.5460410153976193 | 123.66007460488214 | 0.12284225104661312 | 1.076737854215834 | 1.2122755567649866 | 0.024911959966023762 | 6.042115132013957 |
| high | Direct Refine V2 MI | 0.546032632390658 | 123.65725028073346 | 0.12267570026321527 | 1.0771689150068495 | 1.2133568637227845 | 0.02479275067647298 | 7.900155358844334 |

Subject-level paired highlights:

- Versus corrupted, `fsl_refmean` has short_minus_long_FC mean delta -0.0413 (paired subject q=0.0024, n=19).
- Versus corrupted, `DRB_2pass_B64` has SSIM mean delta 0.1435 (paired subject q=0.0000, n=19).
- Versus corrupted, `oracle_motion` has rhoC mean delta 0.4608 (paired subject q=0.0000, n=19).
- Versus corrupted, `DRB_2pass_B64` has FNm mean delta -0.4007 (paired subject q=0.0000, n=19).
- Against Adaptive Direct Refine, `fsl_refmean` has short-minus-long FC delta -0.0378 (q=0.0043); this is interpreted at the subject level, not voxel-pair level.

Interpretation:

- Figure 75 is now interpreted as a stress-test diagnostic, not as a replacement for the original benchmark.
- Stronger temporally smooth motion makes FC distributions more informative, but FC changes are accepted only when SSIM, MAE, rhoC, AttenC, FNm, and runtime remain defensible.
- Dynamic recomputed-basis variants are promising diagnostics when they improve FC metrics without sacrificing activation preservation; otherwise, the main contribution is the stronger FC stress-test design and the reference/basis ablation evidence.

## Main figures in the integrated folder

- `figures/current_low_motion/report_summary/motion_ssim_summary.png`: original low-motion SSIM comparison.
- `figures/current_low_motion/report_summary/activation_map_corr_summary.png`: cluster activation preservation.
- `figures/current_low_motion/expanded/mi_over_time_mean_sem.png`: ImprovementV6 MI-over-time stability.
- `figures/current_low_motion/expanded/mae_vs_interpolation_floor_scatter_v6.png`: interpolation-floor diagnostic.
- `figures/figure75_fc_stress/fig75F_dynamic_basis_fc_distribution.png`: high-motion Figure 75 dynamic-basis FC distributions.
- `figures/figure75_fc_stress/fig75G_dynamic_basis_group_fc_kde.png`: group-level FC KDE.
- `figures/figure75_fc_stress/fig75H_dynamic_basis_distance_binned_fc.png`: distance-binned FC.
- `figures/figure75_fc_stress/fig75I_activation_fc_tradeoff.png`: activation-vs-FC trade-off.
- `figures/figure75_fc_stress/fig75J_dynamic_basis_interpolation_floor_ratio.png`: stress-test interpolation-floor ratios.

## What supersedes what

- The `Results/current` V6 metrics supersede older current-only summaries for FSL fairness, MI, interpolation-floor, QC, convergence, and reference-count criteria.
- The `dynamic_basis_v1` stress report supersedes the minimal Figure 75-only report for moderate/high FC stress interpretation.
- The stress-test results do **not** supersede the original low-motion activation benchmark because their motion amplitudes, temporal sampling, and method set differ.

## Limitations

- The current and stress folders were generated under different motion regimes; pooled rankings across both would be scientifically misleading.
- The stress run may be incomplete if the Slurm resume job is still running; check `integration_manifest.json` and the stress metrics row counts.
- Reference-condition ablation output is empty in the selected full run when only `K10_medoid_current` was evaluated; pilot/reference metadata remain useful but should not be over-interpreted.
- Voxel pairs are not independent subjects. FC distribution evidence is interpreted through subject-level paired summaries.

## Final interpretation

The most defensible final conclusion is that Adaptive Direct Refine and Adaptive Hybrid remain the strongest practical methods in the original activation-aware Step 2 benchmark, with Direct Refine V2 variants and FSL refmean providing fairer updated comparators. The Figure 75 dynamic-basis stress rerun is a complementary stress test: it makes FC-distribution diagnostics more informative under stronger temporally smooth motion and tests whether DRB-MCICA can improve FC behavior without damaging activation preservation. If DRB variants do not beat Adaptive Direct Refine in paired subject-level summaries, they should be framed as useful diagnostics rather than new winners.
