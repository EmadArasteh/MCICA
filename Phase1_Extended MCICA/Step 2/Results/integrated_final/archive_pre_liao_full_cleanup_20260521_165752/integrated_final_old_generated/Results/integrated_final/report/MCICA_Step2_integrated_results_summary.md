# MCICA Step 2 Integrated Results Summary

Generated: 2026-05-21T08:48:54

## Overall goal

MCICA Step 2 evaluates whether motion-correction methods can improve corrupted fMRI volumes while preserving synthetic task activation. The final integrated story keeps the original low-motion activation-aware benchmark from `Results/current` and adds the Figure 75 FC stress rerun from `Results/figure75_fc_stress/dynamic_basis_v1`.

## Latest report cleanup (2026-05-21T13:50:12)

- Removed the former low-motion expanded report figure blocks that were numbered 75--81 in the integrated draft.
- Advanced the LaTeX figure counter after Figure 74, so those removed numbers are not reused in the rebuilt PDF.
- Kept the high-motion Figure 75 stress-test distribution panels (`fig75F`--`fig75L`) in the report body.
- Added a supplementary technical method-settings subsection documenting code-derived hyperparameters, objective voxel counts, neural-network settings, interpolation orders, reference rules, FSL command options, and DRB stress-test variables.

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
| Oracle inverse motion | 0.9617 | 30.5798 | 0.4681 | 0.9993 | 0.4402 | 0.0740 |
| Adaptive Direct Refine V2 MI | 0.9557 | 30.3705 | 0.3241 | 0.9654 | 0.6422 | -- |
| Adaptive Direct Refine V2 activation-aware diagnostic | 0.9547 | 30.3752 | 0.3257 | 0.9639 | 0.6532 | -- |
| Adaptive Direct Refine | 0.9546 | 30.3678 | 0.3309 | 0.9632 | 0.6389 | 32.0771 |
| Adaptive Hybrid | 0.9540 | 30.3826 | 0.3298 | 0.9716 | 0.6352 | 307.7049 |
| Adaptive Static | 0.9026 | 27.3775 | 0.1425 | 0.9549 | 1.2774 | 92.0547 |

Interpretation:

- Adaptive Direct Refine, Adaptive Hybrid, and the Direct Refine V2 variants remain the strongest practical family in the original low-motion activation-aware benchmark.
- FSL refmean/refmean+sinc are fairer FSL comparators than the historical default because they use the same explicit clean mean-reference target.
- Adaptive Iterative remains unstable/poorly tuned relative to its runtime and should not be the preferred standalone method unless a later repaired variant clearly improves it.

## Figure 75 FC stress-test findings

Stress completion status:

- Subject/regime pairs complete: 20/20
- Metric rows: 180 / expected 180
- Missing pairs: `[]`

High-motion summary by SSIM:

| motion_regime | method_label | SSIM_mean | MAE_mean | rhoC_mean | AttenC_mean | FNm_mean | short_minus_long_FC_mean | runtime_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high | Oracle inverse motion | 0.9592 | 25.7355 | 0.6238 | 1.0009 | 0.2684 | 0.0034 | 0.0000 |
| high | FSL MCFLIRT refmean | 0.8427 | 59.9688 | 0.3334 | 0.9728 | 0.5172 | -0.0123 | 4.8004 |
| high | DRB-MCICA-2pass B=64 | 0.7202 | 83.7431 | 0.2284 | 1.0271 | 0.7853 | 0.0350 | 106.4717 |
| high | DRB activation-aware diagnostic, not deployable | 0.6759 | 92.8151 | 0.2109 | 1.0379 | 0.8163 | 0.0439 | 53.1287 |
| high | DRB-MCICA B=64 | 0.6745 | 93.0221 | 0.2130 | 1.0201 | 0.8398 | 0.0469 | 52.8801 |
| high | Adaptive Hybrid | 0.5570 | 115.9478 | 0.0803 | 1.0849 | 1.3352 | 0.0623 | 931.8303 |
| high | Adaptive Direct Refine | 0.5446 | 123.5378 | 0.1300 | 1.0466 | 1.2237 | 0.0300 | 6.0464 |
| high | Direct Refine V2 MI | 0.5446 | 123.5353 | 0.1299 | 1.0470 | 1.2247 | 0.0299 | 7.9285 |

Subject-level paired highlights:

- Versus corrupted, `fsl_refmean` has short_minus_long_FC mean delta -0.0444 (paired subject q=0.0012, n=20).
- Versus corrupted, `DRB_2pass_B64` has SSIM mean delta 0.1462 (paired subject q=0.0000, n=20).
- Versus corrupted, `oracle_motion` has rhoC mean delta 0.4637 (paired subject q=0.0000, n=20).
- Versus corrupted, `DRB_2pass_B64` has FNm mean delta -0.4036 (paired subject q=0.0000, n=20).
- Against Adaptive Direct Refine, `fsl_refmean` has short-minus-long FC delta -0.0411 (q=0.0022); this is interpreted at the subject level, not voxel-pair level.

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

## Integrated markdown and report map

The integrated markdown below is the main reference file. Older markdown files are preserved as provenance in `Results/integrated_final/documentation/source_markdown`, but they should not be used as final standalone conclusions if they conflict with this integrated summary.

| source_file | copied_to | final_status | note |
| --- | --- | --- | --- |
| README_v2.md | documentation/source_markdown/README_v2.md | source provenance | Original Step 2 benchmark overview. |
| Modification and propmts_15 May.md | documentation/source_markdown/Modification and propmts_15 May.md | source provenance | User prompt history and ImprovementV6/dynamic-basis requirements; retained for provenance, not treated as final narrative. |
| Code/README.md | documentation/source_markdown/Code/README.md | source provenance | Code-level benchmark instructions. |
| Report/implementation_audit.md | documentation/source_markdown/Report/implementation_audit.md | source provenance | Historical implementation audit from the report folder. |
| Report/current/implementation_audit.md | documentation/source_markdown/Report/current/implementation_audit.md | source provenance | Current report implementation audit. |
| Results/current/IMPROVEMENTV6_AUDIT.md | documentation/source_markdown/Results/current/IMPROVEMENTV6_AUDIT.md | source provenance | ImprovementV6 audit of existing/missing thesis-style criteria. |
| Results/current/metrics/expanded/improvement_v6_summary.md | documentation/source_markdown/Results/current/metrics/expanded/improvement_v6_summary.md | source summary superseded by integrated summary | Current benchmark V6 summary; superseded by integrated summary for final interpretation. |
| Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md | documentation/source_markdown/Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md | source summary superseded by integrated summary | Dynamic-basis FC stress README; superseded by integrated summary for cross-regime interpretation. |

## Limitations

- The current and stress folders were generated under different motion regimes; pooled rankings across both would be scientifically misleading.
- The stress run may be incomplete if the Slurm resume job is still running; check `integration_manifest.json` and the stress metrics row counts.
- Reference-condition ablation output is empty in the selected full run when only `K10_medoid_current` was evaluated; pilot/reference metadata remain useful but should not be over-interpreted.
- Voxel pairs are not independent subjects. FC distribution evidence is interpreted through subject-level paired summaries.

## Final interpretation

The most defensible final conclusion is that Adaptive Direct Refine and Adaptive Hybrid remain the strongest practical methods in the original activation-aware Step 2 benchmark, with Direct Refine V2 variants and FSL refmean providing fairer updated comparators. The Figure 75 dynamic-basis stress rerun is a complementary stress test: it makes FC-distribution diagnostics more informative under stronger temporally smooth motion and tests whether DRB-MCICA can improve FC behavior without damaging activation preservation. If DRB variants do not beat Adaptive Direct Refine in paired subject-level summaries, they should be framed as useful diagnostics rather than new winners.

<!-- SOURCE_CONSOLIDATION_NOTE -->

## Post-integration source consolidation

On 2026-05-21T09:39:12, the former source result folders `Results/current` and
`Results/figure75_fc_stress` were consolidated into
`Results/integrated_final/source_consolidated`. Files already present in
`integrated_final` by identical SHA-256 content were removed as duplicates from
the old source folders; unique raw/intermediate files were moved into the
consolidated source tree. The old source folders were then removed, so the
integrated folder is now the single result root.

Consolidation manifest: `Results/integrated_final/source_consolidated/consolidation_manifest.json`.

<!-- SINGLE_REPORT_FINALIZATION -->

## Single-report finalization

On 2026-05-21T10:21:06, the former extended current report
from `Report/current` was merged into the final integrated report. The `Report`
folder is now intentionally reduced to one LaTeX file, one PDF, and one markdown
summary:

- `Report/MCICA_Step2_integrated_final_report.tex`
- `Report/MCICA_Step2_integrated_final_report.pdf`
- `Report/MCICA_Step2_integrated_results_summary.md`

Former report assets, old report variants, figures, logs, CSV/JSON summaries,
and LaTeX auxiliary files were moved to `Results/integrated_final/report_sources/legacy_Report_20260521_102106` for provenance.
