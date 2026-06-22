# MCICA Step 2 Integrated Final Provenance

Generated: 2026-05-21T08:48:54

## Folders inspected

- `Results/current`
- `Results/figure75_fc_stress/dynamic_basis_v1`
- `Report`
- `Code`

## Compatibility decision

- Directly poolable: `False`
- Reason: Results/current uses the original low-motion activation-aware benchmark; figure75_fc_stress/dynamic_basis_v1 uses moderate/high AR(1)-smooth stress motion and a different selected method set.
- Final policy: Retain current results for original benchmark conclusions and use Figure 75 stress outputs as a complementary FC stress test.

## Stress-test completion at integration time

- Subject/regime pairs: 20/20
- Metric rows: 180/180
- Missing subject/regime pairs: `[]`
- Slurm status: `{'job_id': '40782405', 'sacct': 'JobID|State|Elapsed|Timelimit|ExitCode\n40782405|COMPLETED|00:55:40|12:00:00|0:0\n40782405.batch|COMPLETED|00:55:40||0:0\n40782405.extern|COMPLETED|00:55:40||0:0'}`

## Generated outputs

- `Report/MCICA_Step2_integrated_results_summary.md`
- `Report/MCICA_Step2_integrated_final_report.tex`
- `Report/MCICA_Step2_integrated_final_report.pdf`
- `Results/integrated_final/INTEGRATION_PROVENANCE.md`
- `Results/integrated_final/integration_manifest.json`

## Integrated markdown/documentation sources

- `README_v2.md` -> `documentation/source_markdown/README_v2.md` (source provenance)
- `Modification and propmts_15 May.md` -> `documentation/source_markdown/Modification and propmts_15 May.md` (source provenance)
- `Code/README.md` -> `documentation/source_markdown/Code/README.md` (source provenance)
- `Report/implementation_audit.md` -> `documentation/source_markdown/Report/implementation_audit.md` (source provenance)
- `Report/current/implementation_audit.md` -> `documentation/source_markdown/Report/current/implementation_audit.md` (source provenance)
- `Results/current/IMPROVEMENTV6_AUDIT.md` -> `documentation/source_markdown/Results/current/IMPROVEMENTV6_AUDIT.md` (source provenance)
- `Results/current/metrics/expanded/improvement_v6_summary.md` -> `documentation/source_markdown/Results/current/metrics/expanded/improvement_v6_summary.md` (source summary superseded by integrated summary)
- `Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md` -> `documentation/source_markdown/Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md` (source summary superseded by integrated summary)

## Archived old generated outputs

- `Results/integrated_final` -> `Results/archive_old_generated_outputs_20260521_084844/integrated_final`

## Copied files

- `Report/MCICA_Step2_integrated_results_summary.md` -> `Backups/integrated_final_20260521_084844/Report/MCICA_Step2_integrated_results_summary.md` (pre-integration backup)
- `Report/MCICA_Step2_integrated_final_report.tex` -> `Backups/integrated_final_20260521_084844/Report/MCICA_Step2_integrated_final_report.tex` (pre-integration backup)
- `Report/MCICA_Step2_integrated_final_report.pdf` -> `Backups/integrated_final_20260521_084844/Report/MCICA_Step2_integrated_final_report.pdf` (pre-integration backup)
- `Code/integrate_final_results.py` -> `Backups/integrated_final_20260521_084844/Code/integrate_final_results.py` (pre-integration backup)
- `Results/current/metrics/activation_metric_diagnostics.csv` -> `Results/integrated_final/metrics/current_low_motion/activation_metric_diagnostics.csv` (current low-motion metrics)
- `Results/current/metrics/activation_metric_sanity_summary.json` -> `Results/integrated_final/metrics/current_low_motion/activation_metric_sanity_summary.json` (current low-motion metrics)
- `Results/current/metrics/activation_preservation_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/activation_preservation_summary.csv` (current low-motion metrics)
- `Results/current/metrics/adaptive_iterative_diagnostics_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/adaptive_iterative_diagnostics_summary.csv` (current low-motion metrics)
- `Results/current/metrics/basis_interpretability_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/basis_interpretability_summary.csv` (current low-motion metrics)
- `Results/current/metrics/case_metrics.csv` -> `Results/integrated_final/metrics/current_low_motion/case_metrics.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/adaptive_direct_v2_selection.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/adaptive_direct_v2_selection.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/adaptive_direct_v2_sweep.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/adaptive_direct_v2_sweep.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/adaptive_iterative_v2_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/adaptive_iterative_v2_summary.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/convergence_logs_summary_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/convergence_logs_summary_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/convergence_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/convergence_summary.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp101.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp101.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp102.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp102.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp103.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp103.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp104.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp104.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp105.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp105.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp106.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp106.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp107.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp107.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp108.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp108.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp109.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp109.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/cross_correlation_sub-xp110.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/cross_correlation_sub-xp110.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_binned_fc_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_binned_fc_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_all_subjects.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_all_subjects.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp101.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp101.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp102.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp102.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp103.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp103.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp104.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp104.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp105.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp105.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp106.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp106.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp107.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp107.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp108.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp108.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp109.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp109.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/distance_dependent_fc_sub-xp110.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/distance_dependent_fc_sub-xp110.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/expanded_comparisons_log.txt` -> `Results/integrated_final/metrics/current_low_motion/expanded/expanded_comparisons_log.txt` (current low-motion metrics)
- `Results/current/metrics/expanded/failure_flags_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/failure_flags_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp101.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp101.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp102.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp102.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp103.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp103.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp104.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp104.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp105.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp105.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp106.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp106.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp107.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp107.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp108.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp108.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp109.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp109.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_distribution_sub-xp110.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_distribution_sub-xp110.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fc_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fc_summary.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/fsl_commands_v6.txt` -> `Results/integrated_final/metrics/current_low_motion/expanded/fsl_commands_v6.txt` (current low-motion metrics)
- `Results/current/metrics/expanded/fsl_variant_summary_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/fsl_variant_summary_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/high_motion_stress_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/high_motion_stress_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/improvement_v6_summary.md` -> `Results/integrated_final/metrics/current_low_motion/expanded/improvement_v6_summary.md` (current low-motion metrics)
- `Results/current/metrics/expanded/mae_interpolation_floor_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mae_interpolation_floor_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mae_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mae_summary.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mae_vs_transformation.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mae_vs_transformation.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mean_absolute_displacement.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mean_absolute_displacement.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mean_pairwise_mi.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mean_pairwise_mi.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mean_pairwise_mi_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mean_pairwise_mi_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_by_subject_method.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_by_subject_method.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp101.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp101.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp102.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp102.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp103.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp103.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp104.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp104.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp105.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp105.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp106.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp106.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp107.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp107.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp108.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp108.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp109.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp109.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/mi_over_time_sub-xp110.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/mi_over_time_sub-xp110.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/motion_stratified_metrics.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/motion_stratified_metrics.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/motion_trace_residuals_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/motion_trace_residuals_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/multicriteria_ranking_table.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/multicriteria_ranking_table.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/multicriteria_ranking_table.tex` -> `Results/integrated_final/metrics/current_low_motion/expanded/multicriteria_ranking_table.tex` (current low-motion metrics)
- `Results/current/metrics/expanded/reference_count_sweep_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/reference_count_sweep_v6.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/subject_qc_measures.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/subject_qc_measures.csv` (current low-motion metrics)
- `Results/current/metrics/expanded/subject_qc_v6.csv` -> `Results/integrated_final/metrics/current_low_motion/expanded/subject_qc_v6.csv` (current low-motion metrics)
- `Results/current/metrics/fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/global_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/global_summary.csv` (current low-motion metrics)
- `Results/current/metrics/implementation_audit.csv` -> `Results/integrated_final/metrics/current_low_motion/implementation_audit.csv` (current low-motion metrics)
- `Results/current/metrics/oracle_ablation_summary.json` -> `Results/integrated_final/metrics/current_low_motion/oracle_ablation_summary.json` (current low-motion metrics)
- `Results/current/metrics/sub-xp101_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp101_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp101_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp101_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp102_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp102_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp102_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp102_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp103_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp103_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp103_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp103_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp104_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp104_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp104_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp104_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp105_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp105_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp105_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp105_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp106_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp106_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp106_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp106_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp107_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp107_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp107_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp107_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp108_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp108_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp108_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp108_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp109_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp109_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp109_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp109_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp110_fsl_regression_leakage_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp110_fsl_regression_leakage_summary.csv` (current low-motion metrics)
- `Results/current/metrics/sub-xp110_variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/sub-xp110_variance_scatter_summary.csv` (current low-motion metrics)
- `Results/current/metrics/variance_scatter_summary.csv` -> `Results/integrated_final/metrics/current_low_motion/variance_scatter_summary.csv` (current low-motion metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_distance_binned_fc.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_distance_binned_fc.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_fc_distribution_samples.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_fc_distribution_samples.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_hyperparameter_sweep_log.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_hyperparameter_sweep_log.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_method_metrics_by_subject.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_method_metrics_by_subject.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_selected_methods.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_selected_methods.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_stats_vs_corrupted.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_stats_vs_corrupted.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/dynamic_basis_stats_vs_direct_refine.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/dynamic_basis_stats_vs_direct_refine.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/full-selected_dynamic_basis_distance_binned_fc.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/full-selected_dynamic_basis_distance_binned_fc.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/full-selected_dynamic_basis_fc_distribution_samples.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/full-selected_dynamic_basis_fc_distribution_samples.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/full-selected_dynamic_basis_frame_metrics.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/full-selected_dynamic_basis_frame_metrics.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/full-selected_dynamic_basis_hyperparameter_sweep_log.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/full-selected_dynamic_basis_hyperparameter_sweep_log.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/full-selected_dynamic_basis_method_metrics_by_subject.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/full-selected_dynamic_basis_method_metrics_by_subject.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/pilot_dynamic_basis_distance_binned_fc.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/pilot_dynamic_basis_distance_binned_fc.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/pilot_dynamic_basis_fc_distribution_samples.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/pilot_dynamic_basis_fc_distribution_samples.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/pilot_dynamic_basis_frame_metrics.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/pilot_dynamic_basis_frame_metrics.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/pilot_dynamic_basis_hyperparameter_sweep_log.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/pilot_dynamic_basis_hyperparameter_sweep_log.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/pilot_dynamic_basis_method_metrics_by_subject.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/pilot_dynamic_basis_method_metrics_by_subject.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/reference_condition_ablation.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/reference_condition_ablation.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/smoke_dynamic_basis_distance_binned_fc.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/smoke_dynamic_basis_distance_binned_fc.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/smoke_dynamic_basis_fc_distribution_samples.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/smoke_dynamic_basis_fc_distribution_samples.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/smoke_dynamic_basis_frame_metrics.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/smoke_dynamic_basis_frame_metrics.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/smoke_dynamic_basis_hyperparameter_sweep_log.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/smoke_dynamic_basis_hyperparameter_sweep_log.csv` (Figure 75 stress metrics)
- `Results/figure75_fc_stress/dynamic_basis_v1/metrics/smoke_dynamic_basis_method_metrics_by_subject.csv` -> `Results/integrated_final/metrics/figure75_fc_stress/smoke_dynamic_basis_method_metrics_by_subject.csv` (Figure 75 stress metrics)
- `Results/current/configs/config_resolved.json` -> `Results/integrated_final/configs/current/config_resolved.json` (current configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_183218.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_183218.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_183757.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_183757.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_184307.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_184307.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_184528.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_184528.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_185643.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_185643.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_185739.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_185739.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260519_200641.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260519_200641.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260520_221312.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260520_221312.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260520_222058.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260520_222058.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_20260520_222428.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_20260520_222428.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/figure75_dynamic_basis_config_latest.json` -> `Results/integrated_final/configs/figure75_fc_stress/figure75_dynamic_basis_config_latest.json` (stress configs)
- `Results/figure75_fc_stress/dynamic_basis_v1/configs/selected_methods.json` -> `Results/integrated_final/configs/figure75_fc_stress/selected_methods.json` (stress configs)
- `Report/MCICA_Step2_integrated_final_report.pdf` -> `Results/integrated_final/reports/legacy_report_outputs/Report/MCICA_Step2_integrated_final_report.pdf` (legacy/generated report outputs)
- `Report/MCICA_Step2_integrated_final_report.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/MCICA_Step2_integrated_final_report.tex` (legacy/generated report outputs)
- `Report/MCICA_Step2_integrated_results_summary.md` -> `Results/integrated_final/reports/legacy_report_outputs/Report/MCICA_Step2_integrated_results_summary.md` (legacy/generated report outputs)
- `Report/activation_metric_diagnostics.csv` -> `Results/integrated_final/reports/legacy_report_outputs/Report/activation_metric_diagnostics.csv` (legacy/generated report outputs)
- `Report/activation_metric_sanity_summary.json` -> `Results/integrated_final/reports/legacy_report_outputs/Report/activation_metric_sanity_summary.json` (legacy/generated report outputs)
- `Report/current/activation_metric_diagnostics.csv` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/activation_metric_diagnostics.csv` (legacy/generated report outputs)
- `Report/current/activation_metric_sanity_summary.json` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/activation_metric_sanity_summary.json` (legacy/generated report outputs)
- `Report/current/expanded_comparisons_log.txt` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/expanded_comparisons_log.txt` (legacy/generated report outputs)
- `Report/current/figure_manifest.txt` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/figure_manifest.txt` (legacy/generated report outputs)
- `Report/current/implementation_audit.md` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/implementation_audit.md` (legacy/generated report outputs)
- `Report/current/mcica_multisubject_v2_report.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/mcica_multisubject_v2_report.tex` (legacy/generated report outputs)
- `Report/current/mcica_multisubject_v2_report_20260517_222557.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/mcica_multisubject_v2_report_20260517_222557.tex` (legacy/generated report outputs)
- `Report/current/mcica_multisubject_v2_summary.json` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/mcica_multisubject_v2_summary.json` (legacy/generated report outputs)
- `Report/current/multicriteria_ranking_table.csv` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/multicriteria_ranking_table.csv` (legacy/generated report outputs)
- `Report/current/multicriteria_ranking_table.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/current/multicriteria_ranking_table.tex` (legacy/generated report outputs)
- `Report/expanded_comparisons_log.txt` -> `Results/integrated_final/reports/legacy_report_outputs/Report/expanded_comparisons_log.txt` (legacy/generated report outputs)
- `Report/figure_manifest.txt` -> `Results/integrated_final/reports/legacy_report_outputs/Report/figure_manifest.txt` (legacy/generated report outputs)
- `Report/implementation_audit.md` -> `Results/integrated_final/reports/legacy_report_outputs/Report/implementation_audit.md` (legacy/generated report outputs)
- `Report/mcica_multisubject_v2_report.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/mcica_multisubject_v2_report.tex` (legacy/generated report outputs)
- `Report/mcica_multisubject_v2_report_20260517_221534.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/mcica_multisubject_v2_report_20260517_221534.tex` (legacy/generated report outputs)
- `Report/mcica_multisubject_v2_report_20260517_222557.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/mcica_multisubject_v2_report_20260517_222557.tex` (legacy/generated report outputs)
- `Report/mcica_multisubject_v2_summary.json` -> `Results/integrated_final/reports/legacy_report_outputs/Report/mcica_multisubject_v2_summary.json` (legacy/generated report outputs)
- `Report/multicriteria_ranking_table.csv` -> `Results/integrated_final/reports/legacy_report_outputs/Report/multicriteria_ranking_table.csv` (legacy/generated report outputs)
- `Report/multicriteria_ranking_table.tex` -> `Results/integrated_final/reports/legacy_report_outputs/Report/multicriteria_ranking_table.tex` (legacy/generated report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report.pdf` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report.pdf` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report.tex` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260519_185512.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260519_185512.tex` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260519_185644.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260519_185644.tex` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260519_185740.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260519_185740.tex` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260520_221318.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260520_221318.tex` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260520_222102.pdf` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260520_222102.pdf` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260520_222102.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260520_222102.tex` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260520_231921.pdf` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260520_231921.pdf` (legacy stress report outputs)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report_20260520_231921.tex` -> `Results/integrated_final/reports/legacy_report_outputs/figure75_dynamic_basis_report/figure75_dynamic_basis_report_20260520_231921.tex` (legacy stress report outputs)
- `Results/current/IMPROVEMENTV6_AUDIT.md` -> `Results/integrated_final/reports/source_reports/IMPROVEMENTV6_AUDIT.md` (current V6 audit)
- `Results/current/mcica_multisubject_v2_report.pdf` -> `Results/integrated_final/reports/source_reports/current_mcica_multisubject_v2_report.pdf` (source current PDF)
- `Report/mcica_multisubject_v2_report.tex` -> `Results/integrated_final/reports/source_reports/current_mcica_multisubject_v2_report.tex` (source current LaTeX)
- `Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md` -> `Results/integrated_final/reports/source_reports/README_DYNAMIC_BASIS_FC_STRESS.md` (source stress README)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report.pdf` -> `Results/integrated_final/reports/source_reports/figure75_dynamic_basis_report.pdf` (source stress PDF)
- `Results/figure75_fc_stress/dynamic_basis_v1/report/figure75_dynamic_basis_report.tex` -> `Results/integrated_final/reports/source_reports/figure75_dynamic_basis_report.tex` (source stress LaTeX)
- `README_v2.md` -> `Results/integrated_final/documentation/source_markdown/README_v2.md` (source markdown provenance)
- `Modification and propmts_15 May.md` -> `Results/integrated_final/documentation/source_markdown/Modification and propmts_15 May.md` (source markdown provenance)
- `Code/README.md` -> `Results/integrated_final/documentation/source_markdown/Code/README.md` (source markdown provenance)
- `Report/implementation_audit.md` -> `Results/integrated_final/documentation/source_markdown/Report/implementation_audit.md` (source markdown provenance)
- `Report/current/implementation_audit.md` -> `Results/integrated_final/documentation/source_markdown/Report/current/implementation_audit.md` (source markdown provenance)
- `Results/current/IMPROVEMENTV6_AUDIT.md` -> `Results/integrated_final/documentation/source_markdown/Results/current/IMPROVEMENTV6_AUDIT.md` (source markdown provenance)
- `Results/current/metrics/expanded/improvement_v6_summary.md` -> `Results/integrated_final/documentation/source_markdown/Results/current/metrics/expanded/improvement_v6_summary.md` (source markdown provenance)
- `Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md` -> `Results/integrated_final/documentation/source_markdown/Results/figure75_fc_stress/dynamic_basis_v1/README_DYNAMIC_BASIS_FC_STRESS.md` (source markdown provenance)
- `Results/current/figures/report_summary/motion_ssim_summary.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/motion_ssim_summary.png` (selected current figure)
- `Results/current/figures/report_summary/activation_map_corr_summary.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/activation_map_corr_summary.png` (selected current figure)
- `Results/current/figures/report_summary/activation_beta_attenuation_summary.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/activation_beta_attenuation_summary.png` (selected current figure)
- `Results/current/figures/report_summary/activation_washing_scatter.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/activation_washing_scatter.png` (selected current figure)
- `Results/current/figures/report_summary/motion_activation_tradeoff_scatter.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/motion_activation_tradeoff_scatter.png` (selected current figure)
- `Results/current/figures/report_summary/subject_method_ssim_heatmap_v2.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/subject_method_ssim_heatmap_v2.png` (selected current figure)
- `Results/current/figures/report_summary/subject_method_activation_corr_heatmap_v2.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/subject_method_activation_corr_heatmap_v2.png` (selected current figure)
- `Results/current/figures/report_summary/subject_method_beta_attenuation_heatmap_v2.png` -> `Results/integrated_final/figures/current_low_motion/report_summary/subject_method_beta_attenuation_heatmap_v2.png` (selected current figure)
- `Results/current/figures/expanded/fig_multicriteria_ranking.png` -> `Results/integrated_final/figures/current_low_motion/expanded/fig_multicriteria_ranking.png` (selected current figure)
- `Results/current/figures/expanded/fig_pareto_ssim_runtime.png` -> `Results/integrated_final/figures/current_low_motion/expanded/fig_pareto_ssim_runtime.png` (selected current figure)
- `Results/current/figures/expanded/fig_pareto_rhoC_runtime.png` -> `Results/integrated_final/figures/current_low_motion/expanded/fig_pareto_rhoC_runtime.png` (selected current figure)
- `Results/current/figures/expanded/mi_over_time_mean_sem.png` -> `Results/integrated_final/figures/current_low_motion/expanded/mi_over_time_mean_sem.png` (selected current figure)
- `Results/current/figures/expanded/mean_pairwise_mi_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/mean_pairwise_mi_v6.png` (selected current figure)
- `Results/current/figures/expanded/motion_trace_sub-xp101_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/motion_trace_sub-xp101_v6.png` (selected current figure)
- `Results/current/figures/expanded/mae_vs_interpolation_floor_scatter_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/mae_vs_interpolation_floor_scatter_v6.png` (selected current figure)
- `Results/current/figures/expanded/mae_ratio_to_oracle_floor_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/mae_ratio_to_oracle_floor_v6.png` (selected current figure)
- `Results/current/figures/expanded/distance_binned_fc_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/distance_binned_fc_v6.png` (selected current figure)
- `Results/current/figures/expanded/subject_qc_violins_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/subject_qc_violins_v6.png` (selected current figure)
- `Results/current/figures/expanded/objective_failure_flags_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/objective_failure_flags_v6.png` (selected current figure)
- `Results/current/figures/expanded/reference_count_sweep_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/reference_count_sweep_v6.png` (selected current figure)
- `Results/current/figures/expanded/adaptive_direct_v2_tradeoff.png` -> `Results/integrated_final/figures/current_low_motion/expanded/adaptive_direct_v2_tradeoff.png` (selected current figure)
- `Results/current/figures/expanded/adaptive_direct_v2_beta_maps.png` -> `Results/integrated_final/figures/current_low_motion/expanded/adaptive_direct_v2_beta_maps.png` (selected current figure)
- `Results/current/figures/expanded/high_motion_stress_v6.png` -> `Results/integrated_final/figures/current_low_motion/expanded/high_motion_stress_v6.png` (selected current figure)
- `Results/current/figures/expanded/fig_fc_group_level.png` -> `Results/integrated_final/figures/current_low_motion/expanded/fig_fc_group_level.png` (selected current figure)
- `Results/current/figures/expanded/fig_fc_summary_bars.png` -> `Results/integrated_final/figures/current_low_motion/expanded/fig_fc_summary_bars.png` (selected current figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75F_dynamic_basis_fc_distribution.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75F_dynamic_basis_fc_distribution.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75F_by_regime_fc_distribution.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75F_by_regime_fc_distribution.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75F_representative_subject_fc_distribution.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75F_representative_subject_fc_distribution.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75G_dynamic_basis_group_fc_kde.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75G_dynamic_basis_group_fc_kde.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75H_dynamic_basis_distance_binned_fc.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75H_dynamic_basis_distance_binned_fc.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75I_activation_fc_tradeoff.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75I_activation_fc_tradeoff.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75J_dynamic_basis_interpolation_floor_ratio.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75J_dynamic_basis_interpolation_floor_ratio.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75K_reference_condition_ablation.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75K_reference_condition_ablation.png` (selected stress figure)
- `Results/figure75_fc_stress/dynamic_basis_v1/figures/fig75L_dynamic_basis_weight_diagnostics.png` -> `Results/integrated_final/figures/figure75_fc_stress/fig75L_dynamic_basis_weight_diagnostics.png` (selected stress figure)
- `Code/run_benchmark_v2.py` -> `Results/integrated_final/code_snapshot/Code/run_benchmark_v2.py` (code snapshot for reproducibility)
- `Code/improvement_v6.py` -> `Results/integrated_final/code_snapshot/Code/improvement_v6.py` (code snapshot for reproducibility)
- `Code/figure75_dynamic_basis.py` -> `Results/integrated_final/code_snapshot/Code/figure75_dynamic_basis.py` (code snapshot for reproducibility)
- `Code/expanded_comparisons.py` -> `Results/integrated_final/code_snapshot/Code/expanded_comparisons.py` (code snapshot for reproducibility)
- `Code/mcica/methods/baseline_mcica.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/baseline_mcica.py` (code snapshot for reproducibility)
- `Code/mcica/methods/adaptive_basis_mcica.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/adaptive_basis_mcica.py` (code snapshot for reproducibility)
- `Code/mcica/methods/adaptive_iterative_mcica.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/adaptive_iterative_mcica.py` (code snapshot for reproducibility)
- `Code/mcica/methods/direct_theta_refine.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/direct_theta_refine.py` (code snapshot for reproducibility)
- `Code/mcica/methods/dynamic_recomputed_basis.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/dynamic_recomputed_basis.py` (code snapshot for reproducibility)
- `Code/mcica/methods/amortized_mcica.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/amortized_mcica.py` (code snapshot for reproducibility)
- `Code/mcica/methods/flow_mcica.py` -> `Results/integrated_final/code_snapshot/Code/mcica/methods/flow_mcica.py` (code snapshot for reproducibility)
- `Code/mcica/fsl_integration.py` -> `Results/integrated_final/code_snapshot/Code/mcica/fsl_integration.py` (code snapshot for reproducibility)
- `Code/tests/test_improvement_v6_metrics.py` -> `Results/integrated_final/code_snapshot/Code/tests/test_improvement_v6_metrics.py` (code snapshot for reproducibility)
- `Code/tests/test_figure75_dynamic_basis.py` -> `Results/integrated_final/code_snapshot/Code/tests/test_figure75_dynamic_basis.py` (code snapshot for reproducibility)
- `Report/MCICA_Step2_integrated_results_summary.md` -> `Results/integrated_final/report/MCICA_Step2_integrated_results_summary.md` (generated integrated markdown)
- `Report/MCICA_Step2_integrated_final_report.tex` -> `Results/integrated_final/report/MCICA_Step2_integrated_final_report.tex` (generated integrated LaTeX)
- `Report/MCICA_Step2_integrated_final_report.pdf` -> `Results/integrated_final/report/MCICA_Step2_integrated_final_report.pdf` (generated integrated PDF)

## Symlinked raw/intermediate directories

- `Results/current/activation_ground_truth` -> `Results/integrated_final/raw_links/current_low_motion/activation_ground_truth` (raw/current symlink)
- `Results/current/corrected_outputs` -> `Results/integrated_final/raw_links/current_low_motion/corrected_outputs` (raw/current symlink)
- `Results/current/masks` -> `Results/integrated_final/raw_links/current_low_motion/masks` (raw/current symlink)
- `Results/current/references` -> `Results/integrated_final/raw_links/current_low_motion/references` (raw/current symlink)
- `Results/figure75_fc_stress/dynamic_basis_v1/activation_ground_truth` -> `Results/integrated_final/raw_links/figure75_fc_stress/activation_ground_truth` (raw/stress symlink)
- `Results/figure75_fc_stress/dynamic_basis_v1/corrected_outputs` -> `Results/integrated_final/raw_links/figure75_fc_stress/corrected_outputs` (raw/stress symlink)
- `Results/figure75_fc_stress/dynamic_basis_v1/references` -> `Results/integrated_final/raw_links/figure75_fc_stress/references` (raw/stress symlink)
- `Results/figure75_fc_stress/dynamic_basis_v1/logs` -> `Results/integrated_final/raw_links/figure75_fc_stress/logs` (raw/stress symlink)

## Assumptions and unresolved issues

- FSL refmean/refmean+sinc are treated as fairer FSL comparators than historical default FSL.
- Activation-aware diagnostic methods are synthetic-only and not deployable.
- FC distribution evidence is interpreted with subject-level paired summaries, not voxel-pair-level independence.
- No raw/intermediate data were deleted; large source directories are referenced by symlink.

## Post-integration source consolidation

- Timestamp: 2026-05-21T09:39:12
- Destination: `Results/integrated_final/source_consolidated`
- Raw symlinks removed: [{'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/current_low_motion/activation_ground_truth', 'target': '/scratch/earasteh/MCICA/Step 2/Results/current/activation_ground_truth'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/current_low_motion/corrected_outputs', 'target': '/scratch/earasteh/MCICA/Step 2/Results/current/corrected_outputs'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/current_low_motion/masks', 'target': '/scratch/earasteh/MCICA/Step 2/Results/current/masks'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/current_low_motion/references', 'target': '/scratch/earasteh/MCICA/Step 2/Results/current/references'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/figure75_fc_stress/activation_ground_truth', 'target': '/scratch/earasteh/MCICA/Step 2/Results/figure75_fc_stress/dynamic_basis_v1/activation_ground_truth'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/figure75_fc_stress/corrected_outputs', 'target': '/scratch/earasteh/MCICA/Step 2/Results/figure75_fc_stress/dynamic_basis_v1/corrected_outputs'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/figure75_fc_stress/logs', 'target': '/scratch/earasteh/MCICA/Step 2/Results/figure75_fc_stress/dynamic_basis_v1/logs'}, {'action': 'remove_symlink', 'source': 'Results/integrated_final/raw_links/figure75_fc_stress/references', 'target': '/scratch/earasteh/MCICA/Step 2/Results/figure75_fc_stress/dynamic_basis_v1/references'}]
- Former source folders removed: `{'Results/current': True, 'Results/figure75_fc_stress': True}`
- Manifest: `Results/integrated_final/source_consolidated/consolidation_manifest.json`

### Source folder actions

- `Results/current` -> `Results/integrated_final/source_consolidated/current`
  - source files: 1315
  - moved unique files: 757
  - duplicate files removed: 558
  - source root removed: True
- `Results/figure75_fc_stress` -> `Results/integrated_final/source_consolidated/figure75_fc_stress`
  - source files: 1174
  - moved unique files: 811
  - duplicate files removed: 363
  - source root removed: True

## Legacy Results folder consolidation

- Timestamp: 2026-05-21T09:40:40
- Destination: `Results/integrated_final/source_consolidated/legacy_results`
- Manifest: `Results/integrated_final/source_consolidated/legacy_results_consolidation_manifest.json`
- `Results/archive_old_generated_outputs_20260520_224214` -> `Results/integrated_final/source_consolidated/legacy_results/archive_old_generated_outputs_20260520_224214`; moved unique=21; duplicates removed=177; removed=True
- `Results/archive_old_generated_outputs_20260520_232001` -> `Results/integrated_final/source_consolidated/legacy_results/archive_old_generated_outputs_20260520_232001`; moved unique=5; duplicates removed=194; removed=True
- `Results/archive_old_generated_outputs_20260521_084844` -> `Results/integrated_final/source_consolidated/legacy_results/archive_old_generated_outputs_20260521_084844`; moved unique=2; duplicates removed=197; removed=True
- `Results/logs` -> `Results/integrated_final/source_consolidated/legacy_results/logs`; moved unique=15; duplicates removed=2; removed=True

### Broken legacy raw symlinks removed

- Removed 24 obsolete symlinks from archived integrated snapshots after source-folder consolidation.
## Final Report Figure 75--81 Cleanup (2026-05-21T13:50:12)

- Edited `Report/MCICA_Step2_integrated_final_report.tex` to remove the former low-motion expanded comparison figure blocks numbered 75--81.
- Inserted `\setcounter{figure}{81}` after the deletion point so later figures do not reuse numbers 75--81.
- Added `Supplementary technical method settings` with code-derived hyperparameters for baseline MCICA, amortized variants, flow, adaptive static/iterative/direct/hybrid, FSL MCFLIRT, stress data generation, and DRB variants.
- Recompiled `Report/MCICA_Step2_integrated_final_report.pdf` successfully after the edit.
