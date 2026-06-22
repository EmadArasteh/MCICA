# Dynamic-Basis Figure 75 FC Stress Test

## Commands used
- `Code/figure75_dynamic_basis.py --stage full-selected --output-root Results/figure75_fc_stress/dynamic_basis_v1 --subjects sub-xp101,sub-xp102,sub-xp103,sub-xp104,sub-xp105,sub-xp106,sub-xp107,sub-xp108,sub-xp109,sub-xp110 --motion-regimes moderate,high --n-timepoints 24 --enable-fsl --compile-pdf`

## Scripts changed
- `Code/figure75_dynamic_basis.py`
- `Code/mcica/methods/dynamic_recomputed_basis.py`
- `Code/tests/test_figure75_dynamic_basis.py`

## New methods added
- Dynamic Recomputed-Basis MCICA (`DRB-MCICA`)
- `DRB-MCICA-2pass`
- `DRB-MI-prefilter`
- `DRB activation-aware diagnostic, not deployable`
- Reference-adaptive direct/dynamic basis ablations

## Motion regimes
- Moderate: translations clipped to ±0.75 vox and rotations to ±3 deg.
- High: translations clipped to ±1.5 vox and rotations to ±4 deg.
- Both use deterministic AR(1)-smooth trajectories with rho=0.85.

## Reference conditions
- `K10_medoid_current`, `K20_medoid`, `K40_medoid`, `K_task_low`, `K_motion_low_task_low`, `K_subject_adaptive`.

## Hyperparameters tested
- Local basis sizes 64 and 128; 2-pass DRB; MI prefilter 128-to-32; K20 and task-low references.

## Main numerical results
- `corrupted`: SSIM=0.6185, rhoC=0.1591, short-minus-long FC=0.0426, MAE/oracle=4.328
- `oracle_motion`: SSIM=0.9595, rhoC=0.6228, short-minus-long FC=0.0081, MAE/oracle=1.000
- `adaptive_direct_refine`: SSIM=0.6256, rhoC=0.1651, short-minus-long FC=0.0393, MAE/oracle=4.240
- `adaptive_hybrid`: SSIM=0.5846, rhoC=0.0961, short-minus-long FC=0.0780, MAE/oracle=4.375
- `fsl_refmean`: SSIM=0.8586, rhoC=0.3430, short-minus-long FC=-0.0018, MAE/oracle=2.223
- `direct_refine_v2_mi`: SSIM=0.6257, rhoC=0.1651, short-minus-long FC=0.0393, MAE/oracle=4.240
- `DRB_B64`: SSIM=0.7277, rhoC=0.2399, short-minus-long FC=0.0320, MAE/oracle=3.274
- `DRB_2pass_B64`: SSIM=0.7647, rhoC=0.2519, short-minus-long FC=0.0174, MAE/oracle=2.971
- `DRB_activation_aware_diagnostic`: SSIM=0.7282, rhoC=0.2323, short-minus-long FC=0.0298, MAE/oracle=3.272

## Best presentation figure
- `fig75I_activation_fc_tradeoff.png` is the most compact activation-vs-FC trade-off view.

## Significance summary
- Paired comparisons vs corrupted are in `metrics/dynamic_basis_stats_vs_corrupted.csv` (72 rows).
- Paired comparisons vs Adaptive Direct Refine are in `metrics/dynamic_basis_stats_vs_direct_refine.csv` (72 rows).
- Selected/fallback methods: DRB_2pass_B64, DRB_activation_aware_diagnostic, DRB_B64.

## Limitations and next steps
- Voxel pairs are sampled to estimate FC distributions; subject-level paired summaries are the inferential unit.
- Activation-aware diagnostic methods use synthetic ground truth and are not deployable on real data.
- If DRB does not beat Adaptive Direct Refine under paired summaries, the strongest conclusion is that the stress test and reference ablation are more informative than the original mild-motion Figure 75.
