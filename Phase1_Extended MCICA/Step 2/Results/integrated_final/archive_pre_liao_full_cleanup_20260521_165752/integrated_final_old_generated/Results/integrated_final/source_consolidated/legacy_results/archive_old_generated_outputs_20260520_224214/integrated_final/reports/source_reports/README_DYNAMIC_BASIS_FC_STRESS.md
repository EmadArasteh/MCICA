# Dynamic-Basis Figure 75 FC Stress Test

## Commands used
- `Code/figure75_dynamic_basis.py --stage report --output-root Results/figure75_fc_stress/dynamic_basis_v1 --compile-pdf`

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
- `corrupted`: SSIM=0.6236, rhoC=0.1574, short-minus-long FC=0.0409, MAE/oracle=4.303
- `oracle_motion`: SSIM=0.9598, rhoC=0.6182, short-minus-long FC=0.0106, MAE/oracle=1.000
- `adaptive_direct_refine`: SSIM=0.6306, rhoC=0.1635, short-minus-long FC=0.0374, MAE/oracle=4.214
- `adaptive_hybrid`: SSIM=0.5865, rhoC=0.0978, short-minus-long FC=0.0791, MAE/oracle=4.370
- `fsl_refmean`: SSIM=0.8600, rhoC=0.3383, short-minus-long FC=-0.0004, MAE/oracle=2.216
- `direct_refine_v2_mi`: SSIM=0.6306, rhoC=0.1635, short-minus-long FC=0.0373, MAE/oracle=4.214
- `DRB_B64`: SSIM=0.7310, rhoC=0.2370, short-minus-long FC=0.0306, MAE/oracle=3.259
- `DRB_2pass_B64`: SSIM=0.7670, rhoC=0.2472, short-minus-long FC=0.0167, MAE/oracle=2.961
- `DRB_activation_aware_diagnostic`: SSIM=0.7312, rhoC=0.2285, short-minus-long FC=0.0284, MAE/oracle=3.258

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
