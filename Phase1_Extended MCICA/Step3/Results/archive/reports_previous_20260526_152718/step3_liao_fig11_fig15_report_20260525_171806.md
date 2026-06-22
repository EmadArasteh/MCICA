# MCICA Step3 Liao Fig. 11/Fig. 15 Validation Report

Results root: `/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250`

## Final Direct Answer Table

| Question | One-subject answer | Evidence |
| --- | --- | --- |
| Does LMS/PCA beat known-transform cubic in Fig. 11-style tests? | yes (1/1 cases) | Global MAE lower in 1/1; voxel majority in 1/1. |
| Does Baseline MCICA (Liao PCA/eigenbasis) beat known-transform cubic? | no (0/1 cases) | Global MAE lower in 0/1; voxel majority in 0/1. |
| Does MCICA improve MI like Liao Fig.15? | yes (delta mean MI=0.3226) | MI curves and summary. |
| Does improved MI agree with lower voxelwise MAE? | no | MAE-vs-MI comparison in Fig. 11 and Fig. 15 summaries. |
| Does performance survive harsher motion? | no (0/0 harsh rows) | Harshness motion cases. |
| Does performance survive multiple moved timepoints? | no (0/1 settings >50%) | multi_timepoint_motion_summary.csv. |
| Does performance survive corrupted references? | no (0/2 settings) | reference_corruption_robustness.csv. |

## Paper-Replicated Diagnostics: Fig. 11 and Fig. 15 Style Tests

### What Fig. 11 in Liao tested

Liao Fig. 11 artificially moved a real fMRI time point, used the original motionless image as gold standard, and compared voxelwise intensity differences after known-transform cubic interpolation and MCICA registration. This add-on repeats that diagnostic with explicit deployable and non-deployable labels.

### Our Fig. 11-style one-subject tests

**Fig. 11 signed example.** Signed voxel-index errors for main methods. Legend entries include MAE and mean signed error.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig11_signed_main_frame003_paper_like_012vox_1deg.png)

**Fig. 11 absolute example.** Absolute voxel-index errors for main methods. Legend entries include MAE, median absolute error, and percent voxels better than cubic.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig11_abs_main_frame003_paper_like_012vox_1deg.png)

**Fig. 11 MAE by motion.** Mean MAE by motion case. Known-transform cubic inverse is the interpolation comparator.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig11_mae_by_motion_case.png)

**Fig. 11 percent voxels better.** Percent of voxels where each method has lower absolute error than known-transform cubic inverse.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig11_percent_voxels_better_than_cubic.png)

**Fig. 11 boundary vs interior.** Boundary voxels are mask edge after one erosion union high-gradient voxels above the 85th percentile inside the mask.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig11_boundary_vs_interior_better_than_cubic.png)

### Does MCICA/PCA beat known-transform cubic?

Baseline MCICA (Liao PCA/eigenbasis) has lower global MAE than cubic in 0/1 finite Fig. 11-style rows, and has more than 50% voxels better than cubic in 0/1 rows.

### Does LMS/PCA show the basis can beat cubic?

LMS/PCA diagnostic (truth-used; not deployable) has lower global MAE than cubic in 1/1 finite Fig. 11-style rows, and has more than 50% voxels better than cubic in 1/1 rows. This tests basis span, not deployable estimation.

### Harsher situations

**Multi-timepoint MAE.** Mean MAE as the number of synthetically moved frames increases.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/multi_timepoint_mae_vs_num_moved_frames.png)

**Multi-timepoint percent better.** Percent of moved-frame cases lower than known-transform cubic inverse.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/multi_timepoint_percent_cases_better_than_cubic.png)

**Reference corruption.** Baseline MCICA (Liao PCA/eigenbasis) under increasing reference-frame corruption, with cubic inverse horizontal comparator.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/reference_corruption_mae_vs_n_corrupted_refs.png)

**Between-slice MAE.** Missing figure: `/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/between_slice_motion_mae_by_slice.png`

### Liao Fig. 15-style mutual information

**Fig. 15 baseline MI.** Mutual information with fixed reference frame before and after Baseline MCICA (Liao PCA/eigenbasis). Higher MI is interpreted as closer alignment to the fixed reference.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig15_baseline_mcica_liao_pca_mi_curve.png)

**Fig. 15 all-method MI.** Readable spaghetti plot for all available MI methods.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig15_all_methods_mi_spaghetti.png)

**Fig. 15 MI summary.** Delta mean MI relative to corrupted input.

![](/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_smoke_20260525_171250/figures/liao_fig15_mi_summary_bar.png)

### Selected Reference Frames

| subject | frame_idx | rank | principal_axis_discrepancy | mean_intensity | std_intensity |
| --- | --- | --- | --- | --- | --- |
| sub-xp101 | 73 | 1 | 0.0 | 795.4224853515625 | 184.2802734375 |
| sub-xp101 | 75 | 2 | 0.00838301343612383 | 797.3668823242188 | 184.623779296875 |
| sub-xp101 | 74 | 3 | 0.010044097350564546 | 795.9015502929688 | 185.5091552734375 |
| sub-xp101 | 72 | 4 | 0.011099971025768398 | 795.7363891601562 | 184.55612182617188 |
| sub-xp101 | 58 | 5 | 0.012025722551543985 | 795.352783203125 | 185.540283203125 |
| sub-xp101 | 120 | 6 | 0.013212503447570625 | 803.8971557617188 | 184.4419403076172 |
| sub-xp101 | 81 | 7 | 0.014039522341433967 | 797.5989379882812 | 184.74636840820312 |
| sub-xp101 | 71 | 8 | 0.014576700049735438 | 797.828125 | 184.0974578857422 |
| sub-xp101 | 94 | 9 | 0.015102551501331322 | 798.4231567382812 | 185.40969848632812 |
| sub-xp101 | 63 | 10 | 0.015504480539383077 | 796.4083862304688 | 185.11737060546875 |

### Average Intensity Difference Summary

| frame_label | motion_case | method_label | MAE | median_abs_error | percent_voxels_better_than_cubic |
| --- | --- | --- | --- | --- | --- |
| manual_frame_003 | paper_like_012vox_1deg | Moved image | 62.12602615356445 | 32.468658447265625 | 24.172262835770148 |
| manual_frame_003 | paper_like_012vox_1deg | Known-transform linear inverse | 39.409427642822266 | 22.677276611328125 | 25.432463447806867 |
| manual_frame_003 | paper_like_012vox_1deg | Known-transform cubic inverse | 25.94695472717285 | 14.255859375 | 0.0 |
| manual_frame_003 | paper_like_012vox_1deg | Known-transform quintic inverse | 23.892234802246094 | 12.961700439453125 | 65.56762155729345 |
| manual_frame_003 | paper_like_012vox_1deg | LMS/PCA diagnostic (truth-used; not deployable) | 22.444934844970703 | 14.102386474609375 | 51.85629887793267 |
| manual_frame_003 | paper_like_012vox_1deg | Baseline MCICA (Liao PCA/eigenbasis) | 49.84235763549805 | 28.8065185546875 | 22.76542842570554 |

### MI Summary

| method_label | mean_MI | median_MI | delta_mean_MI_vs_corrupted | percent_timepoints_MI_increased_vs_corrupted |
| --- | --- | --- | --- | --- |
| Corrupted input | 0.7146371199545725 | 0.7146371199545725 | 0.0 | 0.0 |
| Known-transform cubic inverse | 1.380824918583163 | 1.380824918583163 | 0.6661877986285905 | 100.0 |
| Baseline MCICA (Liao PCA/eigenbasis) | 1.0372632157344492 | 1.0372632157344492 | 0.3226260957798768 | 100.0 |

### Method Availability and Limitations

| method_label | available | reason | error_message |
| --- | --- | --- | --- |
| Moved image | True | computed |  |
| Known-transform linear inverse | True | computed |  |
| Known-transform cubic inverse | True | computed |  |
| Known-transform quintic inverse | True | computed |  |
| LMS/PCA diagnostic (truth-used; not deployable) | True | computed |  |
| Baseline MCICA (Liao PCA/eigenbasis) | True | computed |  |
| Baseline MCICA (legacy Step2 raw basis) | False | disabled in balanced run unless --run-extended-methods is set |  |
| Adaptive Static (Liao PCA/eigenbasis) | False | disabled in balanced run unless --run-extended-methods is set |  |
| Adaptive Direct Refine (Liao seed) | False | disabled in balanced run unless --run-extended-methods is set |  |
| Adaptive Hybrid (Liao seed) | False | disabled in balanced run unless --run-extended-methods is set |  |
| Flow MCICA (Liao PCA/eigenbasis) | False | disabled in balanced run unless --run-extended-methods is set |  |
| FSL MCFLIRT default | False | not run by this add-on unless an external FSL series wrapper is added |  |

```text
## Fig. 11 method availability
- baseline_mcica_legacy: disabled in balanced run unless --run-extended-methods is set

## Fig. 11 method availability
- adaptive_static_liao_pca: disabled in balanced run unless --run-extended-methods is set

## Fig. 11 method availability
- adaptive_direct_refine_liao_seed: disabled in balanced run unless --run-extended-methods is set

## Fig. 11 method availability
- adaptive_hybrid_liao_seed: disabled in balanced run unless --run-extended-methods is set

## Fig. 11 method availability
- flow_mcica_liao_pca: disabled in balanced run unless --run-extended-methods is set

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Between-slice
- Skipped by --skip-between-slice.
```

## Interpretation

LMS/PCA beating cubic means the basis span can reduce interpolation error under oracle weights. MCICA/PCA beating cubic means the deployable Infomax estimator recovered useful weights. If MI increases but MAE worsens, the objective may improve statistical alignment while not improving voxelwise truth fidelity. The conclusion is intentionally cautious and does not claim MCICA beats the known-transform interpolation comparator unless global MAE or voxelwise percentages support it.
