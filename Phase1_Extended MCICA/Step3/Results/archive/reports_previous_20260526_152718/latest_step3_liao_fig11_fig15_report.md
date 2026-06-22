# MCICA Step3 Liao Fig. 11/Fig. 15 Validation Report

Results root: `/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906`

## Final Direct Answer Table

| Question | One-subject answer | Evidence |
| --- | --- | --- |
| Does LMS/PCA beat known-transform cubic in Fig. 11-style tests? | yes (6/42 cases) | Global MAE lower in 6/42; voxel majority in 6/42. |
| Does Baseline MCICA (Liao PCA/eigenbasis) beat known-transform cubic? | no (0/42 cases) | Global MAE lower in 0/42; voxel majority in 0/42. |
| Does MCICA improve MI like Liao Fig.15? | yes (delta mean MI=0.4219) | MI curves and summary. |
| Does improved MI agree with lower voxelwise MAE? | no | MAE-vs-MI comparison in Fig. 11 and Fig. 15 summaries. |
| Does performance survive harsher motion? | no (0/18 harsh rows) | Harshness motion cases. |
| Does performance survive multiple moved timepoints? | no (0/8 settings >50%) | multi_timepoint_motion_summary.csv. |
| Does performance survive corrupted references? | no (0/8 settings) | reference_corruption_robustness.csv. |

## Paper-Replicated Diagnostics: Fig. 11 and Fig. 15 Style Tests

### What Fig. 11 in Liao tested

Liao Fig. 11 artificially moved a real fMRI time point, used the original motionless image as gold standard, and compared voxelwise intensity differences after known-transform cubic interpolation and MCICA registration. This add-on repeats that diagnostic with explicit deployable and non-deployable labels.

### Our Fig. 11-style one-subject tests

**Fig. 11 signed example.** Signed voxel-index errors for main methods. Legend entries include MAE and mean signed error.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_signed_main_frame003_harsh_075vox_4deg.png)

**Fig. 11 absolute example.** Absolute voxel-index errors for main methods. Legend entries include MAE, median absolute error, and percent voxels better than cubic.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_abs_main_frame003_harsh_075vox_4deg.png)

**Fig. 11 MAE by motion.** Mean MAE by motion case. Known-transform cubic inverse is the interpolation comparator.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_mae_by_motion_case.png)

**Fig. 11 percent voxels better.** Percent of voxels where each method has lower absolute error than known-transform cubic inverse.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_percent_voxels_better_than_cubic.png)

**Fig. 11 boundary vs interior.** Boundary voxels are mask edge after one erosion union high-gradient voxels above the 85th percentile inside the mask.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig11_boundary_vs_interior_better_than_cubic.png)

### Does MCICA/PCA beat known-transform cubic?

Baseline MCICA (Liao PCA/eigenbasis) has lower global MAE than cubic in 0/42 finite Fig. 11-style rows, and has more than 50% voxels better than cubic in 0/42 rows.

### Does LMS/PCA show the basis can beat cubic?

LMS/PCA diagnostic (truth-used; not deployable) has lower global MAE than cubic in 6/42 finite Fig. 11-style rows, and has more than 50% voxels better than cubic in 6/42 rows. This tests basis span, not deployable estimation.

### Harsher situations

**Multi-timepoint MAE.** Mean MAE as the number of synthetically moved frames increases.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/multi_timepoint_mae_vs_num_moved_frames.png)

**Multi-timepoint percent better.** Percent of moved-frame cases lower than known-transform cubic inverse.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/multi_timepoint_percent_cases_better_than_cubic.png)

**Reference corruption.** Baseline MCICA (Liao PCA/eigenbasis) under increasing reference-frame corruption, with cubic inverse horizontal comparator.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/reference_corruption_mae_vs_n_corrupted_refs.png)

**Between-slice MAE.** Slice-wise MAE under slice-dependent motion.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/between_slice_motion_mae_by_slice.png)

### Liao Fig. 15-style mutual information

**Fig. 15 baseline MI.** Mutual information with fixed reference frame before and after Baseline MCICA (Liao PCA/eigenbasis). Higher MI is interpreted as closer alignment to the fixed reference.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig15_baseline_mcica_liao_pca_mi_curve.png)

**Fig. 15 all-method MI.** Readable spaghetti plot for all available MI methods.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig15_all_methods_mi_spaghetti.png)

**Fig. 15 MI summary.** Delta mean MI relative to corrupted input.

![](/scratch/earasteh/MCICA/Step3/Results/liao_integrated_one_subject_41404860_20260525_232906/figures/liao_fig15_mi_summary_bar.png)

### Selected Reference Frames

| subject | frame_idx | rank | principal_axis_discrepancy | mean_intensity | std_intensity |
| --- | --- | --- | --- | --- | --- |
| sub-xp101 | 73 | 1 | 0.0 | 795.4224853515625 | 184.2802734375 |
| sub-xp101 | 75 | 2 | 0.008383013436123365 | 797.3668823242188 | 184.623779296875 |
| sub-xp101 | 74 | 3 | 0.010044097350566331 | 795.9015502929688 | 185.5091552734375 |
| sub-xp101 | 72 | 4 | 0.011099971025769333 | 795.7363891601562 | 184.55612182617188 |
| sub-xp101 | 58 | 5 | 0.012025722551542524 | 795.352783203125 | 185.540283203125 |
| sub-xp101 | 120 | 6 | 0.013212503447570589 | 803.8971557617188 | 184.4419403076172 |
| sub-xp101 | 81 | 7 | 0.014039522341434046 | 797.5989379882812 | 184.74636840820312 |
| sub-xp101 | 71 | 8 | 0.014576700049734524 | 797.828125 | 184.0974578857422 |
| sub-xp101 | 94 | 9 | 0.015102551501330044 | 798.4231567382812 | 185.40969848632812 |
| sub-xp101 | 63 | 10 | 0.015504480539382155 | 796.4083862304688 | 185.11737060546875 |

### Average Intensity Difference Summary

| frame_label | motion_case | method_label | MAE | median_abs_error | percent_voxels_better_than_cubic |
| --- | --- | --- | --- | --- | --- |
| manual_frame_003 | paper_like_012vox_1deg | Moved image | 62.12602615356445 | 32.468658447265625 | 24.172262835770148 |
| manual_frame_003 | paper_like_012vox_1deg | Known-transform linear inverse | 39.409427642822266 | 22.677276611328125 | 25.432463447806867 |
| manual_frame_003 | paper_like_012vox_1deg | Known-transform cubic inverse | 25.94695472717285 | 14.255859375 | 0.0 |
| manual_frame_003 | paper_like_012vox_1deg | Known-transform quintic inverse | 23.892234802246094 | 12.961700439453125 | 65.56762155729345 |
| manual_frame_003 | paper_like_012vox_1deg | LMS/PCA diagnostic (truth-used; not deployable) | 22.444934844970703 | 14.102386474609375 | 51.85629887793267 |
| manual_frame_003 | paper_like_012vox_1deg | Baseline MCICA (Liao PCA/eigenbasis) | 50.53219985961914 | 29.145416259765625 | 22.68998639918395 |
| manual_frame_003 | paper_like_012vox_1deg | Baseline MCICA (legacy Step2 raw basis) | 48.155887603759766 | 25.933258056640625 | 29.10043352601156 |
| manual_frame_003 | paper_like_012vox_1deg | Adaptive Static (Liao PCA/eigenbasis) | 48.676849365234375 | 28.001068115234375 | 23.32008670520231 |
| manual_frame_003 | paper_like_012vox_1deg | Adaptive Direct Refine (Liao seed) | 32.678531646728516 | 18.6466064453125 | 36.4767511050663 |
| manual_frame_003 | paper_like_012vox_1deg | Adaptive Hybrid (Liao seed) | 32.60881042480469 | 18.768157958984375 | 36.332242434546075 |
| manual_frame_003 | paper_like_012vox_1deg | Flow MCICA (Liao PCA/eigenbasis) | 65.95709228515625 | 36.98382568359375 | 20.606298877932677 |
| manual_frame_003 | moderate_025vox_2deg | Moved image | 104.76016998291016 | 57.097381591796875 | 15.363609316558993 |
| manual_frame_003 | moderate_025vox_2deg | Known-transform linear inverse | 38.967247009277344 | 21.948516845703125 | 24.623852431145867 |
| manual_frame_003 | moderate_025vox_2deg | Known-transform cubic inverse | 25.738265991210938 | 13.464263916015625 | 0.0 |
| manual_frame_003 | moderate_025vox_2deg | Known-transform quintic inverse | 23.8749942779541 | 12.315185546875 | 64.2734189051343 |
| manual_frame_003 | moderate_025vox_2deg | LMS/PCA diagnostic (truth-used; not deployable) | 25.98094367980957 | 16.720916748046875 | 41.60362121727304 |
| manual_frame_003 | moderate_025vox_2deg | Baseline MCICA (Liao PCA/eigenbasis) | 53.0111198425293 | 30.525390625 | 21.96213022781367 |
| manual_frame_003 | moderate_025vox_2deg | Baseline MCICA (legacy Step2 raw basis) | 57.26094055175781 | 29.58074951171875 | 25.29858041482489 |
| manual_frame_003 | moderate_025vox_2deg | Adaptive Static (Liao PCA/eigenbasis) | 54.484596252441406 | 31.270263671875 | 21.50947806868412 |
| manual_frame_003 | moderate_025vox_2deg | Adaptive Direct Refine (Liao seed) | 30.90389060974121 | 17.21551513671875 | 37.05584835090106 |
| manual_frame_003 | moderate_025vox_2deg | Adaptive Hybrid (Liao seed) | 29.918251037597656 | 16.6002197265625 | 38.22573104386263 |
| manual_frame_003 | moderate_025vox_2deg | Flow MCICA (Liao PCA/eigenbasis) | 102.53167724609375 | 55.43316650390625 | 15.565496429785789 |
| manual_frame_003 | strong_050vox_3deg | Moved image | 135.1836395263672 | 73.43502807617188 | 12.602006120367221 |
| manual_frame_003 | strong_050vox_3deg | Known-transform linear inverse | 39.51570510864258 | 22.3817138671875 | 25.18913634818089 |
| manual_frame_003 | strong_050vox_3deg | Known-transform cubic inverse | 26.585010528564453 | 13.8802490234375 | 0.0 |
| manual_frame_003 | strong_050vox_3deg | Known-transform quintic inverse | 24.783784866333008 | 12.662567138671875 | 64.6261900714043 |
| manual_frame_003 | strong_050vox_3deg | LMS/PCA diagnostic (truth-used; not deployable) | 66.41738891601562 | 39.95355224609375 | 20.566984019041143 |
| manual_frame_003 | strong_050vox_3deg | Baseline MCICA (Liao PCA/eigenbasis) | 56.35314178466797 | 31.920440673828125 | 22.241584495069706 |
| manual_frame_003 | strong_050vox_3deg | Baseline MCICA (legacy Step2 raw basis) | 86.04761505126953 | 48.537322998046875 | 17.30916354981299 |
| manual_frame_003 | strong_050vox_3deg | Adaptive Static (Liao PCA/eigenbasis) | 56.96491241455078 | 32.420074462890625 | 21.81230873852431 |

### MI Summary

| method_label | mean_MI | median_MI | delta_mean_MI_vs_corrupted | percent_timepoints_MI_increased_vs_corrupted |
| --- | --- | --- | --- | --- |
| Corrupted input | 0.6215725387544144 | 0.5750555671528534 | 0.0 | 0.0 |
| Known-transform cubic inverse | 1.4526437807387715 | 1.4381722610196364 | 0.831071241984357 | 100.0 |
| Baseline MCICA (Liao PCA/eigenbasis) | 1.0434980029046594 | 1.041845333684184 | 0.42192546415024496 | 100.0 |

### Method Availability and Limitations

| method_label | available | reason | error_message |
| --- | --- | --- | --- |
| Moved image | True | computed |  |
| Known-transform linear inverse | True | computed |  |
| Known-transform cubic inverse | True | computed |  |
| Known-transform quintic inverse | True | computed |  |
| LMS/PCA diagnostic (truth-used; not deployable) | True | computed |  |
| Baseline MCICA (Liao PCA/eigenbasis) | True | computed |  |
| Baseline MCICA (legacy Step2 raw basis) | True | computed |  |
| Adaptive Static (Liao PCA/eigenbasis) | True | computed |  |
| Adaptive Direct Refine (Liao seed) | True | computed |  |
| Adaptive Hybrid (Liao seed) | True | computed |  |
| Flow MCICA (Liao PCA/eigenbasis) | True | computed on cuda |  |
| FSL MCFLIRT default | False | not run by this add-on unless an external FSL series wrapper is added |  |
| Moved image | True | computed |  |
| Known-transform linear inverse | True | computed |  |
| Known-transform cubic inverse | True | computed |  |
| Known-transform quintic inverse | True | computed |  |
| LMS/PCA diagnostic (truth-used; not deployable) | True | computed |  |
| Baseline MCICA (Liao PCA/eigenbasis) | True | computed |  |
| Baseline MCICA (legacy Step2 raw basis) | True | computed |  |
| Adaptive Static (Liao PCA/eigenbasis) | True | computed |  |
| Adaptive Direct Refine (Liao seed) | True | computed |  |
| Adaptive Hybrid (Liao seed) | True | computed |  |
| Flow MCICA (Liao PCA/eigenbasis) | True | computed on cuda |  |
| FSL MCFLIRT default | False | not run by this add-on unless an external FSL series wrapper is added |  |
| Moved image | True | computed |  |
| Known-transform linear inverse | True | computed |  |
| Known-transform cubic inverse | True | computed |  |
| Known-transform quintic inverse | True | computed |  |
| LMS/PCA diagnostic (truth-used; not deployable) | True | computed |  |
| Baseline MCICA (Liao PCA/eigenbasis) | True | computed |  |
| Baseline MCICA (legacy Step2 raw basis) | True | computed |  |
| Adaptive Static (Liao PCA/eigenbasis) | True | computed |  |
| Adaptive Direct Refine (Liao seed) | True | computed |  |
| Adaptive Hybrid (Liao seed) | True | computed |  |
| Flow MCICA (Liao PCA/eigenbasis) | True | computed on cuda |  |
| FSL MCFLIRT default | False | not run by this add-on unless an external FSL series wrapper is added |  |
| Moved image | True | computed |  |
| Known-transform linear inverse | True | computed |  |
| Known-transform cubic inverse | True | computed |  |
| Known-transform quintic inverse | True | computed |  |
| LMS/PCA diagnostic (truth-used; not deployable) | True | computed |  |
| Baseline MCICA (Liao PCA/eigenbasis) | True | computed |  |
| Baseline MCICA (legacy Step2 raw basis) | True | computed |  |
| Adaptive Static (Liao PCA/eigenbasis) | True | computed |  |
| Adaptive Direct Refine (Liao seed) | True | computed |  |
| Adaptive Hybrid (Liao seed) | True | computed |  |
| Flow MCICA (Liao PCA/eigenbasis) | True | computed on cuda |  |
| FSL MCFLIRT default | False | not run by this add-on unless an external FSL series wrapper is added |  |
| Moved image | True | computed |  |
| Known-transform linear inverse | True | computed |  |
| Known-transform cubic inverse | True | computed |  |
| Known-transform quintic inverse | True | computed |  |
| LMS/PCA diagnostic (truth-used; not deployable) | True | computed |  |
| Baseline MCICA (Liao PCA/eigenbasis) | True | computed |  |
| Baseline MCICA (legacy Step2 raw basis) | True | computed |  |
| Adaptive Static (Liao PCA/eigenbasis) | True | computed |  |
| Adaptive Direct Refine (Liao seed) | True | computed |  |
| Adaptive Hybrid (Liao seed) | True | computed |  |
| Flow MCICA (Liao PCA/eigenbasis) | True | computed on cuda |  |
| FSL MCFLIRT default | False | not run by this add-on unless an external FSL series wrapper is added |  |

```text
## DRB variants
- `drb_legacy` and `drb_liao_seed` were deferred in the default one-subject run. Enable `--run-drb` for the slower diagnostic.

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added

## Fig. 11 method availability
- fsl_mcflirt_default: not run by this add-on unless an external FSL series wrapper is added
```

## Interpretation

LMS/PCA beating cubic means the basis span can reduce interpolation error under oracle weights. MCICA/PCA beating cubic means the deployable Infomax estimator recovered useful weights. If MI increases but MAE worsens, the objective may improve statistical alignment while not improving voxelwise truth fidelity. The conclusion is intentionally cautious and does not claim MCICA beats the known-transform interpolation comparator unless global MAE or voxelwise percentages support it.
