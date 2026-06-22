# MCICA Step3 Add-on Prompt: Liao Fig. 11 + Fig. 15 Style Validation Figures

You are working in the clean Step3 project:

- Step3 root: `/scratch/earasteh/MCICA/Step3`
- Data root: `/scratch/earasteh/MCICA/Data`
- One-subject default: `sub-xp101`
- Existing Step3 report target: `Report/latest_step3_liao_report.pdf`
- Existing Step3 scripts/results should be preserved. Do **not** overwrite previous timestamped results. Create a new timestamped run folder.

## Why this add-on is needed

The current Step3 report correctly shows that the Liao PCA/eigenimage basis has representational power: LMS/PCA can beat known-transform cubic inverse for some central translation/rotation sweep points. However, the current deployable MCICA/PCA estimator does not beat cubic in the Fig. 10-style sweeps.

Now add paper-style validation figures closer to Rui Liao et al. Fig. 11 and Fig. 15:

1. **Liao Fig. 11-style voxel-index intensity-difference plots**:
   - Artificially move real fMRI time points.
   - Correct them with known-transform cubic inverse and MCICA/PCA.
   - Plot voxelwise signed and absolute intensity differences relative to the original motionless image.
   - Include the average intensity difference / MAE directly in the legend, like the Liao Fig. 11 legend reports values.

2. **Liao Fig. 15-style mutual-information plots**:
   - Compute MI between a fixed reference time point and subsequent time points before and after correction.
   - First reproduce this for the Liao PCA MCICA baseline.
   - Then compare all available methods in a readable spaghetti plot with distinct colors and markers.

3. **Harshness / robustness panels**:
   - Test whether “better than known-transform cubic interpolation” is robust to stronger motion, more moved time points, reference contamination, and multiple displacement patterns.

The final goal is not to force MCICA to win, but to clearly answer:
- Is the Liao PCA basis good only under non-deployable LMS weights?
- Can deployable Baseline MCICA (Liao PCA/eigenbasis) ever beat known-transform cubic inverse in a Fig. 11-style test?
- If not, where does it fail: reference ensemble, optimization, objective mismatch, or motion severity?

---

# 1. Preserve and extend the existing Step3 codebase

Work only inside:

```bash
/scratch/earasteh/MCICA/Step3
```

Do not modify Step2 code or Step2 results.

Create a new script:

```bash
/scratch/earasteh/MCICA/Step3/Code/scripts/run_liao_fig11_fig15_validation.py
```

Update the report generator:

```bash
/scratch/earasteh/MCICA/Step3/Code/scripts/generate_step3_liao_report.py
```

Update or add launcher:

```bash
/scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_fig11_fig15_one_subject.sh
```

All outputs should go to a new timestamped folder:

```bash
/scratch/earasteh/MCICA/Step3/Results/liao_fig11_fig15_one_subject_<timestamp>
```

and the latest report should be copied to:

```bash
/scratch/earasteh/MCICA/Step3/Report/latest_step3_liao_fig11_fig15_report.pdf
```

---

# 2. Paper-grounded implementation requirements

Use these exact paper ideas as implementation targets.

## Liao Fig. 11 target

In the paper, Fig. 11 uses one real fMRI time point from the optimal low-motion subseries, artificially moves it, and compares voxel-intensity error against the original motionless image for:

- moved image,
- known-transform cubic interpolation correction,
- MCICA registration.

The paper plots one voxel sample every 200 voxels for readability and includes average error values in the legend. Reproduce this idea, but improve it with summary panels and multiple cases.

## Liao Fig. 15 target

In the paper, Fig. 15 plots mutual information between the first time point and subsequent time points before and after MCICA motion correction. Reproduce this for one subject, first for Baseline MCICA (Liao PCA/eigenbasis), then compare all Step3 methods.

---

# 3. Select real fMRI time points for Fig. 11-style tests

Use one subject only for now: default `sub-xp101`.

From the subject’s 4D fMRI data:

1. Identify the “optimal reference ensemble” of 10 relatively low-motion frames using the existing Step3/Liao principal-axis discrepancy logic.
2. Save the selected indices to:

```bash
metrics/selected_reference_frames.csv
```

with columns:

```text
subject, frame_idx, rank, principal_axis_discrepancy, mean_intensity, std_intensity
```

3. Choose at least three real time points for Fig. 11-style tests:
   - `frame_idx=3`
   - `frame_idx=4`
   - `frame_idx=5`

If those indices are invalid or outside the desired low-motion/reference frame set, also choose three frames from the optimal low-motion reference ensemble and label them clearly:

```text
manual_frame_003
manual_frame_004
manual_frame_005
reference_rank_01
reference_rank_02
reference_rank_03
```

For each selected original volume:

```text
x0 = original motionless / clean real fMRI frame
```

create artificial motion cases as below.

---

# 4. Motion cases for Fig. 11-style validation

For each selected frame, generate artificially moved versions using known synthetic transforms.

Use voxel units for translations and degrees for rotations. Ensure transform direction conventions are saved and described.

## Required motion cases

Use at least these cases:

### A. Liao-paper-like rigid motion

```text
tx, ty, tz = 0.12, 0.12, 0.12 voxels
rx, ry, rz = 1.0, 1.0, 1.0 degrees
```

Label:

```text
paper_like_012vox_1deg
```

### B. Moderate motion

```text
tx, ty, tz = 0.25, 0.25, 0.25 voxels
rx, ry, rz = 2.0, 2.0, 2.0 degrees
```

Label:

```text
moderate_025vox_2deg
```

### C. Strong motion

```text
tx, ty, tz = 0.50, 0.50, 0.50 voxels
rx, ry, rz = 3.0, 3.0, 3.0 degrees
```

Label:

```text
strong_050vox_3deg
```

### D. Harsh / outside-central-pool motion

```text
tx, ty, tz = 0.75, 0.75, 0.75 voxels
rx, ry, rz = 4.0, 4.0, 4.0 degrees
```

Label:

```text
harsh_075vox_4deg
```

### E. Axis-specific cases

Add at least these axis-specific cases:

```text
x_only_075vox: tx=0.75, ty=0, tz=0, rx=0, ry=0, rz=0
zrot_only_4deg: tx=0, ty=0, tz=0, rx=0, ry=0, rz=4
mixed_x_zrot: tx=0.75, ty=0.12, tz=0.12, rx=1, ry=1, rz=4
```

For every case, save the exact transform vector and whether it is applied around image center, centroid, or affine origin.

---

# 5. Methods to compare in Fig. 11-style plots

For every selected frame and artificial motion case, compute:

1. `moved_image`
   - No correction.
2. `known_inverse_cubic`
   - Apply exact inverse transform using cubic interpolation.
   - This is the main known-transform interpolation comparator.
3. `known_inverse_linear`
   - Optional context.
4. `known_inverse_quintic`
   - Optional context if supported.
5. `lms_pca_diagnostic`
   - Non-deployable LMS/PCA using the clean target `x0`.
   - Clearly label as “LMS/PCA diagnostic (truth-used; not deployable).”
6. `baseline_mcica_liao_pca`
   - Deployable Baseline MCICA using Liao PCA/eigenbasis and Infomax objective.
7. `baseline_mcica_legacy`
   - Legacy baseline for continuity.
8. `adaptive_direct_refine_liao_seed`
   - If already available in Step3.
9. `adaptive_hybrid_liao_seed`
   - If already available in Step3.
10. `flow_mcica_liao_pca`
   - If already available and runtime-safe.
11. `oracle_inverse_motion`
   - Same as known inverse cubic if the report already names it this way; avoid duplicating it under two names unless both appear in legacy tables.

Do not silently skip a method. If unavailable, write a row to:

```bash
metrics/method_availability_fig11.csv
```

with:

```text
method, available, reason
```

---

# 6. Liao Fig. 11-style voxel-index plots

For each selected frame and each motion case, generate two plot types.

## 6.1 Signed difference plot

For each method, compute:

```text
signed_error(v) = corrected_method(v) - x0(v)
```

Plot one every `N` masked voxels, default:

```text
sample_stride = 200
```

Use the x-axis:

```text
Voxel index sample (one every 200 masked voxels)
```

Use the y-axis:

```text
Signed intensity difference from original motionless frame
```

Curves:

- moved image: gray dashed
- known inverse cubic: black dotted
- LMS/PCA diagnostic: blue
- Baseline MCICA (Liao PCA/eigenbasis): red
- optional other methods: distinguishable colors/markers or a separate panel.

Legend entries must include average absolute error / MAE, like:

```text
Moved image: MAE=...
Known inverse cubic: MAE=...
LMS/PCA diagnostic: MAE=...
MCICA/PCA: MAE=...
```

Also optionally include mean signed error:

```text
mean signed=...
```

## 6.2 Absolute difference plot

Compute:

```text
abs_error(v) = |corrected_method(v) - x0(v)|
```

Plot the same voxel sample.

Legend must include:

```text
mean abs difference / MAE
median abs difference
% voxels lower error than cubic
```

For readability, create:
- one compact plot with main methods only,
- one expanded plot with all methods.

Save to:

```bash
figures/liao_fig11_signed_frame<idx>_<motion_case>.png
figures/liao_fig11_abs_frame<idx>_<motion_case>.png
figures/liao_fig11_signed_main_frame<idx>_<motion_case>.png
figures/liao_fig11_abs_main_frame<idx>_<motion_case>.png
```

---

# 7. Fig. 11 summary tables and robustness figures

For each `(frame, motion_case, method)`, compute:

```text
MAE
median_abs_error
RMSE
SSIM
PSNR
mean_signed_error
std_signed_error
percent_voxels_better_than_cubic
percent_boundary_voxels_better_than_cubic
percent_interior_voxels_better_than_cubic
```

Save:

```bash
metrics/liao_fig11_frame_motion_method_summary.csv
```

Create summary figures:

## 7.1 Mean MAE by motion severity

Bar/point plot:

```text
x-axis: motion case
y-axis: MAE
line/color: method
```

Highlight whether MCICA/PCA is below or above known inverse cubic.

Save:

```bash
figures/liao_fig11_mae_by_motion_case.png
```

## 7.2 Percent of voxels better than cubic

Plot:

```text
x-axis: motion case
y-axis: percent voxels where |method error| < |cubic error|
line/color: method
```

Save:

```bash
figures/liao_fig11_percent_voxels_better_than_cubic.png
```

## 7.3 Boundary vs interior improvement

Define boundary voxels using brain-mask erosion/dilation or gradient magnitude. Save exact definition in the report.

Plot:

```text
x-axis: method
y-axis: % voxels better than cubic
group: boundary vs interior
```

Save:

```bash
figures/liao_fig11_boundary_vs_interior_better_than_cubic.png
```

## 7.4 Better-than-cubic heatmap / slice map

For one representative frame and motion case, create a slice visualization:

```text
positive = method beats cubic
negative = method worse than cubic
```

For:
- LMS/PCA diagnostic,
- Baseline MCICA (Liao PCA/eigenbasis),
- Adaptive Direct Refine (Liao seed),
- Adaptive Hybrid (Liao seed).

Save:

```bash
figures/liao_fig11_better_than_cubic_map_<method>.png
```

---

# 8. Multiple moved time points / harsher temporal setting

Add a separate experiment where more than one time point in a short fMRI segment is synthetically moved.

Use a segment of at least 10 frames from `sub-xp101`.

Create versions with:

```text
n_moved_timepoints = 1, 2, 3, 5
```

For each setting:
- randomly choose moved timepoints outside the fixed reference frame if possible,
- apply known motion vectors of increasing severity,
- correct with each method,
- compute mean MAE/SSIM across moved timepoints,
- compute MI curves before/after correction.

Important: run two modes:

1. **one_at_a_time_correction**
   - Correct each moved time point independently using the same reference ensemble.
2. **multi_corrupted_series_correction**
   - Allow multiple timepoints to be corrupted in the same series; run the method as it would be deployed.

Save:

```bash
metrics/multi_timepoint_motion_summary.csv
figures/multi_timepoint_mae_vs_num_moved_frames.png
figures/multi_timepoint_percent_cases_better_than_cubic.png
```

The report should explicitly answer whether MCICA/PCA becomes better or worse when more time points are corrupted.

---

# 9. Reference-ensemble corruption robustness, analogous to Liao Fig. 7 logic

The paper tested robustness when some reference volumes were also randomly moved. Add a Step3 one-subject version.

For a fixed target frame and paper-like motion case:
- Use 9 reference frames plus target, following the Liao setup.
- Corrupt `0, 1, 2, ..., 7` reference frames with random motion in a small range.
- Correct the target using Baseline MCICA (Liao PCA/eigenbasis).
- Compare MAE to known inverse cubic.

Plot:

```text
x-axis: number of corrupted reference frames
y-axis: MAE
curves: MCICA/PCA, LMS/PCA diagnostic if applicable
horizontal line: known inverse cubic
```

Save:

```bash
metrics/reference_corruption_robustness.csv
figures/reference_corruption_mae_vs_n_corrupted_refs.png
```

Use cautious interpretation: if MCICA/PCA fails here, say the current implementation is reference-sensitive.

---

# 10. Liao Fig. 15-style mutual information plots

Create a new script section that computes MI between a fixed reference time point and each subsequent time point.

## 10.1 MI estimator

Use a consistent MI estimator for all methods:
- Either histogram-based MI with a fixed number of bins, e.g. 64 bins inside brain mask,
- or normalized mutual information if already implemented.

Save estimator metadata:

```bash
metrics/mi_estimator_metadata.json
```

Required fields:

```text
n_bins
mask_definition
intensity_normalization
reference_timepoint
timepoints_used
whether_mi_is_raw_or_normalized
```

## 10.2 Paper-style single-method plot

Reproduce Liao Fig. 15 first for:

```text
Baseline MCICA (Liao PCA/eigenbasis)
```

Plot:

```text
x-axis: Time point / frame
y-axis: Mutual information with reference frame
curves:
  - Original/corrupted input
  - Baseline MCICA (Liao PCA/eigenbasis)
```

Save:

```bash
figures/liao_fig15_baseline_mcica_liao_pca_mi_curve.png
metrics/liao_fig15_baseline_mcica_liao_pca_mi.csv
```

The plot title should say:

```text
Liao Fig. 15-style MI with fixed reference frame
```

## 10.3 Multi-method spaghetti MI plot

Now compare all methods:

- Corrupted input
- Oracle inverse motion / known inverse cubic
- Baseline MCICA (legacy Step2 raw basis)
- Baseline MCICA (Liao PCA/eigenbasis)
- Flow MCICA (legacy raw basis)
- Flow MCICA (Liao PCA/eigenbasis)
- Adaptive Static (legacy raw basis)
- Adaptive Static (Liao PCA/eigenbasis)
- Adaptive Direct Refine (legacy seed)
- Adaptive Direct Refine (Liao seed)
- Adaptive Hybrid (legacy seed)
- Adaptive Hybrid (Liao seed)
- FSL MCFLIRT, if available

Plot as readable spaghetti:
- distinct colors,
- distinct markers,
- line alpha around 0.7,
- legend outside plot,
- optionally split into two panels if too crowded:
  - panel 1: corrupted, oracle, baseline legacy, baseline Liao PCA
  - panel 2: extended methods.

Save:

```bash
figures/liao_fig15_all_methods_mi_spaghetti.png
figures/liao_fig15_all_methods_mi_spaghetti_split.png
metrics/liao_fig15_all_methods_mi.csv
```

## 10.4 MI summary plot

Compute for each method:

```text
mean_MI
median_MI
delta_mean_MI_vs_corrupted
percent_timepoints_MI_increased_vs_corrupted
```

Save:

```bash
metrics/liao_fig15_mi_summary.csv
figures/liao_fig15_mi_summary_bar.png
```

Report caveat:
- Higher MI is interpreted as closer alignment to the fixed reference, following Liao’s diagnostic.
- It is not a full proof of better activation preservation or better biological validity.

---

# 11. Between-slice / nonrigid-like harshness check, inspired by Liao Fig. 12

Add an optional but recommended diagnostic:

- Apply slice-dependent motion:
  - slices 1–25%: 0.6× base motion
  - slices 25–50%: 0.8× base motion
  - slices 50–75%: 1.0× base motion
  - slices 75–100%: 1.2× base motion

Compare:
- moved image,
- known global inverse cubic,
- Baseline MCICA (Liao PCA/eigenbasis),
- LMS/PCA diagnostic.

Plot voxel-index signed and absolute errors, and also slice-wise MAE:

```text
x-axis: slice index
y-axis: MAE
method: curves
```

Save:

```bash
metrics/between_slice_motion_summary.csv
figures/between_slice_motion_voxel_error.png
figures/between_slice_motion_mae_by_slice.png
```

This will test the paper’s claim that adaptive filtering can help when pure rigid-body inverse interpolation is not sufficient.

---

# 12. Report updates

Update the Step3 report so that it includes a new section:

```text
Paper-Replicated Diagnostics: Fig. 11 and Fig. 15 Style Tests
```

Required subsections:

1. **What Fig. 11 in Liao tested**
   - Explain that a real fMRI time point was artificially moved, original motionless image was the gold standard, and MCICA was compared to known-transform cubic interpolation using voxelwise intensity difference.

2. **Our Fig. 11-style one-subject tests**
   - Include the signed and absolute voxel-index plots.
   - Include legend MAE values.
   - Include table of average intensity differences.

3. **Does MCICA/PCA beat known-transform cubic?**
   - Direct answer:
     - number of cases where global MAE is lower than cubic,
     - number of cases where % voxels better than cubic > 50%,
     - boundary vs interior behavior.

4. **Does LMS/PCA show the basis can beat cubic?**
   - Keep the existing LMS/PCA diagnostic but connect it to the new Fig. 11-style analysis.

5. **Harsher situations**
   - More motion,
   - More moved time points,
   - Corrupted reference ensemble,
   - Between-slice motion if implemented.

6. **Liao Fig. 15-style mutual information**
   - Include baseline MCICA Liao PCA MI plot.
   - Include all-method MI spaghetti plot.
   - Include MI summary table.

7. **Interpretation**
   - Use careful wording:
     - “LMS/PCA beating cubic means the basis span can reduce interpolation error under oracle weights.”
     - “MCICA/PCA beating cubic means the deployable Infomax estimator recovered useful weights.”
     - “If MI increases but MAE worsens, the objective may improve statistical alignment while not improving voxelwise truth fidelity.”

Save report outputs:

```bash
Report/step3_liao_fig11_fig15_report_<timestamp>.md
Report/step3_liao_fig11_fig15_report_<timestamp>.tex
Report/step3_liao_fig11_fig15_report_<timestamp>.pdf
Report/latest_step3_liao_fig11_fig15_report.pdf
```

---

# 13. Acceptance criteria

The run is successful only if these files exist and are non-empty:

```bash
metrics/selected_reference_frames.csv
metrics/liao_fig11_frame_motion_method_summary.csv
metrics/multi_timepoint_motion_summary.csv
metrics/reference_corruption_robustness.csv
metrics/liao_fig15_baseline_mcica_liao_pca_mi.csv
metrics/liao_fig15_all_methods_mi.csv
metrics/liao_fig15_mi_summary.csv
metrics/mi_estimator_metadata.json

figures/liao_fig11_mae_by_motion_case.png
figures/liao_fig11_percent_voxels_better_than_cubic.png
figures/liao_fig11_boundary_vs_interior_better_than_cubic.png
figures/liao_fig15_baseline_mcica_liao_pca_mi_curve.png
figures/liao_fig15_all_methods_mi_spaghetti.png
figures/liao_fig15_mi_summary_bar.png
figures/reference_corruption_mae_vs_n_corrupted_refs.png
figures/multi_timepoint_mae_vs_num_moved_frames.png

Report/latest_step3_liao_fig11_fig15_report.pdf
```

If any method fails, do not hide it. Write:

```bash
RUN_LIMITATIONS.md
```

with:
- failed method,
- error message,
- whether outputs are missing,
- whether the report includes the limitation.

---

# 14. Important label rules

Never use ambiguous labels like:

```text
Baseline MCICA
MCICA
Oracle
```

Use explicit labels:

```text
Baseline MCICA (legacy Step2 raw basis)
Baseline MCICA (Liao PCA/eigenbasis)
Known-transform cubic inverse
LMS/PCA diagnostic (truth-used; not deployable)
Oracle inverse motion / known-transform cubic inverse
Adaptive Direct Refine (Liao seed)
Adaptive Hybrid (Liao seed)
```

In every figure caption, say whether the method is:
- deployable,
- non-deployable diagnostic,
- known-transform interpolation comparator,
- external comparator.

---

# 15. Final direct answer table

At the top of the report, add a direct answer table:

```text
Question | One-subject answer | Evidence
Does LMS/PCA beat known-transform cubic in Fig. 11-style tests? | yes/no + counts | Liao Fig.11 summary
Does Baseline MCICA (Liao PCA/eigenbasis) beat known-transform cubic? | yes/no + counts | Fig.11 global MAE and voxel percentages
Does MCICA improve MI like Liao Fig.15? | yes/no + mean delta MI | MI curves and summary
Does improved MI agree with lower voxelwise MAE? | yes/no/mixed | MAE vs MI table
Does performance survive harsher motion? | yes/no/mixed | harshness plots
Does performance survive multiple moved timepoints? | yes/no/mixed | multi-timepoint summary
Does performance survive corrupted references? | yes/no/mixed | reference-corruption plot
```

The final conclusion must be honest and cautious. Do not claim MCICA beats oracle unless the global MAE and/or voxelwise percentage metrics support it.
