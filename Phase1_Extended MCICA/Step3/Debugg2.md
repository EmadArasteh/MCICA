# Cursor/Codex Prompt: MCICA Step3 One-Subject Liao PCA Rebuild — Improve the Plan Using Current Smoke-Test Results

You are working on the MCICA project. We are now using a clean independent Step3 directory to avoid confusion from Step2:

- Step3 root: `/scratch/earasteh/MCICA/Step3`
- Data root: `/scratch/earasteh/MCICA/Data`
- Do **not** copy data. Use the data in `/scratch/earasteh/MCICA/Data`.
- Rui Liao paper path in Step3:
  `/scratch/earasteh/MCICA/Step3/Papers/An_information-theoretic_criterion_for_intrasubject_alignment_of_FMRI_time_series_motion_corrected_independent_component_analysis.pdf`
- Default one-subject target for now: `sub-xp101`
- Continue to use/adapt Step2 code only as source code, not Step2 results:
  `/scratch/earasteh/MCICA/Step 2/Code`
  `/scratch/earasteh/MCICA/Step 2/scripts`
- All new outputs must go only under:
  `/scratch/earasteh/MCICA/Step3/Results`
  `/scratch/earasteh/MCICA/Step3/Report`
  `/scratch/earasteh/MCICA/Step3/documentation`

## Why this prompt exists

A first Step3 plan and smoke tests have already been run. The direction is correct, but the current outputs show several issues that must be fixed before a full one-subject report is acceptable.

The goal is **not** a full multisubject benchmark yet. The goal is a rigorous, self-contained, one-subject Step3 report that answers:

1. Can a Liao-style dense rotated/shifted PCA/eigenimage basis reconstruct the original image better than known-transform cubic interpolation?
2. Is this only true for the non-deployable LMS/PCA diagnostic, or does actual deployable MCICA/PCA also do it?
3. Do extended methods that depend on a basis actually use the Liao PCA/eigenbasis, or are they still using legacy raw transformed-copy bases?
4. When a plot says “baseline,” is it legacy or Liao PCA? There must be no ambiguity.
5. Are variance and activation-preservation figures meaningful for one subject, or are they currently empty/buggy because too few timepoints or wrong scaling were used?

Keep the existing Step3 plan structure, but upgrade it based on the smoke-test observations below.

---

# Current smoke-test observations that must guide the improved plan

## A. Liao Fig. 10-style sweeps are promising but incomplete

Current generated plots include:

- `liao_fig10_translation_mae_vs_shift.png`
- `liao_fig10_translation_ssim_vs_shift.png`
- `liao_fig10_rotation_mae_vs_rotation.png`
- `liao_fig10_rotation_ssim_vs_rotation.png`

These show the correct basic diagnostic structure:

- moved image error is high,
- known inverse cubic is nearly flat around MAE ≈ 24–26,
- LMS/PCA diagnostic improves strongly near the center,
- LMS/PCA can beat known inverse cubic in a central range,
- LMS/PCA degrades at the edges of the sweep, especially for large rotations/translations.

This is good and should be retained.

But the report must explicitly say:

- Fig. 10-style LMS/PCA is **not deployable**, because LMS uses the clean/original target to solve the weights.
- Fig. 10-style results test the **basis span / interpolation-floor capacity**, not real MCICA weight estimation.
- “Better than oracle/cubic” here means **lower voxel-intensity interpolation error** than known-transform cubic inverse, not better physical motion knowledge.

## B. PCA component sweep is useful but too short / possibly capped incorrectly

Current generated PCA component sweep plots include:

- `liao_pca_component_sweep_mae.png`
- `liao_pca_component_sweep_ssim.png`

In the newest smoke result, the sweep appears to contain only `k = 5, 10, 20, 30`. That is not enough. The plan originally asked for:

`k = [5, 10, 20, 32, 50, 64, 100, 150, 200]`

For a Liao full pool, we expect up to about 100 eigenimages or whatever rank is allowed by the 375 transformed-copy pool and mask. If the sweep is capped at 30, Cursor/Codex must determine why:

- Was a small/debug basis used accidentally?
- Was `liao_small_54_pca20` used instead of `liao_full_375_pca100`?
- Is the PCA rank artificially limited by the implementation?
- Is the number of transformed images actually only 30?
- Is the mask or subset causing rank truncation?
- Is the figure silently omitting larger k values?

Add a required audit table:

`metrics/pca_sweep_rank_audit.csv`

with columns:

- subject
- frame_index
- config_name
- n_pool_raw
- n_pool_unique
- n_voxels_mask
- matrix_shape_before_pca
- centered
- pca_solver
- pool_rank_estimate
- requested_k
- actual_k
- pca_variance_captured
- lms_mae
- lms_ssim
- cubic_mae
- cubic_ssim
- lms_better_than_cubic

The final report must clearly explain whether the short k range was a debug setting or a real rank/cap limit.

## C. MCICA/PCA is not yet convincing

The current plots show LMS/PCA clearly, but MCICA/PCA is missing in most sweep curves or appears as only one red point in some earlier plot. The actual MCICA/PCA objective trace has only about 3 plotted points and improves only slightly. That is not enough to claim actual MCICA works.

Required improvement:

1. Run MCICA/PCA on at least one representative Fig. 10-style case:
   - central case: x-shift = 0 and z-rotation = 0, with other five parameters held at Liao-style half-range values;
   - one positive moderate case: e.g. x-shift = 0.5 voxel and z-rotation = 2 degrees;
   - one negative moderate case: e.g. x-shift = -0.5 voxel and z-rotation = -2 degrees.
2. Save objective traces with enough points:
   - `joint_steps = 600` default,
   - save every 10 or 20 steps,
   - save both objective and image metrics vs step if possible.
3. Plot:
   - `fig_mcica_pca_objective_trace.png`
   - `fig_mcica_pca_mae_vs_step.png`
   - `fig_mcica_pca_ssim_vs_step.png`
   - `fig_mcica_pca_weights_bar_top30.png`
4. Compare:
   - moved image,
   - known inverse cubic,
   - LMS/PCA diagnostic,
   - deployable MCICA/PCA.

The report must state whether the failure/success is due to:
- basis span good but MCICA weight estimation weak,
- or basis span itself insufficient,
- or reference/activation contamination,
- or implementation/constraint issue.

## D. Oracle-candidate inclusion diagnostic is important and should be formalized

A current plot `oracle_candidate_inclusion_mae.png` shows that including the oracle candidate reduces MAE below the known inverse cubic line. This is useful but needs a more rigorous interpretation.

Add a required CSV:

`metrics/oracle_candidate_inclusion.csv`

with:

- candidate_excluded_mae
- candidate_included_mae
- known_inverse_cubic_mae
- candidate_excluded_ssim
- candidate_included_ssim
- known_inverse_cubic_ssim
- selected_oracle_weight_or_projection
- oracle_candidate_rank_if_scored
- basis_mode
- p_constraint
- uses_truth_flag

Interpretation required in report:

- If oracle-candidate inclusion helps, the transform/basis machinery can represent a better solution.
- If MCICA still does not select/use it well, the issue is likely objective/optimization/reference weighting, not the geometric pool alone.
- This diagnostic is not deployable if it uses true inverse transform.

## E. Method summary bar plot is useful but labels and interpretation need improvement

Current one-subject bar plot `M1_one_subject_ssim_psnr_mae_bar.png` is useful because it compares:

- corrupted input,
- oracle inverse motion,
- legacy baseline,
- Liao raw/eigenbasis variants,
- flow legacy/Liao,
- adaptive legacy/Liao seed variants.

But the current report/figures must ensure:

- no label says simply “Baseline MCICA”;
- labels must be:
  - `Baseline MCICA (legacy Step2 raw basis)`
  - `Baseline MCICA (Liao raw basis)`
  - `Baseline MCICA (Liao PCA/eigenbasis)`
- every method using a Liao basis must say exactly how:
  - Liao PCA basis used for image reconstruction?
  - Liao PCA basis only used to seed direct refinement?
  - Liao basis not used, legacy basis only?
- if a method uses Liao only as a seed and then switches to direct continuous refinement, report it as `Liao-seeded direct refine`, not “Liao MCICA.”

## F. Variance scatter plots currently look empty or non-informative

The uploaded variance plots:

- `variance_case_study.pdf`
- `variance_scatter_detail.pdf`

look almost empty/flat. The axes show values near `1e-6`, all points appear collapsed, and median reductions are near zero. This suggests the variance diagnostic is currently not meaningful for the one-subject smoke run.

Fix this before including variance figures in the report.

Audit possible causes:

1. Too few timepoints were used. If `n_timepoints = 1` or too small, temporal variance is meaningless.
2. The corrected outputs may be identical or missing across timepoints.
3. Variance was computed on a single frame instead of a 4D stack.
4. Scaling/clamping is wrong.
5. A display mask or voxel subset is empty.
6. Inside-cluster voxels are not being sampled correctly.
7. The benchmark uses only one frame while the figure is pretending to show temporal variance.

Required changes:

- Add `metrics/variance_diagnostic_audit.csv` with:
  - n_timepoints_used
  - n_inside_voxels
  - n_outside_voxels
  - corrupted_variance_min/median/max
  - corrected_variance_min/median/max by method
  - n_nonzero_variance_voxels
  - mask_voxel_count
  - cluster_voxel_count
- If `n_timepoints_used < 6`, do not include variance scatter as a main result. Mark it as “not meaningful for one-frame smoke test.”
- For one-subject benchmark, use at least `n_timepoints = 12` if runtime permits, otherwise `n_timepoints = 6` minimum.
- Generate variance scatter only from the benchmark 4D corrected stack, not from one-frame Fig. 10 diagnostics.
- Add a report warning if the variance distribution is degenerate.

## G. FC plots should be optional/exploratory for one subject

Do not overclaim FC cleaning from one subject or too few timepoints. If FC is included:

- Require at least 12 timepoints.
- Add `metrics/fc_audit.csv` with number of frames, number of voxel pairs, and method availability.
- Label FC as exploratory.
- Do not rank methods by FC if timepoints are too few.

---

# Improved implementation plan

## Stage 0 — Inspect current Step3 state

Before editing:

```bash
cd /scratch/earasteh/MCICA/Step3
find . -maxdepth 3 -type f | sort > documentation/step3_file_inventory_before.txt
find /scratch/earasteh/MCICA/Step\ 2/Code -maxdepth 3 -type f | sort > documentation/step2_code_inventory_for_copy.txt
```

Confirm:

- current Step3 code files,
- current scripts,
- current partial/smoke results,
- whether a Step3 env exists,
- whether the smoke figures and CSVs exist.

Write:

`documentation/current_smoke_result_audit.md`

Include a short table of which figures/CSVs already exist and which are missing.

## Stage 1 — Preserve current smoke results, then create a new timestamped rerun

Do not overwrite current smoke outputs. Create:

```bash
/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_refined_<timestamp>
```

Copy current smoke plots into:

```bash
Results/previous_smoke_snapshot_<timestamp>
```

or at least record their paths in `current_smoke_result_audit.md`.

## Stage 2 — Fix and harden `mcica/liao_basis.py`

Ensure `mcica/liao_basis.py` is the single source of truth for Liao dense PCA basis construction.

Required functions/classes:

- `LiaoBasisConfig`
- `build_liao_transform_pool`
- `apply_one_step_composed_transform`
- `build_liao_pca_eigenbasis`
- `lms_reconstruct_to_truth`
- `mcica_optimize_pca_weights`
- `project_unit_l2`
- `project_simplex` only as ablation
- `summarize_liao_basis_metadata`

Required configs:

- `liao_full_375_pca100`
  - rotations: `[-2, -1, 0, 1, 2]` degrees for x/y/z
  - two random translations per rotation in `[-0.25, 0.25]` voxels
  - raw pool expected: 375
  - PCA variance: 0.999
  - max components: 100
- `liao_small_54_pca20`
  - only for smoke/debug
  - must never be used for main report unless explicitly labeled debug

Important:

- Use one-step transform composition to avoid double-resampling inside the basis pool.
- Save actual pool metadata:
  - raw pool size,
  - unique pool size,
  - transform list,
  - random seed,
  - interpolation order,
  - PCA actual components,
  - variance captured.
- Do not use global mean/std rescaling by default.
- Use unit-L2 constraint as default for MCICA weights.
- Do not silently switch to simplex/softmax.

## Stage 3 — Rebuild Liao Fig. 10-style diagnostics properly

Script:

`Code/scripts/run_liao_fig10_fig11_diagnostics.py`

Required command example:

```bash
PYTHONPATH=/scratch/earasteh/MCICA/Step3/Code \
python Code/scripts/run_liao_fig10_fig11_diagnostics.py \
  --subject sub-xp101 \
  --data-root /scratch/earasteh/MCICA/Data \
  --out-root /scratch/earasteh/MCICA/Step3/Results/liao_one_subject_refined_<timestamp> \
  --basis-config liao_full_375_pca100 \
  --run-mcica-pca \
  --joint-steps 600 \
  --save-every 10
```

Required diagnostics:

### L1 Translation sweep

Sweep x-translation:

```text
[-1.25, -1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0, 1.25]
```

Hold other five parameters at approximately Liao half-range:

```text
ty=0.12, tz=0.12, rx=1°, ry=1°, rz=1°
```

For each point compute:

- moved image MAE/SSIM
- known inverse interpolation order 1/3/5 MAE/SSIM
- LMS/PCA MAE/SSIM
- MCICA/PCA MAE/SSIM if feasible
- percent of voxels where LMS/PCA absolute error < known inverse cubic absolute error
- boundary-only and interior-only percentages

Save:

- `metrics/liao_fig10_translation_sweep.csv`
- `figures/L1_liao_fig10_translation_mae.png`
- `figures/L1_liao_fig10_translation_ssim.png`

### L2 Rotation sweep

Sweep z-rotation:

```text
[-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
```

Hold other five parameters:

```text
tx=0.12, ty=0.12, tz=0.12, rx=1°, ry=1°
```

Save:

- `metrics/liao_fig10_rotation_sweep.csv`
- `figures/L2_liao_fig10_rotation_mae.png`
- `figures/L2_liao_fig10_rotation_ssim.png`

### L3 PCA component sweep

Use at least two cases:

- `paper_representative`: Liao-like half-range case.
- `larger_x075`: more difficult translation/rotation case.

Request:

```text
k = [5, 10, 20, 32, 50, 64, 100, 150, 200]
```

If actual rank is lower than requested, log actual k and explain.

Save:

- `metrics/liao_pca_component_sweep.csv`
- `metrics/pca_sweep_rank_audit.csv`
- `figures/L3_pca_component_sweep_mae.png`
- `figures/L4_pca_component_sweep_ssim.png`

### L4 Voxel-index Fig. 11-style diagnostic

For a representative artificially moved real fMRI volume:

- plot one every 200 voxels, as in Liao Fig. 11;
- show signed error or absolute error for:
  - moved image,
  - known inverse cubic,
  - LMS/PCA,
  - MCICA/PCA.

Save:

- `metrics/liao_fig11_voxel_error_summary.csv`
- `figures/L4_liao_fig11_voxel_index_error.png`
- `figures/L4_liao_fig11_error_histogram.png`

### L5 Better-than-oracle maps

For the representative case:

- compute voxelwise boolean:
  `abs(error_LMS_PCA) < abs(error_known_inverse_cubic)`
- compute the same for MCICA/PCA if available.
- summarize globally, boundary mask, interior mask, and activation cluster if available.

Save:

- `metrics/better_than_oracle_voxel_summary.csv`
- `figures/L5_lms_pca_better_than_cubic_map.png`
- `figures/L5_error_difference_histogram.png`

### L6 Oracle-candidate inclusion

Keep the current diagnostic but formalize it:

- excluded candidate,
- included candidate,
- known inverse cubic reference line.

Save:

- `metrics/oracle_candidate_inclusion.csv`
- `figures/L6_oracle_candidate_inclusion_mae.png`
- `figures/L6_oracle_candidate_inclusion_ssim.png`

### L7 MCICA optimization trace

Use enough iterations and save enough trace points:

- objective vs step,
- MAE vs step,
- SSIM vs step,
- norm of p vs step,
- top weights at final step.

Save:

- `metrics/mcica_pca_objective_trace.csv`
- `figures/L7_mcica_pca_objective_trace.png`
- `figures/L7_mcica_pca_mae_ssim_trace.png`
- `figures/L7_mcica_pca_top_weights.png`

If the trace has fewer than 20 points, mark the run as incomplete.

## Stage 4 — One-subject benchmark with corrected labels and Liao variants

Script:

`Code/scripts/run_step3_one_subject_benchmark.py`

Use `sub-xp101`.

Run at least:

- `corrupted_input`
- `oracle_inverse_motion`
- `baseline_mcica_legacy`
- `baseline_mcica_liao_raw_basis`
- `baseline_mcica_liao_pca_eigenbasis`
- `flow_mcica_legacy`
- `flow_mcica_liao_pca`
- `adaptive_static_legacy`
- `adaptive_static_liao_pca`
- `adaptive_direct_refine_legacy_seed`
- `adaptive_direct_refine_liao_seed`
- `adaptive_hybrid_legacy`
- `adaptive_hybrid_liao_seed`
- `fsl_mcflirt` if available

For each method save:

- corrected NIfTI / numpy arrays,
- case metrics,
- runtime,
- method metadata,
- whether Liao PCA was used and how.

Save:

- `metrics/one_subject_method_summary.csv`
- `metrics/one_subject_case_metrics.csv`
- `metrics/method_liao_usage_audit.csv`
- `figures/M1_one_subject_ssim_psnr_mae_bar.png`
- `figures/M2_method_tradeoff_ssim_vs_mae.png`
- `figures/M3_method_residual_slice_grid.png`

## Stage 5 — Fix variance scatter or explicitly disable it

Do not include empty variance plots as main evidence.

Run variance only if:

```text
n_timepoints_used >= 6
```

Prefer:

```text
n_timepoints_used >= 12
```

Save:

- `metrics/variance_diagnostic_audit.csv`
- `metrics/variance_scatter_summary.csv`
- `figures/M4_variance_case_study.png`
- `figures/M4_variance_scatter_detail.png`

If audit shows degenerate variance:

- mark `variance_status = degenerate`
- include a short report paragraph explaining it was not meaningful for the current smoke/one-subject run
- do not use it for method ranking.

## Stage 6 — Extended-method Liao usage audit

Create:

- `documentation/extended_methods_liao_basis_audit.md`
- `metrics/method_liao_usage_audit.csv`
- `figures/M5_liao_usage_matrix.png`

Required columns:

- method_name
- method_label
- uses_legacy_raw_basis
- uses_liao_raw_basis
- uses_liao_pca_eigenbasis
- uses_liao_only_as_seed
- uses_direct_continuous_refine_after_seed
- deployable
- uses_truth
- p_constraint
- n_pool
- n_pca
- pca_var
- notes

This is necessary because previous reports confused “PCA as amortized features” with “PCA/eigenimages as reconstruction basis.”

## Stage 7 — Generate report

Script:

`Code/scripts/generate_step3_liao_report.py`

Report outputs:

- `Report/latest_step3_liao_report.md`
- `Report/latest_step3_liao_report.tex`
- `Report/latest_step3_liao_report.pdf`
- timestamped copies.

Report title:

`MCICA Step3 One-Subject Liao PCA/Eigenbasis Diagnostics`

Required report structure:

1. Executive summary
2. What is LMS/PCA vs MCICA/PCA?
3. Liao Fig. 10-style translation and rotation sweeps
4. PCA component/rank sweep
5. Liao Fig. 11-style voxel-index diagnostic
6. Oracle-candidate inclusion diagnostic
7. MCICA/PCA objective trace and failure/success interpretation
8. One-subject method comparison
9. Which methods actually use Liao PCA?
10. Variance/FC diagnostics status
11. Limitations and next steps

The report must include a clear “answer table”:

| Question | Current one-subject answer | Evidence |
|---|---|---|
| Does LMS/PCA beat known inverse cubic? | yes/no/partially | L1-L5 |
| Does MCICA/PCA beat known inverse cubic? | yes/no/unclear | L4/L7 |
| Is the basis span sufficient? | yes/no/partial | LMS/PCA + oracle-candidate |
| Is the MCICA estimator sufficient? | yes/no/partial | MCICA trace + gap to LMS |
| Do extended methods use Liao PCA? | method-specific | M5 |
| Are variance/FC results meaningful? | yes/no | audit |

Language requirements:

- Never say “MCICA beats oracle” without qualification.
- Use: “lower voxel-intensity error than known-transform cubic inverse interpolation.”
- Distinguish:
  - physical oracle transform knowledge,
  - interpolation/resampling error,
  - LMS/PCA oracle-weight diagnostic,
  - deployable MCICA/PCA estimator.

## Stage 8 — Launcher

Create or update:

`/scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_one_subject_refined.sh`

It should:

1. activate env,
2. set `PYTHONPATH=/scratch/earasteh/MCICA/Step3/Code`,
3. create timestamped output root,
4. run diagnostics,
5. run one-subject benchmark,
6. run variance audit,
7. generate report,
8. print final report path.

Create:

`/scratch/earasteh/MCICA/Step3/scripts/submit_step3_liao_one_subject_refined.sbatch`

Slurm defaults:

```text
time: 24:00:00
mem: 64G
cpus: 8
gpu: optional only if current env needs it
```

Do not require FSL unless FSL methods are requested; if unavailable, log and skip FSL.

## Acceptance criteria

The run is acceptable only if all are true:

1. `Step3/Report/latest_step3_liao_report.pdf` exists.
2. `metrics/liao_fig10_translation_sweep.csv` exists and has non-empty LMS/PCA and cubic columns.
3. `metrics/liao_fig10_rotation_sweep.csv` exists and has non-empty LMS/PCA and cubic columns.
4. `metrics/liao_pca_component_sweep.csv` includes requested k values or `pca_sweep_rank_audit.csv` explains every missing k.
5. `metrics/liao_fig11_voxel_error_summary.csv` exists.
6. `metrics/oracle_candidate_inclusion.csv` exists.
7. `metrics/mcica_pca_objective_trace.csv` has at least 20 saved trace points, or report marks MCICA/PCA as incomplete.
8. `metrics/method_liao_usage_audit.csv` exists and unambiguously labels all methods.
9. No figure/table/report label uses plain “Baseline MCICA.”
10. Variance plots are either meaningful by audit or explicitly marked degenerate/not interpreted.
11. Step2 results are untouched.

## Final instruction

Do not move to full multisubject Step3 until this one-subject report has resolved:

- whether LMS/PCA basis capacity truly beats known inverse cubic in this dataset,
- whether actual MCICA/PCA can estimate useful weights,
- whether Liao PCA helps only diagnostics or also deployable methods,
- whether variance/FC plots are meaningful for the chosen number of timepoints.
