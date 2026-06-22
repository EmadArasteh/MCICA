# Codex Prompt: MCICA Step3 — Clean Liao-Faithful One-Subject Rebuild, PCA/Interpolation Diagnostics, and Extended-Method Basis Audit

## Role and main goal

You are working on the MCICA project on the server. The previous Step 2 directory (/scratch/earasteh/MCICA/Step 2) has become confusing because it contains old reports, old baseline MCICA, a partial Liao-faithful baseline repair, ImprovementV6 material, Figure 75 FC stress-test outputs, and mixed report-generation logic. The user has now created a clean directory: 

```bash
/scratch/earasteh/MCICA/Step3
```

The raw fMRI data remain in:

```bash
/scratch/earasteh/MCICA/Data
```

Do **not** copy the raw data. Instead, copy only the necessary code, configs, report-generation scripts, and bash/slurm launcher files from Step 2 (/scratch/earasteh/MCICA/Step 2) into Step3, then modify them in Step3 so this becomes a clean, reproducible one-subject experiment. 

The purpose of Step3 is to creat another report at end but an important  purpose is to directly answer the user’s recent scientific question: 

> Can a truly Rui Liao-style MCICA basis, especially dense rotated/shifted images reduced by PCA/eigenimages, reduce interpolation error relative to known-transform cubic inverse correction in this fMRI benchmark? If yes, where and under what settings? If no, why not? Also, are the extended MCICA-family methods actually using this Liao PCA/eigenimage idea, or only the new baseline?

Start with **one subject only** for now. Default subject should be `sub-xp101` unless another subject is easier from the existing code. Make the subject configurable.

---

## Server paths

Use only these paths:

```bash
STEP2_ROOT="/scratch/earasteh/MCICA/Step 2"
STEP3_ROOT="/scratch/earasteh/MCICA/Step3"
DATA_ROOT="/scratch/earasteh/MCICA/Data"
PAPER_PATH="/scratch/earasteh/MCICA/Step3/Papers/An_information-theoretic_criterion_for_intrasubject_alignment_of_FMRI_time_series_motion_corrected_independent_component_analysis.pdf"
STEP3_CODE="/scratch/earasteh/MCICA/Step3/Code"
STEP3_RESULTS="/scratch/earasteh/MCICA/Step3/Results"
STEP3_REPORT="/scratch/earasteh/MCICA/Step3/Report"
STEP3_SCRIPTS="/scratch/earasteh/MCICA/Step3/scripts"
```

Do **not** write new results into Step 2. Do **not** read old results as truth except for auditing what was confusing. Step3 outputs must be independent and timestamped.

---

## Context from the recent report critique

The recent Step2 Liao partial report was useful but incomplete. It showed a new method row called **Baseline MCICA (Liao-faithful)** and that method improved over the old baseline, but it did **not** produce the key figures the user expected. The specific problems to solve in Step3 are:

1. The report did not show a Rui Liao-style PCA/eigenimage component sweep.
2. The report did not show a Figure 10-like comparison of dense PCA basis approximation error vs known-transform cubic interpolation error.
3. The report did not show a Figure 11-like voxel-index error plot comparing motion error, known-transform cubic inverse error, and MCICA/PCA-basis error.
4. The report did not clearly show whether MCICA or LMS/PCA basis is sometimes better than oracle inverse interpolation at specific voxels or in specific displacement ranges.
5. The report mentioned PCA mainly in the amortized-feature section, which is **not** the same as Rui Liao’s PCA/eigenimage basis.
6. The report did not clearly state whether Flow, Amortized, Adaptive Static/Iterative/Hybrid, and DRB actually use the new Liao dense PCA/eigenimage basis.
7. Figures and tables used ambiguous names such as “Baseline MCICA,” making it unclear whether they refer to the old baseline or the new Liao-faithful baseline.
8. Some expanded comparisons skipped or errored; the report said ImprovementV6 outputs were not found. Do not repeat that mistake. If a section is not run, label it clearly as not part of this one-subject Step3 scope.
9. The FC figures showed no clear improvement over corrupted input in simple FC-mean terms; do not overclaim FC cleaning.

Step3 must fix these issues cleanly.

---

## Read and reproduce the relevant parts of Rui Liao 2005

Read the local paper:

```bash
/scratch/earasteh/MCICA/Step3/Papers/An_information-theoretic_criterion_for_intrasubject_alignment_of_FMRI_time_series_motion_corrected_independent_component_analysis.pdf
```

Pay special attention to:

### Core MCICA method

- Objective function Eq. (7): Infomax-style entropy criterion.
- MCICA matrix setup Eq. (8)–(10): corrected target image represented as a linear combination of basis images.
- Learning rules Eq. (11)–(13): joint update of unmixing matrix `W`, motion-compensation weights `p`, and Lagrange multiplier `lambda`.
- Important constraint: the paper states `||p|| = 1`; use unit-L2 as the main Liao-faithful constraint. Test simplex/softmax only as ablations, not as the default paper-faithful setting.
- Use around 10 ICA components for motion correction, unless a diagnostic sweep is explicitly being run.

### Reference ensemble and basis generation

The paper’s real-data setup includes:

- Select 10 relatively motionless reference time points using centroid/principal-axis discrepancy.
- For each target timepoint:
  - gross-align using centroid/principal axes to the mean of the selected reference ensemble;
  - generate a dense transform pool around that gross-aligned target;
  - use rotations `[-2, -1, 0, 1, 2]` degrees for three Euler axes: `5^3 = 125` rotations;
  - generate two translated versions for each rotation using random translations in `[-0.25, 0.25]` voxels;
  - total dense pool: 125 rotated images + 250 translated/rotated images = 375 images;
  - perform PCA on these shifted/rotated images;
  - retain about 100 eigenimages, or enough to explain about 99.9% variance;
  - use those PCA eigenimages as the orthogonal basis for MCICA.

For small-motion cases, the paper also mentions a smaller setting:

- rotations `[-0.5, 0, 0.5]`;
- translations in `[-0.1, 0.1]`;
- 54 images and 20 eigenimages.

Implement both settings as named configs:

```python
basis_config="liao_full_375_pca100"
basis_config="liao_small_54_pca20"
```

Default for the main Step3 diagnostic should be `liao_full_375_pca100`.

### Figures 10 and 11 are the key target

The paper’s Figure 10 tests **LMS-optimal linear combination of PCA/eigenimage basis images** against **known-transform cubic interpolation** over a displacement sweep. This is not the same as deployable MCICA, because LMS uses the known original motionless target. It is a diagnostic of whether the basis span can beat the interpolation floor.

The paper’s Figure 11 compares voxel-index errors for:

- image after rigid-body movement,
- cubic interpolation with known inverse transformation,
- MCICA registration.

The user wants Step3 to reproduce these **conceptually** on the current data, for one subject.

---

## Stage 0 — Create clean Step3 structure

Create:

```bash
/scratch/earasteh/MCICA/Step3/Code
/scratch/earasteh/MCICA/Step3/configs
/scratch/earasteh/MCICA/Step3/scripts
/scratch/earasteh/MCICA/Step3/Results
/scratch/earasteh/MCICA/Step3/Report
/scratch/earasteh/MCICA/Step3/documentation
```

Copy only required code from Step 2. Do not copy old results except for optional audit notes. Use `rsync` or `cp -a`, but exclude:

```bash
Results/
Report/
.venv/
.pytest_cache/
__pycache__/
Backups/
```

Suggested command pattern:

```bash
rsync -a \
  --exclude 'Results' \
  --exclude 'Report' \
  --exclude '.venv' \
  --exclude '.pytest_cache' \
  --exclude '__pycache__' \
  "/scratch/earasteh/MCICA/Step 2/Code/" \
  "/scratch/earasteh/MCICA/Step3/Code/"
```

Also inspect Step 2 for the most recent bash/slurm launcher that runs all methods. Copy it into Step3/scripts but rename it. Do not assume the user knows the latest bash filename. Search for likely candidates:

```bash
find "/scratch/earasteh/MCICA/Step 2" -maxdepth 3 -type f \( -name "*.sh" -o -name "*.sbatch" \) | sort
```

Create a new single-subject launcher:

```bash
/scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_one_subject.sh
```

This launcher must run only one subject and must save outputs to a timestamped folder under Step3/Results.

---

## Stage 1 — Add a real Liao basis module

Create a standalone module, for example:

```bash
/scratch/earasteh/MCICA/Step3/Code/mcica/liao_basis.py
```

It must implement:

### 1. Dense Liao transform pool

Functions:

```python
build_liao_dense_transform_pool(
    rotation_grid_deg=(-2, -1, 0, 1, 2),
    n_translated_versions_per_rotation=2,
    translation_abs_max_vox=0.25,
    rng_seed=0,
    include_identity=True,
) -> np.ndarray
```

Return shape approximately `[375, 6]`, with transform parameters:

```python
[tx_vox, ty_vox, tz_vox, rx_deg, ry_deg, rz_deg]
```

Also implement the small-motion pool:

```python
build_liao_small_transform_pool(...)
```

### 2. One-step transform composition

The Liao paper emphasizes avoiding repeated interpolation by concatenating gross alignment and the local rotation/translation before resampling. Implement or reuse an existing transform composition helper. The basis images must be generated from the original target volume in **one resampling per basis image**, not gross-resampled then local-resampled.

### 3. PCA/eigenimage basis

Function:

```python
build_liao_pca_eigenbasis(
    source_volume,
    transform_pool,
    brain_mask,
    interpolation_order=3,
    variance_threshold=0.999,
    max_components=100,
    min_components=20,
    return_pool=False,
) -> dict
```

Return at least:

```python
{
  "basis_eigenimages": np.ndarray,
  "pool_mean": np.ndarray,
  "raw_pool": optional np.ndarray,
  "singular_values": np.ndarray,
  "explained_variance_ratio": np.ndarray,
  "cumulative_variance": np.ndarray,
  "n_components_retained": int,
  "n_pool": int,
  "metadata": dict,
}
```

Important: save enough metadata so the report can state exactly pool size, PCA components retained, variance captured, interpolation order, source volume type, transform direction, and brain mask voxel count.

### 4. LMS/PCA oracle diagnostic

Function:

```python
fit_lms_weights_to_truth(
    basis_eigenimages,
    pool_mean,
    target_truth,
    brain_mask,
    constraint="unconstrained_lstsq",
) -> dict
```

This is diagnostic only. It can use the known truth. It should return the reconstruction and metrics. It is the implementation of the paper’s Eq. (15)-style diagnostic. Label it clearly as:

```text
LMS/PCA diagnostic: uses known truth, not deployable
```

### 5. MCICA/Infomax weights on the same basis

Implement or reuse Step2 MCICA update rules, but make sure it uses the PCA/eigenimage basis, not raw 24/32 transformed copies. Main default:

```python
constraint="unit_l2"
n_components=10
joint_steps=600
lr_schedule="decay" or "cosine"
objective_voxel_mode="full_brain_mask" unless runtime is too high
```

Output the objective trace. Save the trace to CSV and PNG.

---

## Stage 2 — Implement the key one-subject Liao diagnostics

Create a script:

```bash
/scratch/earasteh/MCICA/Step3/Code/scripts/run_liao_fig10_fig11_diagnostics.py
```

It should run for one subject and one selected frame.

Inputs:

```bash
--subject sub-xp101
--data-root /scratch/earasteh/MCICA/Data
--results-root /scratch/earasteh/MCICA/Step3/Results/<timestamp>
--paper-config liao_full_375_pca100
```

### Diagnostic A — Figure 10-style displacement sweep

Use one real BOLD volume as the “motionless” truth, ideally a selected low-motion reference time point:

```python
x0 = v_clean[t0]
```

For each displacement setting:

- Translation sweep along x axis:
  - `x_shift_values = [-1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25]` voxels.
  - Other translations and rotations held near half of maximum basis range, e.g. `ty=0.12`, `tz=0.12`, `rx=1`, `ry=1`, `rz=1`.
- Rotation sweep around z axis:
  - `z_rot_values = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]` degrees.
  - Other parameters held near half range, e.g. `tx=0.12`, `ty=0.12`, `tz=0.12`, `rx=1`, `ry=1`.

For each displacement:

1. Generate moved volume: `x_moved = T(delta) x0`.
2. Compute movement error: `MAE(x_moved, x0)`.
3. Compute exact inverse correction using cubic interpolation: `x_oracle_cubic = T(delta^-1) x_moved` and `MAE(x_oracle_cubic, x0)`.
4. Build a Liao dense transform pool around the moved/gross-aligned volume.
5. Generate PCA/eigenimage basis.
6. Use LMS/PCA diagnostic weights to reconstruct `x0` from the basis.
7. Optionally run MCICA/Infomax on the same PCA basis against the reference ensemble.

Save CSV:

```bash
metrics/liao_fig10_translation_sweep.csv
metrics/liao_fig10_rotation_sweep.csv
```

Required columns:

```text
subject
frame
sweep_type
sweep_value
movement_mae
oracle_cubic_mae
oracle_linear_mae
oracle_quintic_mae
lms_pca_mae
mcica_pca_mae
movement_ssim
oracle_cubic_ssim
lms_pca_ssim
mcica_pca_ssim
n_pool
n_pca_components
pca_variance_captured
pct_voxels_lms_better_than_oracle
pct_voxels_mcica_better_than_oracle
```

Required figures:

```bash
figures/liao_fig10_translation_mae_vs_shift.png
figures/liao_fig10_rotation_mae_vs_rotation.png
figures/liao_fig10_translation_ssim_vs_shift.png
figures/liao_fig10_rotation_ssim_vs_rotation.png
```

The MAE figures must include curves for movement, known-transform cubic inverse, LMS/PCA basis diagnostic, and MCICA/PCA if run. Add shaded or annotated regions where LMS/PCA or MCICA/PCA is below known-transform cubic inverse.

### Diagnostic B — PCA component sweep

For one or more representative displacement values, e.g.

```python
delta = [0.12, 0.12, 0.12, 1, 1, 1]
```

and optionally a larger displacement:

```python
delta = [0.75, 0.12, 0.12, 1, 1, 1]
```

run:

```python
k_values = [5, 10, 20, 32, 50, 64, 100, 150, 200]
```

For each `k`, reconstruct with LMS/PCA and MCICA/PCA if feasible. Save:

```bash
metrics/liao_pca_component_sweep.csv
figures/liao_pca_component_sweep_mae.png
figures/liao_pca_component_sweep_ssim.png
```

This figure is essential. It is the direct answer to the user’s expectation about Rui Liao’s PCA/eigenimage idea.

### Diagnostic C — Figure 11-style voxel-index error plot

Pick one representative rigid movement, ideally:

```python
delta = [0.12, 0.12, 0.12, 1, 1, 1]
```

For one selected slice or the whole brain mask flattened with a stride, compute signed or absolute error arrays:

```python
err_movement = x_moved - x0
err_oracle_cubic = x_oracle_cubic - x0
err_lms_pca = x_lms_pca - x0
err_mcica_pca = x_mcica_pca - x0
```

Plot one of every N voxels, matching Liao Figure 11 style. Save:

```bash
figures/liao_fig11_voxel_index_error_absolute.png
figures/liao_fig11_voxel_index_error_signed.png
metrics/liao_fig11_voxel_error_summary.csv
```

The summary CSV must include:

```text
method
mae
median_abs_error
p95_abs_error
max_abs_error
pct_voxels_better_than_oracle_cubic
pct_boundary_voxels_better_than_oracle_cubic
pct_interior_voxels_better_than_oracle_cubic
```

Create a boundary mask using high gradient or brain-edge voxels. The user specifically wants to know whether the PCA basis can beat known-transform interpolation at **some voxel indexes**. Therefore report voxel-wise percentages and show examples.

### Diagnostic D — Oracle-candidate inclusion sanity check

Create an additional diagnostic where the exact inverse transform is included in the candidate transform pool before PCA. This is synthetic-only and must be labeled:

```text
oracle candidate included: diagnostic only, not deployable
```

Save:

```bash
metrics/oracle_candidate_inclusion.csv
figures/oracle_candidate_inclusion_mae.png
```

---

## Stage 3 — Implement Liao-faithful baseline MCICA cleanly

Create or revise:

```bash
/scratch/earasteh/MCICA/Step3/Code/mcica/methods/baseline_mcica_liao.py
```

This method must:

1. Use the Liao dense transform pool and PCA/eigenbasis module.
2. Use unit-L2 norm constraint for `p` as the main Liao-faithful mode.
3. Use reference ensemble selected by the same 10 low-motion principal-axis discrepancy logic.
4. Use 10 ICA components unless in a sweep.
5. Save objective trace.
6. Save basis metadata.
7. Save corrected NIfTI for the one-subject benchmark.
8. Never be labeled simply “Baseline MCICA”; label must be:
   - machine name: `baseline_mcica_liao_pca`
   - display name: `Baseline MCICA (Liao PCA/eigenbasis)`

Keep the historical baseline as:

- machine name: `baseline_mcica_legacy`
- display name: `Baseline MCICA (legacy Step2 raw basis)`

If the old code uses `baseline_mcica`, map the report label clearly and never leave ambiguous “baseline” labels.

---

## Stage 4 — Audit and optionally adapt extended methods

The user explicitly asked whether the extended methods are also using the Liao PCA idea. Step3 must answer this directly.

Create an audit file:

```bash
/scratch/earasteh/MCICA/Step3/documentation/extended_methods_liao_basis_audit.md
```

For each method, state:

| Method | Uses discrete basis? | Current basis source | Raw transformed copies or PCA/eigenbasis? | Can use Liao basis? | Step3 variant implemented? |
|---|---|---|---|---|---|

Methods to audit:

- Baseline MCICA legacy
- Baseline MCICA Liao PCA
- Flow MCICA
- Amortized MCICA current
- Amortized MCICA expanded
- Adaptive Basis MCICA static
- Adaptive Basis MCICA iterative
- Adaptive Direct Refine
- Adaptive Hybrid
- Dynamic Recomputed-Basis MCICA / DRB, if present in Step2 code
- FSL MCFLIRT, for comparison only

### Required variant logic

Do not fake that every method uses PCA. Instead:

- If a method naturally uses a weighted basis of transformed copies, add a `basis_mode` option:
  - `legacy_raw`
  - `liao_pca`
- If a method only uses direct continuous optimization and has no discrete basis, do not force PCA inside it. Instead add a seed variant if appropriate:
  - `adaptive_direct_refine_legacy_seed`
  - `adaptive_direct_refine_liao_seed`
- If a method cannot reasonably use the Liao PCA basis without retraining or a major redesign, document that and do not claim it used PCA.

At minimum implement and run these one-subject variants:

```text
baseline_mcica_legacy
baseline_mcica_liao_pca
flow_mcica_legacy
flow_mcica_liao_pca
adaptive_static_legacy
adaptive_static_liao_pca
adaptive_direct_refine_legacy_seed
adaptive_direct_refine_liao_seed
adaptive_hybrid_legacy
adaptive_hybrid_liao_seed
fsl_mcflirt_default
oracle_inverse_motion
corrupted_input
```

For amortized methods:

- If the current amortized model cannot be used with Liao PCA basis without retraining, do not run a misleading method.
- Instead create a diagnostic entry:
  - `amortized_current_legacy`
  - `amortized_expanded_legacy`
  - `amortized_liao_pca_requires_retraining` documented in audit.
- If a lightweight one-subject retraining is feasible, run it only as an exploratory diagnostic and label it clearly.

For DRB:

- If the code exists in Step2 and can be adapted safely, run:
  - `drb_legacy`
  - `drb_liao_seed`
- If too expensive for one-subject Step3, document as deferred.

---

## Stage 5 — One-subject benchmark

Create a one-subject benchmark script:

```bash
/scratch/earasteh/MCICA/Step3/Code/scripts/run_step3_one_subject_benchmark.py
```

It should:

1. Load one subject from `/scratch/earasteh/MCICA/Data`.
2. Build synthetic activation and motion as in Step2 unless changed explicitly.
3. Use the selected reference ensemble.
4. Run corrupted input, oracle inverse motion, old baseline legacy, new Liao PCA baseline, and extended method variants above.
5. Compute SSIM, PSNR, MAE, parameter error when available, activation metrics, variance scatter metrics, interpolation-floor comparisons, and FC distribution metrics only if enough frames exist to be meaningful.
6. Save machine-readable metrics:

```bash
metrics/one_subject_method_summary.csv
metrics/one_subject_case_metrics.csv
metrics/activation_preservation_summary.csv
metrics/variance_scatter_summary.csv
metrics/fc_distribution_summary.csv
metrics/interpolation_floor_summary.csv
```

7. Save corrected NIfTI outputs:

```bash
corrected_outputs/<method_name>/*.nii.gz
```

Do not include empty tables with dashes unless the method is explicitly deferred. If something fails, write a clear failure log and do not silently continue into a misleading report.

---

## Stage 6 — Required figures for Step3 report

The report must include these figures, in this order:

### Liao-specific diagnostics

1. **Figure L1 — Liao Fig. 10-style translation sweep**: MAE vs x-shift; movement, oracle cubic inverse, LMS/PCA, MCICA/PCA; highlight regions where LMS/PCA or MCICA/PCA is below oracle cubic inverse.
2. **Figure L2 — Liao Fig. 10-style rotation sweep**: MAE vs z-rotation; same curves.
3. **Figure L3 — PCA component sweep**: number of eigenimages/components vs MAE; include oracle cubic inverse horizontal line.
4. **Figure L4 — PCA component sweep SSIM**: number of eigenimages/components vs SSIM; include oracle cubic inverse horizontal line.
5. **Figure L5 — Liao Fig. 11-style voxel-index absolute error**: movement, oracle cubic inverse, LMS/PCA, MCICA/PCA; one of every N voxels.
6. **Figure L6 — Voxel-wise “better than oracle” map or histogram**: show where LMS/PCA and/or MCICA/PCA have lower absolute error than oracle cubic inverse.
7. **Figure L7 — Oracle-candidate inclusion diagnostic**: with and without oracle candidate in the pool.

### Method comparison diagnostics

8. **Figure M1 — One-subject SSIM/PSNR/MAE bar plot**: all methods, with clear legacy vs Liao baseline labels.
9. **Figure M2 — Motion fidelity vs activation preservation**: x-axis SSIM or MAE; y-axis ρC.
10. **Figure M3 — Activation attenuation vs false outside activation**: AttenC vs FNm.
11. **Figure M4 — Variance scatter/reduction summary**: include Liao PCA baseline and legacy baseline separately.
12. **Figure M5 — Extended methods basis audit plot**: show which methods used legacy raw basis, Liao PCA/eigenbasis, direct refine only, or not applicable.
13. **Figure M6 — FC distribution only if meaningful**: include but do not overclaim; if corrupted is closer to zero than corrected methods, state that clearly.

---

## Stage 7 — Report generation

Create a report generator:

```bash
/scratch/earasteh/MCICA/Step3/Code/scripts/generate_step3_liao_report.py
```

Generate:

```bash
/scratch/earasteh/MCICA/Step3/Report/MCICA_Step3_Liao_OneSubject_<timestamp>.md
/scratch/earasteh/MCICA/Step3/Report/MCICA_Step3_Liao_OneSubject_<timestamp>.tex
/scratch/earasteh/MCICA/Step3/Report/MCICA_Step3_Liao_OneSubject_<timestamp>.pdf
```

Also update:

```bash
/scratch/earasteh/MCICA/Step3/Report/latest_step3_liao_report.md
/scratch/earasteh/MCICA/Step3/Report/latest_step3_liao_report.tex
/scratch/earasteh/MCICA/Step3/Report/latest_step3_liao_report.pdf
```

The report must contain:

1. Why Step3 exists: Step2 had mixed old/new baselines and ambiguous labels.
2. Liao paper target: 375 dense shifted/rotated images, PCA/eigenimages, 99.9% variance, 100 eigenimages, unit-L2 constraint, Fig. 10/11 conceptual replication.
3. Implementation audit: copied code and changed files.
4. Liao basis diagnostics: explain whether LMS/PCA and MCICA/PCA beat known-transform cubic interpolation globally, at boundaries, or only for selected voxels.
5. One-subject method comparison.
6. Extended-method basis audit.
7. Honest conclusion.

Use cautious language: “better than oracle” here means lower voxel-intensity error after resampling/interpolation, not better knowledge of physical motion.

---

## Stage 8 — Bash/slurm launcher

Create:

```bash
/scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_one_subject.sh
```

It must:

1. Use `set -euo pipefail`.
2. Load compatible modules from Step2 launchers.
3. Activate a Step3-local or compatible Python environment.
4. Set:

```bash
export PYTHONPATH="/scratch/earasteh/MCICA/Step3/Code:${PYTHONPATH:-}"
```

5. Create timestamped result folder:

```bash
RESULTS_ROOT="/scratch/earasteh/MCICA/Step3/Results/liao_one_subject_$(date +%Y%m%d_%H%M%S)"
```

6. Run in order:

```bash
python Code/scripts/run_liao_fig10_fig11_diagnostics.py --subject sub-xp101 --results-root "$RESULTS_ROOT" --data-root "$DATA_ROOT"
python Code/scripts/run_step3_one_subject_benchmark.py --subject sub-xp101 --results-root "$RESULTS_ROOT" --data-root "$DATA_ROOT"
python Code/scripts/generate_step3_liao_report.py --results-root "$RESULTS_ROOT" --report-root "$STEP3_REPORT" --compile-pdf
```

7. Save logs to `$RESULTS_ROOT/logs/`.
8. Print final paths to report PDF and metrics CSVs.

Also create a Slurm version if needed:

```bash
/scratch/earasteh/MCICA/Step3/scripts/submit_step3_liao_one_subject.sbatch
```

Suggested resources:

```bash
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --job-name=mcica_step3_liao1
```

---

## Stage 9 — Acceptance criteria

This task is not complete unless all these exist:

```bash
/scratch/earasteh/MCICA/Step3/Code/mcica/liao_basis.py
/scratch/earasteh/MCICA/Step3/Code/mcica/methods/baseline_mcica_liao.py
/scratch/earasteh/MCICA/Step3/Code/scripts/run_liao_fig10_fig11_diagnostics.py
/scratch/earasteh/MCICA/Step3/Code/scripts/run_step3_one_subject_benchmark.py
/scratch/earasteh/MCICA/Step3/Code/scripts/generate_step3_liao_report.py
/scratch/earasteh/MCICA/Step3/scripts/run_step3_liao_one_subject.sh
/scratch/earasteh/MCICA/Step3/documentation/extended_methods_liao_basis_audit.md
```

And every successful run must produce:

```bash
metrics/liao_fig10_translation_sweep.csv
metrics/liao_fig10_rotation_sweep.csv
metrics/liao_pca_component_sweep.csv
metrics/liao_fig11_voxel_error_summary.csv
metrics/oracle_candidate_inclusion.csv
metrics/one_subject_method_summary.csv
figures/liao_fig10_translation_mae_vs_shift.png
figures/liao_fig10_rotation_mae_vs_rotation.png
figures/liao_pca_component_sweep_mae.png
figures/liao_pca_component_sweep_ssim.png
figures/liao_fig11_voxel_index_error_absolute.png
figures/liao_fig11_voxel_index_error_signed.png
figures/voxelwise_better_than_oracle_histogram.png
Report/latest_step3_liao_report.pdf
```

The report must not contain ambiguous “Baseline MCICA” labels, “ImprovementV6 outputs not found” unless clearly irrelevant to Step3, empty tables full of dashes, or claims that a method used Liao PCA basis without code/audit proof.

---

## Stage 10 — What to do if runtime is too high

Prioritize in this order:

1. Figure 10-style LMS/PCA diagnostics.
2. PCA component sweep.
3. Figure 11-style voxel-index error plot.
4. Liao PCA baseline vs old baseline vs oracle.
5. Extended-method basis audit.
6. Extended-method variants.
7. FC diagnostics.

If runtime is too high, reduce the number of displacement values, `k` values, method variants, or MCICA objective voxels. Do not silently drop the Liao diagnostics. Log every reduction in:

```bash
Results/<timestamp>/RUN_LIMITATIONS.md
```

---

## Final instruction to Codex

Do not just rewrite the report. Modify the Step3 code and scripts so the desired diagnostics are actually computed. The central deliverable is a **one-subject Step3 PDF report** that directly answers:

1. Does a Liao-style dense PCA/eigenimage basis reduce interpolation error compared with known-transform cubic inverse correction?
2. Does this happen globally, at boundaries, or only for selected voxels?
3. How does performance change with the number of PCA/eigenimage components?
4. Does deployable MCICA/Infomax on the same basis also beat the interpolation floor, or only the non-deployable LMS diagnostic?
5. Which extended MCICA-family methods actually use the Liao PCA/eigenimage basis, and which do not?
6. When a figure says “baseline,” is it legacy Step2 raw-basis baseline or Liao PCA/eigenbasis baseline?

Make all answers explicit in the report and save all metrics/figures so the user can verify them.


So I want reuslst and reports try to answer questiosna nd solve condsusion over runing the Ruiliaos baseline MCICA and otehr exteneded MCICA methdos base don that to get final report nly for one subjects