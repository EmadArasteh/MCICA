# MCICA Project Workflow (Updated to Latest Extended Report)

This document describes the current end-to-end MCICA benchmark workflow implemented under `/scratch/earasteh/MCICA`, aligned with the revised report generated for:

- `/scratch/earasteh/MCICA/Results/full_multisub_20260409_173743`

## 1) Project Goal

Build and benchmark fMRI motion-correction pipelines with known synthetic ground truth so methods can be compared fairly and quantitatively.

Methods benchmarked:

- Baseline MCICA (classical reference)
- Amortized MCICA
- Flow MCICA
- Adaptive Basis MCICA

Core benchmark outputs:

- corrected volumes
- image-fidelity metrics (SSIM, PSNR)
- transform-parameter recovery error
- runtime
- method objectives

## 2) Data Used

Clean data source:

- OpenNeuro ds002336 motor localizer subset, copied under:
  - `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs`

Subjects currently benchmarked:

- `sub-xp101 ... sub-xp110`

Data checks performed in benchmark flow:

- BOLD 4D existence and loadability
- TR and run duration consistency
- event timing within run duration
- metadata/data consistency written in per-subject and report artifacts

## 3) Synthetic Motion Protocol (Current Implementation)

For each synthetic case:

1. Select clean target frame from low-discrepancy pool.
2. Select references (`k_ref=10`) using paper-style medoid logic:
   - pairwise principal-axes discrepancy between timepoints
   - choose medoid (lowest total discrepancy)
   - choose nearest neighbors to medoid
3. Sample rigid corruption parameters:
   - rotations from `{-2,-1,0,1,2}` deg (paper-style regime)
   - small translations (bounded by config and capped near ~0.25 voxel in sampling rule)
4. Corrupt clean frame with rigid transform around volume center.
5. Compute exact inverse transform by homogeneous-matrix inversion.
6. Construct basis set around coarse principal-axes prealignment:
   - full regime: dense rotation combinations + shifted variants
   - small-motion regime (`<0.1` discrepancy): reduced grid
   - compose in one step to avoid interpolation chaining artifacts

Transform/synthesis details:

- center-based voxel-space rigid transform
- cubic interpolation (`order=3`) for synthesis/correction paths
- constant background fill (`cval=0.0`)

## 4) Methods (What Is Actually Implemented)

Code root:

- `/scratch/earasteh/MCICA/Code/mcica`

### 4.1 Baseline MCICA (`baseline_mcica`)

- Uses MCICA-style Infomax objective surrogate (`H(Y)-H(X)` form).
- Uses strict joint Eq.11-13 style optimizer over `(W, p, lambda)` in current baseline path.
- Builds movement-related candidate pool around coarse prealignment.
- Uses selected basis candidates for correction synthesis.

### 4.2 Amortized MCICA (`amortized_mcica`)

- MLP predicts basis logits in one forward pass.
- Input feature is explicit:
  - `[downsampled(v_t), mean(reference), std(reference)]`
- Softmax with temperature gives `p_theta`.
- Top-k sparsification and transform-space synthesis reduce blur from dense mixtures.

### 4.3 Flow MCICA (`flow_mcica`)

- Uses invertible coupling-flow blocks instead of purely linear unmixing.
- Objective includes entropy terms plus flow log-determinant Jacobian term.
- Optimizes per-case basis logits and flow parameters.
- Applies top-k + transform-space synthesis for final reconstruction.

### 4.4 Adaptive Basis MCICA (`adaptive_basis_mcica`)

- Two-stage basis generation:
  - coarse proposals
  - ranking and top-k selection
  - local refinement around top candidates
- Runs MCICA optimization only on refined basis.
- This is the strongest method in current benchmark fidelity/recovery results.

## 5) Metrics and Interpretation

Stored in `case_metrics.csv`:

- `ssim` (higher better)
- `psnr` (higher better)
- `objective` (higher better within same objective family)
- `param_l2_error` (lower better)
- `runtime_sec` (lower better)

Implementation notes:

- PSNR uses dynamic range (`I_max = max-min` of compared volumes).
- SSIM uses local Gaussian-window statistics (`sigma=1.2`) with constants derived from dynamic range.
- Parameter error is measured directly in 6-DoF transform-parameter space.

## 6) Running the Benchmark

### Full multi-subject (recommended)

- `bash /scratch/earasteh/MCICA/run_full_motion_corrections.sh`

Behavior:

- submits GPU Slurm job by default
- requires CUDA (GPU mode)
- resumable at subject level
- method-level resume inside each subject run
- regenerates aggregate report at end

### Local mode

- `bash /scratch/earasteh/MCICA/run_full_motion_corrections.sh --local <OUT_ROOT> <SUBJECTS_CSV>`

### Single subject/method script path

- `bash /scratch/earasteh/MCICA/Code/scripts/run_all_methods.sh <config.json> <out_dir>`

## 7) Output Structure

Per-subject:

- `<OUT_ROOT>/sub-xxx/case_metrics.csv`
- `<OUT_ROOT>/sub-xxx/summary.json`
- `<OUT_ROOT>/sub-xxx/mcica_report.tex`
- `<OUT_ROOT>/sub-xxx/mcica_report.pdf`
- `<OUT_ROOT>/sub-xxx/figures/data_structure.txt`
- `<OUT_ROOT>/sub-xxx/figures/slice_comparison_case_000.png`
- `<OUT_ROOT>/sub-xxx/figures/slice_error_case_000.png`
- `<OUT_ROOT>/sub-xxx/figures/training_history.png`

Aggregate extended report:

- `<OUT_ROOT>/mcica_multisubject_extended_report.tex`
- `<OUT_ROOT>/mcica_multisubject_extended_report.pdf`
- `<OUT_ROOT>/mcica_multisubject_extended_report.pptx`
- `<OUT_ROOT>/mcica_multisubject_extended_report_slides.md`
- `<OUT_ROOT>/mcica_multisubject_extended_summary.json`
- `<OUT_ROOT>/mcica_report_revision_changelog.md`

Aggregate figures (`<OUT_ROOT>/figures_multisub`):

- `figure1_methodology_main.png` (new A-G explanatory methodology figure)
- `figure1_pipeline_legacy.png` (legacy compact pipeline)
- `figure2_motion_intuition.png`
- `figure3_metric_explainer.png`
- `figure2_ssim_heatmap.png`
- `figure3_psnr_heatmap.png`
- `figure4_objective_vs_dispnorm.png`
- `figure5_runtime_vs_ssim.png`
- `figure6_best_method_counts.png`
- `figure7_method_block_diagrams.png`
- `figure8_training_histories.png`
- `figure9_training_aggregate.png`
- `figure10_reference_selection.png`

## 8) Report Generation Pipeline

Generator entrypoint:

- `/scratch/earasteh/MCICA/Code/generate_multisubject_report.py`

Main report builder module:

- `/scratch/earasteh/MCICA/Code/mcica/multi_subject_report.py`

Current revised report includes:

- explicit notation/symbol definitions with shapes and role type
- method sections in fixed structure (intuition -> IO -> math -> algorithm -> optimization -> reconstruction -> tradeoff)
- expanded synthetic setup and metric interpretation
- extracted hyperparameter appendix from code configs
- richer training diagnostics and interpretation
- improved PPT export based on revised structure and figures

## 9) Reproducibility and Resume Behavior

- Timestamped output roots by default unless overridden.
- Subject configs saved under `<OUT_ROOT>/configs`.
- Fixed seeds supported.
- Existing completed subject outputs are preserved.
- Existing completed `(case_id, method)` rows are reused.
- Aggregate report can be regenerated without rerunning all benchmark compute.
